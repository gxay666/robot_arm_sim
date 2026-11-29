## @file eval_policy.py
# @brief 加载 LeRobot checkpoint 并在 SO-101 上运行闭环评测。

"""从 LeRobot checkpoint 加载策略，在未用于示范的开场中闭环运行。"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.random_utils import set_seed

from policy_env import CAMERAS, FPS, IMAGE_SIZE, PolicyEnv, sample_offsets


## @brief 加载策略权重和处理器，应用可选的推理步数覆盖。
# @param checkpoint 包含配置和权重的 checkpoint 目录。
# @param device 加载策略和预处理张量的设备名。
# @param action_steps 每次预测后执行的动作数。传入 None 时沿用 checkpoint。
# @param denoise_steps Diffusion Policy 或 SmolVLA 的推理去噪步数。传入 None 时沿用 checkpoint。
# @return 评测模式的策略、观测预处理器及动作后处理器组成的元组。
# @exception ValueError 策略不支持去噪步数覆盖，或 Diffusion Policy 的覆盖值大于训练时步数。
def load_policy(checkpoint, device, action_steps, denoise_steps):
    # 读取 checkpoint 保存的策略配置，并用本次命令指定的设备覆盖原设备。
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    if action_steps is not None:
        # 调整每次预测后实际执行的动作数，再按具体策略的规则重新校验配置。
        config.n_action_steps = action_steps
        config.__post_init__()
    if denoise_steps is not None:
        # Diffusion Policy 的调度器步数和 SmolVLA 的流匹配积分步数存放在不同字段。
        if config.type == "diffusion":
            if denoise_steps > config.num_train_timesteps:
                raise ValueError("去噪步数不能超过训练的扩散时步数")
            config.num_inference_steps = denoise_steps
        elif config.type == "smolvla":
            config.num_steps = denoise_steps
        else:
            raise ValueError("--denoise-steps 适用于 Diffusion Policy 和 SmolVLA")
    # 根据配置找到策略类，加载模型权重，并切换到 PyTorch 评测模式。
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config).eval()
    # 恢复保存的预处理和后处理流程，让预处理输出与模型位于同一设备。
    pre, post = make_pre_post_processors(
        config, checkpoint, preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


## @brief 运行多回合闭环评测，写入 JSON 报告并按需录制双相机回放。
def main():
    # 读取 checkpoint 路径、开场采样方式、推理参数和输出选项。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="逐回合 JSON 报告")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--nominal-start", action="store_true", help="使用无扰动的方块开场")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--action-steps", type=int, help="每次推理后执行的动作数，默认使用 checkpoint 配置")
    parser.add_argument("--denoise-steps", type=int, help="覆盖 Diffusion Policy 或 SmolVLA 的采样步数")
    parser.add_argument("--action-smoothing", type=float, default=1.0, help="低通滤波中新动作的权重，默认 1")
    parser.add_argument("--video", type=Path, help="导出双相机 MP4 回放")
    parser.add_argument("--video-episode", type=int, default=1, help="录制第几个回合，默认第 1 回合")
    args = parser.parse_args()

    # 加载模型前校验参数范围、设备可用性、视频格式和 checkpoint 目录。
    if args.episodes < 1 or args.seed < 0 or any(
        count is not None and count < 1 for count in (args.action_steps, args.denoise_steps)
    ):
        parser.error("回合数和动作数须为正，种子须非负")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，可指定 --device cpu")
    if not 0 < args.action_smoothing <= 1:
        parser.error("--action-smoothing 须大于 0 且不超过 1")
    if not 1 <= args.video_episode <= args.episodes:
        parser.error("--video-episode 必须落在评测回合范围内")
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video 路径须以 .mp4 结尾")
    if not args.checkpoint.is_dir():
        parser.error(f"找不到 checkpoint {args.checkpoint}")

    # 设置评测设备和随机种子，加载所有回合共用的策略。
    device = torch.device(args.device)
    checkpoint = args.checkpoint.resolve()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    policy, pre, post = load_policy(checkpoint, args.device, args.action_steps, args.denoise_steps)
    episodes = []

    # 推理期间关闭梯度记录。离开作用域时统一释放仿真渲染器和视频容器。
    with ExitStack() as stack, torch.inference_mode():
        env = stack.enter_context(PolicyEnv())
        stream = None
        if args.video:
            # 需要录像时才加载 PyAV。两路相机横向拼接，视频宽度为单路图像的两倍。
            import av

            args.video.parent.mkdir(parents=True, exist_ok=True)
            container = stack.enter_context(av.open(str(args.video), "w"))
            stream = container.add_stream("libx264", rate=FPS)
            stream.width, stream.height = 2 * IMAGE_SIZE, IMAGE_SIZE
            stream.pix_fmt = "yuv420p"

        # 预先采样每回合方块的 XY 偏移。固定开场把偏移置零。
        offsets = sample_offsets(args.episodes, args.seed)
        if args.nominal_start:
            offsets.fill(0)
        for episode, offset in enumerate(offsets, 1):
            # 重置场景和评测状态，避免前一回合的动作队列或处理器缓存影响下一回合。
            env.reset(offset)
            policy.reset()
            pre.reset()
            post.reset()
            # 每个控制周期读取当前观测，再执行策略选出的一个动作。
            for _ in range(env.horizon):
                observation = env.observe()
                if stream is not None and episode == args.video_episode:
                    # 只录制指定回合，保存执行本周期动作前的双相机画面。
                    images = np.concatenate([observation[key] for key in CAMERAS], axis=1)
                    frame = av.VideoFrame.from_ndarray(images, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                task = observation.pop("task")
                # 将双相机图像、关节状态和任务指令整理成策略需要的单样本 batch。
                batch = pre(prepare_observation_for_inference(observation, device, task, "so101_sim"))
                # ACT 默认在动作队列为空时预测一段动作，每个控制周期从队列取一个。
                # post 按 checkpoint 配置反归一化动作。随后去掉 batch 维，转成 CPU 上的 NumPy 数组。
                action = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
                if args.action_smoothing < 1:
                    # 将新目标与执行器当前保存的目标混合，减小相邻控制周期的目标跳变。
                    weight = args.action_smoothing
                    action = weight * action + (1 - weight) * env.data.ctrl[env.motors]
                # 将六维关节位置目标交给仿真，推进一个控制周期。
                env.step(action)
            # 回合结束后读取物理评分，保留逐回合结果并即时打印。
            result = {"episode": episode, **env.result()}
            episodes.append(result)
            print(json.dumps(result), flush=True)
        if stream is not None:
            # 关闭视频容器前写出编码器缓冲中的剩余数据包。
            for packet in stream.encode():
                container.mux(packet)

    # 汇总实际使用的评测配置、成功回合数和逐回合评分。
    report = {
        "policy": policy.config.type,
        "checkpoint": str(checkpoint.relative_to(Path.cwd()) if checkpoint.is_relative_to(Path.cwd()) else checkpoint),
        "seed": args.seed,
        "nominal_start": args.nominal_start,
        "fps": FPS,
        "action_steps": policy.config.n_action_steps,
        "action_smoothing": args.action_smoothing,
        "video_episode": args.video_episode if args.video else None,
        "successes": sum(episode["success"] for episode in episodes),
        "episodes": episodes,
    }
    # 将生成式策略实际使用的采样步数一并写入报告。
    if policy.config.type == "diffusion":
        report["denoise_steps"] = policy.diffusion.num_inference_steps
    elif policy.config.type == "smolvla":
        report["denoise_steps"] = policy.config.num_steps
    # 保存便于对照实验的 JSON，在终端打印成功数和总回合数。
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f'{report["policy"]} 成功 {report["successes"]}/{args.episodes}', flush=True)


# 直接运行脚本时启动评测，导入时可单独使用 load_policy()。
if __name__ == "__main__":
    main()
