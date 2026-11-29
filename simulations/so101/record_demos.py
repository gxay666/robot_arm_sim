## @file record_demos.py
# @brief 使用 SO-101 逆运动学控制器采集 LeRobot 格式的抓放示范。

"""用现有 IK 控制器采集双相机 SO-101 示范，保存为本地 LeRobot 数据集。"""

import argparse
import json
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from policy_env import CAMERAS, FPS, IMAGE_SIZE, JOINTS, PolicyEnv, sample_offsets

DATASET_ID = "local/so101-pick-place"


## @brief 将成功回合的双相机帧和关节目标写入数据集，并保存所有尝试的评分。
# @return 至少保存一条成功示范时返回 0，否则返回 1。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("回合数须大于零，种子须非负")

    joints = {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)}
    rgb = {"dtype": "image", "shape": (IMAGE_SIZE, IMAGE_SIZE, 3), "names": ["height", "width", "channel"]}
    features = {"observation.state": joints.copy(), "action": joints.copy(), **{key: rgb.copy() for key in CAMERAS}}
    dataset = LeRobotDataset.create(
        DATASET_ID, root=args.output, fps=FPS, features=features, robot_type="so101_sim", use_videos=False,
        image_writer_threads=2,
    )
    results = []
    try:
        with PolicyEnv() as env:
            for episode, offset in enumerate(sample_offsets(args.episodes, args.seed), 1):
                env.reset(offset)
                frames = []
                for action in env.expert_actions():
                    frames.append({**env.observe(), "action": action})
                    env.step(action)
                assert len(frames) == env.horizon
                result = {"episode": episode, **env.result()}
                print(json.dumps(result), flush=True)
                results.append(result)
                if result["success"]:
                    for frame in frames:
                        dataset.add_frame(frame)
                    dataset.save_episode()
    finally:
        dataset.finalize()
    (args.output / "demo_results.json").write_text(json.dumps(
        {"seed": args.seed, "attempts": results}, indent=2,
    ) + "\n")
    accepted = sum(row["success"] for row in results)
    print(f"已保存 {accepted}/{args.episodes} 个成功示范")
    return int(accepted == 0)


if __name__ == "__main__":
    raise SystemExit(main())
