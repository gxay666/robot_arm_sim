# SO-101 机械臂桌面抓放仿真

在 MuJoCo 中用 SO-101 完成桌面方块抓放。逆运动学专家生成示范，LeRobot 用同一批示范训练 ACT、Diffusion Policy 和 SmolVLA，训练后的策略回到仿真中闭环评测。

| 入口 | 可以做什么 |
|---|---|
| [运行 IK 基线](#运行-ik-基线) | 看抓放仿真、运行批量验收、导出视频 |
| [LeRobot 工作流](#用-lerobot-官方命令采集训练和评测) | 从仿真示范采集跑到训练和闭环评测 |
| [已归档的策略实验](#已归档的策略实验) | 查看结果、回放与 checkpoint 复现命令 |
| [目录与文档](#目录与文档) | 查找源码、教学练习和实验报告 |

以下命令从仓库根目录运行，使用项目的 `.venv`。项目在 MuJoCo 3.8.1 和 LeRobot 0.7.0 下验证。

## SO-101 方块抓放

### 运行 IK 基线

SO-101 夹起一个边长 24 mm 的方块，将它搬到托盘上，松爪后撤离。脚本从仿真中读取物体位置，通过逆运动学生成关节轨迹。方块由夹爪接触与摩擦搬运。 [场景 XML](simulations/so101/scene.xml) · [SO-101 模型来源与许可](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)

```bash
# 有图形会话时观看一回合
.venv/bin/python simulations/so101/run_pick_place.py --viewer

# 无窗口验收，首回合为固定开场，其余回合在 X/Y 各 ±12 mm 内采样
.venv/bin/python simulations/so101/run_pick_place.py --episodes 50 --seed 42

# 使用 OSMesa 离屏导出视频
MUJOCO_GL=osmesa .venv/bin/python simulations/so101/run_pick_place.py \
  --video /tmp/so101-pick-and-place.mp4
```

固定种子验收 **50/50** 成功。成功要求双指接触时至少抬升 4 cm，且松爪后方块在托盘上连续稳定至少 0.25 秒。稳定判据还检查接触、中心距离和速度。 [基线回放](simulations/so101/results/videos/so101-pick-and-place.mp4) · [评分与控制代码](simulations/so101/run_pick_place.py)

### 用 LeRobot 官方命令采集、训练和评测

先在项目的 Python 环境里注册本地插件。需要 LeRobot 0.7、Gymnasium 和 MuJoCo。以下命令从仓库根目录运行。 [LeRobot 仿真接口](https://huggingface.co/docs/lerobot/simulation)

```bash
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
export MUJOCO_GL=egl
run_dir="$(mktemp -d /tmp/so101-lerobot.XXXXXX)"
export HF_DATASETS_CACHE="$run_dir/hf-datasets"
```

没有 EGL 时，可在已安装 OSMesa 的机器上使用 `MUJOCO_GL=osmesa`。采集用 `so101_ik` 提供专家动作，从种子 42 开始采样方块位置。下面录制两回合，数据保存在本地。

```bash
.venv/bin/lerobot-record \
  --robot.type=sim --robot.env.type=so101_pick_place \
  --robot.env.expert=true --robot.env.seed=42 --teleop.type=so101_ik \
  --dataset.repo_id=local/so101-pick-place --dataset.root="$run_dir/demos" \
  --dataset.fps=25 --dataset.num_episodes=2 --dataset.episode_time_s=180 \
  --dataset.reset_time_s=0 --dataset.no_stamp=true --dataset.video=false \
  --dataset.push_to_hub=false --play_sounds=false \
  --dataset.single_task="Pick up the orange cube and put it on the green tray."
```

官方录制器会保存所有录制回合，`SO-101 expert episode` 日志会给出每个完整回合的物理评分。对正式训练，只选成功示范时，通过 `--dataset.episodes` 传入从 0 开始的回合索引。已归档实验使用 36 条成功示范，采集汇总见下文。

```bash
.venv/bin/lerobot-train \
  --dataset.repo_id=local/so101-pick-place --dataset.root="$run_dir/demos" \
  --policy.type=act --policy.chunk_size=24 --policy.n_action_steps=8 \
  --policy.device=cpu --policy.push_to_hub=false --trackio.enable=false \
  --steps=1 --save_freq=1 --batch_size=2 --num_workers=0 \
  --output_dir="$run_dir/train"

.venv/bin/lerobot-eval \
  --env.type=so101_pick_place --seed=101 --eval.n_episodes=2 --eval.batch_size=1 \
  --policy.path="$run_dir/train/checkpoints/last/pretrained_model" --policy.device=cpu \
  --output_dir="$run_dir/eval"
```

这里的一步 CPU 训练用于验证工具链。评测会在 `eval/` 下写入 `eval_info.json` 和回放。三种策略的正式 CUDA 训练可以用 `train_policy.sh` 传入原实验参数。若只想验证已有模型，直接用 `lerobot-eval --policy.path` 指向对应的 `pretrained_model/`。

### 已归档的策略实验

三种策略共用 [36 条成功示范、5,760 帧](simulations/so101/results/policies/demos/demo_results.json)。闭环推理使用双相机 RGB 和关节状态，输出五个臂关节和夹爪的目标位置。SmolVLA 额外读取固定抓放指令。下表三行使用同一组 5 个未用于训练的开场，方块在 X/Y 各 ±12 mm 内偏移。

| 策略 | 训练步数 | 成功率 | 评测证据 |
|---|---:|---:|---|
| ACT | 6,000 | 5/5 | [报告](simulations/so101/results/policies/act/evaluations/act-final.json) · [成功回放](simulations/so101/results/policies/act/evaluations/act-final.mp4) |
| Diffusion Policy | 2,600 | 3/5 | [报告](simulations/so101/results/policies/diffusion/sample/evaluations/diffusion-sample-eval.json) · [成功回放](simulations/so101/results/policies/diffusion/sample/evaluations/diffusion-sample-eval.mp4) |
| SmolVLA | 2,400 | 1/5 | [报告](simulations/so101/results/policies/smolvla/evaluations/smolvla-final.json) · [成功回放](simulations/so101/results/policies/smolvla/evaluations/smolvla-success.mp4) |

取得或重新训练相应 checkpoint 后，下列命令可复现表中的开场顺序和报告格式。发行仓库包含评测报告、回放和示范汇总。示范数据与 checkpoint 需在本地生成或另行取得。评测默认使用 CUDA，离屏后端可按环境选择 EGL 或 OSMesa。Diffusion Policy 使用 `diffusers` 额外依赖。

```bash
export MUJOCO_GL=egl
policy_results=simulations/so101/results/policies
run_dir="$(mktemp -d /tmp/so101-eval.XXXXXX)"
for checkpoint in act/checkpoints/006000 diffusion/sample/checkpoints/002600 smolvla/checkpoints/002400; do
  .venv/bin/python simulations/so101/eval_policy.py "$policy_results/$checkpoint/pretrained_model" \
    --episodes 5 --seed 101 --output "$run_dir/${checkpoint%%/*}.json" || break
done
```

## 目录与文档

```text
robot_arm_sim/
├── pyproject.toml              SO-101 仿真插件安装配置
├── lerobot_env_so101/           Gymnasium 环境和 IK 动作提供器
├── simulations/so101/
│   ├── scene.xml               桌面、方块、托盘和相机
│   ├── robotstudio_so101/       机械臂模型、STL 网格和许可证
│   ├── run_pick_place.py       IK 基线、控制和物理判分
│   ├── policy_env.py           共享观测和控制接口
│   ├── train_policy.sh         三种策略的训练参数
│   ├── record_demos.py         归档实验的成功示范采集
│   ├── eval_policy.py          归档实验的闭环评测
│   └── results/
│       ├── videos/            IK 基线回放
│       └── policies/
│           ├── demos/         示范采集汇总
│           ├── act/           评测报告与回放
│           ├── diffusion/     epsilon 与 sample 两组实验
│           └── smolvla/       评测报告与回放
└── scripts/mujoco/              运动学、接触、相机和抓放练习
```

| 要找的内容 | 位置 |
|---|---|
| 示范采集汇总 | [采集报告](simulations/so101/results/policies/demos/demo_results.json) |
| 评测报告与回放 | [SO-101 策略结果](simulations/so101/results/policies/) |
