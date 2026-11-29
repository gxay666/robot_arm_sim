#!/usr/bin/env bash
## @file train_policy.sh
# @brief 用本地 SO-101 示范数据训练 ACT、Diffusion Policy 或 SmolVLA。
# @details 前三个位置参数依次为策略名、数据集目录和输出目录，其余参数转交 LeRobot。
# @note LEROBOT_PYTHON 可选择训练解释器，SMOLVLA_BASE 可选择 SmolVLA 的基础模型。

set -euo pipefail

if (( $# < 3 )); then
  echo "用法: $0 {act|diffusion|smolvla} DATASET_DIR OUTPUT_DIR [LeRobot options]..." >&2
  exit 2
fi

policy=$1
dataset=$2
output=$3
shift 3
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

case "$policy" in
  act)
    settings=(
      --policy.type=act --policy.chunk_size=24 --policy.n_action_steps=8
      --policy.dim_model=256 --policy.dim_feedforward=1024
      --policy.n_encoder_layers=3 --policy.n_vae_encoder_layers=2
      --policy.kl_weight=1.0 --policy.optimizer_lr=0.0001 --policy.optimizer_lr_backbone=0.00003
    )
    ;;
  diffusion)
    settings=(
      --policy.type=diffusion --policy.horizon=24 --policy.n_action_steps=8
      --policy.down_dims='[128,256,384]' --policy.use_separate_rgb_encoder_per_camera=false
      --policy.num_train_timesteps=100 --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10
      --policy.scheduler_warmup_steps=50 --policy.do_mask_loss_for_padding=true
    )
    ;;
  smolvla)
    settings=(
      "--policy.path=${SMOLVLA_BASE:-lerobot/smolvla_base}"
      --policy.input_features='{}' --policy.load_vlm_weights=false
      --policy.chunk_size=24 --policy.n_action_steps=8 --policy.resize_imgs_with_padding='[128,128]'
      --policy.num_steps=6 --policy.scheduler_warmup_steps=50
    )
    ;;
  *)
    echo "未知策略 $policy" >&2
    exit 2
    ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
trainer=("$repo_root/.venv/bin/lerobot-train")
if [[ -n ${LEROBOT_PYTHON:-} ]]; then
  trainer=("$LEROBOT_PYTHON" -m lerobot.scripts.lerobot_train)
fi
exec "${trainer[@]}" \
  --dataset.repo_id=local/so101-pick-place "--dataset.root=$dataset" --dataset.video_backend=pyav \
  "--output_dir=$output" --policy.device=cuda --policy.push_to_hub=false \
  --trackio.enable=false --accelerator.mixed_precision=bf16 \
  --seed=42 --steps=1200 --save_freq=1200 --log_freq=50 --batch_size=8 --num_workers=2 \
  "${settings[@]}" "$@"
