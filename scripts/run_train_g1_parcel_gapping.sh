#!/usr/bin/env bash
set -euo pipefail

# Launch Faster-WAM 2-GPU (10-epoch) training on Galbot One G1 parcel_gapping (offline, local weights).
# Default: 2 GPUs (CUDA_VISIBLE_DEVICES=1,7). Override GPUs or extra CLI flags as needed:
#   bash scripts/run_train_g1_parcel_gapping.sh
#   CUDA_VISIBLE_DEVICES=1,7 bash scripts/run_train_g1_parcel_gapping.sh --save_freq=31200

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV_BIN="/mnt/data3/jiangxirui/conda_envs/fasterwam/bin"
CONFIG_PATH="${REPO_ROOT}/configs/parcel_gapping/fasterwam_parcel_gapping_rel48_3cam.yaml"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,7}"

IFS=',' read -ra GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
NUM_PROCESSES="${NUM_PROCESSES:-${#GPU_LIST[@]}}"

if [[ "${NUM_PROCESSES}" -gt 1 ]]; then
  exec "${CONDA_ENV_BIN}/accelerate" launch \
    --num_processes="${NUM_PROCESSES}" \
    --mixed_precision=bf16 \
    -m lerobot.scripts.lerobot_train \
    --config_path="${CONFIG_PATH}" \
    "$@"
else
  exec "${CONDA_ENV_BIN}/lerobot-train" \
    --config_path="${CONFIG_PATH}" \
    "$@"
fi
