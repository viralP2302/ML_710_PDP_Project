#!/bin/bash
# Launch Experiment 0: Single-GPU baseline
# Usage: bash scripts/launch_single.sh [SEED] [GPU_ID]
#   SEED    - random seed (default: 42)
#   GPU_ID  - which GPU to use (default: 0)

set -e
cd "$(dirname "$0")/.."

SEED=${1:-42}
GPU_ID=${2:-0}

source /l/users/ankan.deria/LSTEAM/env/LSTEAM/env_lsteam/bin/activate

echo "=== Experiment 0: Single-GPU Baseline ==="
echo "  Seed: $SEED | GPU: $GPU_ID"
echo ""

CUDA_VISIBLE_DEVICES=$GPU_ID python train_single.py \
    --config configs/base.yaml \
    --seed $SEED
