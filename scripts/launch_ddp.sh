#!/bin/bash
# Launch Experiment 1: 2-GPU DDP baseline
# Usage: bash scripts/launch_ddp.sh [SEED] [GPU_IDS]
#   SEED    - random seed (default: 42)
#   GPU_IDS - comma-separated GPU IDs (default: 0,1)

set -e
cd "$(dirname "$0")/.."

SEED=${1:-42}
GPU_IDS=${2:-"0,1"}

source /l/users/ankan.deria/LSTEAM/env/LSTEAM/env_lsteam/bin/activate

echo "=== Experiment 1: 2-GPU DDP Baseline ==="
echo "  Seed: $SEED | GPUs: $GPU_IDS"
echo ""

CUDA_VISIBLE_DEVICES=$GPU_IDS torchrun \
    --standalone \
    --nproc_per_node=2 \
    train_ddp.py \
    --base-config configs/base.yaml \
    --config configs/ddp_2gpu.yaml \
    --seed $SEED
