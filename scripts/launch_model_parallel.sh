#!/bin/bash
# Launch Experiment 2: 2-GPU model parallelism
# Usage: bash scripts/launch_model_parallel.sh [SEED] [GPU_IDS]
#   SEED    - random seed (default: 42)
#   GPU_IDS - comma-separated GPU IDs (default: 0,1)

set -e
cd "$(dirname "$0")/.."

SEED=${1:-42}
GPU_IDS=${2:-"0,1"}

source /l/users/ankan.deria/LSTEAM/env/LSTEAM/env_lsteam/bin/activate

echo "=== Experiment 2: 2-GPU Model Parallelism ==="
echo "  Seed: $SEED | GPUs: $GPU_IDS"
echo ""

CUDA_VISIBLE_DEVICES=$GPU_IDS python train_model_parallel.py \
    --base-config configs/base.yaml \
    --config configs/model_parallel_2gpu.yaml \
    --seed $SEED
