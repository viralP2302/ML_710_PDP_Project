#!/bin/bash
# Launch Experiment 3: 2-GPU pipeline parallelism
# Usage: bash scripts/launch_pipeline.sh [SEED] [GPU_IDS]
#   SEED    - random seed (default: 42)
#   GPU_IDS - comma-separated GPU IDs (default: 0,1)

set -e
cd "$(dirname "$0")/.."

SEED=${1:-42}
GPU_IDS=${2:-"0,1"}

source /l/users/ankan.deria/LSTEAM/env/LSTEAM/env_lsteam/bin/activate

echo "=== Experiment 3: 2-GPU Pipeline Parallelism ==="
echo "  Seed: $SEED | GPUs: $GPU_IDS"
echo ""

CUDA_VISIBLE_DEVICES=$GPU_IDS python train_pipeline.py \
    --base-config configs/base.yaml \
    --config configs/pipeline_2gpu.yaml \
    --seed $SEED
