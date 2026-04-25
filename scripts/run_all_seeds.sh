#!/bin/bash
# Run all experiments across all three seeds.
# Usage: bash scripts/run_all_seeds.sh [GPU_SINGLE] [GPU_MULTI]
#   GPU_SINGLE - GPU for single-GPU runs (default: 0)
#   GPU_MULTI  - comma-separated GPUs for 2-GPU runs (default: 0,1)

set -e
cd "$(dirname "$0")/.."

GPU_SINGLE=${1:-0}
GPU_MULTI=${2:-"0,1"}

for SEED in 42 43 44; do
    echo "============================================"
    echo "  Running seed $SEED"
    echo "============================================"

    echo ""
    echo "--- Experiment 0: Single GPU (seed=$SEED) ---"
    bash scripts/launch_single.sh $SEED $GPU_SINGLE

    echo ""
    echo "--- Experiment 1: DDP 2-GPU (seed=$SEED) ---"
    bash scripts/launch_ddp.sh $SEED "$GPU_MULTI"

    echo ""
    echo "--- Experiment 2: Model Parallel 2-GPU (seed=$SEED) ---"
    bash scripts/launch_model_parallel.sh $SEED "$GPU_MULTI"

    echo ""
    echo "--- Experiment 3: Pipeline Parallel 2-GPU (seed=$SEED) ---"
    bash scripts/launch_pipeline.sh $SEED "$GPU_MULTI"
done

echo ""
echo "All runs complete. Generating plots..."
source /l/users/ankan.deria/LSTEAM/env/LSTEAM/env_lsteam/bin/activate
python scripts/plot_results.py
