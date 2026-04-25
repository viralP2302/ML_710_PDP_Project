#!/bin/bash
# ── Experiment 4: 4-GPU Hybrid (Pipeline x Data Parallel) ──
#
# Architecture:
#   Replica 0: GPU 0 (stage 0) + GPU 1 (stage 1)
#   Replica 1: GPU 2 (stage 0) + GPU 3 (stage 1)
#
# Prerequisites:
#   srun --partition=gpu --nodelist=gpu-01 --gres=gpu:4 --mem=32G --pty bash
#
# Usage:
#   bash scripts/launch_hybrid.sh [SEED]

set -e

SEED=${1:-42}

source /l/users/ankan.deria/LSTEAM/env/LSTEAM/env_lsteam/bin/activate
cd /l/users/ankan.deria/PDP_Project

export CUDA_VISIBLE_DEVICES=0,1,2,3

torchrun --standalone --nproc_per_node=2 \
    train_hybrid.py \
    --base-config configs/base.yaml \
    --config configs/hybrid_4gpu.yaml \
    --seed "$SEED"
