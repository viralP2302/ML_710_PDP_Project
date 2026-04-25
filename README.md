# ML 710 Parallel and Distributed Programming Project

DeiT-Tiny training on CIFAR-100 with multiple parallelization strategies in PyTorch.

## Project Goal

This project evaluates how different parallel and distributed training strategies impact:

- throughput (samples/second)
- epoch time
- GPU utilization and memory usage
- statistical efficiency
- goodput

## Model and Dataset

- Model: `deit_tiny_patch16_224` (timm)
- Dataset: CIFAR-100
- Framework: PyTorch

## Implemented Experiments

1. **Experiment 0: Single-GPU Baseline**
   - Training on one GPU for reference metrics.

2. **Experiment 1: 2-GPU Data Parallel (DDP)**
   - Full model replica per GPU.
   - Gradient synchronization via NCCL all-reduce.

3. **Experiment 2: 2-GPU Model Parallelism**
   - DeiT blocks split across two GPUs.
   - Explicit activation transfer between stages.

4. **Experiment 3: 2-GPU Pipeline Parallelism**
   - GPipe-style microbatch pipeline with CUDA streams.
   - Overlapped stage execution.

5. **Experiment 4: 4-GPU Hybrid Parallelism**
   - Two 2-GPU pipeline replicas + cross-replica gradient sync.

## Repository Structure

- `src/`: core modules (model factory, engine, metrics, parallel wrappers)
- `configs/`: YAML configs per strategy
- `train_single.py`, `train_ddp.py`, `train_model_parallel.py`, `train_pipeline.py`, `train_hybrid.py`: entrypoints
- `scripts/`: launch scripts, plotting, presentation builder
- `outputs/`: logs and generated plots
- `presentation/`: final slide deck and presentation assets

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a baseline example:

```bash
python train_single.py --config configs/base.yaml
```

Run distributed examples:

```bash
bash scripts/launch_ddp.sh
bash scripts/launch_model_parallel.sh
bash scripts/launch_pipeline.sh
bash scripts/launch_hybrid.sh
```

Generate plots:

```bash
python scripts/plot_results.py
```

Build presentation:

```bash
python scripts/build_presentation.py
```

## Notes

- Code is organized to keep strategy implementations reusable and comparable.
- Metrics are logged in CSV/JSON for reproducible analysis and plotting.
