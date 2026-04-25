"""Experiment 3: 2-GPU pipeline parallelism for DeiT-Tiny on CIFAR-100.

Uses GPipe-style microbatch pipelining with the same 2-stage split as
model parallelism.  The minibatch is divided into num_microbatches chunks
that flow through the pipeline, enabling temporal overlap between stages.

This version includes per-microbatch CUDA-event timing and GPU utilization
timeline sampling to visualize the pipeline schedule and compare with
model parallelism's bubble problem.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.amp import autocast
from tqdm import tqdm

from src.data import get_dataloaders
from src.pipeline_parallel import DeiTPipelineParallel, PipelineStepTiming
from src.engine import build_optimizer, build_scheduler, build_criterion
from src.metrics import (
    MetricsLogger, EpochMetrics, GpuUtilSampler,
    get_peak_memory_mb, reset_peak_memory,
)


def load_config(base_path: str, override_path: str = None) -> dict:
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    if override_path:
        with open(override_path) as f:
            overrides = yaml.safe_load(f)
        cfg.update(overrides)
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch_pipeline(model, loader, optimizer, criterion, dev0, dev1,
                             epoch, cfg, scheduler=None):
    """Training loop with per-step pipeline timing.

    Returns:
        (avg_loss, throughput_sps, throughput_steps, epoch_time, all_timings)
    """
    model.train()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    total_samples = 0
    num_steps = 0
    all_timings = []

    epoch_start = time.perf_counter()
    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False) if cfg.get("show_progress", True) else loader

    for images, targets in pbar:
        optimizer.zero_grad(set_to_none=True)

        avg_loss, _, step_timing = model.forward_backward_timed(
            images, targets, criterion, use_bf16=use_bf16,
        )
        all_timings.append(step_timing)

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        total_loss += avg_loss * batch_size
        total_samples += batch_size
        num_steps += 1

        if cfg.get("show_progress", True):
            pbar.set_postfix(loss=f"{avg_loss:.4f}")

    epoch_time = time.perf_counter() - epoch_start
    avg_loss = total_loss / max(total_samples, 1)
    throughput_sps = total_samples / max(epoch_time, 1e-6)
    throughput_steps = num_steps / max(epoch_time, 1e-6)

    return avg_loss, throughput_sps, throughput_steps, epoch_time, all_timings


@torch.no_grad()
def evaluate_pipeline(model, loader, criterion, dev0, dev1, cfg):
    model.eval()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(dev0, non_blocking=True)
        targets_dev1 = targets.to(dev1, non_blocking=True)

        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(images)
            loss = criterion(outputs, targets_dev1)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets_dev1).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Exp 3: 2-GPU pipeline parallelism")
    parser.add_argument("--config", type=str, default="configs/pipeline_2gpu.yaml")
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.base_config, args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed)

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    split_point = cfg.get("split_point", 6)
    num_microbatches = cfg.get("num_microbatches", 4)

    print(f"[Exp 3] Pipeline parallelism | seed={args.seed} | "
          f"split={split_point} | microbatches={num_microbatches}")
    print(f"  Stage 0 (cuda:0): patch_embed + blocks[0:{split_point}]")
    print(f"  Stage 1 (cuda:1): blocks[{split_point}:12] + norm + head")

    train_loader, val_loader, _ = get_dataloaders(cfg, distributed=False)
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = DeiTPipelineParallel(cfg, dev0, dev1,
                                 split_point=split_point,
                                 num_microbatches=num_microbatches)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    params_dev0 = sum(p.numel() for p in model.stage0.parameters()) / 1e6
    params_dev1 = sum(p.numel() for p in model.stage1.parameters()) / 1e6
    print(f"  Model: {param_count:.1f}M params (dev0: {params_dev0:.1f}M, dev1: {params_dev1:.1f}M)")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    criterion = build_criterion(cfg).to(dev1)

    logger = MetricsLogger(
        strategy="pipeline_2gpu",
        seed=args.seed,
        output_dir=os.path.join(cfg.get("output_dir", "./outputs"), "logs"),
    )

    best_acc = 0.0
    epochs = cfg.get("epochs", 10)
    all_timing_summaries = []

    for epoch in range(1, epochs + 1):
        reset_peak_memory(dev0)
        reset_peak_memory(dev1)

        gpu_sampler_0 = GpuUtilSampler(device_index=0)
        gpu_sampler_1 = GpuUtilSampler(device_index=1)
        gpu_sampler_0.start()
        gpu_sampler_1.start()

        train_loss, throughput_sps, throughput_steps, epoch_time, step_timings = \
            train_one_epoch_pipeline(
                model, train_loader, optimizer, criterion, dev0, dev1, epoch, cfg,
                scheduler=scheduler,
            )

        val_loss, val_acc = evaluate_pipeline(model, val_loader, criterion, dev0, dev1, cfg)

        peak_mem_0 = get_peak_memory_mb(dev0)
        peak_mem_1 = get_peak_memory_mb(dev1)
        peak_mem_total = peak_mem_0 + peak_mem_1
        avg_util_0 = gpu_sampler_0.stop()
        avg_util_1 = gpu_sampler_1.stop()
        avg_util = (avg_util_0 + avg_util_1) / 2.0

        # Save GPU timeline for epoch 1
        if epoch == 1:
            epoch1_gpu_timeline = {
                "gpu0": list(gpu_sampler_0._samples),
                "gpu1": list(gpu_sampler_1._samples),
            }

        # Average timing across steps
        n = len(step_timings)
        avg_fwd_total = sum(t.fwd_total_ms for t in step_timings) / max(n, 1)
        avg_bwd_total = sum(t.bwd_total_ms for t in step_timings) / max(n, 1)
        avg_fwd_s0 = sum(t.fwd_stage0_total_ms for t in step_timings) / max(n, 1)
        avg_fwd_s1 = sum(t.fwd_stage1_total_ms for t in step_timings) / max(n, 1)
        avg_bwd = avg_bwd_total

        all_timing_summaries.append({
            "epoch": epoch,
            "fwd_total_ms": avg_fwd_total,
            "bwd_total_ms": avg_bwd_total,
            "fwd_stage0_ms": avg_fwd_s0,
            "fwd_stage1_ms": avg_fwd_s1,
            "backward_ms": avg_bwd,
        })

        em = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy_top1=val_acc,
            throughput_samples_per_sec=throughput_sps,
            throughput_steps_per_sec=throughput_steps,
            time_per_epoch_sec=epoch_time,
            peak_gpu_memory_mb=peak_mem_total,
            gpu_utilization_avg=avg_util,
        )
        logger.log_epoch(em)

        print(
            f"  Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | "
            f"throughput={throughput_sps:.0f} samp/s | "
            f"time={epoch_time:.1f}s | "
            f"mem0={peak_mem_0:.0f}MB mem1={peak_mem_1:.0f}MB | "
            f"util0={avg_util_0:.0f}% util1={avg_util_1:.0f}%"
        )
        print(
            f"    Timing: fwd_total={avg_fwd_total:.1f}ms (s0={avg_fwd_s0:.1f}ms s1={avg_fwd_s1:.1f}ms) | "
            f"bwd_total={avg_bwd_total:.1f}ms"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            if cfg.get("save_checkpoint", True):
                ckpt_dir = os.path.join(cfg.get("output_dir", "./outputs"), "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, f"pipeline_2gpu_seed{args.seed}_best.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_acc,
                    "split_point": split_point,
                    "num_microbatches": num_microbatches,
                }, ckpt_path)

    csv_path = logger.save_csv()
    json_path = logger.save_json()

    # Save detailed timing + GPU timeline
    timing_dir = os.path.join(cfg.get("output_dir", "./outputs"), "logs")
    timing_path = os.path.join(timing_dir, f"pipeline_2gpu_seed{args.seed}_timing.json")

    # Save one example step's per-microbatch breakdown (step 10 to skip warmup)
    example_step_idx = min(10, len(step_timings) - 1)
    example_step = step_timings[example_step_idx]

    with open(timing_path, "w") as f:
        json.dump({
            "strategy": "pipeline_2gpu",
            "seed": args.seed,
            "num_microbatches": num_microbatches,
            "per_epoch_timing": all_timing_summaries,
            "epoch1_gpu_timeline": epoch1_gpu_timeline,
            "example_step": {
                "step_index": example_step_idx,
                "fwd_total_ms": example_step.fwd_total_ms,
                "bwd_total_ms": example_step.bwd_total_ms,
                "per_microbatch_fwd_s0_ms": example_step.per_microbatch_fwd_s0,
                "per_microbatch_fwd_s1_ms": example_step.per_microbatch_fwd_s1,
            },
        }, f, indent=2)

    print(f"\n[Exp 3] Done. Best val_acc={best_acc:.4f}")
    print(f"  Metrics saved to: {csv_path}")
    print(f"  Metrics saved to: {json_path}")
    print(f"  Timing data saved to: {timing_path}")


if __name__ == "__main__":
    main()
