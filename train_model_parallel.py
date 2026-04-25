"""Experiment 2: 2-GPU manual model parallelism for DeiT-Tiny on CIFAR-100.

DeiT-Tiny's 12 transformer blocks are split across two GPUs:
  cuda:0  ->  patch_embed + pos_embed + blocks[0:6]
  cuda:1  ->  blocks[6:12] + norm + head

Activations transfer from cuda:0 to cuda:1 between stages.
Inputs enter on cuda:0, loss is computed on cuda:1.
Gradients flow back through the inter-device boundary via autograd.

This version includes per-step CUDA-event timing and per-GPU utilization
timeline sampling to visualize the pipeline bubble.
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
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from src.data import get_dataloaders
from src.model_parallel import DeiTModelParallel, StepTimingCollector, StepTiming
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


def train_one_epoch_mp(model, loader, optimizer, criterion, scaler,
                       dev0, dev1, epoch, cfg, scheduler=None):
    """Training loop with per-step CUDA-event timing.

    Returns:
        (avg_loss, throughput_sps, throughput_steps, epoch_time, timing_collector)
    """
    model.train()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    total_samples = 0
    num_steps = 0
    timing_collector = StepTimingCollector()

    epoch_start = time.perf_counter()
    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False) if cfg.get("show_progress", True) else loader

    for images, targets in pbar:
        images = images.to(dev0, non_blocking=True)
        targets = targets.to(dev1, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Timed forward
        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs, fwd_timing = model.forward_timed(images)
            loss = criterion(outputs, targets)

        # Timed backward (wall-clock since backward spans both devices)
        torch.cuda.synchronize()
        t_bwd_start = time.perf_counter()

        scaler.scale(loss).backward()

        torch.cuda.synchronize()
        t_bwd_end = time.perf_counter()

        fwd_timing.backward_ms = (t_bwd_end - t_bwd_start) * 1000
        timing_collector.append(fwd_timing)

        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        num_steps += 1

        if cfg.get("show_progress", True):
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_time = time.perf_counter() - epoch_start
    avg_loss = total_loss / max(total_samples, 1)
    throughput_sps = total_samples / max(epoch_time, 1e-6)
    throughput_steps = num_steps / max(epoch_time, 1e-6)

    return avg_loss, throughput_sps, throughput_steps, epoch_time, timing_collector


@torch.no_grad()
def evaluate_mp(model, loader, criterion, dev0, dev1, cfg):
    model.eval()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(dev0, non_blocking=True)
        targets = targets.to(dev1, non_blocking=True)

        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(images)
            loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Exp 2: 2-GPU model parallelism")
    parser.add_argument("--config", type=str, default="configs/model_parallel_2gpu.yaml")
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.base_config, args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed)

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    split_point = cfg.get("split_point", 6)

    print(f"[Exp 2] Model parallelism | seed={args.seed} | split={split_point}")
    print(f"  Stage 0 (cuda:0): patch_embed + blocks[0:{split_point}]")
    print(f"  Stage 1 (cuda:1): blocks[{split_point}:12] + norm + head")

    train_loader, val_loader, _ = get_dataloaders(cfg, distributed=False)
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = DeiTModelParallel(cfg, dev0, dev1, split_point=split_point)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    params_dev0 = sum(p.numel() for p in model.parameters() if p.device == dev0) / 1e6
    params_dev1 = sum(p.numel() for p in model.parameters() if p.device == dev1) / 1e6
    print(f"  Model: {param_count:.1f}M params (dev0: {params_dev0:.1f}M, dev1: {params_dev1:.1f}M)")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    criterion = build_criterion(cfg).to(dev1)
    scaler = GradScaler(enabled=False)

    logger = MetricsLogger(
        strategy="model_parallel_2gpu",
        seed=args.seed,
        output_dir=os.path.join(cfg.get("output_dir", "./outputs"), "logs"),
    )

    best_acc = 0.0
    epochs = cfg.get("epochs", 10)
    all_timing_summaries = []
    all_gpu_timelines = {"gpu0": [], "gpu1": [], "timestamps": []}

    for epoch in range(1, epochs + 1):
        reset_peak_memory(dev0)
        reset_peak_memory(dev1)

        # Per-GPU utilization sampling with timestamps
        gpu_sampler_0 = GpuUtilSampler(device_index=0)
        gpu_sampler_1 = GpuUtilSampler(device_index=1)
        gpu_sampler_0.start()
        gpu_sampler_1.start()

        train_loss, throughput_sps, throughput_steps, epoch_time, timing = \
            train_one_epoch_mp(
                model, train_loader, optimizer, criterion, scaler,
                dev0, dev1, epoch, cfg, scheduler=scheduler,
            )

        val_loss, val_acc = evaluate_mp(model, val_loader, criterion, dev0, dev1, cfg)

        peak_mem_0 = get_peak_memory_mb(dev0)
        peak_mem_1 = get_peak_memory_mb(dev1)
        peak_mem_total = peak_mem_0 + peak_mem_1
        avg_util_0 = gpu_sampler_0.stop()
        avg_util_1 = gpu_sampler_1.stop()
        avg_util = (avg_util_0 + avg_util_1) / 2.0

        # Collect per-GPU utilization timeline for this epoch
        if epoch == 1:
            all_gpu_timelines["gpu0"] = list(gpu_sampler_0._samples)
            all_gpu_timelines["gpu1"] = list(gpu_sampler_1._samples)

        tsummary = timing.summary()
        tsummary["epoch"] = epoch
        all_timing_summaries.append(tsummary)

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
        if tsummary:
            print(
                f"    Timing: fwd_s0={tsummary['fwd_stage0_ms']:.1f}ms | "
                f"transfer={tsummary['transfer_fwd_ms']:.1f}ms | "
                f"fwd_s1={tsummary['fwd_stage1_ms']:.1f}ms | "
                f"backward={tsummary['backward_ms']:.1f}ms"
            )

        if val_acc > best_acc:
            best_acc = val_acc
            if cfg.get("save_checkpoint", True):
                ckpt_dir = os.path.join(cfg.get("output_dir", "./outputs"), "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, f"model_parallel_2gpu_seed{args.seed}_best.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_acc,
                    "split_point": split_point,
                }, ckpt_path)

    # Save standard metrics
    csv_path = logger.save_csv()
    json_path = logger.save_json()

    # Save detailed timing + GPU timeline data
    timing_dir = os.path.join(cfg.get("output_dir", "./outputs"), "logs")
    timing_path = os.path.join(timing_dir, f"model_parallel_2gpu_seed{args.seed}_timing.json")
    with open(timing_path, "w") as f:
        json.dump({
            "strategy": "model_parallel_2gpu",
            "seed": args.seed,
            "per_epoch_timing": all_timing_summaries,
            "epoch1_gpu_timeline": all_gpu_timelines,
            "per_step_timing_epoch1": [
                {
                    "step": i,
                    "fwd_stage0_ms": t.fwd_stage0_ms,
                    "transfer_fwd_ms": t.transfer_fwd_ms,
                    "fwd_stage1_ms": t.fwd_stage1_ms,
                    "backward_ms": t.backward_ms,
                }
                for i, t in enumerate(timing.records)
            ] if timing.records else [],
        }, f, indent=2)

    print(f"\n[Exp 2] Done. Best val_acc={best_acc:.4f}")
    print(f"  Metrics saved to: {csv_path}")
    print(f"  Metrics saved to: {json_path}")
    print(f"  Timing data saved to: {timing_path}")


if __name__ == "__main__":
    main()
