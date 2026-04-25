"""Experiment 4: 4-GPU hybrid parallelism (Pipeline x Data Parallel).

Architecture:
  Replica 0: GPU 0 (stage 0) + GPU 1 (stage 1)  -- pipeline parallelism
  Replica 1: GPU 2 (stage 0) + GPU 3 (stage 1)  -- pipeline parallelism
  Gradient sync across replicas via all-reduce    -- data parallelism

Each replica runs the GPipe microbatch schedule from Experiment 3.
After each step, gradients are averaged across replicas so both
replicas converge to the same model.

Launch:
  torchrun --standalone --nproc_per_node=2 train_hybrid.py \\
      --base-config configs/base.yaml --config configs/hybrid_4gpu.yaml --seed 42
  (2 processes, each managing one 2-GPU pipeline replica)
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from tqdm import tqdm

from src.data import get_dataloaders
from src.pipeline_parallel import DeiTPipelineParallel
from src.engine import build_optimizer, build_scheduler, build_criterion
from src.metrics import (
    MetricsLogger, EpochMetrics, GpuUtilSampler,
    get_peak_memory_mb, reset_peak_memory,
)
from src.utils_dist import cleanup_distributed, is_main_process, get_rank, get_world_size


def load_config(base_path: str, override_path: str = None) -> dict:
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    if override_path:
        with open(override_path) as f:
            overrides = yaml.safe_load(f)
        cfg.update(overrides)
    return cfg


def set_seed(seed: int, rank: int = 0):
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sync_gradients(model):
    """All-reduce gradients across data-parallel pipeline replicas.

    NCCL creates separate communicators per device automatically, so
    stage 0 params (on dev0) and stage 1 params (on dev1) are each
    all-reduced with their counterpart on the other replica.
    """
    handles = []
    for param in model.parameters():
        if param.grad is not None:
            handle = dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, async_op=True)
            handles.append(handle)
    for handle in handles:
        handle.wait()


def train_one_epoch_hybrid(model, loader, optimizer, criterion, dev0, dev1,
                           epoch, cfg, scheduler=None):
    """Training loop: pipeline within replica, all-reduce across replicas.

    Returns:
        (avg_loss, throughput_sps, throughput_steps, epoch_time,
         all_timings, avg_sync_ms)
    """
    model.train()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    total_samples = 0
    num_steps = 0
    total_sync_ms = 0.0
    all_timings = []

    epoch_start = time.perf_counter()
    show_progress = cfg.get("show_progress", True) and is_main_process()
    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False) if show_progress else loader

    for images, targets in pbar:
        optimizer.zero_grad(set_to_none=True)

        # Pipeline forward + backward (within this replica)
        avg_loss, _, step_timing = model.forward_backward_timed(
            images, targets, criterion, use_bf16=use_bf16,
        )
        all_timings.append(step_timing)

        # Gradient sync across replicas (data parallelism)
        torch.cuda.synchronize()
        t_sync_start = time.perf_counter()
        sync_gradients(model)
        torch.cuda.synchronize()
        t_sync_end = time.perf_counter()
        total_sync_ms += (t_sync_end - t_sync_start) * 1000

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        total_loss += avg_loss * batch_size
        total_samples += batch_size
        num_steps += 1

        if show_progress:
            pbar.set_postfix(loss=f"{avg_loss:.4f}")

    epoch_time = time.perf_counter() - epoch_start
    avg_loss_val = total_loss / max(total_samples, 1)
    throughput_sps = total_samples / max(epoch_time, 1e-6)
    throughput_steps = num_steps / max(epoch_time, 1e-6)
    avg_sync_ms = total_sync_ms / max(num_steps, 1)

    return avg_loss_val, throughput_sps, throughput_steps, epoch_time, all_timings, avg_sync_ms


@torch.no_grad()
def evaluate_hybrid(model, loader, criterion, dev0, dev1, cfg):
    model.eval()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(dev0, non_blocking=True)
        targets_dev1 = targets.to(dev1, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
    parser = argparse.ArgumentParser(description="Exp 4: 4-GPU hybrid (pipeline x data parallel)")
    parser.add_argument("--config", type=str, default="configs/hybrid_4gpu.yaml")
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ── Distributed init: 2 processes, each managing one 2-GPU pipeline ──
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = get_rank()
    world_size = get_world_size()

    # Map each rank to its GPU pair
    dev0 = torch.device(f"cuda:{local_rank * 2}")
    dev1 = torch.device(f"cuda:{local_rank * 2 + 1}")
    torch.cuda.set_device(dev0)

    cfg = load_config(args.base_config, args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed, rank)

    split_point = cfg.get("split_point", 6)
    num_microbatches = cfg.get("num_microbatches", 4)

    if is_main_process():
        print(f"[Exp 4] Hybrid parallelism | seed={args.seed} | "
              f"world_size={world_size} | split={split_point} | "
              f"microbatches={num_microbatches}")
        print(f"  Replica 0: GPU 0 (stage 0) + GPU 1 (stage 1)")
        print(f"  Replica 1: GPU 2 (stage 0) + GPU 3 (stage 1)")
        print(f"  Gradient sync: all-reduce across {world_size} replicas")

    # ── Data: DistributedSampler splits data across replicas ──
    train_loader, val_loader, train_sampler = get_dataloaders(cfg, distributed=True)
    if is_main_process():
        print(f"  Train batches/replica: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ── Model: pipeline parallel within each replica ──
    model = DeiTPipelineParallel(cfg, dev0, dev1,
                                 split_point=split_point,
                                 num_microbatches=num_microbatches)
    if is_main_process():
        param_count = sum(p.numel() for p in model.parameters()) / 1e6
        params_s0 = sum(p.numel() for p in model.stage0.parameters()) / 1e6
        params_s1 = sum(p.numel() for p in model.stage1.parameters()) / 1e6
        print(f"  Model: {param_count:.1f}M params/replica "
              f"(stage0: {params_s0:.1f}M, stage1: {params_s1:.1f}M)")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    criterion = build_criterion(cfg).to(dev1)

    logger = None
    if is_main_process():
        logger = MetricsLogger(
            strategy="hybrid_4gpu",
            seed=args.seed,
            output_dir=os.path.join(cfg.get("output_dir", "./outputs"), "logs"),
        )

    best_acc = 0.0
    epochs = cfg.get("epochs", 10)
    all_timing_summaries = []
    epoch1_gpu_timeline = {}

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        reset_peak_memory(dev0)
        reset_peak_memory(dev1)

        gpu_sampler_0 = None
        gpu_sampler_1 = None
        if is_main_process():
            gpu_sampler_0 = GpuUtilSampler(device_index=dev0.index)
            gpu_sampler_1 = GpuUtilSampler(device_index=dev1.index)
            gpu_sampler_0.start()
            gpu_sampler_1.start()

        (train_loss, throughput_sps, throughput_steps,
         epoch_time, step_timings, avg_sync_ms) = \
            train_one_epoch_hybrid(
                model, train_loader, optimizer, criterion,
                dev0, dev1, epoch, cfg, scheduler=scheduler,
            )

        val_loss, val_acc = evaluate_hybrid(
            model, val_loader, criterion, dev0, dev1, cfg,
        )

        # All-reduce val metrics for consistent reporting
        val_loss_t = torch.tensor(val_loss, device=dev0)
        val_acc_t = torch.tensor(val_acc, device=dev0)
        dist.all_reduce(val_loss_t, op=dist.ReduceOp.AVG)
        dist.all_reduce(val_acc_t, op=dist.ReduceOp.AVG)
        val_loss = val_loss_t.item()
        val_acc = val_acc_t.item()

        # Total throughput = sum across all replicas
        throughput_t = torch.tensor(throughput_sps, device=dev0)
        dist.all_reduce(throughput_t, op=dist.ReduceOp.SUM)
        total_throughput_sps = throughput_t.item()

        if is_main_process():
            peak_mem_0 = get_peak_memory_mb(dev0)
            peak_mem_1 = get_peak_memory_mb(dev1)
            peak_mem_total = peak_mem_0 + peak_mem_1
            avg_util_0 = gpu_sampler_0.stop()
            avg_util_1 = gpu_sampler_1.stop()
            avg_util = (avg_util_0 + avg_util_1) / 2.0

            if epoch == 1:
                epoch1_gpu_timeline = {
                    "gpu0": list(gpu_sampler_0._samples),
                    "gpu1": list(gpu_sampler_1._samples),
                }

            n = len(step_timings)
            avg_fwd_total = sum(t.fwd_total_ms for t in step_timings) / max(n, 1)
            avg_bwd_total = sum(t.bwd_total_ms for t in step_timings) / max(n, 1)
            avg_fwd_s0 = sum(t.fwd_stage0_total_ms for t in step_timings) / max(n, 1)
            avg_fwd_s1 = sum(t.fwd_stage1_total_ms for t in step_timings) / max(n, 1)

            all_timing_summaries.append({
                "epoch": epoch,
                "fwd_total_ms": avg_fwd_total,
                "bwd_total_ms": avg_bwd_total,
                "fwd_stage0_ms": avg_fwd_s0,
                "fwd_stage1_ms": avg_fwd_s1,
                "sync_ms": avg_sync_ms,
            })

            em = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_accuracy_top1=val_acc,
                throughput_samples_per_sec=total_throughput_sps,
                throughput_steps_per_sec=throughput_steps,
                time_per_epoch_sec=epoch_time,
                peak_gpu_memory_mb=peak_mem_total,
                gpu_utilization_avg=avg_util,
            )
            logger.log_epoch(em)

            print(
                f"  Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | "
                f"throughput={total_throughput_sps:.0f} samp/s | "
                f"time={epoch_time:.1f}s | "
                f"mem0={peak_mem_0:.0f}MB mem1={peak_mem_1:.0f}MB | "
                f"util0={avg_util_0:.0f}% util1={avg_util_1:.0f}% | "
                f"sync={avg_sync_ms:.1f}ms"
            )
            print(
                f"    Pipeline: fwd={avg_fwd_total:.1f}ms "
                f"(s0={avg_fwd_s0:.1f}ms s1={avg_fwd_s1:.1f}ms) | "
                f"bwd={avg_bwd_total:.1f}ms | "
                f"allreduce={avg_sync_ms:.1f}ms"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                if cfg.get("save_checkpoint", True):
                    ckpt_dir = os.path.join(cfg.get("output_dir", "./outputs"), "checkpoints")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    ckpt_path = os.path.join(ckpt_dir, f"hybrid_4gpu_seed{args.seed}_best.pt")
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_accuracy": val_acc,
                        "split_point": split_point,
                        "num_microbatches": num_microbatches,
                    }, ckpt_path)

    if is_main_process():
        csv_path = logger.save_csv()
        json_path = logger.save_json()

        timing_dir = os.path.join(cfg.get("output_dir", "./outputs"), "logs")
        timing_path = os.path.join(timing_dir, f"hybrid_4gpu_seed{args.seed}_timing.json")
        with open(timing_path, "w") as f:
            json.dump({
                "strategy": "hybrid_4gpu",
                "seed": args.seed,
                "num_replicas": world_size,
                "num_microbatches": num_microbatches,
                "per_epoch_timing": all_timing_summaries,
                "epoch1_gpu_timeline": epoch1_gpu_timeline,
            }, f, indent=2)

        print(f"\n[Exp 4] Done. Best val_acc={best_acc:.4f}")
        print(f"  Metrics saved to: {csv_path}")
        print(f"  Metrics saved to: {json_path}")
        print(f"  Timing data saved to: {timing_path}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
