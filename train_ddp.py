"""Experiment 1: 2-GPU DDP baseline training for DeiT-Tiny on CIFAR-100."""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

from src.data import get_dataloaders
from src.model import create_model
from src.engine import (
    train_one_epoch, evaluate, build_optimizer, build_scheduler, build_criterion,
)
from src.metrics import (
    MetricsLogger, EpochMetrics, GpuUtilSampler,
    get_peak_memory_mb, reset_peak_memory,
)
from src.utils_dist import (
    setup_distributed, cleanup_distributed, is_main_process, get_rank, get_world_size,
    reduce_tensor,
)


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


def main():
    parser = argparse.ArgumentParser(description="Exp 1: 2-GPU DDP baseline")
    parser.add_argument("--config", type=str, default="configs/ddp_2gpu.yaml")
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Setup distributed
    local_rank = setup_distributed()
    rank = get_rank()
    world_size = get_world_size()
    device = torch.device(f"cuda:{local_rank}")

    # Config
    cfg = load_config(args.base_config, args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed, rank)

    if is_main_process():
        print(f"[Exp 1] DDP baseline | seed={args.seed} | world_size={world_size}")

    # Data (distributed sampler)
    train_loader, val_loader, train_sampler = get_dataloaders(cfg, distributed=True)
    if is_main_process():
        print(f"  Train batches/rank: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Model
    model = create_model(cfg).to(device)
    model = DDP(model, device_ids=[local_rank])
    if is_main_process():
        param_count = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  Model: {cfg.get('model_name', 'deit_tiny_patch16_224')} ({param_count:.1f}M params)")

    # Optimizer, scheduler, criterion, scaler
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    criterion = build_criterion(cfg)
    scaler = GradScaler(enabled=False)

    # Metrics (only rank 0 logs)
    logger = None
    if is_main_process():
        logger = MetricsLogger(
            strategy="ddp_2gpu",
            seed=args.seed,
            output_dir=os.path.join(cfg.get("output_dir", "./outputs"), "logs"),
        )

    best_acc = 0.0
    epochs = cfg.get("epochs", 10)

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        reset_peak_memory(device)

        gpu_sampler = None
        if is_main_process():
            gpu_sampler = GpuUtilSampler(device_index=local_rank)
            gpu_sampler.start()

        train_loss, throughput_sps, throughput_steps, epoch_time = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, epoch, cfg,
            scheduler=scheduler,
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion, device, cfg)

        # All-reduce val metrics for consistent reporting
        val_loss_t = torch.tensor(val_loss, device=device)
        val_acc_t = torch.tensor(val_acc, device=device)
        val_loss_t = reduce_tensor(val_loss_t)
        val_acc_t = reduce_tensor(val_acc_t)
        val_loss = val_loss_t.item()
        val_acc = val_acc_t.item()

        # Aggregate throughput across ranks (total samples/sec for the whole job)
        throughput_t = torch.tensor(throughput_sps, device=device)
        torch.distributed.all_reduce(throughput_t, op=torch.distributed.ReduceOp.SUM)
        total_throughput_sps = throughput_t.item()

        if is_main_process():
            peak_mem = get_peak_memory_mb(device)
            avg_util = gpu_sampler.stop() if gpu_sampler else -1.0

            em = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_accuracy_top1=val_acc,
                throughput_samples_per_sec=total_throughput_sps,
                throughput_steps_per_sec=throughput_steps,
                time_per_epoch_sec=epoch_time,
                peak_gpu_memory_mb=peak_mem,
                gpu_utilization_avg=avg_util,
            )
            logger.log_epoch(em)

            print(
                f"  Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | "
                f"throughput={total_throughput_sps:.0f} samp/s | "
                f"time={epoch_time:.1f}s | mem={peak_mem:.0f}MB | util={avg_util:.0f}%"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                if cfg.get("save_checkpoint", True):
                    ckpt_dir = os.path.join(cfg.get("output_dir", "./outputs"), "checkpoints")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    ckpt_path = os.path.join(ckpt_dir, f"ddp_2gpu_seed{args.seed}_best.pt")
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": model.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_accuracy": val_acc,
                    }, ckpt_path)

    if is_main_process():
        csv_path = logger.save_csv()
        json_path = logger.save_json()
        print(f"\n[Exp 1] Done. Best val_acc={best_acc:.4f}")
        print(f"  Metrics saved to: {csv_path}")
        print(f"  Metrics saved to: {json_path}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
