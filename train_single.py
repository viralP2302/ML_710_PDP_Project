"""Experiment 0: Single-GPU baseline training for DeiT-Tiny on CIFAR-100."""

import argparse
import os
import random

import numpy as np
import torch
import yaml
from torch.amp import GradScaler

from src.data import get_dataloaders
from src.model import create_model
from src.engine import (
    train_one_epoch, evaluate, build_optimizer, build_scheduler, build_criterion,
)
from src.metrics import (
    MetricsLogger, EpochMetrics, GpuUtilSampler,
    get_peak_memory_mb, reset_peak_memory,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="Exp 0: Single-GPU baseline")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed)

    device = torch.device("cuda:0")
    print(f"[Exp 0] Single-GPU baseline | seed={args.seed} | device={device}")

    # Data
    train_loader, val_loader, _ = get_dataloaders(cfg, distributed=False)
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Model
    model = create_model(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model: {cfg['model_name']} ({param_count:.1f}M params)")

    # Optimizer, scheduler, criterion, scaler
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    criterion = build_criterion(cfg)
    scaler = GradScaler(enabled=False)  # bf16 on Ada doesn't need loss scaling

    # Metrics
    logger = MetricsLogger(
        strategy="single_gpu_baseline",
        seed=args.seed,
        output_dir=os.path.join(cfg.get("output_dir", "./outputs"), "logs"),
    )

    best_acc = 0.0
    epochs = cfg.get("epochs", 10)

    for epoch in range(1, epochs + 1):
        reset_peak_memory(device)
        gpu_sampler = GpuUtilSampler(device_index=0)
        gpu_sampler.start()

        train_loss, throughput_sps, throughput_steps, epoch_time = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, epoch, cfg,
            scheduler=scheduler,
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion, device, cfg)
        peak_mem = get_peak_memory_mb(device)
        avg_util = gpu_sampler.stop()

        em = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy_top1=val_acc,
            throughput_samples_per_sec=throughput_sps,
            throughput_steps_per_sec=throughput_steps,
            time_per_epoch_sec=epoch_time,
            peak_gpu_memory_mb=peak_mem,
            gpu_utilization_avg=avg_util,
        )
        logger.log_epoch(em)

        print(
            f"  Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | "
            f"throughput={throughput_sps:.0f} samp/s | "
            f"time={epoch_time:.1f}s | mem={peak_mem:.0f}MB | util={avg_util:.0f}%"
        )

        # Save best checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            if cfg.get("save_checkpoint", True):
                ckpt_dir = os.path.join(cfg.get("output_dir", "./outputs"), "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, f"single_gpu_seed{args.seed}_best.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_acc,
                }, ckpt_path)

    # Save metrics
    csv_path = logger.save_csv()
    json_path = logger.save_json()
    print(f"\n[Exp 0] Done. Best val_acc={best_acc:.4f}")
    print(f"  Metrics saved to: {csv_path}")
    print(f"  Metrics saved to: {json_path}")


if __name__ == "__main__":
    main()
