"""Training and evaluation loops, reused across all parallelism strategies."""

import time

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from src.utils_dist import is_main_process, reduce_tensor


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    cfg: dict,
    scheduler=None,
):
    """Run one training epoch.

    Args:
        scheduler: If provided, stepped once per iteration (step-level scheduling).

    Returns:
        (avg_train_loss, throughput_samples_per_sec, throughput_steps_per_sec, epoch_time_sec)
    """
    model.train()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    total_samples = 0
    num_steps = 0

    epoch_start = time.perf_counter()

    show_progress = is_main_process() and cfg.get("show_progress", True)
    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False) if show_progress else loader

    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        num_steps += 1

        if show_progress:
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_time = time.perf_counter() - epoch_start
    avg_loss = total_loss / max(total_samples, 1)
    throughput_sps = total_samples / max(epoch_time, 1e-6)
    throughput_steps = num_steps / max(epoch_time, 1e-6)

    return avg_loss, throughput_sps, throughput_steps, epoch_time


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    cfg: dict,
):
    """Run evaluation on the validation set.

    Returns:
        (avg_val_loss, top1_accuracy)
    """
    model.eval()
    use_bf16 = cfg.get("precision", "bf16") == "bf16"
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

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


def build_optimizer(model: nn.Module, cfg: dict):
    lr = cfg.get("lr", 5e-4)
    weight_decay = cfg.get("weight_decay", 0.05)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    """Cosine annealing scheduler with optional warmup."""
    epochs = cfg.get("epochs", 10)
    warmup_steps = cfg.get("warmup_steps", 20)
    total_steps = epochs * steps_per_epoch

    main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6,
    )

    if warmup_steps > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-3, total_iters=warmup_steps,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    else:
        scheduler = main_scheduler

    return scheduler


def build_criterion(cfg: dict):
    label_smoothing = cfg.get("label_smoothing", 0.1)
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
