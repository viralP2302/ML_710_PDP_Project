"""CIFAR-100 dataset and dataloader factory, reused across all parallelism strategies."""

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, DistributedSampler


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_train_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
    ])


def get_val_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
    ])


def get_dataloaders(cfg, distributed: bool = False):
    """Build train and validation dataloaders for CIFAR-100.

    Args:
        cfg: Config dict with keys data_root, batch_size, num_workers, image_size.
        distributed: If True, wrap train set with DistributedSampler.

    Returns:
        (train_loader, val_loader, train_sampler) -- train_sampler is None when
        not distributed; callers must call train_sampler.set_epoch(epoch) each epoch.
    """
    data_root = cfg.get("data_root", "./data")
    batch_size = cfg.get("batch_size", 128)
    num_workers = cfg.get("num_workers", 4)
    image_size = cfg.get("image_size", 224)

    train_ds = datasets.CIFAR100(
        root=data_root, train=True, download=True,
        transform=get_train_transform(image_size),
    )
    val_ds = datasets.CIFAR100(
        root=data_root, train=False, download=True,
        transform=get_val_transform(image_size),
    )

    train_sampler = DistributedSampler(train_ds) if distributed else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, train_sampler
