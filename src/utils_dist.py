"""Distributed training helpers (NCCL backend), reused by DDP/pipeline/hybrid scripts."""

import os
import torch
import torch.distributed as dist


def setup_distributed():
    """Initialize the NCCL process group. Expects env vars set by torchrun."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def reduce_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce a tensor and return the mean across ranks."""
    if not dist.is_initialized() or get_world_size() == 1:
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= get_world_size()
    return rt
