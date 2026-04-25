"""Manual 2-GPU model parallelism for DeiT-Tiny.

Splits the 12 transformer blocks across two GPUs:
  Stage 0 (cuda:0): patch_embed, cls_token, pos_embed, pos_drop, blocks[0:6]
  Stage 1 (cuda:1): blocks[6:12], norm, pool, fc_norm, head_drop, head

Activations are explicitly transferred from cuda:0 -> cuda:1 between stages.
Backward gradients flow back through the same path automatically via autograd.
"""

from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn
import timm


@dataclass
class StepTiming:
    """Timing breakdown for a single training step (in milliseconds)."""
    fwd_stage0_ms: float = 0.0
    transfer_fwd_ms: float = 0.0
    fwd_stage1_ms: float = 0.0
    backward_ms: float = 0.0


class StepTimingCollector:
    """Collects per-step timing breakdowns across an epoch."""

    def __init__(self):
        self.records: List[StepTiming] = []

    def append(self, t: StepTiming):
        self.records.append(t)

    def summary(self) -> dict:
        if not self.records:
            return {}
        n = len(self.records)
        return {
            "fwd_stage0_ms": sum(r.fwd_stage0_ms for r in self.records) / n,
            "transfer_fwd_ms": sum(r.transfer_fwd_ms for r in self.records) / n,
            "fwd_stage1_ms": sum(r.fwd_stage1_ms for r in self.records) / n,
            "backward_ms": sum(r.backward_ms for r in self.records) / n,
        }


class DeiTModelParallel(nn.Module):
    """Wraps a timm VisionTransformer for manual 2-device model parallelism.

    The original model's submodules are moved in-place to their assigned device.
    No parameters are duplicated -- each parameter lives on exactly one GPU.
    """

    def __init__(self, cfg, dev0: torch.device, dev1: torch.device, split_point: int = 6):
        super().__init__()
        self.dev0 = dev0
        self.dev1 = dev1
        self.split_point = split_point

        base_model = timm.create_model(
            cfg.get("model_name", "deit_tiny_patch16_224"),
            pretrained=cfg.get("pretrained", False),
            num_classes=cfg.get("num_classes", 100),
        )

        # ── Stage 0: embedding + first half of blocks -> cuda:0 ──
        self.patch_embed = base_model.patch_embed.to(dev0)
        self.cls_token = base_model.cls_token.to(dev0)
        self.pos_embed = base_model.pos_embed.to(dev0)
        self.pos_drop = base_model.pos_drop.to(dev0)
        self.norm_pre = base_model.norm_pre.to(dev0)
        self.blocks_stage0 = nn.Sequential(
            *list(base_model.blocks.children())[:split_point]
        ).to(dev0)

        # ── Stage 1: second half of blocks + head -> cuda:1 ──
        self.blocks_stage1 = nn.Sequential(
            *list(base_model.blocks.children())[split_point:]
        ).to(dev1)
        self.norm = base_model.norm.to(dev1)
        self.fc_norm = base_model.fc_norm.to(dev1)
        self.head_drop = base_model.head_drop.to(dev1)
        self.head = base_model.head.to(dev1)

        self.global_pool = base_model.global_pool
        self.num_prefix_tokens = base_model.num_prefix_tokens
        self.no_embed_class = base_model.no_embed_class

        del base_model

    def _pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        """Prepend cls token and add positional embedding (on dev0)."""
        to_cat = []
        if self.cls_token is not None:
            to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))

        if self.no_embed_class:
            x = x + self.pos_embed
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
        else:
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
            x = x + self.pos_embed

        return self.pos_drop(x)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        """Global pooling (on dev1)."""
        if self.global_pool == "avg":
            x = x[:, self.num_prefix_tokens:].mean(dim=1)
        elif self.global_pool == "avgmax":
            x_avg = x[:, self.num_prefix_tokens:].mean(dim=1)
            x_max = x[:, self.num_prefix_tokens:].max(dim=1).values
            x = 0.5 * (x_avg + x_max)
        elif self.global_pool == "token":
            x = x[:, 0]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── Stage 0 on dev0 ──
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x = self.norm_pre(x)
        x = self.blocks_stage0(x)

        # ── Activation transfer: dev0 -> dev1 ──
        x = x.to(self.dev1)

        # ── Stage 1 on dev1 ──
        x = self.blocks_stage1(x)
        x = self.norm(x)
        x = self._pool(x)
        x = self.fc_norm(x)
        x = self.head_drop(x)
        x = self.head(x)

        return x

    def forward_timed(self, x: torch.Tensor) -> tuple:
        """Forward pass with per-stage timing.

        Uses synchronize + wall-clock time because CUDA events cannot
        measure elapsed time across different devices.

        Returns:
            (output_tensor, StepTiming) -- timing does NOT include backward.
        """
        import time

        # ── Stage 0 on dev0 ──
        torch.cuda.synchronize(self.dev0)
        t0 = time.perf_counter()

        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x = self.norm_pre(x)
        x = self.blocks_stage0(x)

        torch.cuda.synchronize(self.dev0)
        t1 = time.perf_counter()

        # ── Activation transfer: dev0 -> dev1 ──
        x = x.to(self.dev1)

        torch.cuda.synchronize(self.dev1)
        t2 = time.perf_counter()

        # ── Stage 1 on dev1 ──
        x = self.blocks_stage1(x)
        x = self.norm(x)
        x = self._pool(x)
        x = self.fc_norm(x)
        x = self.head_drop(x)
        x = self.head(x)

        torch.cuda.synchronize(self.dev1)
        t3 = time.perf_counter()

        timing = StepTiming(
            fwd_stage0_ms=(t1 - t0) * 1000,
            transfer_fwd_ms=(t2 - t1) * 1000,
            fwd_stage1_ms=(t3 - t2) * 1000,
        )
        return x, timing
