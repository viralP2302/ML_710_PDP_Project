"""GPipe-style 2-GPU pipeline parallelism for DeiT-Tiny.

Same two-stage split as model parallelism, but the minibatch is divided into
microbatches that flow through the pipeline.  While stage 1 processes
microbatch k, stage 0 is already working on microbatch k+1, creating
temporal overlap that improves GPU utilization.

Schedule (GPipe, 4 microbatches, F=forward, B=backward):

    Stage 0:  F0  F1  F2  F3  ·   B3  B2  B1  B0
    Stage 1:  ·   F0  F1  F2  F3  B3  B2  B1  B0  ·

    time ──────────────────────────────────────────►

Implementation uses separate CUDA streams per stage to achieve real
GPU-level overlap.  Activations are detached at the stage boundary so
that backward can be pipelined independently per stage.
"""

import time as _time
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import timm


@dataclass
class PipelineStepTiming:
    """Timing for one minibatch through the full GPipe schedule (ms)."""
    fwd_total_ms: float = 0.0
    bwd_total_ms: float = 0.0
    fwd_stage0_total_ms: float = 0.0
    transfer_total_ms: float = 0.0
    fwd_stage1_total_ms: float = 0.0
    backward_total_ms: float = 0.0
    per_microbatch_fwd_s0: list = None
    per_microbatch_fwd_s1: list = None


class DeiTPipelineStage0(nn.Module):
    """Stage 0: patch embedding + positional encoding + first half of blocks."""

    def __init__(self, base_model, split_point: int, device: torch.device):
        super().__init__()
        self.device = device
        self.patch_embed = base_model.patch_embed.to(device)
        self.cls_token = base_model.cls_token.to(device)
        self.pos_embed = base_model.pos_embed.to(device)
        self.pos_drop = base_model.pos_drop.to(device)
        self.norm_pre = base_model.norm_pre.to(device)
        self.blocks = nn.Sequential(
            *list(base_model.blocks.children())[:split_point]
        ).to(device)
        self.no_embed_class = base_model.no_embed_class

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)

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

        x = self.pos_drop(x)
        x = self.norm_pre(x)
        x = self.blocks(x)
        return x


class DeiTPipelineStage1(nn.Module):
    """Stage 1: second half of blocks + norm + pool + classifier head."""

    def __init__(self, base_model, split_point: int, device: torch.device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            *list(base_model.blocks.children())[split_point:]
        ).to(device)
        self.norm = base_model.norm.to(device)
        self.fc_norm = base_model.fc_norm.to(device)
        self.head_drop = base_model.head_drop.to(device)
        self.head = base_model.head.to(device)
        self.global_pool = base_model.global_pool
        self.num_prefix_tokens = base_model.num_prefix_tokens

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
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
        x = self.blocks(x)
        x = self.norm(x)
        x = self._pool(x)
        x = self.fc_norm(x)
        x = self.head_drop(x)
        x = self.head(x)
        return x


class DeiTPipelineParallel(nn.Module):
    """GPipe-style pipeline parallelism for DeiT-Tiny across 2 GPUs.

    Uses separate CUDA streams so that stage 0 on microbatch i+1 overlaps
    with stage 1 on microbatch i, reducing the pipeline bubble.

    Activations are detached at the stage boundary so backward can also
    be pipelined: stage 1 backward on microbatch i runs while stage 0
    backward on microbatch i-1 runs.
    """

    def __init__(self, cfg, dev0: torch.device, dev1: torch.device,
                 split_point: int = 6, num_microbatches: int = 4):
        super().__init__()
        self.dev0 = dev0
        self.dev1 = dev1
        self.num_microbatches = num_microbatches

        base_model = timm.create_model(
            cfg.get("model_name", "deit_tiny_patch16_224"),
            pretrained=cfg.get("pretrained", False),
            num_classes=cfg.get("num_classes", 100),
        )

        self.stage0 = DeiTPipelineStage0(base_model, split_point, dev0)
        self.stage1 = DeiTPipelineStage1(base_model, split_point, dev1)
        del base_model

        self.s0_stream = torch.cuda.Stream(device=dev0)
        self.s1_stream = torch.cuda.Stream(device=dev1)

    def forward_backward(self, images: torch.Tensor, targets: torch.Tensor,
                         criterion: nn.Module, use_bf16: bool = True):
        """Execute the full pipelined GPipe schedule for one minibatch.

        Uses CUDA streams to overlap stage 0 and stage 1 computation.
        Activations are detached at the boundary so backward can be
        pipelined per-stage independently.

        Returns:
            (avg_loss_value, None)
        """
        mb = self.num_microbatches
        image_chunks = images.chunk(mb, dim=0)
        target_chunks = targets.chunk(mb, dim=0)
        actual_mb = len(image_chunks)

        s0_outputs = [None] * actual_mb
        s1_inputs = [None] * actual_mb
        losses = [None] * actual_mb
        s0_fwd_events = [None] * actual_mb
        s1_bwd_events = [None] * actual_mb

        # ── Pipelined forward ──
        # Stage 0 processes mb[i] while stage 1 processes mb[i-1]
        for i in range(actual_mb + 1):
            if i < actual_mb:
                with torch.cuda.stream(self.s0_stream):
                    x = image_chunks[i].to(self.dev0, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        s0_outputs[i] = self.stage0(x)
                    s0_fwd_events[i] = self.s0_stream.record_event()

            if i > 0:
                j = i - 1
                with torch.cuda.stream(self.s1_stream):
                    self.s1_stream.wait_event(s0_fwd_events[j])
                    h_det = s0_outputs[j].detach().to(self.dev1)
                    h_det.requires_grad_(True)
                    s1_inputs[j] = h_det
                    t = target_chunks[j].to(self.dev1, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits = self.stage1(h_det)
                        losses[j] = criterion(logits, t)

        torch.cuda.synchronize()

        # ── Pipelined backward ──
        # Stage 1 backward on mb[i], then stage 0 backward on mb[i-1]
        total_loss_val = 0.0
        for i in range(actual_mb + 1):
            if i < actual_mb:
                with torch.cuda.stream(self.s1_stream):
                    (losses[i] / actual_mb).backward()
                    total_loss_val += losses[i].item()
                    s1_bwd_events[i] = self.s1_stream.record_event()

            if i > 0:
                j = i - 1
                with torch.cuda.stream(self.s0_stream):
                    self.s0_stream.wait_event(s1_bwd_events[j])
                    grad = s1_inputs[j].grad.to(self.dev0)
                    s0_outputs[j].backward(grad)

        torch.cuda.synchronize()

        return total_loss_val / actual_mb, None

    def forward_backward_timed(self, images: torch.Tensor, targets: torch.Tensor,
                               criterion: nn.Module, use_bf16: bool = True):
        """Pipelined GPipe schedule with timing instrumentation.

        Collects per-stage CUDA-event timing (same-device events only)
        and wall-clock timing for overall forward/backward phases.

        Returns:
            (avg_loss, None, PipelineStepTiming)
        """
        mb = self.num_microbatches
        image_chunks = images.chunk(mb, dim=0)
        target_chunks = targets.chunk(mb, dim=0)
        actual_mb = len(image_chunks)

        s0_outputs = [None] * actual_mb
        s1_inputs = [None] * actual_mb
        losses = [None] * actual_mb
        s0_fwd_events = [None] * actual_mb
        s1_bwd_events = [None] * actual_mb

        # Per-microbatch same-device CUDA events for timing
        s0_start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(actual_mb)]
        s0_end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(actual_mb)]
        s1_start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(actual_mb)]
        s1_end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(actual_mb)]

        # ── Pipelined forward with per-stage timing ──
        torch.cuda.synchronize()
        t_fwd_start = _time.perf_counter()

        for i in range(actual_mb + 1):
            if i < actual_mb:
                with torch.cuda.stream(self.s0_stream):
                    x = image_chunks[i].to(self.dev0, non_blocking=True)
                    s0_start_ev[i].record(self.s0_stream)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        s0_outputs[i] = self.stage0(x)
                    s0_end_ev[i].record(self.s0_stream)
                    s0_fwd_events[i] = self.s0_stream.record_event()

            if i > 0:
                j = i - 1
                with torch.cuda.stream(self.s1_stream):
                    self.s1_stream.wait_event(s0_fwd_events[j])
                    h_det = s0_outputs[j].detach().to(self.dev1)
                    h_det.requires_grad_(True)
                    s1_inputs[j] = h_det
                    t = target_chunks[j].to(self.dev1, non_blocking=True)
                    s1_start_ev[j].record(self.s1_stream)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits = self.stage1(h_det)
                        losses[j] = criterion(logits, t)
                    s1_end_ev[j].record(self.s1_stream)

        torch.cuda.synchronize()
        t_fwd_end = _time.perf_counter()

        # ── Pipelined backward ──
        t_bwd_start = _time.perf_counter()

        total_loss_val = 0.0
        for i in range(actual_mb + 1):
            if i < actual_mb:
                with torch.cuda.stream(self.s1_stream):
                    (losses[i] / actual_mb).backward()
                    total_loss_val += losses[i].item()
                    s1_bwd_events[i] = self.s1_stream.record_event()

            if i > 0:
                j = i - 1
                with torch.cuda.stream(self.s0_stream):
                    self.s0_stream.wait_event(s1_bwd_events[j])
                    grad = s1_inputs[j].grad.to(self.dev0)
                    s0_outputs[j].backward(grad)

        torch.cuda.synchronize()
        t_bwd_end = _time.perf_counter()

        # Collect per-microbatch same-device timing
        mb_fwd_s0 = [s0_start_ev[i].elapsed_time(s0_end_ev[i]) for i in range(actual_mb)]
        mb_fwd_s1 = [s1_start_ev[i].elapsed_time(s1_end_ev[i]) for i in range(actual_mb)]

        timing = PipelineStepTiming(
            fwd_total_ms=(t_fwd_end - t_fwd_start) * 1000,
            bwd_total_ms=(t_bwd_end - t_bwd_start) * 1000,
            fwd_stage0_total_ms=sum(mb_fwd_s0),
            fwd_stage1_total_ms=sum(mb_fwd_s1),
            transfer_total_ms=0.0,
            backward_total_ms=(t_bwd_end - t_bwd_start) * 1000,
            per_microbatch_fwd_s0=mb_fwd_s0,
            per_microbatch_fwd_s1=mb_fwd_s1,
        )

        return total_loss_val / actual_mb, None, timing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Simple sequential forward for evaluation (no microbatching)."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = self.stage0(x.to(self.dev0))
            h = h.to(self.dev1)
            return self.stage1(h)
