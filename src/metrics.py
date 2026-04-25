"""Metrics collection and export for all parallelism experiments."""

import csv
import json
import os
import subprocess
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import torch


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy_top1: float
    throughput_samples_per_sec: float
    throughput_steps_per_sec: float
    time_per_epoch_sec: float
    peak_gpu_memory_mb: float
    gpu_utilization_avg: float


class MetricsLogger:
    """Accumulates per-epoch metrics and exports to CSV / JSON."""

    def __init__(self, strategy: str, seed: int, output_dir: str = "./outputs"):
        self.strategy = strategy
        self.seed = seed
        self.output_dir = output_dir
        self.records: List[EpochMetrics] = []
        os.makedirs(output_dir, exist_ok=True)

    def log_epoch(self, metrics: EpochMetrics):
        self.records.append(metrics)

    def _base_path(self) -> str:
        return os.path.join(self.output_dir, f"{self.strategy}_seed{self.seed}")

    def save_csv(self, path: Optional[str] = None):
        path = path or f"{self._base_path()}.csv"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(self.records[0]).keys()))
            writer.writeheader()
            for r in self.records:
                writer.writerow(asdict(r))
        return path

    def save_json(self, path: Optional[str] = None):
        path = path or f"{self._base_path()}.json"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "strategy": self.strategy,
            "seed": self.seed,
            "epochs": [asdict(r) for r in self.records],
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        return path


def get_peak_memory_mb(device: Optional[torch.device] = None) -> float:
    """Return peak GPU memory allocated in MB since last reset."""
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


def reset_peak_memory(device: Optional[torch.device] = None):
    torch.cuda.reset_peak_memory_stats(device)


def sample_gpu_utilization(device_index: int = 0) -> float:
    """Query nvidia-smi for current GPU utilization percentage.

    Returns -1.0 on failure (e.g. nvidia-smi not available).
    """
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits",
             f"--id={device_index}"],
            capture_output=True, text=True, timeout=5,
        )
        return float(result.stdout.strip())
    except Exception:
        return -1.0


class GpuUtilSampler:
    """Samples GPU utilization in the background at fixed intervals.

    Usage:
        sampler = GpuUtilSampler(device_index)
        sampler.start()
        ... training epoch ...
        avg_util = sampler.stop()
    """

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._samples: List[float] = []
        self._running = False
        self._thread = None

    def start(self):
        import threading
        self._samples = []
        self._running = True

        def _loop():
            while self._running:
                val = sample_gpu_utilization(self.device_index)
                if val >= 0:
                    self._samples.append(val)
                time.sleep(1.0)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
        if not self._samples:
            return -1.0
        return sum(self._samples) / len(self._samples)
