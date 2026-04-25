"""Generate comparison plots for quality and metric analysis across experiments.

Reads CSV outputs from outputs/logs/ and produces figures in outputs/plots/.
Supports multiple seeds per strategy and plots mean +/- std where available.
Also generates parallelism-specific plots from timing JSON files:
  - Stage timing breakdown (stacked bar: fwd_s0, transfer, fwd_s1, backward)
  - GPU utilization timeline (per-second per-GPU line chart)
  - Pipeline Gantt chart (microbatch schedule visualization)
"""

import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

LOGS_DIR = os.path.join("outputs", "logs")
PLOTS_DIR = os.path.join("outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

STRATEGY_LABELS = {
    "single_gpu_baseline": "1-GPU Baseline",
    "ddp_2gpu": "2-GPU DDP",
    "model_parallel_2gpu": "2-GPU Model Parallel",
    "pipeline_2gpu": "2-GPU Pipeline",
    "hybrid_4gpu": "4-GPU Hybrid",
}

STRATEGY_COLORS = {
    "single_gpu_baseline": "#1f77b4",
    "ddp_2gpu": "#ff7f0e",
    "model_parallel_2gpu": "#2ca02c",
    "pipeline_2gpu": "#d62728",
    "hybrid_4gpu": "#9467bd",
}


def load_all_csvs():
    """Load all experiment CSVs into a dict: {strategy: {seed: DataFrame}}."""
    results = {}
    csv_files = sorted(glob.glob(os.path.join(LOGS_DIR, "*.csv")))
    if not csv_files:
        print(f"No CSV files found in {LOGS_DIR}. Run experiments first.")
        sys.exit(1)

    for path in csv_files:
        fname = os.path.basename(path).replace(".csv", "")
        parts = fname.rsplit("_seed", 1)
        if len(parts) != 2:
            continue
        strategy = parts[0]
        seed = int(parts[1])
        df = pd.read_csv(path)
        results.setdefault(strategy, {})[seed] = df

    return results


def aggregate(dfs_by_seed, column):
    """Compute mean and std across seeds for a column. Returns (epochs, mean, std)."""
    all_vals = []
    for seed, df in sorted(dfs_by_seed.items()):
        all_vals.append(df[column].values)
    arr = np.array(all_vals)
    return np.arange(1, arr.shape[1] + 1), arr.mean(axis=0), arr.std(axis=0)


def plot_learning_curves(results):
    """Train loss and val accuracy vs epoch, overlaid across strategies."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for strategy, dfs_by_seed in results.items():
        label = STRATEGY_LABELS.get(strategy, strategy)
        color = STRATEGY_COLORS.get(strategy, None)

        epochs, mean_loss, std_loss = aggregate(dfs_by_seed, "train_loss")
        ax = axes[0]
        ax.plot(epochs, mean_loss, label=label, color=color, linewidth=2)
        if len(dfs_by_seed) > 1:
            ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss,
                            alpha=0.15, color=color)

        epochs, mean_acc, std_acc = aggregate(dfs_by_seed, "val_accuracy_top1")
        ax = axes[1]
        ax.plot(epochs, mean_acc, label=label, color=color, linewidth=2)
        if len(dfs_by_seed) > 1:
            ax.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc,
                            alpha=0.15, color=color)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Train Loss vs Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Accuracy (Top-1)")
    axes[1].set_title("Validation Accuracy vs Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "learning_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_throughput_comparison(results):
    """Bar chart of average throughput (samples/sec) across strategies."""
    strategies = []
    means = []
    stds = []

    for strategy, dfs_by_seed in results.items():
        label = STRATEGY_LABELS.get(strategy, strategy)
        all_throughputs = []
        for seed, df in dfs_by_seed.items():
            all_throughputs.append(df["throughput_samples_per_sec"].mean())
        strategies.append(label)
        means.append(np.mean(all_throughputs))
        stds.append(np.std(all_throughputs) if len(all_throughputs) > 1 else 0)

    colors = [STRATEGY_COLORS.get(s, "#333333") for s in results.keys()]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(strategies))
    ax.bar(x, means, yerr=stds, color=colors, capsize=5, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=15)
    ax.set_ylabel("Throughput (samples/sec)")
    ax.set_title("Average Throughput Comparison")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "throughput_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_system_metrics(results):
    """Bar charts: time per epoch, peak memory, GPU utilization."""
    metric_defs = [
        ("time_per_epoch_sec", "Avg Time per Epoch (s)", "time_per_epoch.png"),
        ("peak_gpu_memory_mb", "Peak GPU Memory (MB)", "peak_memory.png"),
        ("gpu_utilization_avg", "Avg GPU Utilization (%)", "gpu_utilization.png"),
    ]

    for col, ylabel, fname in metric_defs:
        strategies = []
        means = []
        stds = []

        for strategy, dfs_by_seed in results.items():
            label = STRATEGY_LABELS.get(strategy, strategy)
            vals = []
            for seed, df in dfs_by_seed.items():
                vals.append(df[col].mean())
            strategies.append(label)
            means.append(np.mean(vals))
            stds.append(np.std(vals) if len(vals) > 1 else 0)

        colors = [STRATEGY_COLORS.get(s, "#333333") for s in results.keys()]

        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(strategies))
        ax.bar(x, means, yerr=stds, color=colors, capsize=5,
               edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, axis="y", alpha=0.3)

        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, fname)
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved: {path}")


def plot_statistical_efficiency(results):
    """Val accuracy at same total processed samples for each strategy."""
    if "single_gpu_baseline" not in results:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    for strategy, dfs_by_seed in results.items():
        label = STRATEGY_LABELS.get(strategy, strategy)
        color = STRATEGY_COLORS.get(strategy, None)

        for seed, df in sorted(dfs_by_seed.items()):
            cumulative_samples = df["throughput_samples_per_sec"].values * df["time_per_epoch_sec"].values
            cumulative_samples = np.cumsum(cumulative_samples)
            ax.plot(cumulative_samples, df["val_accuracy_top1"].values,
                    label=f"{label} (seed={seed})", color=color, alpha=0.7)

    ax.set_xlabel("Cumulative Processed Samples")
    ax.set_ylabel("Val Accuracy (Top-1)")
    ax.set_title("Statistical Efficiency: Accuracy vs Processed Samples")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "statistical_efficiency.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def print_summary_table(results):
    """Print a text summary table of final-epoch metrics."""
    print("\n" + "=" * 90)
    print(f"{'Strategy':<25} {'Val Acc':>10} {'Throughput':>14} {'Epoch Time':>12} {'Peak Mem':>10}")
    print("=" * 90)

    for strategy, dfs_by_seed in results.items():
        label = STRATEGY_LABELS.get(strategy, strategy)
        accs, thrs, times, mems = [], [], [], []
        for seed, df in dfs_by_seed.items():
            last = df.iloc[-1]
            accs.append(last["val_accuracy_top1"])
            thrs.append(last["throughput_samples_per_sec"])
            times.append(last["time_per_epoch_sec"])
            mems.append(last["peak_gpu_memory_mb"])

        def fmt(vals):
            if len(vals) == 1:
                return f"{vals[0]:.2f}"
            return f"{np.mean(vals):.2f} +/- {np.std(vals):.2f}"

        print(f"{label:<25} {fmt(accs):>10} {fmt(thrs):>14} {fmt(times):>12} {fmt(mems):>10}")

    print("=" * 90)


def load_timing_json(strategy: str, seed: int = 42) -> dict:
    """Load a timing JSON file if it exists."""
    path = os.path.join(LOGS_DIR, f"{strategy}_seed{seed}_timing.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def plot_stage_timing_breakdown():
    """Stacked bar chart comparing per-step timing breakdown across strategies.

    Shows how much time is spent in: fwd_stage0, transfer, fwd_stage1, backward.
    This directly visualizes the pipeline bubble in model parallel.
    """
    strategies_data = {}

    mp_timing = load_timing_json("model_parallel_2gpu")
    if mp_timing and mp_timing.get("per_epoch_timing"):
        last = mp_timing["per_epoch_timing"][-1]
        strategies_data["2-GPU Model Parallel"] = {
            "Fwd Stage 0\n(cuda:0)": last["fwd_stage0_ms"],
            "Transfer\n(cuda:0->1)": last["transfer_fwd_ms"],
            "Fwd Stage 1\n(cuda:1)": last["fwd_stage1_ms"],
            "Backward\n(both GPUs)": last["backward_ms"],
        }

    pp_timing = load_timing_json("pipeline_2gpu")
    if pp_timing and pp_timing.get("per_epoch_timing"):
        last = pp_timing["per_epoch_timing"][-1]
        # Pipeline uses wall-clock fwd_total (includes overlap) rather than
        # summing individual stage times (which would overcount due to overlap)
        fwd_total = last.get("fwd_total_ms", last.get("fwd_stage0_ms", 0) + last.get("fwd_stage1_ms", 0))
        bwd_total = last.get("bwd_total_ms", last.get("backward_ms", 0))
        strategies_data["2-GPU Pipeline\n(pipelined)"] = {
            "Fwd Stage 0\n(cuda:0)": 0,
            "Transfer\n(cuda:0->1)": 0,
            "Fwd Stage 1\n(cuda:1)": fwd_total,
            "Backward\n(both GPUs)": bwd_total,
        }

    hy_timing = load_timing_json("hybrid_4gpu")
    if hy_timing and hy_timing.get("per_epoch_timing"):
        last = hy_timing["per_epoch_timing"][-1]
        fwd_total = last.get("fwd_total_ms", 0)
        bwd_total = last.get("bwd_total_ms", 0)
        sync_ms = last.get("sync_ms", 0)
        strategies_data["4-GPU Hybrid\n(pipe+DDP)"] = {
            "Fwd Stage 0\n(cuda:0)": 0,
            "Transfer\n(cuda:0->1)": sync_ms,
            "Fwd Stage 1\n(cuda:1)": fwd_total,
            "Backward\n(both GPUs)": bwd_total,
        }

    if not strategies_data:
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    strategies = list(strategies_data.keys())
    phases = list(next(iter(strategies_data.values())).keys())
    phase_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    x = np.arange(len(strategies))
    width = 0.5

    bottoms = np.zeros(len(strategies))
    for j, phase in enumerate(phases):
        vals = [strategies_data[s][phase] for s in strategies]
        bars = ax.bar(x, vals, width, bottom=bottoms, label=phase,
                      color=phase_colors[j], edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if val > 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + val / 2,
                        f"{val:.1f}ms", ha="center", va="center", fontsize=8,
                        fontweight="bold", color="white")
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=11)
    ax.set_ylabel("Time per Step (ms)")
    ax.set_title("Per-Step Timing Breakdown: Where Each GPU Spends Time")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "stage_timing_breakdown.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_gpu_utilization_timeline():
    """Line chart showing per-GPU utilization over time for epoch 1.

    Plots GPU 0 and GPU 1 utilization side-by-side for model parallel
    and pipeline parallel, revealing the bubble pattern.
    """
    strategies_to_plot = [
        ("model_parallel_2gpu", "Model Parallel"),
        ("pipeline_2gpu", "Pipeline Parallel"),
        ("hybrid_4gpu", "Hybrid (Pipeline + DDP)"),
    ]

    found = []
    for strategy, label in strategies_to_plot:
        data = load_timing_json(strategy)
        if data and data.get("epoch1_gpu_timeline"):
            found.append((strategy, label, data["epoch1_gpu_timeline"]))

    if not found:
        return

    fig, axes = plt.subplots(len(found), 1, figsize=(14, 4 * len(found)), squeeze=False)

    for idx, (strategy, label, timeline) in enumerate(found):
        ax = axes[idx, 0]
        gpu0 = timeline.get("gpu0", [])
        gpu1 = timeline.get("gpu1", [])

        t0 = np.arange(len(gpu0))
        t1 = np.arange(len(gpu1))

        ax.plot(t0, gpu0, color="#4C72B0", linewidth=1.5, label="GPU 0 (Stage 0)", alpha=0.9)
        ax.plot(t1, gpu1, color="#DD8452", linewidth=1.5, label="GPU 1 (Stage 1)", alpha=0.9)
        ax.fill_between(t0, gpu0, alpha=0.15, color="#4C72B0")
        ax.fill_between(t1, gpu1, alpha=0.15, color="#DD8452")

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("GPU Utilization (%)")
        ax.set_title(f"{label}: Per-GPU Utilization Over Epoch 1")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

        if gpu0 and gpu1:
            avg0 = np.mean(gpu0)
            avg1 = np.mean(gpu1)
            ax.axhline(y=avg0, color="#4C72B0", linestyle="--", alpha=0.5, linewidth=1)
            ax.axhline(y=avg1, color="#DD8452", linestyle="--", alpha=0.5, linewidth=1)
            ax.text(len(gpu0) * 0.02, avg0 + 2, f"avg={avg0:.0f}%", color="#4C72B0", fontsize=9)
            ax.text(len(gpu1) * 0.02, avg1 + 2, f"avg={avg1:.0f}%", color="#DD8452", fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "gpu_utilization_timeline.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_pipeline_gantt():
    """Gantt chart showing the pipelined microbatch schedule for one step.

    Shows how stage 0 processes mb[i+1] while stage 1 processes mb[i],
    creating temporal overlap that reduces the bubble.
    """
    pp_timing = load_timing_json("pipeline_2gpu")
    if not pp_timing or not pp_timing.get("example_step"):
        return

    step = pp_timing["example_step"]
    fwd_s0 = step["per_microbatch_fwd_s0_ms"]
    fwd_s1 = step["per_microbatch_fwd_s1_ms"]
    num_mb = len(fwd_s0)
    bwd_total = step.get("bwd_total_ms", 0)
    bwd_per_mb = bwd_total / max(num_mb, 1)

    mb_colors = plt.cm.Set2(np.linspace(0, 1, max(num_mb, 3)))

    fig, ax = plt.subplots(figsize=(16, 4))

    # ── Forward: pipelined schedule ──
    # Stage 0 runs all microbatches consecutively
    t_s0 = 0.0
    s0_end_times = []
    for i in range(num_mb):
        ax.barh(1, fwd_s0[i], left=t_s0, height=0.4, color=mb_colors[i],
                edgecolor="black", linewidth=0.5)
        ax.text(t_s0 + fwd_s0[i] / 2, 1, f"F{i}", ha="center", va="center",
                fontsize=9, fontweight="bold")
        t_s0 += fwd_s0[i]
        s0_end_times.append(t_s0)

    # Stage 1 starts each microbatch after stage 0 finishes it (with overlap)
    t_s1 = s0_end_times[0]
    for i in range(num_mb):
        t_s1 = max(t_s1, s0_end_times[i])
        ax.barh(0, fwd_s1[i], left=t_s1, height=0.4, color=mb_colors[i],
                edgecolor="black", linewidth=0.5)
        ax.text(t_s1 + fwd_s1[i] / 2, 0, f"F{i}", ha="center", va="center",
                fontsize=9, fontweight="bold")
        t_s1 += fwd_s1[i]

    # ── Backward: pipelined ──
    bwd_start = t_s1 + 0.5
    t_bwd1 = bwd_start
    bwd1_end_times = []
    for i in range(num_mb):
        ax.barh(0, bwd_per_mb, left=t_bwd1, height=0.4, color=mb_colors[i],
                edgecolor="black", linewidth=0.5, alpha=0.6)
        ax.text(t_bwd1 + bwd_per_mb / 2, 0, f"B{i}", ha="center", va="center",
                fontsize=8)
        t_bwd1 += bwd_per_mb
        bwd1_end_times.append(t_bwd1)

    t_bwd0 = bwd1_end_times[0]
    for i in range(num_mb):
        t_bwd0 = max(t_bwd0, bwd1_end_times[i])
        ax.barh(1, bwd_per_mb, left=t_bwd0, height=0.4, color=mb_colors[i],
                edgecolor="black", linewidth=0.5, alpha=0.6)
        ax.text(t_bwd0 + bwd_per_mb / 2, 1, f"B{i}", ha="center", va="center",
                fontsize=8)
        t_bwd0 += bwd_per_mb

    # Mark idle regions
    ax.axvspan(0, s0_end_times[0], ymin=0.0, ymax=0.5, alpha=0.08, color="red")
    ax.text(s0_end_times[0] / 2, -0.3, "idle", ha="center", fontsize=7, color="red", alpha=0.7)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Stage 1\n(cuda:1)", "Stage 0\n(cuda:0)"], fontsize=11)
    ax.set_xlabel("Time (ms)")
    ax.set_title(f"GPipe Pipelined Schedule: {num_mb} Microbatches, 2 Stages (Step {step['step_index']})")
    ax.grid(True, axis="x", alpha=0.3)

    legend_elements = [
        mpatches.Patch(facecolor=mb_colors[i], edgecolor="black", label=f"Microbatch {i}")
        for i in range(num_mb)
    ] + [
        mpatches.Patch(facecolor="gray", alpha=0.3, label="Forward (solid)"),
        mpatches.Patch(facecolor="gray", alpha=0.6, label="Backward (faded)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8, ncol=num_mb + 2)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "pipeline_gantt.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def main():
    print("Loading experiment results...")
    results = load_all_csvs()
    print(f"  Found strategies: {list(results.keys())}")
    for s, seeds in results.items():
        print(f"    {s}: seeds={sorted(seeds.keys())}")

    print("\nGenerating standard plots...")
    plot_learning_curves(results)
    plot_throughput_comparison(results)
    plot_system_metrics(results)
    plot_statistical_efficiency(results)

    print("\nGenerating parallelism-specific plots...")
    plot_stage_timing_breakdown()
    plot_gpu_utilization_timeline()
    plot_pipeline_gantt()

    print_summary_table(results)
    print(f"\nAll plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
