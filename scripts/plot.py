#!/usr/bin/env python3
"""Построение графиков по results/benchmark.csv."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRICS = [
    ("gflops", "GFLOPS"),
    ("gbs", "GB/s"),
    ("time_ms", "time (ms)"),
]


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, xcol: str,
                fixed_col: str, out_dir: Path, prefix: str) -> None:
    for fixed_value in sorted(df[fixed_col].unique()):
        sub = df[df[fixed_col] == fixed_value]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for impl in sorted(sub["impl"].unique()):
            group = sub[sub["impl"] == impl].sort_values(xcol)
            ax.plot(group[xcol], group[metric], marker="o", linewidth=1.6,
                    markersize=4, label=impl)
        ax.set_xlabel(xcol)
        ax.set_ylabel(ylabel)
        ax.set_title(f"softmax: {ylabel} vs {xcol} (fixed {fixed_col}={fixed_value})")
        ax.set_xscale("log", base=2)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = out_dir / f"{prefix}_{metric}_vs_{xcol}_fixed_{fixed_col}{fixed_value}.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
        print(f"saved {out}")


def plot_omp_speedup(df: pd.DataFrame, out_dir: Path, prefix: str) -> None:
    scaling = df[df["task"] == "softmax_scaling"]
    if scaling.empty:
        print("No softmax_scaling rows, skip OpenMP speedup plot")
        return

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (m, n), group in scaling.groupby(["M", "N"]):
        group = group.sort_values("threads")
        if group.empty:
            continue
        base = float(group[group["threads"] == group["threads"].min()]["time_ms"].iloc[0])
        speedup = base / group["time_ms"]
        ax.plot(group["threads"], speedup, marker="o", linewidth=1.6,
                label=f"{m}x{n}")

    threads = sorted(scaling["threads"].unique())
    ax.plot(threads, threads, "--", color="gray", linewidth=1.0, label="ideal")
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.set_title("softmax: OpenMP scalability")
    ax.set_xticks(threads)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = out_dir / f"{prefix}_omp_speedup_vs_threads.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="results/benchmark.csv",
                        help="path to benchmark CSV")
    parser.add_argument("--out", default="results/plots",
                        help="output directory for PNG")
    parser.add_argument("--prefix", default="softmax", help="output file prefix")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    grid = df[df["task"] == "softmax"].copy()
    if grid.empty:
        raise SystemExit("No task=softmax rows in CSV")

    # Фиксируем M, по X откладываем N.
    for metric, ylabel in METRICS:
        plot_metric(grid, metric, ylabel, "N", "M", out_dir, args.prefix)

    # Второй вариант осей: фиксируем N, по X откладываем M.
    for metric, ylabel in METRICS:
        plot_metric(grid, metric, ylabel, "M", "N", out_dir, args.prefix)

    plot_omp_speedup(df, out_dir, args.prefix)


if __name__ == "__main__":
    main()
