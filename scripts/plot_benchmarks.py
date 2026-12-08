#!/usr/bin/env python3
"""Benchmark Analysis & Visualization for OpenMP and CUDA FP64 Matrix Multiplication.

Recreates and expands the matplotlib benchmark plotting code from `MatrixMult.ipynb`
(Cell 22) and the `pgfplots` tables in `report/main.tex` (Chapters 1–3):
1. Intel ICC compiler vectorization flags benchmark (N = 2000 on Intel Core i9-12900K)
2. OpenMP multicore strong scaling (1..24 threads across N = 2048..16384)
3. Sequential vs. Naive CUDA (8x8) vs. Shared-Memory Tiled CUDA (16x16) on Tesla T4
4. Fixed host/I/O vs. parallelized GEMM hotspot breakdown
5. Nsight Compute (ncu) FP64 Roofline verification (230 GFLOPS vs. 254.4 GFLOPS peak)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_OUT_SUMMARY = (
    Path(__file__).resolve().parent.parent / "report" / "figures" / "benchmarks_summary.png"
)

# 1. Chapter 1.1: ICC compiler flag benchmark at N = 2000 (Intel Core i9-12900K)
ICC_FLAGS_N2000: list[tuple[str, float]] = [
    ("-O0", 16.65),
    ("-O1", 4.24),
    ("-O2", 4.08),
    ("-O2 -xHost", 1.90),
    ("-O3", 1.32),
    ("-O3 -xHost", 0.48),
]

# 2. Chapter 2.1: OpenMP execution times (seconds) on 24-thread Intel Core i9-12900K
OMP_CORES = np.array([1, 2, 4, 8, 16, 24])
OMP_TIMES_SEC: dict[int, np.ndarray] = {
    2048: np.array([0.68, 0.39, 0.34, 0.26, 0.24, 0.21]),
    4096: np.array([4.55, 2.15, 1.34, 0.86, 0.82, 0.80]),
    8192: np.array([34.88, 17.19, 9.53, 5.85, 5.26, 4.58]),
    16384: np.array([302.50, 172.99, 127.49, 73.20, 65.83, 60.78]),
}

# 3. Chapter 3: Google Colab benchmarks (Intel Xeon @ 2.20GHz + NVIDIA Tesla T4 GPU)
MATRIX_SIZES = np.array([2048, 4096, 8192, 16384])
SEQ_TOTAL_MS = np.array([5687.3, 45918.1, 409104.4, 3229828.0])
SEQ_PARALLEL_MS = np.array([5295.2, 45429.5, 408181.3, 3226080.3])

CUDA_NAIVE_TOTAL_MS = np.array([1253.7, 2559.6, 13617.3, 121712.7])
CUDA_NAIVE_REGION_MS = np.array([224.7, 1590.2, 11936.3, 116796.4])
CUDA_TILED_TOTAL_MS = np.array([1005.2, 1814.8, 6838.4, 42996.8])

# 4. Nsight Compute (ncu) & nvprof hardware metrics for Tiled CUDA (N = 8192, TILE_WIDTH = 16)
NCU_N = 8192
NCU_WARP_OCCUPANCY_PCT = 99.98
NCU_DFMA_INSTRUCTIONS = 549_755_813_888  # Exact 8192^3
NVPROF_HOTSPOT_MS = 4777.3
NVPROF_KERNEL_ONLY_S = 4.64291
TESLA_T4_FP64_PEAK_GFLOPS = 254.4


def print_benchmark_summary() -> None:
    """Print all benchmark tables and hardware throughput metrics to stdout."""
    print("=" * 84)
    print(" HIGH-PERFORMANCE MATRIX MULTIPLICATION (FP64 GEMM) — BENCHMARK SUMMARY")
    print("=" * 84)

    print("\n[1] Single-Core SIMD Vectorization Flags (Intel Core i9-12900K, icc, N = 2000)")
    base_t = ICC_FLAGS_N2000[0][1]
    for flags, t_s in ICC_FLAGS_N2000:
        print(f"  • icc {flags:12s} : {t_s:6.2f} s  ({base_t / t_s:5.2f}x vs -O0)")

    print("\n[2] OpenMP Multicore Strong Scaling (icc -O3 -xHost -qopenmp, up to 24 threads)")
    header = "  N     | " + " | ".join(f"{c:2d}c (s)" for c in OMP_CORES) + " | 24c Speedup"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for n, times in OMP_TIMES_SEC.items():
        row = " | ".join(f"{t:7.2f}" for t in times)
        print(f"  {n:5d} | {row} |   {times[0] / times[-1]:5.2f}x")

    print("\n[3] GPU Acceleration on NVIDIA Tesla T4 (gcc -O3 baseline vs nvcc -O3 -arch=sm_75)")
    naive_sp = SEQ_TOTAL_MS / CUDA_NAIVE_TOTAL_MS
    tiled_sp = SEQ_TOTAL_MS / CUDA_TILED_TOTAL_MS
    print(f"  {'N':5s} | {'Seq (s)':9s} | {'Naive CUDA (s)':14s} | {'Tiled CUDA (s)':14s} | {'Naive Sp.':9s} | {'Tiled Sp.':9s}")
    print("  " + "-" * 74)
    for i, n in enumerate(MATRIX_SIZES):
        print(
            f"  {n:5d} | {SEQ_TOTAL_MS[i]/1000:9.2f} | {CUDA_NAIVE_TOTAL_MS[i]/1000:14.2f} | "
            f"{CUDA_TILED_TOTAL_MS[i]/1000:14.2f} | {naive_sp[i]:8.2f}x | {tiled_sp[i]:8.2f}x"
        )

    flops = 2.0 * NCU_DFMA_INSTRUCTIONS
    hotspot_gflops = flops / ((NVPROF_HOTSPOT_MS / 1000.0) * 1e9)
    kernel_gflops = flops / (NVPROF_KERNEL_ONLY_S * 1e9)
    print("\n[4] Nsight Compute (ncu) & nvprof Hardware Saturation (Tesla T4, N = 8192, Tile 16x16)")
    print(f"  • Sustained SM warp occupancy : {NCU_WARP_OCCUPANCY_PCT:.2f}%")
    print(f"  • Executed FP64 DFMA ops      : {NCU_DFMA_INSTRUCTIONS:,} (= {NCU_N}³ -> {flops/1e12:.2f} TFLOPs)")
    print(f"  • Effective hotspot throughput: {hotspot_gflops:.1f} GFLOPS ({hotspot_gflops/TESLA_T4_FP64_PEAK_GFLOPS*100:.1f}% of {TESLA_T4_FP64_PEAK_GFLOPS} GFLOPS T4 FP64 peak)")
    print(f"  • Pure kernel throughput      : {kernel_gflops:.1f} GFLOPS ({kernel_gflops/TESLA_T4_FP64_PEAK_GFLOPS*100:.1f}% of {TESLA_T4_FP64_PEAK_GFLOPS} GFLOPS T4 FP64 peak)")
    print("=" * 84)


def save_summary_figure(output_path: Path) -> None:
    """Generate a 3-panel summary chart of OpenMP scaling, CUDA execution time & CUDA speedup."""
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel 1: OpenMP Strong Scaling across matrix sizes
    ax0 = axes[0]
    for n, marker, color in [(4096, "^", "#6baed6"), (8192, "s", "#2171b5"), (16384, "o", "#08306b")]:
        times = OMP_TIMES_SEC[n]
        ax0.plot(OMP_CORES, times[0] / times, marker=marker, linewidth=2, color=color, label=f"N = {n:,}")
    ax0.set_title("OpenMP CPU Strong Scaling (i9-12900K)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("OMP_NUM_THREADS (Cores)")
    ax0.set_ylabel("Speedup T(1) / T(p)")
    ax0.set_xticks(OMP_CORES)
    ax0.set_ylim(0, 8.5)
    ax0.grid(True, alpha=0.35)
    ax0.legend(frameon=True)

    # Panel 2: Log-Log Execution Time (Sequential vs Naive CUDA vs Tiled CUDA)
    ax1 = axes[1]
    ax1.plot(MATRIX_SIZES, SEQ_TOTAL_MS / 1000.0, "s-", linewidth=2.2, color="#1f77b4", label="Sequential CPU (gcc -O3)")
    ax1.plot(MATRIX_SIZES, CUDA_NAIVE_TOTAL_MS / 1000.0, "^-", linewidth=2.2, color="#d62728", label="Naive CUDA (8×8 blocks)")
    ax1.plot(MATRIX_SIZES, CUDA_TILED_TOTAL_MS / 1000.0, "o-", linewidth=2.2, color="#2ca02c", label="Tiled Shared-Mem CUDA (16×16)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(MATRIX_SIZES)
    ax1.set_xticklabels([str(n) for n in MATRIX_SIZES])
    ax1.set_title("End-to-End Runtime vs. Matrix Size N", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Matrix Dimension N (FP64)")
    ax1.set_ylabel("Total Execution Time (s, log scale)")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.8)

    # Panel 3: CUDA Speedup Comparison
    ax2 = axes[2]
    naive_sp = SEQ_TOTAL_MS / CUDA_NAIVE_TOTAL_MS
    tiled_sp = SEQ_TOTAL_MS / CUDA_TILED_TOTAL_MS
    x = np.arange(len(MATRIX_SIZES))
    w = 0.36
    bars1 = ax2.bar(x - w / 2, naive_sp, width=w, color="#e6550d", label="Naive CUDA (8×8)")
    bars2 = ax2.bar(x + w / 2, tiled_sp, width=w, color="#31a354", label="Tiled Shared-Mem CUDA (16×16)")
    for bar in (*bars1, *bars2):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}×",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{n:,}" for n in MATRIX_SIZES])
    ax2.set_ylim(0, 86)
    ax2.set_title("GPU Speedup on NVIDIA Tesla T4", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Matrix Dimension N (FP64)")
    ax2.set_ylabel("Speedup over Sequential Baseline")
    ax2.grid(True, axis="y", alpha=0.35)
    ax2.legend(frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"\nSaved benchmark summary chart to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print FP64 matrix multiplication benchmark tables and generate summary charts."
    )
    parser.add_argument(
        "--save-chart",
        type=Path,
        default=DEFAULT_OUT_SUMMARY,
        help="Output path for the 3-panel benchmark summary PNG.",
    )
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="Print benchmark tables only without generating PNG charts.",
    )
    args = parser.parse_args()

    print_benchmark_summary()
    if not args.no_chart:
        save_summary_figure(args.save_chart)


if __name__ == "__main__":
    main()
