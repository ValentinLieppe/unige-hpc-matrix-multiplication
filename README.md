# High-Performance Matrix Multiplication with OpenMP & CUDA

> **Roofline Profiling, SIMD Vectorization, Shared-Memory Multicore OpenMP, and Tiled FP64 CUDA Kernels**  
> *Università degli Studi di Genova (UniGe) — High Performance Programming (Instructor: Prof. Daniele D'Agostino)*

<p align="center">
  <img src="report/figures/benchmarks_summary.png" alt="OpenMP Strong Scaling & CUDA Tesla T4 Speedup Summary" width="98%"/>
</p>

## Overview

Dense matrix-matrix multiplication ($C = A \times B$, $O(N^3)$ arithmetic complexity) is a foundational kernel in scientific computing and deep learning. This project systematically accelerates **double-precision (`FP64`) matrix multiplication** up to $16,384 \times 16,384$ matrices ($8.8 \times 10^{12}$ FLOPs, ~6 GB footprint) across CPU and GPU architectures:

1. **Single-Core SIMD Vectorization & Roofline Profiling:** Compiler flag benchmarking (`icc -O0` through `-O3 -xHost`, yielding a **34.7×** single-core speedup) and **Intel Advisor Roofline** characterization on an Intel Core i9-12900K.
2. **Multicore CPU Parallelization (`OpenMP`):** Shared-memory row-block parallelization across up to **24 threads**, analyzing memory-bandwidth saturation and Amdahl's serial I/O limits.
3. **Massively Parallel GPU Acceleration (`CUDA` on NVIDIA Tesla T4):**
   * **Kernel 1 — Global-Memory 2D Grid (`src/cuda/matrixmult_cuda_naive.cu`):** One thread per output entry $C_{i,j}$ with warp-aligned block dimension tuning (`8×8` vs `16×16` vs `32×32`), reaching **30.04×** speedup.
   * **Kernel 2 — Shared-Memory 2D Tiling (`src/cuda/matrixmult_cuda_tiled.cu`):** Cooperative block loading into on-chip `__shared__` memory (`TILE_WIDTH = 16`) to cut global DRAM traffic by $16\times$, reaching **75.12× end-to-end speedup** at $N = 16,384$.
4. **Hardware Saturation Proof (`nvprof` & NVIDIA Nsight Compute `ncu`):** Hardware counter verification showing **99.98% sustained warp occupancy** and **230.2–236.8 GFLOPS FP64**, saturating **>90% of the Tesla T4's 254.4 GFLOPS theoretical FP64 peak**.

📄 **[Read the Full Technical Report (PDF)](report/High_Performance_Computing_Matrix_Mult.pdf)** | 📓 **[View the Tesla T4 Colab Notebook](notebooks/MatrixMult_Colab_T4.ipynb)**

---

## Key Benchmark Results

### 1. Single-Core Vectorization & Roofline Analysis (Intel Core i9-12900K)

Keeping the `i -> k -> j` loop ordering enables unit-stride (`stride-1`) memory accesses across rows of $B$ and $C$. Benchmarking Intel C Compiler (`icc`) optimization levels at $N = 2,000$ demonstrates why parallel speedups must always be measured against a properly vectorized baseline:

| Compiler Flags (`icc`) | Runtime ($N = 2000$) | Speedup vs. `-O0` | Key Mechanism |
| :--- | :---: | :---: | :--- |
| `-O0` | 16.65 s | 1.00× | Unoptimized scalar execution |
| `-O1` / `-O2` | 4.24 s / 4.08 s | 3.93× / 4.08× | Loop optimization & register allocation |
| `-O3` | 1.32 s | 12.61× | High-level loop transformations & SSE vectorization |
| **`-O3 -xHost`** | **0.48 s** | **34.69×** | **Native AVX2/FMA auto-vectorization** |

<p align="center">
  <img src="report/figures/roofline.jpg" alt="Intel Advisor Roofline Analysis (N = 8192)" width="94%"/>
</p>

Intel Advisor's **Roofline model** at $N = 8,192$ places the `i-k-j` multiplication loop (red dot, 73% of total program runtime) directly on the **L2 Cache Bandwidth roof (`164.19 GB/s`)**, confirming strong SIMD vectorization and identifying memory bandwidth as the primary CPU bottleneck.

---

### 2. Multicore CPU Strong Scaling (`OpenMP`, 1–24 Threads)

Parallelizing the outer row loop (`#pragma omp parallel for private(i,j,k) schedule(static) shared(a,b,c)`) on a 24-thread Intel Core i9-12900K (`icc -O3 -xHost -qopenmp`):

| Matrix Size $N$ | 1 Core (s) | 2 Cores (s) | 4 Cores (s) | 8 Cores (s) | 16 Cores (s) | 24 Cores (s) | Max Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2,048** | 0.68 | 0.39 | 0.34 | 0.26 | 0.24 | **0.21** | **3.24×** |
| **4,096** | 4.55 | 2.15 | 1.34 | 0.86 | 0.82 | **0.80** | **5.69×** |
| **8,192** | 34.88 | 17.19 | 9.53 | 5.85 | 5.26 | **4.58** | **7.62×** |
| **16,384** | 302.50 | 172.99 | 127.49 | 73.20 | 65.83 | **60.78** | **4.98×** |

* **Takeaway:** Speedup plateaus around **5×–7.6×** beyond 8–16 cores because threads contend for shared L3/DRAM memory bandwidth and sequential host initialization / result file I/O remains unparallelized.

---

### 3. GPU Acceleration (`CUDA` on NVIDIA Tesla T4, Compute Capability 7.5)

Benchmarked on Google Colaboratory (`Intel Xeon @ 2.20 GHz` with `gcc -O3` host baseline + `NVIDIA Tesla T4 16 GB`, compiled via `nvcc -O3 -arch=sm_75`):

| Matrix Size $N$ | Sequential CPU (s) | Naive CUDA `8×8` (s) | **Tiled Shared-Mem CUDA `16×16` (s)** | Naive Speedup | **Tiled Speedup** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2,048** | 5.69 | 1.25 | **1.01** | 4.54× | **5.66×** |
| **4,096** | 45.92 | 2.56 | **1.81** | 17.94× | **25.30×** |
| **8,192** | 409.10 | 13.62 | **6.84** | 30.04× | **59.82×** |
| **16,384** | 3,229.83 (~53.8 min) | 121.71 (~2.0 min) | **43.00 s** | 26.54× | **75.12×** |

#### Hardware Roofline & Nsight Compute (`ncu` / `nvprof`) Verification ($N = 8,192$, `TILE_WIDTH = 16`)

<p align="center">
  <img src="report/figures/nvprof.png" alt="nvprof GPU Kernel & Memory Transfer Profile" width="88%"/>
</p>

* **Kernel vs. PCIe Transfers (`nvprof`):** `90.82%` of GPU time is spent in pure matrix computation (`4.6429 s`) vs. `9.18%` in Host$\leftrightarrow$Device `cudaMemcpy`.
* **Sustained Warp Occupancy (`ncu`):** `sm__warps_active.avg.pct_of_peak_sustained_active = 99.98%` — Streaming Multiprocessors remain saturated with active warps with zero shared-memory or register-spill stalls.
* **Exact FP64 FMA Instruction Count (`ncu`):** `sm__sass_thread_inst_executed_op_dfma_pred_on.sum = 549,755,813,888` ($= 8,192^3$ DFMA instructions $= 1.10 \times 10^{12}$ FP64 FLOPs).
* **Peak FP64 Arithmetic Saturation:** Achieving **230.2 GFLOPS** across the timed hotspot (**236.8 GFLOPS** pure kernel) vs. the NVIDIA Tesla T4's **254.4 GFLOPS** hardware FP64 ceiling (**90.5%–93.1% of theoretical hardware peak**), proving the tiled kernel has transitioned from memory-bound to **FP64 compute-bound** (due to Turing's 32:1 FP32-to-FP64 throughput ratio).

---

## Repository Structure

```text
unige-hpc-matrix-multiplication/
├── Makefile                                       # Build targets for CPU, OpenMP, CUDA, smoke tests & plots
├── requirements.txt                               # Python dependencies for benchmark scripts
├── src/
│   ├── cpu/
│   │   ├── matrixmult_seq.c                       # Cache-friendly (i-k-j) sequential FP64 GEMM + timers
│   │   └── matrixmult_openmp.c                    # Multicore OpenMP shared-memory FP64 GEMM
│   └── cuda/
│       ├── matrixmult_cuda_naive.cu               # 2D global-memory CUDA kernel (tunable BLOCK_SIZE)
│       └── matrixmult_cuda_tiled.cu               # 2D __shared__ memory tiled CUDA kernel (tunable TILE_WIDTH)
├── scripts/
│   ├── plot_benchmarks.py                         # Reproduces all benchmark tables & 3-panel summary chart
│   └── gpu_device_info.py                         # Queries CUDA SM / warp / shared-memory limits via Numba
├── notebooks/
│   └── MatrixMult_Colab_T4.ipynb                  # Original Google Colab notebook (Tesla T4 + nvprof + ncu)
└── report/
    ├── High_Performance_Computing_Matrix_Mult.pdf # Final compiled project report (PDF)
    ├── main.tex                                   # LaTeX source of the report
    └── figures/                                   # Roofline models, tiling diagrams, profiler traces & plots
```

---

## Quickstart & Build Instructions

### 1. Build & Run CPU / OpenMP Implementations
```bash
# Quick compile + numerical verification test (N = 512, verifies C[i][j] == 3072.0)
make test

# Build for a custom matrix dimension (e.g., N = 2048 or N = 8192)
make cpu N=2048

# Run sequential baseline
./bin/matrixmult_seq

# Run OpenMP with a specific number of threads
OMP_NUM_THREADS=8 ./bin/matrixmult_openmp
```
*(For Intel processors with Intel oneAPI / `icc` installed: `make cpu CC=icc CFLAGS="-O3 -xHost -DN=8192" OMP_FLAGS="-qopenmp"`)*

### 2. Build & Run CUDA Kernels (Requires NVIDIA GPU + `nvcc`)
```bash
# Default targets Turing sm_75 (Tesla T4); override CUDA_ARCH for Ampere (sm_80/sm_86), Ada (sm_89), etc.
make cuda N=8192 TILE_WIDTH=16 BLOCK_SIZE=8 CUDA_ARCH=sm_75

./bin/matrixmult_cuda_naive
./bin/matrixmult_cuda_tiled
```

### 3. Reproduce Benchmark Tables & Performance Plots
```bash
pip install -r requirements.txt
python3 scripts/plot_benchmarks.py
```

---

## Academic Context & Author

* **Author:** **Valentin Lieppe**
* **Institution:** Università degli Studi di Genova (UniGe) — *High Performance Programming*
* **Instructor:** Prof. Daniele D'Agostino
