#!/usr/bin/env python3
"""Query CUDA GPU architectural limits using Numba (recreated from MatrixMult.ipynb).

Used on Google Colaboratory (NVIDIA Tesla T4, Compute Capability 7.5) to inspect
warp size (32), max threads per block (1024), max threads per SM (1024), max blocks
per SM (16), and shared memory per block (49,152 bytes) prior to block/tile tuning.
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from numba import cuda
    except ImportError:
        print("Error: `numba` is not installed. Install it via `pip install numba` on a CUDA host.")
        return 1

    if not cuda.is_available():
        print("No NVIDIA CUDA-capable GPU detected in this environment.")
        return 0

    device = cuda.get_current_device()
    name = device.name.decode() if isinstance(device.name, bytes) else device.name

    print("=== CUDA Device Architectural Parameters ===")
    print(f"Name                             : {name}")
    print(f"Compute capability               : {device.compute_capability}")
    print(f"Streaming Multiprocessors (SMs)  : {device.MULTIPROCESSOR_COUNT}")
    print(f"Warp size                        : {device.WARP_SIZE}")
    print(f"Max threads per block            : {device.MAX_THREADS_PER_BLOCK}")
    print(f"Max threads per SM               : {device.MAX_THREADS_PER_MULTIPROCESSOR}")
    print(f"Max blocks per SM                : {device.MAX_BLOCKS_PER_MULTIPROCESSOR}")
    print(f"Shared memory per block (bytes)  : {device.MAX_SHARED_MEMORY_PER_BLOCK:,}")
    print(f"Registers per block              : {device.MAX_REGISTERS_PER_BLOCK:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
