/*
 * Shared-Memory Tiled CUDA Double-Precision Matrix Multiplication (FP64 GEMM)
 *
 * Recreated from Appendix E (`codeCUDA3.cu`) of the UniGe HPC Project Report:
 * "Parallelization of Matrix Multiplication with OpenMP and CUDA" (Valentin Lieppe).
 *
 * Uses 2D shared-memory tiles (`sh_A`, `sh_B`) of size TILE_WIDTH x TILE_WIDTH
 * (16x16 optimal on NVIDIA Tesla T4) to cut global memory traffic by a factor
 * of TILE_WIDTH, achieving 99.98% warp occupancy, 230+ GFLOPS FP64 (~90.4% of
 * Tesla T4 theoretical FP64 peak), and a 75.12x speedup at N = 16384.
 *
 * Compile (Tesla T4 / Turing sm_75):
 *   nvcc -O3 -arch=sm_75 -DN=8192 -DTILE_WIDTH=16 src/cuda/matrixmult_cuda_tiled.cu -o bin/matrixmult_cuda_tiled
 */

#ifndef N
#define N 8192
#endif

#ifndef TILE_WIDTH
#define TILE_WIDTH 16
#endif

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err = (call);                                                            \
        if (err != cudaSuccess) {                                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err));                                                \
            exit(EXIT_FAILURE);                                                              \
        }                                                                                    \
    } while (0)

static double time_diff_sec(const struct timeval *start, const struct timeval *end) {
    return (double)(end->tv_sec - start->tv_sec) + 1e-6 * (double)(end->tv_usec - start->tv_usec);
}

__global__ void MatrixMultTiled(const double *A, const double *B, double *C) {
    int by = blockIdx.y;
    int bx = blockIdx.x;

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int i = by * TILE_WIDTH + ty;
    int j = bx * TILE_WIDTH + tx;

    __shared__ double sh_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ double sh_B[TILE_WIDTH][TILE_WIDTH];

    double value = 0.0;
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int phase = 0; phase < numTiles; phase++) {
        int a_col = phase * TILE_WIDTH + tx;
        if (i < N && a_col < N)
            sh_A[ty][tx] = A[(size_t)i * N + a_col];
        else
            sh_A[ty][tx] = 0.0;

        int b_row = phase * TILE_WIDTH + ty;
        if (b_row < N && j < N)
            sh_B[ty][tx] = B[(size_t)b_row * N + j];
        else
            sh_B[ty][tx] = 0.0;

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; k++) {
            value += sh_A[ty][k] * sh_B[k][tx];
        }

        __syncthreads();
    }

    if (i < N && j < N) {
        C[(size_t)i * N + j] = value;
    }
}

int main(void) {
    struct timeval start, stop, startregion, stopregion;
    dim3 threads(TILE_WIDTH, TILE_WIDTH);
    dim3 blocks((N + TILE_WIDTH - 1) / TILE_WIDTH, (N + TILE_WIDTH - 1) / TILE_WIDTH);

    gettimeofday(&start, NULL);

    size_t bytes = (size_t)N * (size_t)N * sizeof(double);
    double *a = (double *)malloc(bytes);
    double *b = (double *)malloc(bytes);
    double *c = (double *)malloc(bytes);
    if (!a || !b || !c) {
        fprintf(stderr, "Host allocation failed for N=%d\n", N);
        return EXIT_FAILURE;
    }

    double *dev_a = NULL, *dev_b = NULL, *dev_c = NULL;
    CUDA_CHECK(cudaMalloc((void **)&dev_a, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dev_b, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dev_c, bytes));

    for (size_t idx = 0; idx < (size_t)N * (size_t)N; idx++) {
        a[idx] = 2.0;
        b[idx] = 3.0;
        c[idx] = 0.0;
    }

    CUDA_CHECK(cudaMemcpy(dev_a, a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev_b, b, bytes, cudaMemcpyHostToDevice));

    gettimeofday(&startregion, NULL);
    MatrixMultTiled<<<blocks, threads>>>(dev_a, dev_b, dev_c);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(c, dev_c, bytes, cudaMemcpyDeviceToHost));
    gettimeofday(&stopregion, NULL);

    double hotspot_sec = time_diff_sec(&startregion, &stopregion);
    printf("Time spent in hotspot region : %0.3f ms (%.2f GFLOPS, TILE_WIDTH=%d)\n",
           hotspot_sec * 1000.0,
           (2.0 * (double)N * (double)N * (double)N) / (hotspot_sec * 1e9),
           TILE_WIDTH);

    FILE *f = fopen("mat-res-cuda.txt", "w");
    if (!f) {
        perror("fopen");
        return EXIT_FAILURE;
    }
    fprintf(f, "%d\n\n", N);
    int out_lim = (N < 1000) ? N : 1000;
    for (int i = 0; i < out_lim; i++) {
        for (int j = 0; j < out_lim; j++) {
            fprintf(f, "%.0f ", c[(size_t)i * N + j]);
        }
        fprintf(f, "\n");
    }
    fclose(f);

    gettimeofday(&stop, NULL);
    printf("Time spent in total          : %0.3f ms\n", time_diff_sec(&start, &stop) * 1000.0);

    double expected = 6.0 * (double)N;
    int ok = fabs(c[0] - expected) < 1e-6;
    printf("Verification                 : %s (C[0][0] = %.1f)\n", ok ? "PASSED" : "FAILED", c[0]);

    free(a);
    free(b);
    free(c);
    CUDA_CHECK(cudaFree(dev_a));
    CUDA_CHECK(cudaFree(dev_b));
    CUDA_CHECK(cudaFree(dev_c));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
