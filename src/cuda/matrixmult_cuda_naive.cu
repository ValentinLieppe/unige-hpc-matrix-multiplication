/*
 * Naive Global-Memory CUDA Double-Precision Matrix Multiplication (FP64 GEMM)
 *
 * Recreated from Appendix D (`codeCUDA.cu`) of the UniGe HPC Project Report:
 * "Parallelization of Matrix Multiplication with OpenMP and CUDA" (Valentin Lieppe).
 *
 * Assigns one GPU thread per output matrix entry C[i, j] using 2D thread blocks
 * (8x8 found optimal on NVIDIA Tesla T4 sm_75 due to higher SM block occupancy).
 *
 * Compile (Tesla T4 / Turing sm_75):
 *   nvcc -O3 -arch=sm_75 -DN=8192 -DBLOCK_SIZE=8 src/cuda/matrixmult_cuda_naive.cu -o bin/matrixmult_cuda_naive
 */

#ifndef N
#define N 4096
#endif

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 8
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

__global__ void MatrixMultNaive(const double *a, const double *b, double *c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < N) {
        double sum = 0.0;
        for (int k = 0; k < N; k++) {
            sum += a[i * N + k] * b[k * N + j];
        }
        c[i * N + j] = sum;
    }
}

int main(void) {
    struct timeval start, stop, startregion, stopregion;
    dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocks((N + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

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
    MatrixMultNaive<<<blocks, threads>>>(dev_a, dev_b, dev_c);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(c, dev_c, bytes, cudaMemcpyDeviceToHost));
    gettimeofday(&stopregion, NULL);

    double hotspot_sec = time_diff_sec(&startregion, &stopregion);
    printf("Time spent in hotspot region : %0.3f ms (%.2f GFLOPS)\n",
           hotspot_sec * 1000.0,
           (2.0 * (double)N * (double)N * (double)N) / (hotspot_sec * 1e9));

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
