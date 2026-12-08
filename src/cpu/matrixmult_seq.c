/*
 * Sequential Double-Precision Matrix Multiplication (FP64 GEMM)
 *
 * Recreated from Appendices A & B of the UniGe HPC Project Report:
 * "Parallelization of Matrix Multiplication with OpenMP and CUDA" (Valentin Lieppe).
 *
 * Uses the cache- and SIMD-friendly (i -> k -> j) loop ordering analyzed with
 * Intel Advisor's Roofline model, with per-stage wall-clock profiling.
 *
 * Compile:
 *   gcc -O3 -march=native -DN=2048 src/cpu/matrixmult_seq.c -o bin/matrixmult_seq
 *   icc -O3 -xHost -DN=2048 src/cpu/matrixmult_seq.c -o bin/matrixmult_seq
 */

#ifndef N
#define N 2048
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

static double time_diff_sec(const struct timeval *start, const struct timeval *end) {
    return (double)(end->tv_sec - start->tv_sec) + 1e-6 * (double)(end->tv_usec - start->tv_usec);
}

int main(void) {
    struct timeval start, stop, start1, stop1, start2, stop2, start3, stop3;
    gettimeofday(&start, NULL);

    double (*a)[N] = (double (*)[N])malloc(sizeof(double[N][N]));
    double (*b)[N] = (double (*)[N])malloc(sizeof(double[N][N]));
    double (*c)[N] = (double (*)[N])malloc(sizeof(double[N][N]));
    if (!a || !b || !c) {
        fprintf(stderr, "Error: failed to allocate %zu MB for %dx%d matrices.\n",
                (3 * sizeof(double[N][N])) / (1024 * 1024), N, N);
        free(a);
        free(b);
        free(c);
        return 1;
    }

    /* 1. Matrix initialization */
    gettimeofday(&start1, NULL);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            a[i][j] = 2.0;
            b[i][j] = 3.0;
            c[i][j] = 0.0;
        }
    }
    gettimeofday(&stop1, NULL);
    double t_init_ms = time_diff_sec(&start1, &stop1) * 1000.0;

    /* 2. Matrix multiplication hotspot (i-k-j order for stride-1 vectorization) */
    gettimeofday(&start2, NULL);
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double aik = a[i][k];
            for (int j = 0; j < N; ++j) {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    gettimeofday(&stop2, NULL);
    double t_gemm_sec = time_diff_sec(&start2, &stop2);
    double t_gemm_ms = t_gemm_sec * 1000.0;

    /* 3. Write up to 1000x1000 top-left submatrix to disk */
    FILE *f = fopen("mat-res.txt", "w");
    if (!f) {
        perror("fopen");
        free(a);
        free(b);
        free(c);
        return 1;
    }

    gettimeofday(&start3, NULL);
    fprintf(f, "%d\n\n", N);
    int out_lim = (N < 1000) ? N : 1000;
    for (int i = 0; i < out_lim; i++) {
        for (int j = 0; j < out_lim; j++) {
            fprintf(f, "%.0f ", c[i][j]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    gettimeofday(&stop3, NULL);
    double t_io_ms = time_diff_sec(&start3, &stop3) * 1000.0;

    gettimeofday(&stop, NULL);
    double t_total_ms = time_diff_sec(&start, &stop) * 1000.0;
    double gflops = (2.0 * (double)N * (double)N * (double)N) / (t_gemm_sec * 1e9);

    double expected = 6.0 * (double)N;
    int ok = fabs(c[0][0] - expected) < 1e-6 && fabs(c[N - 1][N - 1] - expected) < 1e-6;

    printf("=== Sequential FP64 Matrix Multiplication (N = %d) ===\n", N);
    printf("Time spent in 1st loop (init) : %0.3f ms\n", t_init_ms);
    printf("Time spent in 2nd loop (GEMM) : %0.3f ms (%.2f GFLOPS)\n", t_gemm_ms, gflops);
    printf("Time spent in 3rd loop (I/O)  : %0.3f ms\n", t_io_ms);
    printf("Time spent in total           : %0.3f ms (parallelizable: %.1f%%)\n",
           t_total_ms, (t_gemm_ms / t_total_ms) * 100.0);
    printf("Verification                  : %s (C[0][0] = %.1f, expected %.1f)\n",
           ok ? "PASSED" : "FAILED", c[0][0], expected);

    free(a);
    free(b);
    free(c);
    return ok ? 0 : 1;
}
