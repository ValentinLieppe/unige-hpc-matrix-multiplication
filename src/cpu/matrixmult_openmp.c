/*
 * OpenMP Multicore Double-Precision Matrix Multiplication (FP64 GEMM)
 *
 * Cleaned & parameterized version of `matrixmultopenmp.c` (Appendix C of the
 * UniGe HPC Project Report — Valentin Lieppe).
 *
 * Parallelizes row blocks across CPU threads using static scheduling while
 * preserving inner-loop (k -> j) stride-1 SIMD auto-vectorization.
 *
 * Compile:
 *   icc -O3 -xHost -qopenmp -DN=8192 src/cpu/matrixmult_openmp.c -o bin/matrixmult_openmp
 *   gcc -O3 -march=native -fopenmp -DN=8192 src/cpu/matrixmult_openmp.c -o bin/matrixmult_openmp
 *
 * Run with specific thread count:
 *   OMP_NUM_THREADS=24 ./bin/matrixmult_openmp
 */

#ifndef N
#define N 2048
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
static double wall_time_sec(void) { return omp_get_wtime(); }
static int max_threads(void) { return omp_get_max_threads(); }
#else
#include <sys/time.h>
static double wall_time_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + 1e-6 * (double)tv.tv_usec;
}
static int max_threads(void) { return 1; }
#endif

int main(void) {
    int i, j, k;
    double time_start = wall_time_sec();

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

    #pragma omp parallel for private(i, j) schedule(static) shared(a, b, c)
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            a[i][j] = 2.0;
            b[i][j] = 3.0;
            c[i][j] = 0.0;
        }
    }

    double gemm_start = wall_time_sec();
    #pragma omp parallel for private(i, j, k) schedule(static) shared(a, b, c)
    for (i = 0; i < N; ++i) {
        for (k = 0; k < N; ++k) {
            for (j = 0; j < N; ++j) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    double gemm_sec = wall_time_sec() - gemm_start;

    FILE *f = fopen("mat-res.txt", "w");
    if (!f) {
        perror("fopen");
        free(a);
        free(b);
        free(c);
        return 1;
    }

    fprintf(f, "%d\n\n", N);
    int out_lim = (N < 1000) ? N : 1000;
    for (int r = 0; r < out_lim; r++) {
        for (int col = 0; col < out_lim; col++) {
            fprintf(f, "%.0f ", c[r][col]);
        }
        fprintf(f, "\n");
    }
    fclose(f);

    double total_sec = wall_time_sec() - time_start;
    double gflops = (2.0 * (double)N * (double)N * (double)N) / (gemm_sec * 1e9);
    double expected = 6.0 * (double)N;
    int ok = fabs(c[0][0] - expected) < 1e-6 && fabs(c[N - 1][N - 1] - expected) < 1e-6;

    printf("=== OpenMP FP64 Matrix Multiplication (N = %d, Threads = %d) ===\n", N, max_threads());
    printf("GEMM kernel time (s)  = %.4f (%.2f GFLOPS)\n", gemm_sec, gflops);
    printf("Elapsed time (s)      = %.4f\n", total_sec);
    printf("Verification          = %s (C[0][0] = %.1f)\n", ok ? "PASSED" : "FAILED", c[0][0]);

    free(a);
    free(b);
    free(c);
    return ok ? 0 : 1;
}
