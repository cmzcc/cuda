#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int size;
    int baseline;
} matmul_options;

static inline double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void fill_matrix(double* mat, int rows, int cols) {
    for (long i = 0; i < (long)rows * cols; ++i) {
        mat[i] = (double)((i % 100) - 50) / 50.0;
    }
}

static inline void zero_matrix(double* mat, size_t elements) {
    memset(mat, 0, elements * sizeof(double));
}

static inline void serial_matmul(const double* A, const double* B, double* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double aik = A[i * n + k];
            const double* brow = &B[k * n];
            double* crow = &C[i * n];
            for (int j = 0; j < n; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
}

static inline matmul_options parse_options(int argc, char** argv, int default_size) {
    matmul_options opts = { .size = default_size, .baseline = 0 };
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--size") == 0) && i + 1 < argc) {
            opts.size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--baseline") == 0) {
            opts.baseline = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [-n N|--size N] [--baseline]\n", argv[0]);
            exit(EXIT_SUCCESS);
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            exit(EXIT_FAILURE);
        }
    }
    if (opts.size <= 0) {
        fprintf(stderr, "Matrix size must be positive.\n");
        exit(EXIT_FAILURE);
    }
    return opts;
}

int main(int argc, char** argv) {
    const matmul_options opts = parse_options(argc, argv, 10240);
    const int n = opts.size;
    const size_t elements = (size_t)n * n;

    double* A = (double*)malloc(elements * sizeof(double));
    double* B = (double*)malloc(elements * sizeof(double));
    double* C = (double*)malloc(elements * sizeof(double));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed for %d x %d matrices\n", n, n);
        free(A); free(B); free(C);
        return EXIT_FAILURE;
    }

    fill_matrix(A, n, n);
    fill_matrix(B, n, n);
    zero_matrix(C, elements);

    double serial_time = 0.0;
    if (opts.baseline) {
        double* ref = (double*)calloc(elements, sizeof(double));
        if (!ref) {
            fprintf(stderr, "Allocation failed for baseline matrix\n");
            return EXIT_FAILURE;
        }
        double start = wall_time();
        serial_matmul(A, B, ref, n);
        serial_time = wall_time() - start;
        free(ref);
    }

    const double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double aik = A[i * n + k];
            const double* brow = &B[k * n];
            double* crow = &C[i * n];
            for (int j = 0; j < n; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
    const double t1 = omp_get_wtime();

    const double parallel_time = t1 - t0;
    const int threads = omp_get_max_threads();
    printf("[openmp] n=%d, threads=%d, time=%.3f s, GFLOP/s=%.2f", n, threads,
           parallel_time, 2.0 * n * n * n / parallel_time / 1e9);
    if (opts.baseline && serial_time > 0.0) {
        const double speedup = serial_time / parallel_time;
        const double efficiency = (speedup / threads) * 100.0;
        printf(", baseline=%.3f s, speedup=%.2f, efficiency=%.1f%%", serial_time,
               speedup, efficiency);
    }
    printf("\n");

    free(A);
    free(B);
    free(C);
    return EXIT_SUCCESS;
}
