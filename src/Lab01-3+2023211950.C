#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <mpi.h>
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

static void compute_blocks(int n, int world_size, int* rows, int* counts, int* displs) {
    int base = n / world_size;
    int extra = n % world_size;
    int offset = 0;
    for (int r = 0; r < world_size; ++r) {
        rows[r] = base + (r < extra ? 1 : 0);
        counts[r] = rows[r] * n;
        displs[r] = offset;
        offset += counts[r];
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    matmul_options opts = { .size = 10240, .baseline = 0 };
    if (world_rank == 0) {
        opts = parse_options(argc, argv, 10240);
    }
    MPI_Bcast(&opts, sizeof(matmul_options), MPI_BYTE, 0, MPI_COMM_WORLD);
    const int n = opts.size;
    const size_t elements = (size_t)n * n;

    double* B = (double*)malloc(elements * sizeof(double));
    double* A_root = NULL;
    double* C_root = NULL;
    double serial_time = 0.0;

    int* rows = (int*)malloc(world_size * sizeof(int));
    int* counts = (int*)malloc(world_size * sizeof(int));
    int* displs = (int*)malloc(world_size * sizeof(int));
    if (!B || !rows || !counts || !displs) {
        fprintf(stderr, "Rank %d failed to allocate global buffers\n", world_rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    compute_blocks(n, world_size, rows, counts, displs);

    if (world_rank == 0) {
        A_root = (double*)malloc(elements * sizeof(double));
        C_root = (double*)calloc(elements, sizeof(double));
        if (!A_root || !C_root) {
            fprintf(stderr, "Root failed to allocate global matrices\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        fill_matrix(A_root, n, n);
        fill_matrix(B, n, n);
        if (opts.baseline) {
            double* ref = (double*)calloc(elements, sizeof(double));
            double start = wall_time();
            serial_matmul(A_root, B, ref, n);
            serial_time = wall_time() - start;
            printf("[serial-baseline] n=%d, time=%.3f s\n", n, serial_time);
            free(ref);
        }
    }

    MPI_Bcast(B, elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const int local_rows = rows[world_rank];
    double* A_local = (double*)malloc((size_t)local_rows * n * sizeof(double));
    double* C_local = (double*)calloc((size_t)local_rows * n, sizeof(double));
    if (!A_local || !C_local) {
        fprintf(stderr, "Rank %d failed to allocate local matrices\n", world_rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    MPI_Scatterv(A_root, counts, displs, MPI_DOUBLE, A_local,
                 counts[world_rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < n; ++k) {
            double aik = A_local[i * n + k];
            const double* brow = &B[k * n];
            double* crow = &C_local[i * n];
            for (int j = 0; j < n; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
    const double t1 = MPI_Wtime();

    MPI_Gatherv(C_local, counts[world_rank], MPI_DOUBLE,
                C_root, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (world_rank == 0) {
        const double parallel_time = t1 - t0;
        const int threads = omp_get_max_threads();
        const int workers = threads * world_size;
        printf("[hybrid] n=%d, ranks=%d, threads/rank=%d, time=%.3f s",
               n, world_size, threads, parallel_time);
        if (opts.baseline && serial_time > 0.0) {
            double speedup = serial_time / parallel_time;
            double efficiency = (speedup / workers) * 100.0;
            printf(", baseline=%.3f s, speedup=%.2f, efficiency=%.1f%%",
                   serial_time, speedup, efficiency);
        }
        printf("\n");
    }

    free(A_root);
    free(C_root);
    free(B);
    free(A_local);
    free(C_local);
    free(rows);
    free(counts);
    free(displs);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
