CC=gcc
MPICC=mpicc
NVCC?=nvcc
CFLAGS=-O2 -std=c11 -Wall -Wextra -march=native
OMPFLAGS=-fopenmp

TARGETS=matmul_openmp matmul_mpi matmul_hybrid psrs_openmp cannon_mpi

.PHONY: all clean matrix cuda psrs cannon

all: $(TARGETS)

matrix: matmul_openmp matmul_mpi matmul_hybrid

psrs: psrs_openmp

cannon: cannon_mpi

matmul_openmp: src/matmul_openmp.c
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ src/matmul_openmp.c

matmul_mpi: src/matmul_mpi.c
	$(MPICC) $(CFLAGS) -o $@ src/matmul_mpi.c

matmul_hybrid: src/matmul_hybrid.c
	$(MPICC) $(CFLAGS) $(OMPFLAGS) -o $@ src/matmul_hybrid.c

psrs_openmp: src/psrs_openmp.c
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ src/psrs_openmp.c

cannon_mpi: src/cannon_mpi.c
	$(MPICC) $(CFLAGS) -o $@ src/cannon_mpi.c -lm

cuda:
	@if ! command -v $(NVCC) >/dev/null 2>&1; then \
		echo "nvcc not found in PATH"; exit 1; \
	fi
	$(NVCC) -O2 -o hello_cuda src/hello_cuda.cu

clean:
	rm -f $(TARGETS) hello_cuda psrs_openmp
