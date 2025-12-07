#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

// Cannon 矩阵乘法算法
// 要求：矩阵维度 n 必须能被 sqrt(p) 整除，其中 p 是进程数
// 进程排列成 sqrt(p) × sqrt(p) 的网格

typedef struct {
    int n;           // 全局矩阵维度
    int grid_size;   // 进程网格大小 (sqrt(p))
    int block_size;  // 每个进程的块大小 (n / grid_size)
    int row;         // 当前进程在网格中的行
    int col;         // 当前进程在网格中的列
    int rank;        // 当前进程的秩
    int size;        // 总进程数
} CannonContext;

// 打印矩阵（用于调试小规模数据）
void print_matrix(const char* name, double* mat, int rows, int cols, int rank) {
    printf("[Rank %d] %s (%dx%d):\n", rank, name, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            printf("%.2f ", mat[i * cols + j]);
        }
        printf("\n");
    }
    printf("\n");
}

// 初始化上下文
int init_cannon_context(CannonContext* ctx, int n, int rank, int size) {
    ctx->n = n;
    ctx->size = size;
    ctx->rank = rank;
    
    // 计算进程网格大小
    ctx->grid_size = (int)sqrt((double)size);
    if (ctx->grid_size * ctx->grid_size != size) {
        if (rank == 0) {
            fprintf(stderr, "错误: 进程数 %d 必须是完全平方数\n", size);
        }
        return -1;
    }
    
    // 检查矩阵维度能否被网格大小整除
    if (n % ctx->grid_size != 0) {
        if (rank == 0) {
            fprintf(stderr, "错误: 矩阵维度 %d 必须能被网格大小 %d 整除\n", n, ctx->grid_size);
        }
        return -1;
    }
    
    ctx->block_size = n / ctx->grid_size;
    ctx->row = rank / ctx->grid_size;
    ctx->col = rank % ctx->grid_size;
    
    return 0;
}

// 局部矩阵乘法
void local_matmul(double* A, double* B, double* C, int block_size) {
    for (int i = 0; i < block_size; i++) {
        for (int k = 0; k < block_size; k++) {
            double aik = A[i * block_size + k];
            for (int j = 0; j < block_size; j++) {
                C[i * block_size + j] += aik * B[k * block_size + j];
            }
        }
    }
}

// Cannon 算法主函数
void cannon_matmul(double* A_local, double* B_local, double* C_local, CannonContext* ctx, MPI_Comm cart_comm) {
    int block_size = ctx->block_size;
    int grid_size = ctx->grid_size;
    int elements = block_size * block_size;
    
    // 临时缓冲区
    double* A_buf = (double*)malloc(elements * sizeof(double));
    double* B_buf = (double*)malloc(elements * sizeof(double));
    
    memcpy(A_buf, A_local, elements * sizeof(double));
    memcpy(B_buf, B_local, elements * sizeof(double));
    
    // 初始对齐
    // A: 第 i 行循环左移 i 步
    // B: 第 j 列循环上移 j 步
    
    int source, dest;
    MPI_Status status;
    
    // A 矩阵左移 row 步
    MPI_Cart_shift(cart_comm, 1, -ctx->row, &source, &dest);
    MPI_Sendrecv_replace(A_buf, elements, MPI_DOUBLE, dest, 0, source, 0, cart_comm, &status);
    
    // B 矩阵上移 col 步
    MPI_Cart_shift(cart_comm, 0, -ctx->col, &source, &dest);
    MPI_Sendrecv_replace(B_buf, elements, MPI_DOUBLE, dest, 0, source, 0, cart_comm, &status);
    
    // 主循环：grid_size 次迭代
    for (int step = 0; step < grid_size; step++) {
        // 局部矩阵乘法并累加到 C
        local_matmul(A_buf, B_buf, C_local, block_size);
        
        if (step < grid_size - 1) {
            // A 矩阵左移一步
            MPI_Cart_shift(cart_comm, 1, -1, &source, &dest);
            MPI_Sendrecv_replace(A_buf, elements, MPI_DOUBLE, dest, 0, source, 0, cart_comm, &status);
            
            // B 矩阵上移一步
            MPI_Cart_shift(cart_comm, 0, -1, &source, &dest);
            MPI_Sendrecv_replace(B_buf, elements, MPI_DOUBLE, dest, 0, source, 0, cart_comm, &status);
        }
    }
    
    free(A_buf);
    free(B_buf);
}

// 串行矩阵乘法（用于验证）
void serial_matmul(double* A, double* B, double* C, int n) {
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double aik = A[i * n + k];
            for (int j = 0; j < n; j++) {
                C[i * n + j] += aik * B[k * n + j];
            }
        }
    }
}

// 验证结果
int verify_result(double* C_serial, double* C_parallel, int n) {
    for (int i = 0; i < n * n; i++) {
        if (fabs(C_serial[i] - C_parallel[i]) > 1e-6) {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    int n = 4;  // 默认矩阵大小
    int verbose = 0;
    int verify = 0;
    
    // 解析命令行参数
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            verbose = 1;
        } else if (strcmp(argv[i], "--verify") == 0) {
            verify = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            if (rank == 0) {
                printf("Usage: mpirun -np P %s [-n SIZE] [-v|--verbose] [--verify]\n", argv[0]);
                printf("  -n SIZE         Matrix size (must be divisible by sqrt(P))\n");
                printf("  -v, --verbose   Print detailed information\n");
                printf("  --verify        Verify result with serial computation\n");
                printf("  P               Number of processes (must be perfect square)\n");
            }
            MPI_Finalize();
            return 0;
        }
    }
    
    // 初始化 Cannon 上下文
    CannonContext ctx;
    if (init_cannon_context(&ctx, n, rank, size) != 0) {
        MPI_Finalize();
        return 1;
    }
    
    if (rank == 0) {
        printf("Cannon 矩阵乘法算法\n");
        printf("矩阵维度: %d x %d\n", n, n);
        printf("进程网格: %d x %d\n", ctx.grid_size, ctx.grid_size);
        printf("块大小: %d x %d\n", ctx.block_size, ctx.block_size);
    }
    
    // 创建笛卡尔拓扑
    int dims[2] = {ctx.grid_size, ctx.grid_size};
    int periods[2] = {1, 1};  // 循环边界
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);
    
    // 分配内存
    double* A_global = NULL;
    double* B_global = NULL;
    double* C_global = NULL;
    double* C_serial = NULL;
    
    if (rank == 0) {
        A_global = (double*)malloc(n * n * sizeof(double));
        B_global = (double*)malloc(n * n * sizeof(double));
        C_global = (double*)calloc(n * n, sizeof(double));
        
        // 使用学号初始化矩阵（示例：2023211950）
        // 对于 4x4 矩阵，使用学号的前 16 位数字（循环填充）
        const char* student_id = "2023211950";
        int id_len = strlen(student_id);
        
        // 初始化 A 矩阵
        for (int i = 0; i < n * n; i++) {
            A_global[i] = (double)(student_id[i % id_len] - '0');
        }
        
        // B = A^T (转置)
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                B_global[i * n + j] = A_global[j * n + i];
            }
        }
        
        if (verbose) {
            printf("\n矩阵 A:\n");
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    printf("%.0f ", A_global[i * n + j]);
                }
                printf("\n");
            }
            
            printf("\n矩阵 B (A的转置):\n");
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    printf("%.0f ", B_global[i * n + j]);
                }
                printf("\n");
            }
        }
        
        // 串行验证计算
        if (verify) {
            C_serial = (double*)calloc(n * n, sizeof(double));
            double t_start = MPI_Wtime();
            serial_matmul(A_global, B_global, C_serial, n);
            double t_end = MPI_Wtime();
            printf("串行计算时间: %.6f 秒\n", t_end - t_start);
        }
    }
    
    // 分配局部矩阵
    int block_size = ctx.block_size;
    int elements = block_size * block_size;
    double* A_local = (double*)malloc(elements * sizeof(double));
    double* B_local = (double*)malloc(elements * sizeof(double));
    double* C_local = (double*)calloc(elements, sizeof(double));
    
    // 分发数据块
    if (rank == 0) {
        // 根进程发送数据
        for (int p = 0; p < size; p++) {
            int p_row = p / ctx.grid_size;
            int p_col = p % ctx.grid_size;
            
            // 提取对应的块
            double* A_block = (double*)malloc(elements * sizeof(double));
            double* B_block = (double*)malloc(elements * sizeof(double));
            
            for (int i = 0; i < block_size; i++) {
                for (int j = 0; j < block_size; j++) {
                    int global_i = p_row * block_size + i;
                    int global_j = p_col * block_size + j;
                    A_block[i * block_size + j] = A_global[global_i * n + global_j];
                    B_block[i * block_size + j] = B_global[global_i * n + global_j];
                }
            }
            
            if (p == 0) {
                memcpy(A_local, A_block, elements * sizeof(double));
                memcpy(B_local, B_block, elements * sizeof(double));
            } else {
                MPI_Send(A_block, elements, MPI_DOUBLE, p, 0, MPI_COMM_WORLD);
                MPI_Send(B_block, elements, MPI_DOUBLE, p, 1, MPI_COMM_WORLD);
            }
            
            free(A_block);
            free(B_block);
        }
    } else {
        MPI_Recv(A_local, elements, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(B_local, elements, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    
    // 执行 Cannon 算法
    cannon_matmul(A_local, B_local, C_local, &ctx, cart_comm);
    
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();
    
    // 收集结果
    if (rank == 0) {
        // 根进程接收数据
        for (int p = 0; p < size; p++) {
            int p_row = p / ctx.grid_size;
            int p_col = p % ctx.grid_size;
            
            double* C_block;
            if (p == 0) {
                C_block = C_local;
            } else {
                C_block = (double*)malloc(elements * sizeof(double));
                MPI_Recv(C_block, elements, MPI_DOUBLE, p, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            
            // 将块放入全局矩阵
            for (int i = 0; i < block_size; i++) {
                for (int j = 0; j < block_size; j++) {
                    int global_i = p_row * block_size + i;
                    int global_j = p_col * block_size + j;
                    C_global[global_i * n + global_j] = C_block[i * block_size + j];
                }
            }
            
            if (p != 0) free(C_block);
        }
        
        printf("\nCannon 并行计算时间: %.6f 秒\n", t_end - t_start);
        
        if (verbose) {
            printf("\n结果矩阵 C = A × B:\n");
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    printf("%.0f ", C_global[i * n + j]);
                }
                printf("\n");
            }
        }
        
        // 验证结果
        if (verify) {
            if (verify_result(C_serial, C_global, n)) {
                printf("✓ 结果验证正确\n");
            } else {
                printf("✗ 结果验证失败\n");
            }
            free(C_serial);
        }
        
        free(A_global);
        free(B_global);
        free(C_global);
    } else {
        MPI_Send(C_local, elements, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
    }
    
    free(A_local);
    free(B_local);
    free(C_local);
    
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
