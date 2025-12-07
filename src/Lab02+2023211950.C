#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// 比较函数用于 qsort
static int compare_int(const void* a, const void* b) {
    return (*(int*)a - *(int*)b);
}

// PSRS (Parallel Sorting by Regular Sampling) 算法
void psrs_sort(int* data, int n, int p) {
    if (p <= 0 || n <= 0) return;
    
    // 计算每个处理器的数据块大小
    int block_size = (n + p - 1) / p;
    
    // 阶段1：均匀划分 - 将数据分配给各处理器
    int** local_data = (int**)malloc(p * sizeof(int*));
    int* local_sizes = (int*)malloc(p * sizeof(int));
    
    for (int i = 0; i < p; i++) {
        int start = i * block_size;
        int end = (i + 1) * block_size;
        if (end > n) end = n;
        local_sizes[i] = end - start;
        local_data[i] = (int*)malloc(local_sizes[i] * sizeof(int));
        memcpy(local_data[i], data + start, local_sizes[i] * sizeof(int));
    }
    
    // 阶段2：局部排序 - 每个处理器对自己的数据排序
    #pragma omp parallel num_threads(p)
    {
        int tid = omp_get_thread_num();
        if (tid < p && local_sizes[tid] > 0) {
            qsort(local_data[tid], local_sizes[tid], sizeof(int), compare_int);
        }
    }
    
    // 阶段3：选取样本 - 每个处理器选取 p 个均匀分布的样本
    int* samples = (int*)malloc(p * p * sizeof(int));
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) {
            if (local_sizes[i] > 0) {
                int idx = (j * local_sizes[i]) / p;
                if (idx >= local_sizes[i]) idx = local_sizes[i] - 1;
                samples[i * p + j] = local_data[i][idx];
            } else {
                samples[i * p + j] = 0;
            }
        }
    }
    
    // 阶段4：样本排序 - 对所有样本进行排序
    qsort(samples, p * p, sizeof(int), compare_int);
    
    // 阶段5：选择主元 - 从排序后的样本中选择 p-1 个主元
    int* pivots = (int*)malloc((p - 1) * sizeof(int));
    for (int i = 0; i < p - 1; i++) {
        pivots[i] = samples[(i + 1) * p];
    }
    
    // 阶段6：主元划分 - 根据主元将每个处理器的数据划分成 p 段
    int** partitions = (int**)malloc(p * p * sizeof(int*));
    int* partition_sizes = (int*)malloc(p * p * sizeof(int));
    
    for (int i = 0; i < p; i++) {
        int* local = local_data[i];
        int size = local_sizes[i];
        int prev = 0;
        
        for (int j = 0; j < p; j++) {
            int curr = size;
            if (j < p - 1) {
                // 找到第一个大于 pivots[j] 的位置
                for (int k = prev; k < size; k++) {
                    if (local[k] > pivots[j]) {
                        curr = k;
                        break;
                    }
                }
            }
            
            partition_sizes[i * p + j] = curr - prev;
            partitions[i * p + j] = (int*)malloc(partition_sizes[i * p + j] * sizeof(int));
            memcpy(partitions[i * p + j], local + prev, partition_sizes[i * p + j] * sizeof(int));
            prev = curr;
        }
    }
    
    // 阶段7：全局交换 - 每个处理器收集所有处理器发给它的数据段
    int** received = (int**)malloc(p * sizeof(int*));
    int* received_sizes = (int*)malloc(p * sizeof(int));
    
    for (int i = 0; i < p; i++) {
        int total = 0;
        for (int j = 0; j < p; j++) {
            total += partition_sizes[j * p + i];
        }
        received_sizes[i] = total;
        received[i] = (int*)malloc(total * sizeof(int));
        
        int offset = 0;
        for (int j = 0; j < p; j++) {
            memcpy(received[i] + offset, partitions[j * p + i], 
                   partition_sizes[j * p + i] * sizeof(int));
            offset += partition_sizes[j * p + i];
        }
    }
    
    // 阶段8：归并排序 - 每个处理器对收到的数据进行归并排序
    #pragma omp parallel num_threads(p)
    {
        int tid = omp_get_thread_num();
        if (tid < p && received_sizes[tid] > 0) {
            qsort(received[tid], received_sizes[tid], sizeof(int), compare_int);
        }
    }
    
    // 将结果复制回原数组
    int offset = 0;
    for (int i = 0; i < p; i++) {
        memcpy(data + offset, received[i], received_sizes[i] * sizeof(int));
        offset += received_sizes[i];
    }
    
    // 释放内存
    for (int i = 0; i < p; i++) {
        free(local_data[i]);
        free(received[i]);
        for (int j = 0; j < p; j++) {
            free(partitions[i * p + j]);
        }
    }
    free(local_data);
    free(local_sizes);
    free(samples);
    free(pivots);
    free(partitions);
    free(partition_sizes);
    free(received);
    free(received_sizes);
}

int main(int argc, char** argv) {
    int n = 30;  // 默认数组大小
    int p = 3;   // 默认处理器数量
    int verbose = 0;
    int baseline = 0;  // 是否运行串行基准测试
    
    // 解析命令行参数
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            p = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            verbose = 1;
        } else if (strcmp(argv[i], "--baseline") == 0) {
            baseline = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [-n SIZE] [-p PROCESSORS] [-v|--verbose] [--baseline]\n", argv[0]);
            printf("  -n SIZE         Array size (default: 30)\n");
            printf("  -p PROCESSORS   Number of processors (default: 3)\n");
            printf("  -v, --verbose   Print detailed steps\n");
            printf("  --baseline      Run serial sort for comparison\n");
            return 0;
        }
    }
    
    // 指定的测试数据
    int test_data[30] = {4, 55, 81, 73, 45, 18, 42, 93, 68, 78, 
                         71, 65, 28, 99, 10, 45, 31, 22, 27, 96, 
                         21, 33, 44, 86, 46, 11, 20, 11, 83, 32};
    
    int* data = (int*)malloc(n * sizeof(int));
    
    // 如果 n=30，使用指定数据；否则生成随机数据
    if (n == 30) {
        memcpy(data, test_data, 30 * sizeof(int));
    } else {
        srand(time(NULL));
        for (int i = 0; i < n; i++) {
            data[i] = rand() % 100;
        }
    }
    
    printf("PSRS 排序算法 (n=%d, p=%d)\n", n, p);
    
    // 只在小数据时打印原始数据
    if (n <= 100 && verbose) {
        printf("原始数据: ");
        for (int i = 0; i < n; i++) {
            printf("%d%s", data[i], i < n - 1 ? ", " : "\n");
        }
    }
    
    // 串行基准测试
    double serial_time = 0.0;
    if (baseline) {
        int* serial_data = (int*)malloc(n * sizeof(int));
        memcpy(serial_data, data, n * sizeof(int));
        
        printf("[串行基准] 开始排序...\n");
        double s_start = omp_get_wtime();
        qsort(serial_data, n, sizeof(int), compare_int);
        double s_end = omp_get_wtime();
        serial_time = s_end - s_start;
        
        printf("[串行基准] n=%d, 用时: %.6f 秒\n", n, serial_time);
        free(serial_data);
    }
    
    printf("[PSRS并行] 开始排序...\n");
    double start = omp_get_wtime();
    psrs_sort(data, n, p);
    double end = omp_get_wtime();
    double parallel_time = end - start;
    
    // 只在小数据时打印排序结果
    if (n <= 100 && verbose) {
        printf("排序结果: ");
        for (int i = 0; i < n; i++) {
            printf("%d%s", data[i], i < n - 1 ? ", " : "\n");
        }
    }
    
    // 验证排序正确性
    int correct = 1;
    for (int i = 1; i < n; i++) {
        if (data[i] < data[i-1]) {
            correct = 0;
            break;
        }
    }
    
    printf("[PSRS并行] n=%d, p=%d, 用时: %.6f 秒, 排序%s\n", 
           n, p, parallel_time, correct ? "正确" : "错误");
    
    // 如果运行了基准测试，计算加速比和并行效率
    if (baseline && serial_time > 0.0) {
        double speedup = serial_time / parallel_time;
        double efficiency = (speedup / p) * 100.0;
        printf("[性能对比] 串行: %.6f s, 并行: %.6f s, 加速比: %.2fx, 并行效率: %.1f%%\n",
               serial_time, parallel_time, speedup, efficiency);
    }
    
    free(data);
    return 0;
}
