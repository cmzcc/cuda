# OpenMP + MPI + (可选 CUDA) 并行环境搭建与矩阵乘示例

该仓库提供：
1. OpenMP / MPI / MPI+OpenMP 混合的矩阵乘实现（用于性能评估与加速比计算）。
2. OpenMP 并行 PSRS 排序算法实现。
3. 可选 CUDA HelloWorld（加分项）。

## 文件结构
- `src/matmul_common.h`：矩阵初始化、串行基准、命令行解析等公共逻辑。
- `src/matmul_openmp.c`：OpenMP 版本，支持 `--baseline` 自动输出加速比与效率。
- `src/matmul_mpi.c`：MPI 版本，支持 `--baseline`。
- `src/matmul_hybrid.c`：MPI+OpenMP 混合版本，支持 `--baseline`。
- `src/psrs_openmp.c`：OpenMP 实现的 PSRS (Parallel Sorting by Regular Sampling) 排序算法。
- `PSRS_Manual_Simulation.md`：PSRS 算法手工模拟过程（n=30, p=3）。
- `src/hello_cuda.cu`：CUDA HelloWorld（可选）。
- `.vscode/tasks.json`：VSCode `Ctrl+Shift+B` 调用 `make`。

## 环境检查与依赖
```bash
gcc --version
g++ --version
mpirun --version || mpicc --version
nproc
lscpu | egrep 'CPU\(s\)|Thread\(s\)|Core\(s\) per socket|Socket\(s\)'
```
若缺少依赖（需 sudo）：
```bash
sudo apt update
sudo apt install -y build-essential openmpi-bin libopenmpi-dev
# CUDA: 参照 NVIDIA 官方指引安装 toolkit，确保 nvcc 在 PATH
```

## 构建与运行

### 矩阵乘法程序
```bash
cd /home/mingzhe/cuimingzhe_intern/cuda
make                       # 构建 OpenMP / MPI / 混合矩阵乘程序

# OpenMP（--baseline 会先跑串行版本，输出 baseline/speedup/efficiency）
OMP_NUM_THREADS=8 ./matmul_openmp -n 10240 --baseline

# MPI
mpirun -np 4 ./matmul_mpi -n 10240 --baseline

# MPI+OpenMP 混合
OMP_NUM_THREADS=4 mpirun -np 4 ./matmul_hybrid -n 10240 --baseline

# 可选 CUDA（若安装了 nvcc）
make cuda && ./hello_cuda
```
> 报告要求矩阵维度不小于 `10^4`。程序默认使用 `n=10240`（略大于 10000），可根据机器内存调整。

### PSRS 排序算法
```bash
# 构建 PSRS 程序
make psrs_openmp
# 或直接
gcc -O2 -std=c11 -fopenmp -o psrs_openmp src/psrs_openmp.c

# 运行（默认使用指定的 30 个数据，3 个处理器）
./psrs_openmp

# 大规模性能测试（10^8 规模，8 处理器，含串行基准对比）
OMP_NUM_THREADS=8 ./psrs_openmp -n 100000000 -p 8 --baseline

# 10^9 规模测试（16 处理器，需等待较长时间）
OMP_NUM_THREADS=16 ./psrs_openmp -n 1000000000 -p 16 --baseline

# 自定义参数
./psrs_openmp -n 1000 -p 8 --baseline    # 1000 个随机数，8 个处理器
OMP_NUM_THREADS=4 ./psrs_openmp -n 5000 -p 4 -v  # 详细输出模式

# 查看帮助
./psrs_openmp -h
```

**PSRS 手工模拟**：详见 `PSRS_Manual_Simulation.md`，包含完整的 8 个阶段计算过程、工作流程图和关键代码分析。

**性能示例**（n=10^8, p=8）：
- 串行时间：~7.03 秒
- 并行时间：~1.48 秒
- 加速比：~4.74x
- 并行效率：~59.2%

**源码哈希**：`sha256sum src/psrs_openmp.c`
```
95ba0f42accf07000af2c736f216c2430de5711102eefe0f38dae2364f5e9fd9
```

## 并行算法工作流程与关键代码分析

### 1. OpenMP 并行矩阵乘

**工作流程图：**
```
┌─────────────────────────────────────────────────────────┐
│  主线程初始化矩阵 A, B, C (n×n)                          │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
         ┌─────────────────────────────┐
         │  #pragma omp parallel for   │  ← 行级并行
         └─────────────┬───────────────┘
                       │
         ┌─────────────┴────────────────┐
         │   线程分配（按行划分）         │
         └─────────────┬────────────────┘
                       │
    ┌──────────────────┼──────────────────┐
    ▼                  ▼                  ▼
┌────────┐        ┌────────┐         ┌────────┐
│线程 0  │        │线程 1  │   ...   │线程 N-1│
│处理    │        │处理    │         │处理    │
│行 0~k  │        │行 k~2k │         │行 m~n  │
└───┬────┘        └───┬────┘         └───┬────┘
    │                 │                  │
    │   每个线程执行：for i in [my_rows]  │
    │     for k = 0 to n-1:              │
    │       for j = 0 to n-1:            │
    │         C[i][j] += A[i][k]*B[k][j] │
    │                 │                  │
    └─────────────────┼──────────────────┘
                      ▼
              ┌───────────────┐
              │  隐式同步屏障  │
              └───────┬───────┘
                      ▼
              ┌───────────────┐
              │  结果矩阵 C    │
              └───────────────┘
```

**关键代码分析（`src/matmul_openmp.c`）：**
```c
// 1. 行级并行化：OpenMP 自动将外层 i 循环分配给多个线程
#pragma omp parallel for schedule(static)
for (int i = 0; i < n; ++i) {
    // 每个线程处理若干行，彼此独立无竞争
    for (int k = 0; k < n; ++k) {
        double aik = A[i * n + k];
        const double* brow = &B[k * n];  // B 矩阵被所有线程共享读取
        double* crow = &C[i * n];        // 每个线程写自己负责的行
        for (int j = 0; j < n; ++j) {
            crow[j] += aik * brow[j];    // ikj 顺序提升缓存局部性
        }
    }
}
// 2. schedule(static)：静态划分，减少调度开销
// 3. 无需显式同步：循环结束时隐式屏障确保所有线程完成
```

**优点**：共享内存，通信开销低；实现简单。  
**瓶颈**：受限于单机核数；内存带宽成为瓶颈。

---

### 2. MPI 并行矩阵乘

**工作流程图：**
```
         ┌────────────────────────────────┐
         │  Rank 0: 初始化完整 A, B 矩阵   │
         └──────────┬─────────────────────┘
                    │
       ┌────────────┼────────────┐
       │            │            │
       ▼            ▼            ▼
   ┌───────┐   ┌───────┐   ┌───────┐
   │ Rank 0│   │ Rank 1│   │ Rank 2│  ... (world_size 个进程)
   └───┬───┘   └───┬───┘   └───┬───┘
       │           │           │
       ├─ MPI_Scatterv ────────┤  ← 分发 A 的行块
       │   (A_local)           │
       │           │           │
       ├─ MPI_Bcast ──────────┤  ← 广播完整 B 矩阵
       │   (B 在每个进程)      │
       │           │           │
       ▼           ▼           ▼
   ┌──────────────────────────────┐
   │ 各进程独立计算局部矩阵乘：    │
   │ C_local = A_local × B        │
   │ (串行或可内部加 OpenMP)       │
   └──────────┬───────────────────┘
              │
       ┌──────┴─────────────┐
       │                    │
       ▼                    ▼
   ┌───────┐           ┌───────┐
   │ Rank 0│           │ Rank i│
   │C_local│           │C_local│
   └───┬───┘           └───┬───┘
       │                   │
       └─ MPI_Gatherv ─────┤  ← 收集结果到 Rank 0
                 │
                 ▼
         ┌───────────────┐
         │ Rank 0: C 完整 │
         └───────────────┘
```

**关键代码分析（`src/matmul_mpi.c`）：**
```c
// 1. 行块划分：根据进程数将 n 行分配给各进程
static void compute_blocks(int n, int world_size, int* rows, int* counts, int* displs) {
    int base = n / world_size;
    int extra = n % world_size;  // 不均匀部分分给前 extra 个进程
    int offset = 0;
    for (int r = 0; r < world_size; ++r) {
        rows[r] = base + (r < extra ? 1 : 0);  // 每个进程的行数
        counts[r] = rows[r] * n;               // 元素总数
        displs[r] = offset;                    // 起始偏移
        offset += counts[r];
    }
}

// 2. 分发 A 矩阵的行块给各进程（变长分发）
MPI_Scatterv(A_root,          // 根进程的完整 A
             counts, displs,  // 每个进程接收的数量和起始位置
             MPI_DOUBLE, 
             A_local,         // 本进程的局部 A
             counts[world_rank], MPI_DOUBLE, 
             0, MPI_COMM_WORLD);

// 3. 广播 B 矩阵给所有进程（每个进程都需要完整的 B）
MPI_Bcast(B, elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

// 4. 各进程独立计算局部矩阵乘（和串行代码相同）
for (int i = 0; i < local_rows; ++i) {
    for (int k = 0; k < n; ++k) {
        double aik = A_local[i * n + k];
        // ... 与串行版本相同的内层循环
    }
}

// 5. 收集结果到根进程
MPI_Gatherv(C_local,          // 本进程计算的结果
            counts[world_rank], MPI_DOUBLE,
            C_root,           // 根进程的完整 C
            counts, displs, MPI_DOUBLE, 
            0, MPI_COMM_WORLD);
```

**优点**：可扩展到多节点；进程间独立性强。  
**瓶颈**：通信开销（Bcast B 矩阵占用大量带宽）；每个进程需存储完整 B。

---

### 3. MPI+OpenMP 混合并行

**工作流程图：**
```
     ┌──────────────────────────────────────┐
     │  Rank 0 初始化 A, B（与 MPI 版相同）  │
     └────────────┬─────────────────────────┘
                  │
    ┌─────────────┼─────────────┐
    │             │             │
    ▼             ▼             ▼
┌────────┐    ┌────────┐    ┌────────┐
│ Rank 0 │    │ Rank 1 │    │ Rank 2 │  (MPI 进程)
└───┬────┘    └───┬────┘    └───┬────┘
    │             │             │
    ├─ MPI_Scatterv ────────────┤  ← 分发 A 行块
    │   (A_local)                │
    ├─ MPI_Bcast ───────────────┤  ← 广播 B
    │             │             │
    │     在每个 MPI 进程内：      │
    │   ┌───────────────────┐   │
    │   │ #pragma omp       │   │  ← 进程内 OpenMP 并行
    │   │ parallel for      │   │
    │   └────┬──────────────┘   │
    │        │                  │
    │   ┌────┴─────┬─────┐      │
    │   ▼          ▼     ▼      │
    │ Thread0  Thread1 ... Threadm  ← 每个进程内的线程
    │   │          │       │    │
    │   └── 共同计算 ──────┘    │
    │     C_local = A_local × B │
    │             │             │
    └─ MPI_Gatherv ─────────────┤  ← 收集结果
                  │
                  ▼
          ┌──────────────┐
          │ Rank 0: C    │
          └──────────────┘

┌──────────────────────────────────────────────────┐
│  资源分层：                                       │
│  • 第一层：MPI 跨节点/跨进程（粗粒度行块划分）    │
│  • 第二层：OpenMP 进程内多线程（细粒度行并行）   │
│  总并行度 = MPI_ranks × OMP_threads             │
└──────────────────────────────────────────────────┘
```

**关键代码分析（`src/matmul_hybrid.c`）：**
```c
// 混合版本 = MPI 版本 + OpenMP 指令

// 1. MPI 部分（与纯 MPI 版本相同）
MPI_Scatterv(...);  // 分发 A 行块
MPI_Bcast(...);     // 广播 B

// 2. 在每个 MPI 进程内，使用 OpenMP 加速局部计算
#pragma omp parallel for schedule(static)
for (int i = 0; i < local_rows; ++i) {  // local_rows 由 MPI 划分决定
    // OpenMP 线程进一步划分当前进程负责的行
    for (int k = 0; k < n; ++k) {
        double aik = A_local[i * n + k];
        const double* brow = &B[k * n];
        double* crow = &C_local[i * n];
        for (int j = 0; j < n; ++j) {
            crow[j] += aik * brow[j];
        }
    }
}
// 每个 MPI 进程内的多个线程协作完成 A_local × B

// 3. 收集结果（与 MPI 版相同）
MPI_Gatherv(...);

// 4. 效率计算考虑总工作者数
const int workers = threads * world_size;  // 总并行度
double efficiency = (speedup / workers) * 100.0;
```

**优点**：两级并行，充分利用多节点+多核；适合大规模集群。  
**瓶颈**：需要平衡 MPI 进程数与 OpenMP 线程数；过多 MPI 进程会增加通信开销，过多线程会受内存带宽限制。

---

## 性能指标采集
- 每个程序在 `--baseline` 下都会先内部执行一次串行版本，并打印 `baseline / speedup / efficiency`。
- 可通过 `OMP_NUM_THREADS`、`mpirun -np`、`taskset` 控制并行度，填充报告中的对比表格或折线图。

## 哈希值校验
提交前记录源码 SHA256，确保报告截图与提交文件一致：
```bash
sha256sum src/matmul_openmp.c
sha256sum src/matmul_mpi.c
sha256sum src/matmul_hybrid.c
```

## 报告建议内容
1. 环境配置过程与 `gcc/g++/mpirun/nvcc` 版本截图。
2. CPU 物理核心 / 逻辑处理器数截图（`nproc`、`lscpu`）。
3. OpenMP / MPI / 混合矩阵乘在 `n>=10000` 时的运行截图（包含时间、speedup、efficiency）。
4. 串行与并行时间、加速比、并行效率的表格或折线图。
5. OpenMP / MPI / 混合算法的流程示意图（可用 draw.io/PPT 绘制，描述线程/进程划分、数据分发与回收）。
6. 关键代码段分析：`#pragma omp parallel for`、`MPI_Scatterv/MPI_Gatherv`、混合版本的通信+线程协作方式。
7. `sha256sum` 输出截图。

## 注意事项
- `n=10000` 时单个矩阵约占 0.8GB（double），单机运行请确保足够内存；MPI 版本会在每个进程保留一份 `B` 矩阵。
- MPI 版本通过 `MPI_Scatterv` 分发行块、`MPI_Gatherv` 汇总结果；如需进一步优化，可扩展为块循环或 Cannon 算法。
- 流程图可参考上述数据划分方式，突出线程/进程与通信步骤即可满足“工作流程”要求。
- CUDA 示例为加分项，如未安装 `nvcc` 可跳过，不影响主任务得分。
