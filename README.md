# 并行计算实验合集（Parallel Computing Labs）

天津大学《并行计算》课程实验，使用 POSIX 线程（pthread）手写多线程并行，理解线程创建/汇合、任务划分、负载均衡与假共享。

## Exp 1 · 正弦泰勒级数的多线程并行（`exp01/`）

用 pthread 并行计算 sin(x) 的泰勒级数：

- 按线程数对级数项做跨步（cyclic）划分，每个线程独立累加后合并
- 含 PBS 集群作业脚本（`cal_sin.pbs`）

## Exp 2-3 · 稀疏线性系统的并行共轭梯度法（`exp02/`、`exp03/`）

在 CSR 稀疏矩阵上手写并行 CG 求解器，核心算子全部多线程化：

- **并行 SpMV**：按行划分计算 \(Ap=A p\)
- **并行点积**：线程局部累加再全局归并，局部变量对齐避免假共享
- **并行向量更新**：\(x/r\) 与搜索方向 \(p\) 的更新
- 完整 CG 迭代（残差、步长 \(\alpha\)、\(\beta\)、收敛判定）与计时

## 编译运行

```bash
g++ -O2 -pthread exp02/sparse.cpp -o sparse
./sparse matrix.txt vector.txt <thread_num>
```

在 Linux/PBS 环境运行，依赖 pthread 与 g++。
