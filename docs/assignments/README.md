# KernelLab 课程大纲：从第一性原理到现代 CUDA / CuTe 算子工程

欢迎来到 **KernelLab**。这不是一份“面向 API 调参”的速成手册，而是一门**以硬件第一性原理为核心、以动手写 Kernel 为主线**的系统实验课。

本课程融合三份经典教材与一线工程资料：

1. ***Programming Massively Parallel Processors (PMPP, 5th Edition)*** —— 建立 GPU 执行模型、存储层级、并行原语的扎实根基。
2. ***LeetCUDA：CUDA Kernel 优化之路***（DefTruth）—— 以 LLM 真实核心算子为战场，掌握向量化、Warp Shuffle、Online Softmax、Tensor Core PTX 与 FlashAttention-2。
3. ***CuTe 知乎技术专栏合集***（`@reed`、`@竹熙佳处`、`@懒蚂蚁呀不嘿`、`@紫气东来` 等）—— 掌握现代 CUTLASS 3.x / CuTe 布局代数，用声明式数学抽象替代手工下标地狱。

---

## 一、你的开发与实验工作流

本仓库的 `framework/` 已经为你打包好了全部测试脚手架（CPU FP64 参考解、边界/哨兵检验、CUDA Event 计时、带宽/算力统计、`--profile` 剖析入口）。**每一讲你只需专注于写 `labs/XX_xxx/kernel.cu` 这一个文件。**

在本地写完代码后，通过 `sync.sh` 同步到 Linux GPU 服务器（RTX 5090D 或 DGX Spark GB10），执行三板斧：

```bash
# 1. 配置与编译（首次运行；也可用 cuda-sm120 对应 5090D，cuda-sm121 对应 Spark GB10）
cmake --preset cuda-release
cmake --build --preset cuda-release --parallel

# 2. 正确性检验（通过自动打印 max_abs / max_rel 误差，未完成关卡显示 [TODO]）
./build/cuda-release/bin/lab03_transpose_bank_conflict --verify

# 3. 性能横向对比（自动输出各关卡延迟、有效带宽 GB/s、算力与加速比）
./build/cuda-release/bin/lab03_transpose_bank_conflict --bench

# 4. 单一实现干净剖析（配合 ncu / nsys）
ncu --set full ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem_pad
```

> **关于硬件对照实验**：你手上有两台极具教学对比价值的机器——**RTX 5090D（`sm_120`，高显存带宽离散 GPU）** 与 **DGX Spark GB10（`sm_121`，统一内存架构）**。建议在关键实验（Lab 01、03、09、10、11）中把同一份代码在两台机器上各跑一次，你会亲眼看到 **Roofline 拐点（Ridge Point）** 如何因硬件带宽/算力比不同而移动。

---

## 二、三阶段 16 讲完整课程地图

### 第一阶段：PMPP 筑基篇 —— 硬件直觉与经典并行原语（Labs 01–06）

这一阶段目标只有一个：**把 GPU 的物理结构刻进肌肉记忆**——理解 Warp、SIMT、Global Memory 合并访问、Shared Memory Bank Conflict、原子竞争与并行归约/前缀和。

| Lab | 题目 | 核心硬件概念 | 参考章节 | 代码入口 |
| :--- | :--- | :--- | :--- | :--- |
| **01** | [GPU 执行模型、Roofline 与 FMA](01_roofline_fma.md) | SM/Warp/Grid-Stride、H2D/D2H/D2D 带宽、Roofline 模型 | PMPP Ch.1–4；LeetCUDA Ch.1 | `labs/01_roofline_fma/kernel.cu` |
| **02** | [Elementwise 与 `float4` 向量化](02_elementwise_vec4.md) | 合并访存、`LDG.E.128` 128-bit 事务、尾部对齐处理 | PMPP Ch.3；LeetCUDA Ch.1.2 | `labs/02_elementwise_vec4/kernel.cu` |
| **03** | [矩阵转置：合并访存 vs Bank Conflict](03_transpose_bank_conflict.md) | 32B Sector 合并访存 vs 32 Bank × 4B、Shared Memory Padding | PMPP Ch.5–6；LeetCUDA Ch.1.6 | `labs/03_transpose_bank_conflict/kernel.cu` |
| **04** | [并行归约、Warp Shuffle 与 Dot Product](04_reduction_warp_shuffle.md) | 树形归约、分支发散、`__shfl_xor_sync` 两级归约 | PMPP Ch.10；LeetCUDA Ch.1.4 | `labs/04_reduction_warp_shuffle/kernel.cu` |
| **05** | [原子直方图与共享内存私有化](05_histogram_atomic.md) | Atomic 串行化瓶颈、Shared Memory Privatization、热点分布 | PMPP Ch.9；LeetCUDA Ch.1.3 | `labs/05_histogram_atomic/kernel.cu` |
| **06** | [并行前缀和（Scan）](06_scan_prefix_sum.md) | Kogge-Stone vs Blelloch 工作效率、多 Block 层次扫描 | PMPP Ch.11 | `labs/06_scan_prefix_sum/kernel.cu` |

### 第二阶段：LeetCUDA 算子实战篇 —— LLM 核心算子与 Tensor Core（Labs 07–12）

这一阶段直接切入现代大模型推理最核心的算子，逐步从带宽受限（Memory-bound）走向算力受限（Compute-bound），最终手写 Tensor Core 汇编级 HGEMM 与 FlashAttention-2。

| Lab | 题目 | 核心优化技术 | 参考章节 | 代码入口 |
| :--- | :--- | :--- | :--- | :--- |
| **07** | [Safe Softmax 与 Online Softmax](07_softmax_online.md) | 数值溢出防护、`(m, d)` 单遍融合归约、Warp 融合 | LeetCUDA Ch.1.5 | `labs/07_softmax_online/kernel.cu` |
| **08** | [RMSNorm 与 LayerNorm](08_rmsnorm_layernorm.md) | 算子融合（减少 HBM 读写）、`rsqrtf`、`float4` 向量化 | LeetCUDA Ch.1.7 | `labs/08_rmsnorm_layernorm/kernel.cu` |
| **09** | [SGEMV 与 Warp 级归约](09_sgemv_warp_reduce.md) | LLM Decode 带宽瓶颈、Warp/行映射、多行共享 Warp | LeetCUDA Ch.1.9 | `labs/09_sgemv_warp_reduce/kernel.cu` |
| **10** | [SGEMM 渐进优化](10_sgemm_tiling.md) | Block Tile → Thread Tile（8×8）→ `float4` → 双缓冲 | PMPP Ch.5；LeetCUDA Ch.2 | `labs/10_sgemm_tiling/kernel.cu` |
| **11** | [HGEMM 与 Tensor Core 极致优化](11_hgemm_tensor_core.md) | WMMA → `mma.sync.m16n8k16` + `ldmatrix` → `cp.async` 多级流水 + XOR Swizzle | LeetCUDA Ch.3 | `labs/11_hgemm_tensor_core/kernel.cu` |
| **12** | [FlashAttention-2 算子实现](12_flash_attention.md) | IO-Aware 分块、消除 $O(N^2)$ 显存读写、Split-Q 在线重缩放 | LeetCUDA Ch.4 | `labs/12_flash_attention/kernel.cu` |

### 第三阶段：CuTe 布局代数与现代 Kernel 工程（Labs 13–16）

完成 Lab 11 后，你一定深刻体会过手写 `mma.sync` / `ldmatrix` / Swizzle 下标有多容易算错。CuTe 用一套极其优雅的**张量布局代数**把这些复杂的下标变换全部变成编译期类型运算。

> **启用方式**：第三阶段依赖开源头文件库 NVIDIA CUTLASS（纯头文件，无需单独编译）。在服务器上执行一次即可自动启用 Labs 13–16：
> ```bash
> git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass
> cmake --preset cuda-release
> ```

| Lab | 题目 | 核心抽象 | 参考资料 | 代码入口 |
| :--- | :--- | :--- | :--- | :--- |
| **13** | [CuTe Layout 代数与 Swizzle（纯 Host 可测）](13_cute_layout_algebra.md) | `Shape:Stride`、`composition`、`zipped_divide`、`Swizzle<B,M,S>` | `@reed` / `@竹熙佳处` Layout 篇 | `labs/13_cute_layout_algebra/exercises.cpp` |
| **14** | [CuTe Tensor、切片与 `TiledCopy`](14_cute_tiled_copy.md) | `make_tensor`、`local_tile`、`make_tiled_copy`、`cp.async` | `@reed` / `@懒蚂蚁呀不嘿` Copy 篇 | `labs/14_cute_tiled_copy/kernel.cu` |
| **15** | [CuTe Swizzle SMEM、`ldmatrix` 与 `TiledMMA`](15_cute_swizzle_mma.md) | `Swizzle` 布局、`SM75_U32x4_LDSM_N`、`TiledMMA`、`retile` | `@reed` / `@紫气东来` MMA 篇 | `labs/15_cute_swizzle_mma/kernel.cu` |
| **16** | [毕业设计：CuTe 多级流水线 HGEMM](16_cute_hgemm.md) | 多级流水、寄存器双缓冲、R2S/S2G Epilogue，与 Lab 11 正面对决 | LeetCUDA Ch.3.4；`@reed` GEMM 篇 | `labs/16_cute_hgemm/kernel.cu` |

---

## 三、配套工具文档

- [性能剖析实战指南（`compute-sanitizer` / `nsys` / `ncu`）](PROFILING_GUIDE.md) —— 遇到性能不达预期或越界崩溃时随时查阅。
- **学习笔记（可选）**：每做完一讲，建议在 `reports/` 下用 10 行记录你的实测带宽/TFLOP/s 和最关键的一个认知收获，无需写冗长模板。
