# Lab 16：毕业设计 —— 生产级 CuTe 多级流水线 HGEMM（正面对决 Lab 11！）

> **参考资料**：LeetCUDA 第 3.4 节（CuTe HGEMM 优化）· `@reed` *CuTe GEMM 完整工程解析*  
> **代码位置**：`labs/16_cute_hgemm/kernel.cu`  
> **终极对决**：本讲与 **Lab 11** 拥有完全相同的矩阵契约与 `4096 × 4096 × 4096` 基准测试。完成本讲后，请把你**手写 PTX 的 Lab 11** 与 **CuTe 写的 Lab 16** 放在同一台机器（RTX 5090D & DGX Spark GB10）上同台竞技！

---

## 一、第一性原理：把硬件流水线拉满的最后三块拼图

在 Lab 15 中，你已经跑通了单级（Single-Stage）的 `Swizzle SMEM + ldmatrix + TiledMMA`。但它离硬件峰值 TFLOP/s 还差最后三块工程拼图：

### 拼图 1：多级 `cp.async` 共享内存流水线（K_STAGE = 3）
把 `sA`、`sB` 扩展一个维度变成 `(BM, BK, Int<3>{})` 和 `(BN, BK, Int<3>{})`（动态共享内存 `extern __shared__` 配合 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`！）：

```
时间轴 --->
  Prologue:  发起 Stage 0 (k=0) 和 Stage 1 (k=1) 的 cp.async
  Main Loop:
    wait_group<1>()   // 确保 Stage 0 已就绪，同时 Stage 1 仍在后台搬运！
    用 ldmatrix + MMA 计算 Stage 0（此时硬件同时在后台把 Stage 2 搬进空闲槽位！）
    发起 Stage 2 (k=2) 的 cp.async -> commit_group()
    环形推进读写指针：smem_read = (smem_read + 1) % 3, smem_write = (smem_write + 1) % 3
```

### 拼图 2：寄存器级预取（Register Double Buffering）
在当前 `BK = 32` 的 SMEM 块里，需要跑 2 次 `k = 16` 的 `MMA`（`ik = 0` 和 `ik = 1`）。
如果给寄存器碎片 `tCrA` 和 `tCrB` 保留全部 `nk = 2` 个槽位：
- 在算 `ik = 0` 的 `cute::gemm` **之前**，就提前发射 `ik = 1` 的 `ldmatrix`；
- 这样 Tensor Core 在轰鸣计算 `ik = 0` 时，Shared Memory 的 `ldmatrix` 延迟被彻底隐藏！

### 拼图 3：共享内存重用的高效 Epilogue（R2S → S2G）+ Block Swizzle
主循环算完后，累加器 `tCrC` 散落在每个线程的寄存器里。如果直接 `cute::copy(tCrC, tCgC)` 写回 HBM：
- 每线程只写 2 个 `half`（4 字节，非 128-bit 写回，合并度较差）。
- **优雅的共享内存复用法**：主循环结束后，`sA` 和 `sB` 已经功成身退！直接把同一块共享内存复用成 `sC`（带 Swizzle 布局）：
  1. `R2S`：按 `TiledCopy` 把寄存器 `tCrC` 写进 `sC`；
  2. `__syncthreads()`；
  3. `S2G`：用 128-bit `UniversalCopy<uint128_t>` 以完美合并方式一口气刷回 Global Memory `gC`！
- 再加上 **Block Swizzle**（改变 `blockIdx.x / blockIdx.y` 到输出块 `(bx, by)` 的映射，让同时活跃的相邻 SM 共享同一批 `A` / `B` 行列块），让 **L2 Cache 命中率** 暴涨，彻底释放最后 10–15% 的 TFLOP/s！

---

## 二、问题规约与边界约定

- 与 Lab 11 完全一致：**TN 布局** FP16 矩阵乘 `C[M, N] = A[M, K] * B_col[N, K]`。
- 验证形状：`{128×128×64, 256×256×128, 256×128×256}`；
- 基准测试：`4096 × 4096 × 4096`（可与 `lab11_hgemm_tensor_core --bench` 直接对比 TFLOP/s 与代码行数！）。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/16_cute_hgemm/kernel.cu`：

1. **Level 1 (`multistage`)**：
   - 推荐配置：`BM = 128, BN = 128, BK = 32, K_STAGE = 3`，128 线程（4 Warp）；
   - 注意计算动态共享内存字节数 `shm_size = (cosize(sA_layout) + cosize(sB_layout)) * sizeof(half_t)`，并在 launch 前调用 `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size)`（当超过 48 KiB 时必须设置！）；
   - 实现 3-stage `cp.async` 预填充（Prologue）+ 主循环环形推进 + 尾部排空，先用直接 `cute::copy(tCrC, tCgC)` 跑通验证并测出首个高 TFLOP/s 基线！
2. **Level 2 (`epilogue_opt`)**：
   - 在 Level 1 基础上依次叠加（每次只改一个变量并 `--bench` 记录收益！）：
     1. 寄存器预取（在 `cute::gemm` 前提前 `ldmatrix` 下一拍 `ik_next`）；
     2. 复用共享内存的 `R2S → S2G` 128-bit 向量化 Epilogue；
     3. Block Swizzle（如每 `S = 4` 或 `8` 列一组按 Z 字形调度 CTA，用 `ncu` 观察 `lts__t_sector_hit_rate.pct` L2 命中率跃升！）。

---

## 四、构建、验证与巅峰对决

```bash
cmake --build --preset cuda-release --target lab16_cute_hgemm --parallel
./build/cuda-release/bin/lab16_cute_hgemm --verify
./build/cuda-release/bin/lab16_cute_hgemm --bench

# 同台竞技：对比你的手写 PTX（Lab 11）与 CuTe 工程版（Lab 16）！
./build/cuda-release/bin/lab11_hgemm_tensor_core --bench --impl mma_stages_swizzle
./build/cuda-release/bin/lab16_cute_hgemm --bench --impl epilogue_opt

# 用 ncu 查看最终 Tensor Core 利用率、L2 命中率与 Warp Stall 分布
ncu --set default ./build/cuda-release/bin/lab16_cute_hgemm --profile --impl epilogue_opt
```

---

## 五、毕业反思

走到这里，你已经完成了从最底层的 **Grid-Stride FMA**，到 **Global 合并访存 vs Shared Bank Conflict**、**Warp Shuffle**、**Online Softmax**、**FlashAttention-2**，再到 **PTX Tensor Core 汇编** 与 **CuTe 代数工程** 的完整攀登。

回答最后一个教授提问，写进你的学习总结：
1. 对比 Lab 11（手写 PTX）和 Lab 16（CuTe）的源码复杂度、可读性与实测 TFLOP/s，CuTe 的“零成本抽象（Zero-Cost Abstraction）”真的零成本吗？用 `cuobjdump -sass` 检查两者主循环的指令密度。
2. 在 **RTX 5090D（`sm_120`）** 与 **DGX Spark GB10（`sm_121`）** 上，Blackwell 架构还进一步引入了 **TMA（Tensor Memory Accelerator）** 与 **tcgen05 / UMMA** 新指令——有了这 16 讲的 CuTe Layout 与流水线功底，你可以无缝切入 CUTLASS 3.x / 4.x 的 Hopper & Blackwell 源码阅读！
