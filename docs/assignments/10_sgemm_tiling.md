# Lab 10：SGEMM 渐进优化（从 1% 到逼近 FP32 算力天花板）

> **参考教材**：PMPP 5th Ed. 第 5 章（Tiled Matrix Multiplication）· LeetCUDA 第 2 章（SGEMM 优化）  
> **代码位置**：`labs/10_sgemm_tiling/kernel.cu`  
> **里程碑意义**：GEMM 是整个深度学习系统的心脏。本讲你将亲手把一个性能只有几百 GFLOP/s 的 Naive 矩阵乘，通过 **三级缓存层次分块（Block Tile → Thread Tile → Double Buffer）**，一步步拉升几十倍，真正跨过 Roofline 拐点进入 Compute-Bound！

---

## 一、第一性原理：三级数据复用，如何把算术强度拉高 100 倍？

计算 $C = A \cdot B$，其中 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{K \times N}$、$C \in \mathbb{R}^{M \times N}$。总计算量为 $2MNK$ FLOPs。

### 阶段 1：Naive GEMM —— 算术强度仅 `0.25 FLOP/Byte`！
每个线程负责算 1 个输出元素 `C[r][c]`，内循环每步读 `A[r][k]`（4B）和 `B[k][c]`（4B），做 2 次 FLOP（1 乘 1 加）：
$$\text{AI}_{\text{naive}} = \frac{2}{8} = 0.25\text{ FLOP/Byte}$$
这和 Lab 01 的 FMA 一样被显存带宽死死按在地上摩擦！

### 阶段 2：Block Tiling（Shared Memory 分块，PMPP Ch.5）—— 流量砍掉 $B_M$ 倍！
让一个 Block 协同把一块 $32 \times 32$ 的 `A` 子块和 `B` 子块搬进 Shared Memory（`As[32][32]`, `Bs[32][32]`），再在片内做 32 次乘加：
- 每个从 HBM 搬进来的 `float` 被块内 32 个线程复用 32 次，**HBM 流量骤降 32 倍**！
- 但仔细算一下 **Shared Memory 的算术强度**：内循环里每个线程依然是读 2 个 SMEM `float`（8B）做 2 次 FLOP，现在瓶颈从 HBM 转移到了 **Shared Memory 带宽**！

### 阶段 3：Thread Tiling（寄存器外积微核，LeetCUDA Ch.2）—— 彻底解放 SMEM！
如果让**单个线程负责算一块 $T_M \times T_N = 8 \times 8 = 64$ 个输出元素**（全部存放在 64 个寄存器 `r_c[8][8]` 里！）：

```
                 B 的小条 (1 × 8，8 个寄存器 r_b[8])
                 [ b0  b1  b2  b3  b4  b5  b6  b7 ]
A 的小条 (8 × 1)   +--------------------------------+
  [ a0 ]           |  外积一次：仅读 8+8=16 个 SMEM float |
  [ a1 ]           |  却一口气完成 8×8 = 64 次 FMA      |
  ...              |  = 128 FLOPs！！                   |
  [ a7 ]           +--------------------------------+
```

- **Shared Memory 访存骤降 4 倍**（读 16 个数干 64 次 FMA，每读 1 个 float 干 8 次 FLOP）！
- 配合 `128 × 128` 的大 Block Tile（`16 × 16 = 256` 线程，每线程算 `8 × 8`）与 `float4` 向量化加载，同时**把 `s_a` 转置存储为 `s_a[BK][BM]`**，读取 `r_a[8]` 时就能直接连续用 `float4` 无冲突地从 Shared Memory 发射 `LDS.128`！

### 阶段 4：Double Buffering（两级共享内存双缓冲）—— 隐藏 HBM 延迟！
在阶段 3 中，每算完一个 `BK` 分块，整个 Block 都要停下来等下一块从 HBM 搬进 SMEM。
如果开两块 Shared Memory 缓冲区 `s_a[2][BK][BM]`、`s_b[2][BK][BN]`：
- **计算当前块 `stage`** 的同时，让寄存器提前发起 **下一块 `stage ^ 1`** 的全局内存预取，流水线重叠隐藏访存延迟！

---

## 二、问题规约与边界约定

- 全部矩阵均为行主序 FP32：$C[i, j] = \sum_{k=0}^{K-1} A[i, k] \cdot B[k, j]$。
- Level 1 (`naive`) & Level 2 (`block_tile`) 需处理任意非对齐尺寸（含 `{37×53×41}`）；
- Level 3 (`thread_tile_vec4`) & Level 4 (`double_buffer`) 可假定 `M, N` 为 `128` 的倍数、`K` 为 `8` 的倍数（测试集 `{128×128×64, 256×256×128, 256×128×256}`，基准测试 `2048×2048×2048`）。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/10_sgemm_tiling/kernel.cu`：

1. **Level 1 (`naive`)**：
   - `dim3 block(16, 16)`，每线程用 `for (int k = 0; k < K; ++k)` 累加 1 个输出元素。
2. **Level 2 (`block_tile`)**：
   - `BM = BN = BK = 32`，`dim3 block(32, 32)`；
   - 循环 `k_tile = 0; k_tile < K; k_tile += 32`，越界位置在 SMEM 中补 `0.0f`；
   - `__syncthreads()` → 32 次乘加 → `__syncthreads()`（注意每轮末尾的第二个屏障不能省，否则快线程会把慢线程还在读的 SMEM 覆盖！）。
3. **Level 3 (`thread_tile_vec4`)**：
   - 经典配置：`BM = 128, BN = 128, BK = 8, TM = 8, TN = 8`，`blockDim = (16, 16)`（256 线程）；
   - `s_a[BK][BM]`（转置存！，或 `s_a[BK][BM + 4]` 消除写冲突）、`s_b[BK][BN]`；
   - 搬运 `A` 的 `128 × 8 = 1024` 个 float：256 线程正好每人搬 1 个 `float4`（4 个 float），拆开写入 `s_a[k][m]`；
   - 搬运 `B` 的 `8 × 128 = 1024` 个 float：256 线程每人 1 个 `float4` 直接写入 `s_b[k][n..n+3]`；
   - 内循环 `k = 0..7`：用 `float4` 读入 `r_a[8]` 和 `r_b[8]`，两层 `#pragma unroll` 累加进 `r_c[8][8]`；
   - 最终将 `r_c[8][8]` 以 `float4` 写回 `C`。
4. **Level 4 (`double_buffer`)**：
   - 将 `s_a` 和 `s_b` 扩展为 `[2][...]` 双缓冲：循环前先预加载第 0 块到 `buf = 0`，循环体内先用寄存器预取下一块 GMEM → 计算当前 `buf` → 将预取的寄存器写入 `buf ^ 1` → `__syncthreads()`！

---

## 四、构建、验证与阶梯加速实验

```bash
cmake --build --preset cuda-release --target lab10_sgemm_tiling --parallel
./build/cuda-release/bin/lab10_sgemm_tiling --verify
./build/cuda-release/bin/lab10_sgemm_tiling --bench
# 想看更大矩阵（4096x4096）上的巅峰 TFLOP/s：
./build/cuda-release/bin/lab10_sgemm_tiling --bench --size 4096
```

---

## 五、常见坑与思考题

- **常见坑**：`block_tile` 漏写内循环末尾的第二个 `__syncthreads()`（只写了一个），导致随机错位；或者 `thread_tile_vec4` 中把 `A` 的转置写入下标 `s_a[col][row]` 写反。
- **思考题 1**：算一下 `thread_tile_vec4` 中单个线程至少需要多少个 32 位寄存器（`r_c[8][8]` = 64 个 + `r_a[8]` + `r_b[8]` + 索引约 90–110 个）。用 `nvcc --ptxas-options=-v` 看看编译器实际分配了多少寄存器，有没有发生 **Register Spill（本地内存溢出 `lmem`）**？
- **思考题 2**：为什么 `s_a[BK][BM]` 转置存储之后，读 `s_a[k][ty*8 .. ty*8+7]` 可以直接用 `LDS.128` 向量化读取，且同一个 Warp 的不同线程之间没有 Bank Conflict？
