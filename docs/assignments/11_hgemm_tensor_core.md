# Lab 11：HGEMM 与 Tensor Core 极致优化（WMMA → PTX `mma.sync` + `cp.async` + Swizzle）

> **参考教材**：LeetCUDA 第 3 章（HGEMM Tensor Core：WMMA / MMA PTX / `ldmatrix` / `cp.async` / XOR Swizzle）  
> **代码位置**：`labs/11_hgemm_tensor_core/kernel.cu`  
> **硬件说明**：本讲采用的 Ampere+ PTX 指令集（`mma.sync.m16n8k16`、`ldmatrix`、`cp.async`）在 **RTX 5090D（`sm_120`）** 与 **DGX Spark GB10（`sm_121`）** 上均原生全速支持。

---

## 一、第一性原理：CUDA Core vs Tensor Core 的数量级鸿沟

在 Lab 10 中，我们用 CUDA Core 拼尽全力也只能触碰 FP32 算力天花板。而现代 GPU 绝大部分硅片面积都献给了 **Tensor Core（矩阵乘加专用单元）**：
- CUDA Core：1 条 `FFMA` 指令 = 1 线程干 **2 FLOPs**（一个 Warp 干 64 FLOPs）；
- Tensor Core：1 条 `mma.sync.m16n8k16` 指令 = 整个 Warp 协同干一次 $16 \times 8 \times 16$ 的 FP16 矩阵乘加 = **$2 \times 16 \times 8 \times 16 = 4096\text{ FLOPs}$**！

为了喂饱这头每秒数百 TFLOP/s 的巨兽，我们需要打通四根硬件管道（所有 PTX 宏已在 `framework/include/kernellab/common.cuh` 中为你封装好，无需死记汇编语法）：

```
Global Memory (HBM)
   |  1. cp.async.cg.shared.global (16B 异步直拷，完全绕过寄存器，不阻塞计算！)
   v
Shared Memory (XOR Swizzle 布局，零 Bank Conflict！)
   |  2. ldmatrix.sync.aligned.x4.m8n8 (1条指令一个Warp集体从SMEM装载整个16x16矩阵碎片！)
   v
Registers (A: 4个uint32 = 8个half; B: 2个uint32 = 4个half; C: 2个uint32 = 4个half)
   |  3. mma.sync.aligned.m16n8k16.row.col (Tensor Core 全速轰鸣！)
   v
Global Memory C
```

### 为什么本讲采用 **TN 布局**？
注意到 `mma.sync.aligned.m16n8k16.row.col` 的后缀是 `.row.col`：
- 矩阵 `A`（`M × K`）按**行主序（Row-Major）**存储，`K` 维度在内存中连续；
- 矩阵 `B`（`K × N`）按**列主序（Col-Major）**存储（即等价于 `B_col[N, K]` 行主序，`K` 维度同样在内存中连续！）。
- `harness.cpp` 已经提前按 TN 布局准备好了 `d_a`（`M × K`）与 `d_b_col`（`N × K`），并按精确 FP64 校验 `C[i, j] = sum_k A[i, k] * B_col[j, k]`。

### 看懂 `mma.sync.m16n8k16` 的寄存器与 `ldmatrix` 映射

不要背诵！记住两个核心几何事实：
1. **指令形状**：一个 Warp（32 线程）执行 `HMMA16816`，消费 `A(16×16)`（拆成 4 个 `8×8` 子块，`RA0..RA3`）与 `B(16×8)`（拆成 2 个 `8×8` 子块，`RB0..RB1`），累加到 `C(16×8)`（`RC0..RC1`，每个寄存器打包 2 个 `half`）。
2. **`ldmatrix` 神器**：手算每个线程该去 SMEM 读哪 8 个 `half` 非常痛苦，但硬件提供了 `LDMATRIX_X4(RA0, RA1, RA2, RA3, smem_addr)`——你只需让 32 个线程各自提供一个 **8-half（16 字节）行的首地址**，硬件自动帮你把四个 `8×8` 矩阵精确分发到每个线程的 `RA0..RA3` 里，与 `HMMA16816` 严丝合缝！

### 告别 Padding 浪费：XOR Swizzle 消除 Shared Memory Bank Conflict

Lab 03 我们用 `+1` 列 Padding 消除 Bank Conflict，但 Tensor Core 的 `cp.async` 和 `ldmatrix` **要求每一行地址必须 16 字节对齐**，不能随便 `+1` 列，加 `+8` 列又会白白浪费共享内存空间！

**XOR Swizzle 的优雅数学**：把一行 64 个 `half`（128 字节）切成 8 个 16 字节的块（`chunk = col / 8 ∈ [0, 7]`），存取第 `row` 行第 `chunk` 块时，把列块号改成：

```cpp
int swizzled_chunk = chunk ^ (row & 7);  // 仅 1 条位异或指令，0 字节额外内存开销！
```

因为异或运算是**双射（Bijection）**，同一行的 8 个块依然分布在不同的 Bank，而同一列的连续 8 行（`row = 0..7`）经过异或后恰好落在 8 个完全不同的 16B Bank 组上——**无论是 `cp.async` 写入还是 `ldmatrix` 读取，Bank Conflict 全部归零！**

---

## 二、问题规约与边界约定

- 接口 `kernel.h` 为了保持无 CUDA 依赖，指针类型为 `uint16_t*`，在 `kernel.cu` 入口直接 `reinterpret_cast<const half*>(d_a)` 即可。
- 验证形状：`{128×128×64, 256×256×128, 256×128×256}`；基准测试：`4096 × 4096 × 4096`（137.4 GFLOPs，直接展示真实 TFLOP/s！）。
- 允许使用 FP16 累加（`HMMA16816`）或 FP32 累加后转 FP16 写回（`HMMA16816_F32`），两种均满足测试误差容忍度。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/11_hgemm_tensor_core/kernel.cu`：

1. **Level 1 (`wmma`)**：
   - 使用 NVIDIA 高层 C++ API `<mma.h>` 中的 `nvcuda::wmma::fragment`、`load_matrix_sync`、`mma_sync`、`store_matrix_sync`（注意 `B` 的 layout 参数用 `wmma::col_major`！）；
   - 先跑通 `16×16×16` 单 Warp 映射或带 SMEM 分块的 WMMA，作为 Tensor Core 起步基线。
2. **Level 2 (`mma_ldmatrix`)**：
   - 脱离 WMMA 黑盒，使用 `common.cuh` 中的 `LDMATRIX_X4` / `LDMATRIX_X2` + `HMMA16816`（或 `HMMA16816_F32`）！
   - 推荐经典分块：`BM = 128, BN = 128, BK = 32`，8 个 Warp（`256` 线程，排列为 `4×2` 或 `2×4` Warp Tile，每个 Warp 负责 `64×32` 或 `32×64`）；
   - 先用普通 Padding（`BK + 8`）的 Shared Memory 跑通正确性，感受 TFLOP/s 暴涨！
3. **Level 3 (`mma_stages_swizzle`)**：
   - **三件套全上**：
     1. 将同步加载替换为 `CP_ASYNC_CG` + `CP_ASYNC_COMMIT_GROUP` + `CP_ASYNC_WAIT_GROUP(K_STAGE - 2)`（3-stage 环形流水线！）；
     2. 把 SMEM 从 Padding 升级为 **XOR Swizzle**（释放大量共享内存以容纳 3 个 Stage！）；
     3. （选做冲刺）加入寄存器双缓冲（Prefetch 下一个 `k=16` 的 `ldmatrix`）+ Block Swizzle（提升 L2 命中率）。

---

## 四、构建、验证与巅峰算力实测

```bash
cmake --build --preset cuda-release --target lab11_hgemm_tensor_core --parallel
./build/cuda-release/bin/lab11_hgemm_tensor_core --verify
./build/cuda-release/bin/lab11_hgemm_tensor_core --bench

# 用 ncu 检查 Tensor Core 管道利用率（sm__pipe_tensor_op_hmma_cycles_active）
ncu --set default ./build/cuda-release/bin/lab11_hgemm_tensor_core --profile --impl mma_stages_swizzle
```

---

## 五、常见坑与思考题

- **常见坑 1（`__cvta_generic_to_shared`）**：PTX 指令 `cp.async` 和 `ldmatrix` 的共享内存地址参数必须是 32 位 Shared 地址空间偏移量，必须通过 `static_cast<uint32_t>(__cvta_generic_to_shared(ptr))` 转换，不能直接传 64 位通用指针！
- **常见坑 2（`cp.async` 流水线尾部）**：循环结束前最后 `K_STAGE - 1` 个 Stage 已经发完，别忘了在消费最后几个 Stage 时用 `CP_ASYNC_WAIT_GROUP(0)` 等齐，不要越界发起新一轮 `cp.async`。
- **思考题**：写完 Level 3 后，回头看看你写了多少行手工算 `swizzle`、`ldmatrix` 线程地址、`MMA` 写回坐标的代码——**记住这份“痛感”！** 等到了 Stage 3（Lab 15–16），你会看到 CuTe 如何用 20 行声明式 Layout 代码干掉你这里 200 行极易出错的下标算术！
