# Lab 15：CuTe Swizzle SMEM、`ldmatrix` 与 `TiledMMA` 微核

> **参考资料**：CuTe 知乎专栏合集（`@reed` *CuTe MMA 抽象*、`@紫气东来` *TiledMMA 与 retile 原理*）  
> **代码位置**：`labs/15_cute_swizzle_mma/kernel.cu`  
> **承上启下**：在 Lab 11 里，你手写了 `ldmatrix` 的 32 线程地址映射和 `mma.sync` 的寄存器碎片分配。本讲把这些全部交给 CuTe 的 `TiledMMA` + `S2R TiledCopy` + `retile_D`，彻底打通通往 Lab 16 生产级 CuTe HGEMM 的最后一公里！

---

## 一、第一性原理：`TiledMMA` 如何把硬件指令变成乐高积木？

在 CuTe 中，定义一个面向 Ampere/Ada/Blackwell 的 FP16 Tensor Core 计算引擎，只需三行类型声明：

```cpp
using mma_op     = SM80_16x8x16_F16F16F16F16_TN;      // 底层就是 mma.sync.m16n8k16.row.col!
using mma_traits = MMA_Traits<mma_op>;
using mma_atom   = MMA_Atom<mma_traits>;

// 把单个 16×8×16 的 Warp 原子扩展到整个 CTA（例如 2×2 个 Warp，每个 Warp 在 N 维翻倍！）
using TiledMMA = decltype(make_tiled_mma(
    mma_atom{},
    Layout<Shape<_2, _2, _1>>{},           // AtomLayoutMNK：2×2 = 4 个 Warp（128 线程）
    Tile<_32, _32, _16>{}                  // PermutationMNK：扩展 N/M 维覆盖并配合 ldmatrix.x4
));
```

拿到 `TiledMMA` 后，每个线程只需向它“领任务”：

```cpp
auto thr_mma = tiled_mma.get_slice(threadIdx.x);
Tensor tCrA = thr_mma.partition_fragment_A(sA);  // 自动在寄存器里分配好 A 碎片！
Tensor tCrB = thr_mma.partition_fragment_B(sB);  // 自动在寄存器里分配好 B 碎片！
Tensor tCrC = thr_mma.partition_fragment_C(gC);  // 自动在寄存器里分配好 C 累加器！
clear(tCrC);                                      // 累加器清零
```

### 最精妙的一步：怎么用 `ldmatrix` 把 SMEM 搬进 `tCrA`？—— `retile_D`！

`s2r_copy_a = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, half_t>{}, tiled_mma)` 直接以 `tiled_mma` 为蓝本生成配套的 `ldmatrix` 搬运器！
- 源端：`tAsA = thr_s2r_a.partition_S(sA)`；
- 目标端：寄存器 `tCrA` 本来是按 `MMA` 视角排布的，通过 **`tCrA_view = thr_s2r_a.retile_D(tCrA)`** 零成本重塑成一个“与 `ldmatrix` 严格对齐的视图”！
- 于是整套 `ldmatrix + mma.sync` 循环浓缩成了令人惊叹的 **3 行代码**：

```cpp
cute::copy(s2r_copy_a, tAsA(_, _, ik), tCrA_view(_, _, ik));
cute::copy(s2r_copy_b, tBsB(_, _, ik), tCrB_view(_, _, ik));
cute::gemm(tiled_mma, tCrC, tCrA(_, _, ik), tCrB(_, _, ik), tCrC);
```

---

## 二、问题规约与边界约定

- 与 Lab 11 完全一致的 **TN 布局** FP16 矩阵乘：`A[M, K]` 行主序、`B_col[N, K]` 行主序、`C[M, N]` 行主序。
- 在 `kernel.cu` 中，将 `const uint16_t*` 转为 `const cute::half_t*` 即可无缝接入 CuTe。
- Level 1 (`single_warp`) 测试小矩阵 `{16×8×16, 16×16×32}`（专供你验证对 `TiledMMA` 最小原子的掌控）；
- Level 2 (`swizzle_smem`) 测试 CTA 级矩阵 `{128×128×64, 256×256×128}` 并可在 `2048×2048×2048` 上 `--bench`。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/15_cute_swizzle_mma/kernel.cu`：

1. **Level 1 (`single_warp`)**：
   - 启动仅 **1 个 Warp（`<<<1, 32>>>`）**；
   - 定义最简单的单原子 `TiledMMA`（`make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{})`）；
   - 将 `gA(M, K)`、`gB(N, K)`、`gC(M, N)` 直接切分：`thr_mma.partition_A(gA)`、`thr_mma.partition_B(gB)`、`thr_mma.partition_C(gC)`，并用 `make_fragment_like` 创建寄存器碎片 `tCrA, tCrB, tCrC`；
   - 沿 `K` 维循环：`cute::copy` 进寄存器 → `cute::gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)` → 最终 `cute::copy(tCrC, tCgC)` 写回！
   - **这一步只需要不到 40 行代码**，就能让你彻底看透 `TiledMMA` 的工作脉络！
2. **Level 2 (`swizzle_smem`)**：
   - 升级到完整 CTA 分块（如 `BM = 128, BN = 128, BK = 32`，128 线程 = 4 Warp）；
   - 给 `sA`、`sB` 构造 `Swizzle<3, 3, 3>` 组合布局（用 `tile_to_shape` 平铺到 `(BM, BK)` 与 `(BN, BK)`）；
   - 用 Lab 14 的 G2S `TiledCopy` 把 `gA/gB` 搬入 `sA/sB`，用 `make_tiled_copy_A/B(Copy_Atom<SM75_U32x4_LDSM_N, half_t>{}, tiled_mma)` + `retile_D` 发射 `ldmatrix`，执行 `cute::gemm`，最终写回 `gC`！

---

## 四、构建、验证与调试

```bash
cmake --build --preset cuda-release --target lab15_cute_swizzle_mma --parallel
./build/cuda-release/bin/lab15_cute_swizzle_mma --verify
./build/cuda-release/bin/lab15_cute_swizzle_mma --bench
```

---

## 五、常见坑与思考题

- **常见坑**：遇到编译报错时，CuTe 模板错误堆栈可能很长——**永远只看报错信息里 `static_assert` 附近的那一行**（通常是 `ThrLayout` 线程数与 `blockDim.x` 不匹配，或者 `sA` 的形状与 `TiledMMA` 的 `K` 维不能整除）。在 `if (thread0())` 里用 `print(tCrA); print(tAsA);` 打印各张量形状是排查一切维度不匹配的万能钥匙！
- **思考题**：为什么 `SM80_16x8x16_F16F16F16F16_TN` 要求传入 `gB` 的逻辑形状是 **`(N, K)`** 而不是 `(K, N)`？想一想在 CuTe 的 GEMM 约定中，`A` 的形状永远是 `(M, K)`、`B` 的形状永远是 `(N, K)`、`C` 的形状永远是 `(M, N)`，这种统一性带来了什么好处？
