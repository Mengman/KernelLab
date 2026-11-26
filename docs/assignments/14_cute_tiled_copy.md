# Lab 14：CuTe `Tensor`、分块切片与 `TiledCopy`（G2S `cp.async` 与 Swizzle 转置）

> **参考资料**：CuTe 知乎专栏合集（`@reed` *CuTe Tensor & Copy 抽象*、`@懒蚂蚁呀不嘿` *TiledCopy 深度拆解*）  
> **代码位置**：`labs/14_cute_tiled_copy/kernel.cu`  
> **对照体验**：本讲的 Level 3 将用 CuTe 重写你在 **Lab 03** 里手写过的矩阵转置，感受从“手算坐标”到“声明式张量搬运”的范式跃迁！

---

## 一、第一性原理：`Tensor = Engine (指针) + Layout (布局)`

如果说 Lab 13 的 `Layout` 是一张地图，那么 **`Tensor` 就是“显存/共享内存/寄存器首地址 + 地图”**：

```cpp
// 把裸指针包装成 2D Tensor（零运行期开销！）
Tensor gA = make_tensor(make_gmem_ptr(d_in), make_shape(M, N), make_stride(N, _1{}));
```

包装成 `Tensor` 后，GPU 编程中所有繁琐的“分块给 Block → 分配给 Thread”全部变成两行语义极度清晰的操作：

```cpp
// 1. CTA 级切片：取出当前 Block (blockIdx.y, blockIdx.x) 负责的 BM×BN 子块！
Tensor gA_tile = local_tile(gA, make_shape(Int<BM>{}, Int<BN>{}), make_coord(blockIdx.y, blockIdx.x));

// 2. 线程级切片 + 搬运：交给 TiledCopy 自动按线程分工并调用硬件指令！
auto thr_copy = tiled_copy.get_slice(threadIdx.x);
Tensor tAgA = thr_copy.partition_S(gA_tile);  // Source 视角（当前线程负责读哪些元素）
Tensor tAsA = thr_copy.partition_D(sA);       // Dest   视角（当前线程负责写到 SMEM 哪里）
cute::copy(tiled_copy, tAgA, tAsA);           // 一行代码发射 128-bit cp.async！
```

### 拆解 `make_tiled_copy` 的三个核心组件

```cpp
using CopyAtom = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, float>;
auto tiled_copy = make_tiled_copy(
    CopyAtom{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{}, // ThrLayout：128 个线程按 16×8 排成方阵
    Layout<Shape<_1, _4>>{}                   // ValLayout：每个线程一次搬 1×4 个 float (= 16B = uint128_t!)
);
```

算一笔简单的账：
- 16 行 × 8 列 = 128 个线程；
- 每线程负责 `1 × 4` 个 `float`（正好匹配 `uint128_t` = 128 bit！）；
- 所以一次 `cute::copy` 恰好覆盖一块 `16 × 32` 的矩阵区域，如果目标 Tile 是 `32 × 32`，CuTe 会**自动沿外层 Repeat 维度循环 2 次**，完全不需要你手写循环下标！

---

## 二、问题规约与边界约定

- 所有输入/输出均为行主序 FP32，验证形状 `{64×64, 128×256, 512×512}`（均为 32 的倍数，让你聚焦 CuTe 核心抽象），基准测试 `4096 × 4096`。
- Level 1 & 2 完成矩阵拷贝 `B = A`；Level 3 完成矩阵转置 `B = A^T`（可直接拿 `--bench` 带宽去和 Lab 03 的 `smem_pad` 对比！）。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/14_cute_tiled_copy/kernel.cu`：

1. **Level 1 (`copy_basic`)**：
   - 将 `d_in`、`d_out` 包装为行主序 `Tensor gIn`、`gOut`；
   - 使用 `local_tile` 切出 `32 × 32` 的 CTA 子块，再用 `local_partition` 按 `Layout<Shape<_16, _16>, Stride<_16, _1>>`（256 线程）分给每个线程，调用 `cute::copy(tIn, tOut)` 完成搬运！
2. **Level 2 (`tiled_copy_g2s`)**：
   - 声明 `__shared__ alignas(128) float smem[32 * 32];` 并包装成 `Tensor sTile`；
   - 用 `make_tiled_copy` 定义一个带 `SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>` 的 128-bit 异步 `TiledCopy`（G2S）；
   - 执行 `cute::copy(tiled_copy_g2s, tGg, tGs)` → `cp_async_fence(); cp_async_wait<0>(); __syncthreads();` → 再用普通 `UniversalCopy<uint128_t>` 从 `sTile` 写回 `gOut_tile`！
3. **Level 3 (`cute_transpose`)**：
   - **用 CuTe 写零 Bank Conflict 转置**！核心只有两点：
     1. 给 `sTile` 绑定 Swizzle 布局：`composition(Swizzle<3, 2, 3>{}, make_layout(make_shape(_32{}, _32{}), make_stride(_32{}, _1{})))`（想一想 Lab 13 思考题 2，FP32 每 4 个 float = 16B，所以 `M = 2`！）；
     2. 写出到 `gOut` 时，把 `sTile` 的行列视图翻转（创建一个转置视角的 `Tensor sTile_T`：`make_tensor(sTile.data(), composition(Swizzle<3, 2, 3>{}, make_layout(make_shape(_32{}, _32{}), make_stride(_1{}, _32{}))))` 或使用 `cute::make_layout` 交换 Shape/Stride），让写回 `gOut` 依然是完全合并的！

---

## 四、构建、验证与 `ncu` 对比 Lab 03

```bash
cmake --build --preset cuda-release --target lab14_cute_tiled_copy --parallel
./build/cuda-release/bin/lab14_cute_tiled_copy --verify
./build/cuda-release/bin/lab14_cute_tiled_copy --bench

# 验证 CuTe Swizzle 转置的 Shared Memory Bank Conflict 确实为 0！
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./build/cuda-release/bin/lab14_cute_tiled_copy --profile --impl cute_transpose
```

---

## 五、常见坑与思考题

- **常见坑**：声明静态 Shared Memory 数组时，如果没有加 `alignas(128)`（或 `alignas(16)`），`cp.async` 128-bit 写入可能因未 16B 对齐触发硬件异常！
- **思考题**：观察 `tiled_copy.get_slice(tid).partition_S(gTile)` 返回张量的三维形状 `(CPY, CPY_M, CPY_N)`——这三个维度分别代表什么含义？（用 `if (thread0()) print(tAgA.shape());` 在 Kernel 里打印一次，瞬间豁然开朗！）
