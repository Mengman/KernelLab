# Lab 01：GPU 执行模型、Roofline 屋顶线与 FMA 基线

> **参考教材**：PMPP 5th Ed. 第 1–4 章 · LeetCUDA 第 1.1 节  
> **代码位置**：`labs/01_roofline_fma/kernel.cu`（已保留你完成的 P01 实现）  
> **状态**：✅ 核心 Kernel 已迁移完毕；本讲重点是**在 5090D 与 Spark GB10 上标定你的硬件 Roofline 基线**。

---

## 一、本课导读：先认识你的硬件，再谈优化

很多初学者写完一个 CUDA Kernel，测出耗时 `0.42 ms`，却不知道这算“已经榨干了 GPU”还是“还有 10 倍优化空间”。**没有理论上限作为标尺，任何性能数字都没有意义。**

性能工程的第一条黄金法则叫 **Roofline 模型（屋顶线模型）**：任何 Kernel 的实际算力都不可能同时超过两个天花板——

$$\text{Achievable Perf (FLOP/s)} \le \min\Big(\text{Peak Compute},\; \text{Peak Memory BW} \times \text{AI}\Big)$$

其中 **算术强度（Arithmetic Intensity, AI）** 定义为：

$$\text{AI} = \frac{\text{总浮点运算次数 (FLOPs)}}{\text{总全局显存读写字节数 (Bytes)}}$$

以本讲的向量 FMA（`c[i] += a[i] * b[i]`）为例：
- 每个元素做 **2 次浮点运算**（1 次乘法 + 1 次加法）；
- 每次迭代需要读取 `a[i]`、`b[i]`、`c[i]` 并写回 `c[i]`，共搬运 **4 × 4 = 16 Bytes**；
- 因此它的算术强度仅为 $\text{AI} = 2 / 16 = \mathbf{0.125\text{ FLOP/Byte}}$！

而现代 GPU（如 RTX 5090D）的 FP32 算力与显存带宽比值（即 Roofline 的**拐点 Ridge Point**）通常在 **50–100 FLOP/Byte** 左右。

```
Performance (TFLOP/s)
  ^
  |                     __________________________  Peak Compute Ceiling
  |                   /
  |                 /   <-- Ridge Point (Peak Compute / Peak BW)
  |               /
  |             /  Memory-Bound Region
  |     *     /    (Lab 01 FMA: AI = 0.125, 死死贴在斜坡上!)
  |____|____/_____________________________________> Arithmetic Intensity (FLOP/Byte)
     0.125               Ridge Point (~60+)
```

**核心洞察**：FMA 是彻头彻尾的 **Memory-Bound（带宽受限）** 算子。评价它的好坏，不是看它跑了多少 TFLOP/s，而是看它的**有效显存带宽（Effective Bandwidth, GB/s）** 距离 `cudaMemcpy D2D` 实测带宽天花板有多近！

---

## 二、为什么必须用 Grid-Stride Loop？

你在 P01 中已经正确写出了 **Grid-Stride Loop（网格跨步循环）**：

```cpp
std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
for (std::size_t i = start; i < n; i += stride) {
    c[i] += a[i] * b[i];
}
```

相比“一个线程只干一个元素”，它有三大工程优势：
1. **任意数据规模免疫**：哪怕 `n` 超过硬件 Grid 维度上限，或者你故意只启动 `SM 数量 × 若干` 个 Block，逻辑依然完全正确。
2. **保持完美合并访存**：同一迭代内，一个 Warp 里的 32 个线程永远访问连续的 32 个 `float`（128 字节）。
3. **易于复用与调试**：把 Grid 设为 `<<<1, 1>>>` 时它自然退化为串行循环，排查复杂算法 Bug 时非常方便。

---

## 三、本讲实验任务

本讲你的 `fma_grid_stride` Kernel 已经完成迁移。请分别在 **RTX 5090D** 与 **DGX Spark GB10** 上运行以下三条命令，建立你的硬件基准档案：

```bash
# 1. 查看硬件参数（SM 数量、L2 缓存、Shared Memory 上限、显存位宽）
./build/cuda-release/bin/device_inspect

# 2. 验证 FMA 在 0 / 1 / 31 / 257 / 100003 等边界规模下的正确性
./build/cuda-release/bin/lab01_roofline_fma --verify

# 3. 实测 D2D / H2D / D2H 拷贝带宽与 FMA 有效带宽
./build/cuda-release/bin/lab01_roofline_fma --bench
```

---

## 四、思考题

1. 对比 `--bench` 输出中的 `memcpy_h2d_page` 与 `memcpy_d2d`：为什么 PCIe（或系统总线）上的主机到设备拷贝带宽远低于设备内部显存带宽？在 **DGX Spark GB10（统一内存）** 与 **RTX 5090D（独立显存 + PCIe）** 上，这两者的差距有什么显著不同？
2. 计算一下你实测的 `fma_grid_stride` 带宽占 `memcpy_d2d` 带宽的百分比。如果已经超过 85%，继续拼命优化算术指令（比如把 `a * b + c` 换成 `fmaf`）还能提速吗？为什么？
3. 为什么在计算 `start` 和 `stride` 时，必须把 `blockIdx.x` 强转为 `std::size_t`（64 位无符号整数）再乘以 `blockDim.x`？（提示：当向量元素超过 $2^{31} \approx 21$ 亿个时会发生什么？）
