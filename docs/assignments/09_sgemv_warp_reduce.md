# Lab 09：SGEMV 与 Warp 级归约（LLM Decode 阶段的真正瓶颈）

> **参考教材**：LeetCUDA 第 1.9 节（SGEMV）  
> **代码位置**：`labs/09_sgemv_warp_reduce/kernel.cu`

---

## 一、第一性原理：为什么大模型“吐字阶段（Decode）”算力利用率不到 5%？

大模型推理分为两个截然不同的阶段：
- **Prefill（首字处理提示词）**：一次输入几百上千个 Token，线性层是矩阵乘矩阵 **GEMM**（$M$ 很大，算术强度高，Compute-Bound，吃满 Tensor Core）。
- **Decode（逐字生成）**：每次只生成 1 个 Token（Batch=1 时 $M=1$），线性层退化成**矩阵乘向量 GEMV**：$y = A \cdot x$，其中权重矩阵 $A \in \mathbb{R}^{M \times K}$，输入向量 $x \in \mathbb{R}^K$！

算一下 SGEMV 的算术强度：
- 搬运数据量：读取整个权重矩阵 $A$（$4MK$ Bytes）+ 向量 $x$（$4K$ Bytes）+ 写回 $y$（$4M$ Bytes）；
- 计算量：$2MK$ FLOPs；
- **算术强度 $\text{AI} \approx \frac{2MK}{4MK} = \mathbf{0.5\text{ FLOP/Byte}}$！**

无论你的 5090D Tensor Core 算力有多惊人，Decode 阶段的速度几乎**100% 取决于你能不能把显存带宽打满**（这也是为什么 DGX Spark GB10 与 RTX 5090D 的 Decode 吐字速度差异几乎正比于两者的显存带宽比！）。

### 为什么不能“1 个线程算 1 行”，而必须“1 个 Warp 协同算 1 行”？

```
❌ 错误做法（1 thread = 1 row）：
  Warp 内 32 个线程分别读第 0 行、第 1 行、...、第 31 行的第 k 列：
  Lane 0 -> A[0][k]
  Lane 1 -> A[1][k]   <-- 相邻线程地址相差 K*4 Bytes！严重非合并访存！带宽暴跌！

✅ 正确做法（1 warp = 1 row）：
  Warp 内 32 个线程横向排开，合力扫描同一行 A[row][0..K-1]：
  Lane 0 -> A[row][0],  A[row][32], ...   |
  Lane 1 -> A[row][1],  A[row][33], ...   |==> 完美 128B 合并访存！
  ...                                     |
  Lane 31-> A[row][31], A[row][63], ...   |
  最后用 5 条 __shfl_xor_sync 指令把 32 个局部和归约成 y[row]，Lane 0 写出！
```

### 当 $K$ 非常小（例如 $K = 16$）怎么办？

如果 $K = 16$ 还坚持“1 个 Warp 算 1 行”，那么每个 Warp 里 `lane 16..31` 一半的线程全程摸鱼（50% 算力与访存通道直接浪费）！
- **破局技巧（Multi-Row per Warp）**：让 **1 个 Warp（32 线程）同时算 2 行**——`lane 0..15` 算第 `2w` 行，`lane 16..31` 算第 `2w + 1` 行；
- 归约时只需把 `__shfl_xor_sync` 的起始 `offset` 从 `16` 改成 **`8`**（`offset = 8, 4, 2, 1`）！因为异或 8、4、2、1 永远不会跨越 `0..15` 和 `16..31` 的边界，两行互不干扰、同时归约完毕！

---

## 二、问题规约与边界约定

- 计算 $y[r] = \sum_{c=0}^{K-1} A[r \cdot K + c] \cdot x[c]$，其中 $A$ 为 `[M, K]` 行主序 FP32。
- Level 1 & 2 测试形状：`{16×32, 64×128, 128×1024, 512×4096}`；基准测试：`4096 × 4096`。
- Level 3（`k16_multi_row`）专门测试 `K = 16` 形状：`{16×16, 128×16, 1024×16}`。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/09_sgemv_warp_reduce/kernel.cu`：

1. **Level 1 (`warp_k32`)**：
   - 每个 Block 开 `dim3(32, 4)`（即 4 个 Warp = 128 线程，每个 Block 负责 4 行！`row = blockIdx.x * 4 + threadIdx.y`，`lane = threadIdx.x`）；
   - `lane` 沿列以步长 32 遍历 `c = lane; c < K; c += 32`，累加 `sum += A[row * K + c] * x[c]`；
   - 调用 `sum = warp_reduce_sum(sum);`，`if (lane == 0) y[row] = sum;`。
2. **Level 2 (`warp_vec4`)**：
   - 同样的 `dim3(32, 4)` 映射，每个线程一次用 `CONST_FLOAT4` 读取 4 个 `A` 元素与 4 个 `x` 元素（整个 Warp 一次吞下 `32 × 4 = 128` 个 `float` = 512 Bytes！），处理 `K % 4` 尾部后再做 `warp_reduce_sum`。
3. **Level 3 (`k16_multi_row`)**：
   - 专门针对 `K = 16`：每个 Warp 同时负责 2 行（可用 `dim3(16, 8)`，同样是 128 线程/Block，每 Block 算 8 行，每行 16 线程）；
   - 写出仅循环 `offset = 8, 4, 2, 1` 的 16 线程分段 `warp_reduce_sum_16`，`if (threadIdx.x == 0) y[row] = sum;`。

---

## 四、构建、验证与性能实验

```bash
cmake --build --preset cuda-release --target lab09_sgemv_warp_reduce --parallel
./build/cuda-release/bin/lab09_sgemv_warp_reduce --verify
./build/cuda-release/bin/lab09_sgemv_warp_reduce --bench
```

---

## 五、常见坑与思考题

- **常见坑**：在 `dim3(32, 4)` 中把 `threadIdx.x` 和 `threadIdx.y` 搞反——CUDA 永远按 `threadIdx.x` 连续编排 Warp，所以**必须是 `threadIdx.x` 沿着行内连续的 $K$ 维度走**，才能保证同一 Warp 合并访存！
- **思考题**：当 `M = 4096, K = 4096` 时，`x` 只有 16 KiB，被全 GPU 4096 个 Warp 疯狂复用（100% 命中 L2/L1）。如果把矩阵 $A$ 从 FP32 量化成 INT4（权重量化），SGEMV 的理论吞吐会提升多少倍？现在你明白为什么 W4A16 量化能让大模型 Decode 提速近 4 倍了吗？
