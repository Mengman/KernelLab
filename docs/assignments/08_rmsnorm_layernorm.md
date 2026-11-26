# Lab 08：RMSNorm 与 LayerNorm（算子融合与向量化访存）

> **参考教材**：LeetCUDA 第 1.7 节（LayerNorm & RMSNorm）  
> **代码位置**：`labs/08_rmsnorm_layernorm/kernel.cu`

---

## 一、第一性原理：为什么 PyTorch 拆开写的 Norm 比手写 CUDA 慢 3–5 倍？

在 Transformer（LLaMA / Qwen 用 **RMSNorm**，GPT / BERT 用 **LayerNorm**）的每一层里，归一化算子都要出现两次：

- **RMSNorm**（省去了减均值，速度更快）：
  $$y_{r, c} = \frac{x_{r, c}}{\sqrt{\frac{1}{N}\sum_{k=0}^{N-1} x_{r, k}^2 + \varepsilon}} \cdot \gamma_c$$

- **LayerNorm**：
  $$\mu_r = \frac{1}{N}\sum_{k=0}^{N-1} x_{r, k}, \qquad \sigma_r^2 = \frac{1}{N}\sum_{k=0}^{N-1}(x_{r, k} - \mu_r)^2$$
  $$y_{r, c} = \frac{x_{r, c} - \mu_r}{\sqrt{\sigma_r^2 + \varepsilon}} \cdot \gamma_c + \beta_c$$

如果不用算子融合（Kernel Fusion），按框架小算子依次执行 `pow → mean → add → rsqrt → mul → mul`，每一步都要把整个 `[M, N]` 激活张量写回 HBM 再读回来，造成 **6–8 次冗余显存往返**！

而把整套公式融进**单个 Fused Kernel**（1 个 Block 负责 1 行）后：
- 理论最低显存流量仅需 **读 1 次 `x` + 读 1 次 `gamma`/`beta`（常驻 L2！）+ 写 1 次 `y`**；
- 硬件特殊函数单元（SFU）提供单指令 **`rsqrtf(val)`**（平方根倒数），比 `1.0f / sqrtf(val)` 更快更准！

### 数值稳定性提醒：求方差别用 $E[x^2] - (E[x])^2$！

很多初学者想省一遍扫描，用 $\text{Var}(x) = \frac{1}{N}\sum x_i^2 - \mu^2$ 算 LayerNorm 方差。但在 FP32 下，当均值较大而方差很小时（例如 $x_i \approx 1000 + \delta_i$），两个大数相减会发生严重的**灾难性抵消（Catastrophic Cancellation）**，甚至算出负方差导致 `NaN`！
- **稳妥做法 1**：两遍扫描（先求 $\mu$，再求 $\sum (x_i - \mu)^2$），如果行长能放进寄存器/SMEM，无需重复读 HBM；
- **进阶做法 2（选做）**：**Welford 在线算法**，单遍同时精确维护 `(count, mean, M2)`，并同样可以用 Warp Shuffle 合并！

---

## 二、问题规约与边界约定

- 输入 `d_x` 与输出 `d_y` 均为 `[M, N]` 行主序 FP32；权重 `d_gamma`（以及 LayerNorm 的 `d_beta`）长度为 `N`，所有行共享。
- 常数 $\varepsilon = 10^{-5}$ 通过参数 `eps` 传入。
- 测试形状覆盖 `{1×32, 8×128, 16×768, 17×777, 32×4096}`；基准测试为典型 LLaMA-7B/8B 隐藏层规模 **`4096 × 4096`**。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/08_rmsnorm_layernorm/kernel.cu`：

1. **Level 1 (`rmsnorm`)**：
   - 1 Block 负责 1 行（`gridDim.x = M`, `blockDim.x = 256`）；
   - Pass 1：跨步累加 `sum_sq += x[c] * x[c]` → 两级 Warp Shuffle 求整行平方和 → 算出 `inv_rms = rsqrtf(row_sq / N + eps)` 并经由 Shared Memory 广播给全 Block；
   - Pass 2：跨步写出 `y[c] = x[c] * inv_rms * gamma[c]`。
2. **Level 2 (`rmsnorm_vec4`)**：
   - 当 `N % 4 == 0` 时，用 `CONST_FLOAT4` 读取 `x` 和 `gamma`、用 `FLOAT4` 写回 `y`（非 4 倍数时回退到标量版 `rmsnorm`）。
   - **进阶思考**：对于 `N = 4096`、`blockDim.x = 256`，每个线程只负责 `4096 / 256 = 16` 个元素（仅 4 个 `float4`）！如果你把这 4 个 `float4` 直接缓存在线程的局部数组（寄存器）里，Pass 2 **完全不用再读一次 Global Memory 的 `x`**！试着测测寄存器缓存带来的带宽提升！
3. **Level 3 (`layernorm`)**：
   - 先用两级 Warp Shuffle 求行均值 `mean`，再求行方差 `var`，算出 `inv_std = rsqrtf(var + eps)`，最后写出 `(x[c] - mean) * inv_std * gamma[c] + beta[c]`。
4. **Level 4 (`layernorm_vec4`)**：
   - `float4` 向量化 LayerNorm（选做：尝试 Welford 单遍并行合并）。

---

## 四、构建、验证与性能实验

```bash
cmake --build --preset cuda-release --target lab08_rmsnorm_layernorm --parallel
./build/cuda-release/bin/lab08_rmsnorm_layernorm --verify
./build/cuda-release/bin/lab08_rmsnorm_layernorm --bench
```

---

## 五、常见坑与思考题

- **常见坑**：在 `N = 4096` 时，`gamma[0..4095]` 只有 16 KiB，几乎 100% 命中 L1/L2 Cache，所以我们的带宽计算公式按 `2 * M * N * 4B`（读 `x` + 写 `y`）统计。如果你的 `rmsnorm` 没有在 Pass 2 复用缓存且 `x` 放不下 L2，实际 HBM 读取会变成 `2 * read + 1 * write`，有效带宽上限会被压到理论值的 ~67%。
- **思考题**：对比 `--bench` 里 `rmsnorm_vec4` 与 `layernorm_vec4` 的耗时——这就是现代开源大模型（LLaMA、Qwen、DeepSeek）纷纷用 RMSNorm 替换 LayerNorm 的底层硬件原因之一。
