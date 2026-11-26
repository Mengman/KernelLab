# Lab 12：FlashAttention-2（IO-Aware 分块注意力与在线重缩放）

> **参考教材**：LeetCUDA 第 4 章（FlashAttention-2）· Dao et al., *FlashAttention-2* (2023)  
> **代码位置**：`labs/12_flash_attention/kernel.cu`  
> **地位**：本讲是 Stage 2 的皇冠明珠——它把 **Lab 07 的 Online Softmax** 与 **Lab 10 的分块 Tiling** 完美合体，彻底解决了长上下文 Transformer 的显存墙！

---

## 一、第一性原理：标准 Attention 究竟慢在哪里？

缩放点积注意力（Scaled Dot-Product Attention）定义为：

$$S = \frac{Q K^T}{\sqrt{d}} \in \mathbb{R}^{N \times N}, \qquad P = \text{Softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

其中 $Q, K, V, O \in \mathbb{R}^{N \times d}$（多头批处理形状为 `[B, H, N, d]`）。

**标准拆开写的致命缺陷（$O(N^2)$ 显存墙）**：
1. 算 $S = Q K^T$，把巨大的 $N \times N$ 矩阵写回 HBM；
2. 读回 $S$ 做 Softmax，把巨大的 $P$ 写回 HBM；
3. 读回 $P$ 乘以 $V$ 得到 $O$。

当上下文长度 $N = 32768$ 时，单个 Head 的 $S$ 矩阵就高达 **4 GiB**！不仅爆显存，而且反复读写 HBM 让 GPU 算力 90% 的时间都在空等。

### FlashAttention-2 的绝妙破局：全程不把 $S$ 和 $P$ 落盘 HBM！

核心思想：**沿 $Q$ 的序列维度拆外循环（Split-Q，不同 Block 彻底并行，无需同步！），沿 $K, V$ 的序列维度拆内循环（每次只搬一块 $B_c \times d$ 进片内 SRAM）**，并用 **Online Softmax 重缩放公式** 动态修正局部输出 $O$！

```
外循环（并行分配给不同 Block）：每个 Block 负责一块 Q_i (B_r × d)，常驻 SMEM/寄存器！
  初始化该块每行的运行状态：
    m_i = -inf      (历史最大分数)
    l_i = 0         (历史指数分母和)
    O_i = 0         (未归一化的累积输出向量，形状 B_r × d)

  内循环 j = 0 .. N/B_c - 1（沿 K, V 序列流式滑过）：
    1. 搬运 K_j (B_c × d) 和 V_j (B_c × d) 进 Shared Memory
    2. 在片内计算小块分数 S_ij = Q_i * K_j^T / sqrt(d)      (大小仅 B_r × B_c，极小！)
    3. 计算本块行最大 m_tile = rowmax(S_ij)，更新全局最大：
         m_new = max(m_i, m_tile)
    4. 计算缩放系数 alpha = exp(m_i - m_new)
       计算本块局部指数权重 P_tilde = exp(S_ij - m_new)
    5. 用新基准重缩放旧状态并累加新块贡献：
         l_new = alpha * l_i + rowsum(P_tilde)
         O_i   = alpha * O_i + P_tilde * V_j        <-- 魔法就在这里！
         m_i = m_new,  l_i = l_new

  循环结束，最后统一除一次分母（FlashAttention-2 关键优化，省去内循环除法！）：
    O_i = O_i / l_i  -->  写回 Global Memory！
```

**停下来核对一下代数恒等式！**
为什么内循环里不除以 $l_i$，只在最后除一次 $l_i$ 就完全等价于全局精确 Softmax？
因为我们在整个内循环中维护的不变量是：

$$O_i^{(j)} = \sum_{t=0}^{(j+1)B_c - 1} e^{S_{i,t} - m_i^{(j)}} V_t, \qquad l_i^{(j)} = \sum_{t=0}^{(j+1)B_c - 1} e^{S_{i,t} - m_i^{(j)}}$$

每当 $m_i$ 更新成更大的 $m_{\text{new}}$，旧的 $O_i$ 和 $l_i$ 同时乘以修正因子 $e^{m_i - m_{\text{new}}}$，就把所有历史项的指数基准**精确对齐**到了 $m_{\text{new}}$！直到扫完整个 $K, V$，最后只需一步 $O_i / l_i$，分子分母的 $e^{-m_{\text{final}}}$ 恰好构成全局精确 Softmax！

**显存复杂度**：从 $O(N^2)$ 直接降至 **$O(N)$**（零中间矩阵落盘）！

---

## 二、问题规约与边界约定

- 本讲为让你 **100% 聚焦 FlashAttention-2 的分块与在线重缩放算法**（不与 FP16 MMA 寄存器布局耦合），采用 **FP32 连续张量** `Q, K, V, O`，形状 `[B, H, N, d]`（固定 `d = 64`，非因果掩码）。
- 验证形状：`{B=1,H=1,N=64,d=64}`, `{B=2,H=2,N=128,d=64}`, `{B=2,H=4,N=256,d=64}`；
- 基准测试：`B=4, H=8, N=1024, d=64`（可通过 `--size 2048` 或 `--size 4096` 体验长序列下 FlashAttention 对 Naive 的碾压！）。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/12_flash_attention/kernel.cu`：

1. **Level 1 (`naive`)**：
   - 先写一个最直白的参考 GPU Baseline（例如 1 个线程或 1 个 Warp 负责计算 `O[b, h, row, :]`：先遍历所有 `j=0..N-1` 求最大分数 `max_s`，再遍历一次求指数和与加权累加 `V`，无 Shared Memory 分块），用于验证你对 `[B, H, N, d]` 四维偏移的理解，并提供直观的性能对照基线！
2. **Level 2 (`flash_v2`)**：
   - **Grid 映射**：`dim3 grid(div_ceil(N, Br), B * H)`（`blockIdx.y` 定位 `(b, h)` 头，`blockIdx.x` 定位第几个 $Q$ 块！）；
   - 推荐入门参数：`Br = 32, Bc = 32, d = 64`，每个 Block 启动 `32` 线程（1 Warp，每线程管 $Q$ 的 1 行）或 `128` 线程（4 Warp，每 Warp 管 8 行，或 `Br = 64, Bc = 32`）；
   - 声明共享内存 `s_q[Br][64]`、`s_k[Bc][64]`、`s_v[Bc][64]`（共约 24 KiB，任何 GPU 都轻松装下！）；
   - 把 `Q_i` 一次性搬入 `s_q`（或各线程寄存器），内循环沿 `j = 0; j < N; j += Bc` 搬入 `s_k` 与 `s_v`，严格按照上面的 FlashAttention-2 五步公式维护 `m_i, l_i, O_i[64]`，最后除以 `l_i` 写回 `d_o`！
3. **Level 3 (`flash_v2_opt`)**：
   - 在 Level 2 基础上优化：
     - 使用 `float4` 向量化加载 `Q, K, V` 进共享内存与点积计算；
     - 合理调整 `Br, Bc` 与线程数（如 `Br = 64, Bc = 64` 或每线程多列协同 + Warp Shuffle），观察 `ncu` 中 HBM 流量与算力利用率的变化！

---

## 四、构建、验证与长序列对照实验

```bash
cmake --build --preset cuda-release --target lab12_flash_attention --parallel
./build/cuda-release/bin/lab12_flash_attention --verify
./build/cuda-release/bin/lab12_flash_attention --bench
# 挑战长序列 N=2048，观察 FlashAttention-2 的巨大优势！
./build/cuda-release/bin/lab12_flash_attention --bench --size 2048
```

---

## 五、常见坑与思考题

- **常见坑 1（忘记乘 `1 / sqrt(d)`）**：`scale = rsqrtf(static_cast<float>(d))`（当 `d = 64` 时正好是 `0.125f`），别漏乘！
- **常见坑 2（`O_i` 数组过大导致寄存器溢出）**：如果 1 个线程独自在栈上开 `float acc[64]`，会直接吃掉 64 个寄存器，导致严重 Register Spill。**优化思路**：让一个 Warp 内的 4 个或 8 个线程协同负责 1 行的 `d = 64` 个维度（每人只需 8~16 个寄存器！），用分段 Warp Shuffle 求点积和！
- **思考题**：如果想给本讲加上 **Causal Mask（自回归因果掩码，只看 $j \le i$）**，在内循环遍历 $K_j, V_j$ 时，哪些块可以直接 `break` 跳过（白捡近 2 倍加速！）？哪些对角块需要在 Softmax 前把 $j > i$ 的分数置为 $-\infty$？
