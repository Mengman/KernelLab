# Lab 07：Safe Softmax 与 Online Softmax（FlashAttention 的数学心脏）

> **参考教材**：LeetCUDA 第 1.5 节（Softmax & Online Softmax）  
> **代码位置**：`labs/07_softmax_online/kernel.cu`  
> **地位**：从这一讲起正式进入 **Stage 2：LLM 核心算子实战**。Online Softmax 是读懂并手写 FlashAttention-2（Lab 12）的绝对前提！

---

## 一、第一性原理：为什么直接算 `exp(x)` 会炸成 `NaN`，又如何把 3 趟压成 2 趟？

对矩阵每一行向量 $x = (x_0, x_1, \dots, x_{N-1})$，Softmax 定义为：

$$y_i = \frac{e^{x_i}}{\sum_{j=0}^{N-1} e^{x_j}}$$

### 问题 1：数值溢出（Overflow）
FP32 最大表示约 $3.4 \times 10^{38} \approx e^{88.7}$。只要输入里出现一个 $x_i = 90.0$（本讲测试集故意包含了 `x ∈ [80, 120]`！），`expf(90.0f)` 立刻溢出成 `+Inf`，进而 `Inf / Inf = NaN`！

**Safe Softmax（经典 3 趟法）**：利用平移不变性，先减去该行最大值 $m = \max_j x_j$：

$$y_i = \frac{e^{x_i - m}}{\sum_{j=0}^{N-1} e^{x_j - m}}$$

这样所有指数输入都 $\le 0$，彻底杜绝上溢！但它需要**读取输入行 $x$ 三遍**：
1. 第 1 遍读 $x$：归约求行最大值 $m$；
2. 第 2 遍读 $x$：计算分母 $d = \sum_j e^{x_j - m}$；
3. 第 3 遍读 $x$：写出 $y_i = e^{x_i - m} / d$。

### 问题 2：能否把第 1 遍和第 2 遍合并成**单遍扫描**？—— Online Softmax！

NVIDIA 论文 *Online normalizer calculation for softmax* (Milakov & Gimelshein, 2018) 给出了一个拍案叫绝的递推公式。

假设我们已经扫描了前半段数据，手里握着两个状态量 $(m_{\text{old}}, d_{\text{old}})$（即前半段的最大值与以 $m_{\text{old}}$ 为基准的指数和）。现在新来了一个元素 $x$（或另一半数据块的状态 $(m_B, d_B)$）：

```cpp
struct MD {
    float m; // 当前已知最大值（初始为 -FLT_MAX）
    float d; // 当前以 m 为基准的指数和（初始为 0.0f）
};
```

合并两个状态 $A = (m_A, d_A)$ 和 $B = (m_B, d_B)$ 只需要三行数学：

$$m_{\text{new}} = \max(m_A, m_B)$$
$$d_{\text{new}} = d_A \cdot e^{m_A - m_{\text{new}}} + d_B \cdot e^{m_B - m_{\text{new}}}$$

**请停下来欣赏这行公式 10 秒钟！**
1. 当新来单个元素 $x$ 时，它等价于状态 $(x, 1.0)$；
2. 这个合并操作 `combine(A, B)` **同时满足交换律和结合律**！
3. **这意味着你可以直接用 Lab 04 学过的 Warp Shuffle 对 `(m, d)` 结构体做并行归约！**

```
单遍读取 x[0..N-1]：
  每个线程在寄存器内更新自己的 (m, d)
        |
        v  __shfl_xor_sync 交换 (other_m, other_d) 并用 combine() 合并！
  Block 内所有线程同步拿到整行的精确 (row_m, row_d)
        |
        v  第 2 遍读 x[0..N-1]，直接写出 y[i] = expf(x[i] - row_m) / row_d
```

原本要读 3 遍显存（3R + 1W），现在直接砍成 **2 遍（2R + 1W）**，显存流量立省 25%！（如果行长 $N$ 足够小能装进寄存器/SMEM，甚至只需 1R + 1W！）

---

## 二、问题规约与边界约定

- 输入/输出均为 `[M, N]` 行主序 FP32 矩阵，对每一行 $r \in [0, M)$ 独立计算 Softmax。
- **并行映射**：建议 **1 个 Block 负责 1 行**（`gridDim.x = M`，`blockDim.x = 256` 或 `512`），块内线程以步长 `blockDim.x` 协同扫描该行的 `N` 个元素（支持任意 `N`，包括 `N = 32, 777, 4096`）。
- **必过压力测试**：测试集包含 `8x4096_overflow`（`x ∈ [80, 120]`），任何未减最大值的实现都会直接产生 `NaN` 失败。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/07_softmax_online/kernel.cu`：

1. **Level 1 (`safe_2pass`)**：
   - 1 个 Block 处理 1 行：
     - Pass 1：每个线程跨步求局部 `max`，再用两级 Warp Shuffle 求整行最大值 `row_max`（通过 Shared Memory 广播给全 Block）；
     - Pass 2：每个线程跨步累加 `expf(x[c] - row_max)`，再两级 Warp Shuffle 求整行分母 `row_sum` 并广播；
     - Pass 3：跨步写出 `y[c] = expf(x[c] - row_max) / row_sum`。
2. **Level 2 (`online_1pass`)**：
   - 编写 `struct MD { float m; float d; };` 以及 `__device__ MD combine_md(MD a, MD b)`；
   - 编写 `warp_reduce_md(MD val)`：每轮分别对 `val.m` 和 `val.d` 调用 `__shfl_xor_sync(0xffffffffu, ..., offset)`，再调用 `combine_md`；
   - Pass 1 一边遍历该行一边维护 `(m, d)`，两级 Warp Shuffle 合并出整行 `(row_m, row_d)`；
   - Pass 2 直接写出 `y[c] = expf(x[c] - row_m) / row_d`（少读一整遍全局显存！）。
3. **Level 3 (`online_vec4`)**：
   - 在 Level 2 基础上，用 `CONST_FLOAT4` / `FLOAT4` 一次处理 4 个元素（当 `N % 4 != 0` 时用标量处理尾部，注意只有当行首地址 `x + r * N` 也是 16B 对齐——即 `N % 4 == 0`——时才走 `float4` 路径，否则安全回退到标量路径！）。

---

## 四、构建、验证与性能实验

```bash
cmake --build --preset cuda-release --target lab07_softmax_online --parallel
./build/cuda-release/bin/lab07_softmax_online --verify
./build/cuda-release/bin/lab07_softmax_online --bench
```

---

## 五、常见坑与思考题

- **常见坑 1（行首未对齐）**：`x` 的首地址是 256B 对齐的，但第 `r` 行的首地址 `x + r * N` 只有在 `N % 4 == 0` 时才保证 16B 对齐！如果 `N = 777`，第 1 行的首地址 `x + 777` 直接强转 `float4*` 会触发 `misaligned address` 崩溃！
- **常见坑 2（`expf(-FLT_MAX - (-FLT_MAX))`）**：在 `combine_md(a, b)` 中，如果某线程没有任何元素（初始 `m = -FLT_MAX, d = 0`），当 `a.m == -FLT_MAX && b.m == -FLT_MAX` 时，直接计算 `expf(a.m - new_m)` 可能会算出 `expf(0) = 1`，好在乘以 `d = 0` 还是 `0`，但若出现 `-Inf - (-Inf)` 就会变 `NaN`！稳妥做法：初始值设为 `m = -1e38f` 或在 `combine_md` 中对 `d == 0.0f` 特判直接返回另一方。
- **思考题**：为什么说 FlashAttention 本质上只是把 Online Softmax 的标量分母重缩放，顺手推广到了输出向量 $O$ 的重缩放？
