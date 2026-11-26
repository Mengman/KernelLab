# Lab 06：并行前缀和（Scan）—— Kogge-Stone、Blelloch 与多块层次扫描

> **参考教材**：PMPP 5th Ed. 第 11 章（Prefix Sum / Scan）  
> **代码位置**：`labs/06_scan_prefix_sum/kernel.cu`

---

## 一、第一性原理：看似完全串行的依赖，如何拆成高度并行？

**包含前缀和（Inclusive Prefix Sum / Scan）** 定义为：

$$y[i] = \sum_{j=0}^{i} x[j], \quad i = 0, 1, \dots, n-1$$

例如输入 `[3, 1, 7, 0, 4, 1, 6, 3]`，输出 `[3, 4, 11, 11, 15, 16, 22, 25]`。
它是 GPU 上流压缩（Stream Compaction）、基数排序（Radix Sort）、稀疏矩阵构建、MoE Token 路由偏移计算等无数算法的基石。

初看之下，$y[i] = y[i-1] + x[i]$ 似乎每一步都强依赖上一步，完全没法并行。但利用**加法结合律**，GPU 上诞生了两种截然不同的经典算法：

### 1. Kogge-Stone 算法（步骤极少，但“总功”略多）

每一轮 `stride = 1, 2, 4, 8, ...`，所有满足 `tid >= stride` 的线程**同时**把左边距离 `stride` 的值加到自己身上：

```
输入:      [x0]  [x1]  [x2]  [x3]  [x4]  [x5]  [x6]  [x7]
stride=1:  [x0] [0..1][1..2][2..3][3..4][4..5][5..6][6..7]
stride=2:  [x0] [0..1][0..2][0..3][1..4][2..5][3..6][4..7]
stride=4:  [x0] [0..1][0..2][0..3][0..4][0..5][0..6][0..7]  <-- 仅 log2(N) 步完成！
```

- **步数（Span）**：$\log_2 N$（极低延迟！）
- **总加法次数（Work）**：$O(N \log_2 N)$（比串行 $O(N)$ 多做了 $\log_2 N$ 倍无用功，在资源紧张时影响能效）。
- **极其关键的同步坑**：不能直接写 `s[tid] += s[tid - stride];`，因为相邻线程可能在读旧值前被别人覆盖！必须分成两步：**先读到寄存器 `val = s[tid - stride];` → `__syncthreads();` → 再写 `s[tid] += val; __syncthreads();`**（或者用双缓冲 `ping/pong` 共享内存数组）。

### 2. Blelloch（Brent-Kung 思想）工作高效算法：$O(N)$ 总功！

Blelloch 把前缀和拆成一棵优雅的二叉树两趟遍历（天然算出 **Exclusive Scan**，最后每个位置 `+ orig_val` 即得 Inclusive Scan）：

```
【Up-Sweep 上扫（归约阶段）：建立部分和树】
  初始:       [3]   [1]   [7]   [0]   [4]   [1]   [6]   [3]
  stride=1:    3    [4]    7    [7]    4    [5]    6    [9]
  stride=2:    3     4     7   [11]    4     5     6   [14]
  stride=4:    3     4     7    11     4     5     6   [25]  <-- 根节点存总和!

【Down-Sweep 下扫（分发阶段）：根节点置 0，父节点值传给左子，父+原左子传给右子】
  置零根:      3     4     7    11     4     5     6    [0]
  stride=4:    3     4     7    [0]    4     5     6   [11]
  stride=2:    3    [0]    7    [4]    4   [11]    6   [16]
  stride=1:   [0]   [3]   [4]  [11]  [11]  [15]  [16]  [22]  <-- Exclusive Scan!
  + 原输入:   [3]   [4]  [11]  [11]  [15]  [16]  [22]  [25]  <-- Inclusive Scan!
```

- **总功（Work）**：仅 $2(N-1) = O(N)$，与最优串行算法同阶！

### 3. 跨越单块限制：多 Block 层次扫描（Three-Pass Hierarchical Scan）

当 $N = 1{,}000{,}003$ 时，单个 Block 装不下，拆成三步（经典的 **Scan-Scan-Add**）：
1. **Pass 1（块内扫描）**：把数组切成若干大小为 `B`（如 512 或 1024）的块，每个 Block 独立做块内 Inclusive Scan，同时把本块的最后一个元素（即本块总和）写进辅助数组 `block_sums[blockIdx.x]`；
2. **Pass 2（块和扫描）**：对 `block_sums` 本身做前缀和（如果块数 > 1024，递归调用自己即可！）；
3. **Pass 3（统一加偏移）**：对于第 `b > 0` 个块里的所有元素，统一加上 `scanned_block_sums[b - 1]`！

---

## 二、问题规约与边界约定

- 使用 `int32_t` 精确整数检验（零浮点误差干扰）。
- Level 1 (`kogge_stone`) 与 Level 2 (`blelloch`) 要求支持任意单块规模 $1 \le n \le 1024$（注意：**包含非 2 的幂**如 `1, 17, 255`！）。
- Level 3 (`multiblock`) 要求支持任意大数组（测试集涵盖 `1025, 4096, 65537, 1000003`）。

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/06_scan_prefix_sum/kernel.cu`：

1. **Level 1 (`kogge_stone`)**：
   - 启动 `<<<1, 1024>>>`，把 `d_in[tid]`（越界补 `0`）加载到 `__shared__ int32_t s[1024]`；
   - 按 `stride = 1, 2, 4, ..., 512` 循环，严格注意“先读 → 同步 → 再写 → 同步”；
   - 将 `s[tid]` 写回 `d_out[tid]`（仅 `tid < n`）。
2. **Level 2 (`blelloch`)**：
   - 将输入补零填充到 `1024`（2 的幂），保存 `int32_t orig = (tid < n) ? d_in[tid] : 0;`；
   - 实现 Up-Sweep → `if (tid == 0) s[1023] = 0;` → Down-Sweep 得到 Exclusive Scan；
   - 写回 `d_out[tid] = s[tid] + orig`（仅 `tid < n`）。
3. **Level 3 (`multiblock`)**：
   - 复用你的单块 Scan Kernel，写出经典的 **三趟（支持递归）Scan-Scan-Add**！
   - 提示：辅助缓冲区 `d_block_sums` 可以在 `launch_scan_multiblock` 中用 `kernellab::DeviceBuffer<int32_t>`（RAII 自动释放）分配。

---

## 四、构建、验证与性能实验

```bash
cmake --build --preset cuda-release --target lab06_scan_prefix_sum --parallel
./build/cuda-release/bin/lab06_scan_prefix_sum --verify
compute-sanitizer --tool racecheck ./build/cuda-release/bin/lab06_scan_prefix_sum --verify
./build/cuda-release/bin/lab06_scan_prefix_sum --bench
```

---

## 五、常见坑与思考题

- **常见坑**：Blelloch Down-Sweep 时忘记把根元素 `s[B - 1]` 置 0；或在 Up/Down-Sweep 中把 `stride` 的循环终止条件写错一位，导致前一半正确、后一半全错。
- **思考题 1**：观察 Blelloch 在 `stride = 16, 32, 64` 时的共享内存访问下标——它有没有 Bank Conflict？如何通过把下标加上 `idx >> 5`（每 32 个元素插 1 个空位）来彻底消除？
- **思考题 2**：三趟多块 Scan 把全局显存读了两遍、写了两遍（共 $4N$ 访存，带宽利用率理论上限 ~50%）。了解现代工业库 CUB `DeviceScan` 是如何用 **Decoupled Look-back（单趟解耦回看）** 把访存压回 $2N$ 的。
