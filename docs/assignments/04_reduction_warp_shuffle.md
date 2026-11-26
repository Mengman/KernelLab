# Lab 04：并行归约、Warp Shuffle 与向量点积

> **参考教材**：PMPP 5th Ed. 第 10 章（Reduction）· LeetCUDA 第 1.4 节（Reduce & Dot Product）  
> **代码位置**：`labs/04_reduction_warp_shuffle/kernel.cu`

---

## 一、第一性原理：从 $O(N)$ 串行到 $O(\log N)$ 并行树，再到寄存器直连

求一个 1600 万元素数组的和（Sum）或点积（Dot Product），串行 CPU 需要 1600 万步；在 GPU 上我们把它拆成两层：
1. **网格层（Grid-Stride 局部累加）**：每个线程先把分给自己的几千个元素在**寄存器**里串行加成一个标量 `sum`（零同步、零显存写！）；
2. **块内归约（Block Reduce）**：把一个 Block 内 256 个线程手里的 `sum` 合并成 1 个值，最后由线程 0 用一次 `atomicAdd(d_out, block_sum)` 汇总到全局结果。

### 为什么 Shared Memory 树形归约要“反向跨步”？

假设一个 Block 有 8 个线程，存在 `sdata[0..7]` 里：

```
❌ 错误的相邻配对（交错寻址）：
  step 1: tid=0,2,4,6 干活，tid=1,3,5,7 发呆 -> 同一个 Warp 内一半线程分叉发散，且产生 Bank Conflict！

✅ 正确的顺序寻址（Sequential Addressing）：
  stride = blockDim.x / 2, ..., 1:
  [s0] [s1] [s2] [s3] | [s4] [s5] [s6] [s7]
    |    |    |    |      /    /    /    /
    +----+----+----+-----+    /    /    /     stride = 4: 连续线程 tid=0..3 活跃！
  [s0+4][s1+5][s2+6][s3+7]
    |     |      /     /                      stride = 2: 连续线程 tid=0..1 活跃！
  [s0+2+4+6][s1+3+5+7]
    |          /                              stride = 1: tid=0 得出最终和！
```

### 更进一步：Warp Shuffle（寄存器到寄存器直连！）

当归约缩小到一个 Warp（32 个线程）以内时，还要把数据写进 Shared Memory、做 `__syncthreads()`、再读出来吗？**完全不需要！**

NVIDIA GPU 提供了 **Warp Shuffle 指令**（如 `__shfl_xor_sync(0xffffffffu, val, offset)`），允许同一个 Warp 里的 32 个线程**直接交换寄存器里的数值**，既不占 Shared Memory，也不需要 `__syncthreads()`：

```
蝶形异或归约（__shfl_xor_sync，以 4 线程为例）：
  初始：  lane0=a   lane1=b   lane2=c   lane3=d
  offset=2: (0^2, 1^3) -> lane0=a+c  lane1=b+d  lane2=a+c  lane3=b+d
  offset=1: (0^1, 2^3) -> 全部 lane 都拿到了 a+b+c+d！（顺带完成广播！）
```

于是整个 Block（最多 1024 线程 = 32 个 Warp）的归约变得极其优雅——**两级 Warp Shuffle**：
1. 每个 Warp 各自做一次 `warp_reduce_sum(val)`（5 条指令，无 SMEM）；
2. 每个 Warp 的 `lane_id == 0` 把本 Warp 的和写入极小的 `__shared__ float warp_sums[32]`；
3. `__syncthreads()` 后，仅由 **Warp 0**（`warp_id == 0`）把 `warp_sums[lane_id]` 读回寄存器，再做一次 `warp_reduce_sum`！
4. `tid == 0` 调用 `atomicAdd(d_out, block_sum)`。

> 提示：`kernellab/common.cuh` 已经为你写好了 `warp_reduce_sum(float)` 和 `warp_reduce_max(float)`，鼓励你**先自己手写一遍理解原理**，之后在 Stage 2 直接复用！

---

## 二、问题规约与边界约定

- **归约求和**：$\text{out}[0] = \sum_{i=0}^{n-1} \text{in}[i]$（调用前 harness 已将 `d_out[0]` 清零）。
- **向量点积**：$\text{out}[0] = \sum_{i=0}^{n-1} a[i] \cdot b[i]$。
- **边界测试集**：`n ∈ {1, 3, 31, 32, 33, 255, 256, 1025, 100003}`。
- **极其容易踩的坑**：当 `blockDim.x = 256`（即只有 8 个 Warp）时，第 2 级归约里 Warp 0 的 `lane_id = 8..31` 对应不存在的 Warp——读取 `warp_sums` 前**必须清零（`lane_id < num_warps ? warp_sums[lane_id] : 0.0f`）**，否则会把垃圾值加进去！

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/04_reduction_warp_shuffle/kernel.cu`：

1. **Level 1 (`sum_smem`)**：
   - 使用 256 线程的 Block，先用 Grid-Stride 循环累加到寄存器 `local_sum`，写入 `__shared__ float sdata[256]`；
   - 用顺序寻址树形归约（`stride = 128, 64, ..., 1` + `__syncthreads()`），最后 `tid == 0` 做 `atomicAdd(d_out, sdata[0])`。
2. **Level 2 (`sum_warp_shuffle`)**：
   - 保持同样的 Grid-Stride 寄存器累加，把块内归约升级为 **两级 Warp Shuffle**（仅需 `__shared__ float warp_sums[32]`）。
3. **Level 3 (`dot_warp_shuffle`)**：
   - 将内层循环从 `local_sum += in[i]` 改为 `local_sum += a[i] * b[i]`（算子融合：无需先生成临时乘积数组再求和，省掉 2 次显存读写！）。
4. **Level 4 (`dot_vec4`)**：
   - 用 `CONST_FLOAT4` 一次读取 4 对 `(a, b)` 并在寄存器内做 4 次乘加，妥善处理 `n % 4` 尾部，再做两级 Warp Shuffle！

---

## 四、构建、验证与性能实验

```bash
cmake --build --preset cuda-release --target lab04_reduction_warp_shuffle --parallel
./build/cuda-release/bin/lab04_reduction_warp_shuffle --verify
./build/cuda-release/bin/lab04_reduction_warp_shuffle --bench
```

---

## 五、常见坑与思考题

- **常见坑**：忘记 `d_out` 的清零责任（本 lab 由 harness 负责清零，但在真实项目里不要假设输出显存是 0）；或者启动的 Grid 太大（例如 `n / 256 = 65536` 个 Block），导致上万次全局 `atomicAdd` 竞争！对于 16M 元素，Grid 启动 **256 ~ 1024 个 Block**（约为 SM 数量的 4–8 倍）配合 Grid-Stride 往往是最优的。
- **思考题 1**：为什么 `__shfl_xor_sync` 的第一个参数叫 `mask`（`0xffffffffu`）？如果在一个 `if (tid < n)` 分支里调用 `__shfl_xor_sync(0xffffffffu, ...)` 且 Warp 内有部分线程没进入 `if`，会发生什么未定义行为？
- **思考题 2**：我们为什么在 `harness.cpp` 里给 10 万元素的 FP32 归约设置了 `atol=1e-2` 而不是 `1e-6`？浮点加法满足结合律吗？每次运行 `atomicAdd` 顺序不同会导致结果最后几位有微小抖动吗？
