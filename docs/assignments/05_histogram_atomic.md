# Lab 05：原子直方图与共享内存私有化（Privatization）

> **参考教材**：PMPP 5th Ed. 第 9 章（Parallel Histogram）· LeetCUDA 第 1.3 节（Histogram）  
> **代码位置**：`labs/05_histogram_atomic/kernel.cu`

---

## 一、第一性原理：当“并行”变成“在同一个门前排长队”

直方图统计（Histogram）是最经典的 **Scatter（散射写）** 问题：输入是 1600 万个取值在 `[0, 255]` 的整数，我们要统计每个桶（Bin）各出现了多少次。

直接写 `hist[val]++` 会发生严重的数据竞争（Read-Modify-Write 丢失更新），因此必须用原子操作 `atomicAdd(&hist[val], 1)`。

但是，原子操作本质上是**硬件对同一地址的串行化锁**：
- 如果 10 万个线程同时执行 `atomicAdd(&d_hist[val], 1)`：
  - 当数据是**均匀分布**（256 个桶雨露均沾）时，L2 Cache 原子单元还能勉强吞吐；
  - 当数据是**高度倾斜的热点分布**（例如全图都是黑色像素，`val ∈ {0, 1, 2, 3}`）时，全 GPU 成千上万个线程全部挤在 **Global Memory / L2 的 4 个地址上排单队**！吞吐量直接雪崩。

### 破局之道：共享内存私有化（Privatization）

与其让全 GPU 几万个线程一起抢 1 份全局直方图，不如**给每个 Block 在极高速的 Shared Memory 里配一份私有直方图 `__shared__ uint32_t s_hist[256]`**（仅占 1 KiB！）：

```
                 全局直方图（1份，竞争惨烈）
                   d_hist[0..255]
                     ^        ^
          最终仅合并 1 次！   最终仅合并 1 次！
         (atomicAdd × 256)   (atomicAdd × 256)
                |                 |
      [Block 0 私有副本]   [Block 1 私有副本]  ...
       s_hist[0..255]       s_hist[0..255]
      (仅块内 256 线程竞争，在片内高速 SRAM 完成!)
```

**收益量化**：
1. 原子操作的物理位置从片外 Global/L2 搬到了片内 Shared Memory，单次原子延迟暴降一个数量级；
2. 竞争规模从“全 GPU 几万线程”缩小到“单个 Block 256 线程”；
3. 结合 **Grid-Stride + 粗化（每个 Block 处理大量元素）**，最终合并到 Global Memory 的原子操作次数仅为 `GridSize × 256`，几乎可以忽略不计！

---

## 二、问题规约与边界约定

- 输入 `d_in`：`n` 个 `uint32_t`，保证每个值都在 `[0, 255]` 范围内。
- 输出 `d_hist`：长度为 `256` 的 `uint32_t` 数组（harness 每次启动前已清零）。
- **魔鬼测试集**：`harness.cpp` 不仅测 `uniform`（均匀分布），还特意测了 `hotspot_4bins`（全部落在 0..3）和 `single_bin_all0`（全部是 0）——**`--bench` 会把 `uniform` 和 `hotspot4` 同屏对比**，让你亲眼看到全局原子在热点分布下的崩溃，以及私有化后的稳如泰山！

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/05_histogram_atomic/kernel.cu`：

1. **Level 1 (`global_atomic`)**：
   - Grid-Stride 循环读取 `uint32_t v = d_in[i];`，直接执行 `atomicAdd(&d_hist[v], 1u);`。
2. **Level 2 (`smem_privatized`)**：
   - 声明 `__shared__ uint32_t s_hist[kNumBins];`（`blockDim.x = 256` 正好 1 线程负责 1 个桶！）；
   - **第一步**：并行清零 `s_hist[threadIdx.x] = 0u; __syncthreads();`；
   - **第二步**：Grid-Stride 读取 `d_in[i]`，在共享内存上执行 `atomicAdd(&s_hist[v], 1u);`；
   - **第三步**：`__syncthreads();` 后，把私有副本合并到全局：`if (s_hist[threadIdx.x] > 0) atomicAdd(&d_hist[threadIdx.x], s_hist[threadIdx.x]);`。
3. **Level 3 (`smem_vec4`)**：
   - 使用 `reinterpret_cast<const uint4*>(d_in)`（一次读 4 个 `uint32_t` = 16B）做主干循环，对 `.x, .y, .z, .w` 分别更新 `s_hist`，并处理 `n % 4` 尾部元素。

---

## 四、构建、验证与热点对照实验

```bash
cmake --build --preset cuda-release --target lab05_histogram_atomic --parallel
./build/cuda-release/bin/lab05_histogram_atomic --verify
./build/cuda-release/bin/lab05_histogram_atomic --bench
```

---

## 五、常见坑与思考题

- **常见坑**：共享内存**不会**自动清零！如果漏了 `s_hist[tid] = 0; __syncthreads();`，结果会带上上一个 Block 留下的脏数据；同样，最终合并前漏掉 `__syncthreads();` 会导致只统计了一半数据（用 `compute-sanitizer --tool racecheck` 一抓一个准）。
- **思考题 1**：如果输入数据**全部等于 0**（`single_bin_all0`），哪怕用了 `smem_privatized`，Block 内的 256 个线程仍然全在抢 `s_hist[0]`。PMPP 第 9 章介绍了什么技巧可以进一步缓解单桶极端热点？（提示：在循环内连续读到相同值时，用**寄存器聚合 Aggregation** 攒起来再一次 `atomicAdd`！）
- **思考题 2**：为什么在 `smem_privatized` 中，Grid 大小（启动多少个 Block）不宜过大也不宜过小？估算一下在 5090D / GB10 上大约启动多少个 Block 最合适。
