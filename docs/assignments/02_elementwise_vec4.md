# Lab 02：Elementwise 算子与 `float4` 128-bit 向量化访存

> **参考教材**：PMPP 5th Ed. 第 3 章 · LeetCUDA 第 1.2 节（Elementwise & 向量化访存）  
> **代码位置**：`labs/02_elementwise_vec4/kernel.cu`  
> **状态**：Level 1（`plain`）与 Level 2（`grid_stride`）已迁移自你的 P02；本讲你需要攻克 **Level 3：`vec4`**。

---

## 一、第一性原理：为什么标量访存会浪费指令槽？

在 Lab 01 中我们知道逐元素算子（Elementwise，例如本讲的 `o[i] = alpha * x[i] + beta * y[i]`）是典型的带宽受限算子。

当我们用标量方式写 `float vx = x[i];` 时：
- 每个线程发起一次 **32-bit（4 字节）** 加载指令 `LDG.E`；
- 一个 Warp（32 个线程）合计发起 1 条指令，拉回 `32 × 4B = 128B`（正好一条 L1 Cache Line / 4 个 32B Sector）。

如果我们让每个线程一次读写一个 `float4`（16 字节，对应 4 个连续 `float`）呢？

```
标量模式（1 thread = 1 float = 4B）:
  Warp 发射 4 次 LDG.E.32 指令  -->  处理 128 个 float（512B）
  需要 4× 的地址计算、循环控制、指令发射与 Load/Store Queue 槽位！

向量化模式（1 thread = 1 float4 = 16B）:
  Warp 仅发射 1 次 LDG.E.128 指令 --> 一次搬运 32 × 16B = 512B（4 条 Cache Line）！

  Lane 0          Lane 1          ...   Lane 31
 [f0 f1 f2 f3]   [f4 f5 f6 f7]         [f124 f125 f126 f127]
  <-- 16B -->     <-- 16B -->            <----- 16B ----->
```

**硬件收益**：
1. **指令数骤降 4 倍**：更少的整数地址计算指令、更少的 `LDG`/`STG` 发射压力。
2. **更高的内存级并行（MLP）**：单条 `LDG.E.128` 即可请求 4 个连续的 128B 缓存行，更容易把显存控制器喂饱，尤其在较小的 Grid 或稍复杂的 Elementwise 算子（如 GELU/SiLU/SwiGLU）中收益非常明显。

### 极其关键的对齐前提（Alignment）

硬件的 `LDG.E.128` / `STG.E.128` 指令**严格要求首地址是 16 字节对齐的**（即 `addr % 16 == 0`）。
- `cudaMalloc` 分配的显存首地址至少 256 字节对齐，因此 `x + 4 * idx` 天然 16 字节对齐！
- **危险坑点**：如果 `n` 不是 4 的倍数（例如 `n = 100003`），直接按 `float4` 读最后一个块会**越界访问** `x[100003]`！因此向量化 Kernel 必须分两部分处理：
  1. **主干部分**：前 `n_vec = n / 4` 个 `float4` 向量，用 `CONST_FLOAT4` / `FLOAT4` 处理；
  2. **尾部（Tail）部分**：剩余的 `n % 4` 个元素（索引 `4 * n_vec` 到 `n - 1`），用标量逐个补齐。

---

## 二、问题规约与边界约定

- **公式**：$o[i] = \alpha \cdot x[i] + \beta \cdot y[i]$，$i \in [0, n)$。
- **边界测试集**（`harness.cpp` 自动覆盖）：`n ∈ {0, 1, 3, 4, 5, 31, 255, 256, 257, 100003}`，且输出缓冲区预先填满哨兵值 `-9999.0f`，一旦漏写最后一个尾元素立刻抓现行。
- **可用辅助宏**（已在 `kernellab/common.cuh` 中定义）：
  ```cpp
  float4 vx = CONST_FLOAT4(x[idx]);  // 等价于 reinterpret_cast<const float4*>(&x[idx])[0]
  FLOAT4(o[idx]) = vo;
  ```

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/02_elementwise_vec4/kernel.cu`：

- **Level 1 (`plain`)**：✅ 已完成（每线程处理 1 元素）。
- **Level 2 (`grid_stride`)**：✅ 已完成（Grid-Stride 循环）。
- **Level 3 (`vec4`) —— 本讲 TODO**：
  1. 编写 `axpby_vec4_kernel`：
     - 令 `const std::size_t vec_n = n / 4;`；
     - 用 Grid-Stride 循环遍历向量下标 `v = start; v < vec_n; v += stride`，用 `CONST_FLOAT4(x[v * 4])` 和 `CONST_FLOAT4(y[v * 4])` 一次读取 4 个 `float`，分别计算 `.x, .y, .z, .w`，再打包写回 `FLOAT4(o[v * 4])`；
     - 在尾部处理剩余的 `n % 4` 个元素（例如让 `const std::size_t tail_idx = vec_n * 4 + start; if (tail_idx < n) ...`，注意仅需前 3 个线程即可覆盖所有可能的余数！）。
  2. 在 `launch_axpby_vec4` 中合理计算 Grid 大小并调用 `CUDA_KERNEL_CHECK()`，返回 `kernellab::LabStatus::Ok`。

---

## 四、构建、验证与反汇编检验

```bash
cmake --build --preset cuda-release --target lab02_elementwise_vec4 --parallel

# 1. 验证全部边界规模（尤其 1, 3, 5, 100003 的尾部处理）
./build/cuda-release/bin/lab02_elementwise_vec4 --verify

# 2. 用 memcheck 确认 float4 没有任何越界读写
compute-sanitizer --tool memcheck ./build/cuda-release/bin/lab02_elementwise_vec4 --verify --impl vec4

# 3. 对比 plain / grid_stride / vec4 的带宽
./build/cuda-release/bin/lab02_elementwise_vec4 --bench

# 4. 亲眼验证编译器确实生成了 128-bit 访存指令！
cuobjdump -sass ./build/cuda-release/bin/lab02_elementwise_vec4 | grep -E "LDG\.E\.128|STG\.E\.128" | head -n 10
```

---

## 五、常见坑与思考题

- **常见坑**：把 `grid_size` 按 `n / 4` 计算后，如果 `n = 3`，则 `n / 4 == 0`！此时如果不保证至少启动 1 个 Block，尾部 3 个元素根本没线程去算！
- **思考题 1**：如果 `n = 32M` 时 `vec4` 与 `plain` 的有效带宽几乎差不多（都接近 90% D2D 上限），这说明了什么？什么情况下 `vec4` 会拉开更明显的优势？（提示：观察 `ncu` 里的 `Issued Instructions` 数量，以及将 `float` 换成 `half` 时每次标量读只有 2 字节！）
- **思考题 2**：为什么不能对任意偏移的指针（比如 `x + 1`）直接强转 `float4*`？如果遇到非 16 字节对齐的输入数组，工程上一般怎么处理？
