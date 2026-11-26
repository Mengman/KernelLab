# GPU 调试与性能剖析实战指南

> 写 CUDA Kernel 最忌讳“凭感觉瞎猜性能瓶颈”。NVIDIA 提供的三件套（`compute-sanitizer`、`nsys`、`ncu`）就是你的 X 光机。

---

## 一、先查错，再谈快：`compute-sanitizer`

当 `--verify` 报错、结果出现 `NaN`、或者 `CUDA_CHECK` 报 `illegal memory access` 时，**第一时间跑 `compute-sanitizer`**，不要靠肉眼猜：

```bash
# 1. 检查显存/共享内存越界、非法地址访问
compute-sanitizer --tool memcheck ./build/cuda-debug/bin/lab03_transpose_bank_conflict --verify

# 2. 检查共享内存数据竞争（比如漏写 __syncthreads()！）
compute-sanitizer --tool racecheck ./build/cuda-debug/bin/lab03_transpose_bank_conflict --verify --impl smem_pad

# 3. 检查未初始化显存读取
compute-sanitizer --tool initcheck ./build/cuda-debug/bin/lab03_transpose_bank_conflict --verify
```

> 提示：用 `cuda-debug` preset（含 `-lineinfo` / 调试符号）跑 `compute-sanitizer`，可以直接定位到出错的源码行号。

---

## 二、看宏观时间线：`nsys`（Nsight Systems）

当你怀疑瓶颈在 **H2D/D2H 拷贝、Kernel 启动开销（Launch Overhead）或流并行（Stream Overlap）** 时，用 `nsys` 看全局时间轴：

```bash
nsys profile -o trace_lab02 --stats=true \
    ./build/cuda-release/bin/lab02_elementwise_vec4 --bench --warmup 2 --iters 10
```

重点看输出表格中的：
- **CUDA API Summary**：`cudaLaunchKernel`、`cudaMemcpy` 占了多少时间？
- **CUDA GPU Kernel Summary**：真正的 Kernel 执行时间占比高吗？如果大量时间在空等（Gap），说明是 Launch Bound 或 Host 侧瓶颈。

---

## 三、显微镜看单个 Kernel：`ncu`（Nsight Compute）

每个 Lab 都内置了 `--profile --impl <name>`，只干净地跑一次目标 Kernel，专供 `ncu` 采集：

```bash
# 1. 快速看核心 Roofline 与瓶颈摘要（最常用，几秒跑完）
ncu --set default \
    ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem_pad

# 2. 完整剖析并导出 .ncu-rep（可拖回本地 Windows 的 Nsight Compute GUI 查看源码级热点）
ncu --set full -o report_lab03_smem_pad -f \
    ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem_pad

# 3. 精准只查共享内存 Bank Conflict（Lab 03 / Lab 10 / Lab 11 神器！）
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
    ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem
```

### 看懂 `ncu` 最关键的 5 个指标

| 指标区 | 你要问自己的问题 | 常见诊断 |
| :--- | :--- | :--- |
| **GPU Speed Of Light** (`SM %` vs `Memory %`) | 这个 Kernel 是**算力受限**还是**访存受限**？ | 两者都 >75% 接近硬件极限；两者都 <40% 通常是延迟隐藏不足（Occupancy 太低或指令依赖）。 |
| **Memory Workload Analysis** | Global Memory 每笔请求实际有效字节占比高吗？ | 看 **L1/TEX Global Load/Store Sectors per Request**：合并完美时一个 Warp 读 `float` = 128B = **4 Sectors**；若变成 32 Sectors，说明跨步访存（Uncoalesced）！ |
| **Shared Memory Bank Conflicts** | 共享内存读/写冲突次数是否为 0？ | `smem` 转置会产生大量冲突，加 `+1` Padding 或 XOR Swizzle 后应直接降为 `0`。 |
| **Warp State Statistics (Stall Reasons)** | Warp 大部分时间在等什么？ | `Stall Long Scoreboard` = 等显存（需要隐藏访存延迟/加缓存/预取）；`Stall Barrier` = 等 `__syncthreads()`；`Stall Math Pipe Throttle` = 算力管线打满（好现象！）。 |
| **Occupancy & Register Usage** | 每个线程用了多少寄存器？限制了活跃 Warp 数吗？ | 寄存器过多导致 SM 上同时驻留的 Block 太少，无法隐藏访存延迟。 |

---

## 四、反汇编看指令：`cuobjdump` / `nvdisasm`

想知道编译器到底有没有把你的代码编译成 `LDG.E.128`（float4 向量化读取）或 `HMMA.16816`（Tensor Core 乘加）？直接看 SASS 汇编：

```bash
cuobjdump -sass ./build/cuda-release/bin/lab02_elementwise_vec4 | grep -E "LDG\.E\.128|STG\.E\.128" | head -n 20
```
