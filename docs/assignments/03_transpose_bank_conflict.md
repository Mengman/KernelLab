# Lab 03：矩阵转置 —— 彻底分清 Global 合并访存与 Shared Bank Conflict

> **参考教材**：PMPP 5th Ed. 第 5–6 章 · LeetCUDA 第 1.6 节（Transpose）  
> **代码位置**：`labs/03_transpose_bank_conflict/kernel.cu`  
> **核心地位**：这是整个第一阶段**最重要的一课**。写完并测懂这一讲，你对 GPU 存储层级的理解会直接跨上一个台阶。

---

## 一、第一性原理：两个极易混淆的硬件概念

在开始写代码前，我们必须把 GPU 上**物理位置完全不同、工作机制完全相反**的两件事彻底拆开：

| 对比维度 | Global Memory 合并访存（Coalescing） | Shared Memory Bank 冲突（Bank Conflict） |
| :--- | :--- | :--- |
| **物理位置** | 片外显存（GDDR7 / HBM / 统一内存）+ L1/L2 Cache | SM 片内极高速 SRAM（延迟仅 ~20 cycles） |
| **硬件最小传输单元** | **32B Sector**（4 个 Sector 组成 128B Cache Line） | **32 个独立 Bank，每个 Bank 宽 4 Bytes（1 个 `float`）** |
| **Warp 怎么访问最快** | 32 个线程访问**地址相邻**的 32 个 `float`（落在同一条 128B Line 里，只需 4 个 Sector） | 32 个线程访问**32 个不同 Bank**（地址步长不是 32 的倍数即可，连续访问 `stride=1` 正好 1 对 1 命中 32 个 Bank！） |
| **怎么访问最慢（踩雷）** | **跨步访问**（如 `A[tx][col]`，相邻线程地址相差 `N × 4B`）：32 个线程落进 32 个不同 Sector，**带宽瞬间腰斩甚至跌成 1/8~1/32**！ | **步长为 32 的倍数**（如 `smem[tx][col]` 且行宽为 32）：32 个线程全挤进 **Bank 0** 排队，**延迟直接放大 32 倍**！ |

### 一张图彻底看懂！

假设行主序（Row-Major）矩阵 `A` 宽为 `N = 1024`，一个 Warp 的 32 个线程编号 `tx = 0..31`：

```
【Global Memory 视角】
  (A) 合并访问 A[row][tx]（极快！只需 4 个 32B Sector = 128B）：
      tx=0 -> A[row][0]  |
      tx=1 -> A[row][1]  |==> 紧紧挨在同一段 128B 连续地址里，一次搬回！
      ...                |
      tx=31-> A[row][31] |

  (B) 跨步访问 A[tx][col]（极慢！需要 32 个独立 Sector = 1024B，有效利用率仅 12.5%！）：
      tx=0 -> addr 0      (Sector 0  搬 32B，只用 4B，扔掉 28B)
      tx=1 -> addr 4096   (Sector 128 搬 32B，只用 4B，扔掉 28B)
      ...
      tx=31-> addr 126976 (Sector 3968 搬 32B，只用 4B，扔掉 28B)

【Shared Memory 视角：32 个 Bank 像 32 个银行窗口】
  地址 addr 落在哪个窗口？  bank_id = (addr_in_floats) % 32

  __shared__ float tile[32][32];       // 行宽 = 32（大坑！）
    tile[0][0]  -> Bank 0
    tile[1][0]  -> Bank 0  <-- 32 个线程读同一列 tile[tx][c]，
    tile[2][0]  -> Bank 0      全部堵在 Bank 0 窗口排长队！（32-way Bank Conflict）
    ...
    tile[31][0] -> Bank 0

  __shared__ float tile[32][33];       // 行宽 = 33（仅多加 1 列 Padding！）
    tile[0][0]  -> (0*33 + 0) % 32 = Bank 0
    tile[1][0]  -> (1*33 + 0) % 32 = Bank 1  <-- 32 个线程均匀分散到
    tile[2][0]  -> (2*33 + 0) % 32 = Bank 2      Bank 0 ~ Bank 31！
    ...                                          同一拍全部并行服务！（0 Conflict！）
    tile[31][0] -> (31*33+ 0) % 32 = Bank 31
```

### 矩阵转置的“两难困境”与破局之道

转置要做的是 `B[col][row] = A[row][col]`。
- 如果直接在 Global Memory 里做（Naive）：要么**读 `A` 合并、写 `B` 跨步**，要么**读 `A` 跨步、写 `B` 合并**——总有一边踩进 Global 跨步地雷！
- **破局思路**：把 Shared Memory 当作片内中转站！
  1. 线程块以**合并方式**从 Global Memory 读一块 `32 × 32` 的小块进 `tile[ty][tx]`；
  2. `__syncthreads()` 等待全部装填完毕；
  3. 线程块**交换行列角色**，从 `tile[tx][ty]` 读出转置后的元素，再以**合并方式**写回 Global Memory 的目标块！
  4. 最后给 `tile` 加上神奇的一列 Padding `tile[32][33]`，把步骤 3 的 32-way Bank Conflict 彻底归零！

---

## 二、问题规约与边界约定

- 输入矩阵 `A` 形状为 `[M, N]`（行主序），输出矩阵 `B` 形状为 `[N, M]`（行主序），满足：
  $$B[c \cdot M + r] = A[r \cdot N + c], \quad 0 \le r < M,\; 0 \le c < N$$
- **边界测试集**：包含非方阵与非 32 倍数尺寸 `1×1, 1×33, 33×1, 17×29, 32×32, 33×65, 128×256, 513×257`。
- **关键提醒**：使用 `tile[32][32]` / `tile[32][33]` 时，**读取阶段的越界判断 `(in_r < M && in_c < N)` 与写回阶段的越界判断 `(out_r < N && out_c < M)` 是两组不同的坐标！** 且绝对不能因为某个线程越界就提前 `return`，否则会跳过 `__syncthreads()` 导致死锁！

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/03_transpose_bank_conflict/kernel.cu`，按顺序逐关通关：

### Level 1：`launch_transpose_naive`
- 使用 2D Block（如 `dim3(32, 8)` 或 `dim3(16, 16)`），每个线程计算 `r = blockIdx.y * blockDim.y + threadIdx.y`，`c = blockIdx.x * blockDim.x + threadIdx.x`。
- 越界保护后执行 `out[c * M + r] = in[r * N + c]`（读合并、写跨步）。

### Level 2：`launch_transpose_smem`
- 声明 `__shared__ float tile[32][32];`
- **进阶小技巧**：一个 Block 可以开 `dim3(32, 32)`（1024 线程），也可以开 `dim3(32, 8)`（256 线程，每个线程沿 `y` 方向循环 4 次，步长 8——减少 Block 寄存器/同步开销，更贴近工业写法！两者都完全正确）。
- 阶段 1（读入）：`r = blockIdx.y * 32 + ty`, `c = blockIdx.x * 32 + tx`，若 `r < M && c < N`，写入 `tile[ty][tx] = in[r * N + c]`。
- `__syncthreads();`
- 阶段 2（转置写出）：目标块在 `B` 中的左上角变成 `(out_block_r = blockIdx.x * 32, out_block_c = blockIdx.y * 32)`！令 `out_r = out_block_r + ty`, `out_c = out_block_c + tx`，注意此时 `tx` 沿着 `out` 的连续列变化（**写合并！**），它需要从 `tile[tx][ty]` 取值！若 `out_r < N && out_c < M`，写入 `out[out_r * M + out_c] = tile[tx][ty]`。

### Level 3：`launch_transpose_smem_pad`
- 把 Level 2 中的 `__shared__ float tile[32][32];` 改成 `__shared__ float tile[32][33];`（仅改 1 个数字！）。
- 运行 `--bench` 和 `ncu`，亲眼见证这 **1 个字节都没浪费多少的 `+1`** 带来怎样的 Bank Conflict 清零与带宽跃升！

### Level 4（选做挑战）：`launch_transpose_vec4`
- 当 `M, N` 都是 4 的倍数时（非倍数时回退到 `smem_pad`），尝试用 `float4` 加载或写出，或者结合线程粗化（每个线程搬运更多元素）继续逼近 `memcpy_d2d` 带宽极限。

---

## 四、构建、验证与 `ncu` 实证命令

```bash
cmake --build --preset cuda-release --target lab03_transpose_bank_conflict --parallel

# 1. 验证所有非方阵 / 非对齐边界
./build/cuda-release/bin/lab03_transpose_bank_conflict --verify

# 2. 在 4096x4096 矩阵上横向对比 4 个版本的有效带宽
./build/cuda-release/bin/lab03_transpose_bank_conflict --bench

# 3. 用 ncu 亲眼抓包 Bank Conflict（对比 smem 与 smem_pad 的数字！）
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem

ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem_pad
```

---

## 五、常见坑与思考题

- **常见坑 1（死锁）**：在 `__syncthreads()` 之前写了 `if (r >= M || c >= N) return;`——边缘 Block 里部分线程提前退出，剩余线程永远卡死在屏障上！正确做法是把 `if` 包在读写语句外面，让全 Block 线程一起通过 `__syncthreads()`。
- **常见坑 2（行列写反）**：`B` 的行数是 `N`、列数是 `M`，所以 `B` 的索引是 `out_r * M + out_c`，边界判断是 `out_r < N && out_c < M`，非常容易把 `M` 和 `N` 写反！
- **思考题 1**：为什么 `tile[32][33]` 中的 33 可以消除 Bank Conflict，那改成 `tile[32][34]` 行不行？改成 `tile[32][34]` 会发生几路 Bank Conflict？（提示：算一算 `gcd(34, 32)`！）
- **思考题 2**：在现代 GPU（如 RTX 5090D）的巨大 L2 Cache 加持下，`naive` 版本的读合并写跨步 vs 读跨步写合并，哪一个更快？不妨自己把 `naive` 的行列索引互换测一下！
- **思考题 3**：我们在 Stage 3（Lab 14）还会用 CuTe 的 **XOR Swizzle** 消除 Bank Conflict——它连那额外 1 列 Padding 的共享内存都不需要浪费！你可以先想一想：`tile[row][col ^ row]` 为什么也能让同一列的不同行落进不同 Bank？
