# Lab 13：CuTe Layout 布局代数与 Swizzle（纯 Host 可测，零 GPU 门槛！）

> **参考资料**：CuTe 知乎专栏合集（`@reed` *CuTe Layout 深度剖析*、`@竹熙佳处` *CuTe Layout 代数运算*、NVIDIA 官方 `cute/01_layout.md`）  
> **代码位置**：`labs/13_cute_layout_algebra/exercises.cpp`  
> **前置准备**：请确保已拉取纯头文件库 CUTLASS：`git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass`，然后重新运行 `cmake --preset cuda-release`（或 `cpu-debug`——本讲**纯 CPU 就能编译验证**！）。

---

## 一、5 分钟 CuTe 现代 C++ 语法速通卡（先扫清模板恐惧！）

看到 CuTe 代码里满屏的 `Layout<Shape<_8, _4>, Stride<_4, _1>>`、`make_tuple`、`auto`，不必慌张！你只需要掌握 **4 个小概念** 就能畅通无阻：

1. **编译期整数 `_8{}` vs 运行期整数 `8`**：
   - `Int<8>{}`（简写 `_8{}`，来自 `using namespace cute;`）是一个**把数值 8 刻在类型里的零开销常量**！编译器在编译期就能把涉及它的乘法、除法、取模全部常量折叠掉，生成零多余指令的极速 SASS。
   - 普通 `int` 变量则是运行期动态值（例如矩阵维度 `M, N, K`）。CuTe 允许编译期与运行期混用，例如 `make_shape(M, _64{})`！
2. **永远用 `auto` 接 CuTe 返回值**：
   - CuTe 的布局运算返回的类型名极长（比如嵌套 tuple），**绝对不要手写类型名**，一律写 `auto layout = make_layout(...);`！
3. **万能调试神器 `cute::print` / `cute::print_layout`**：
   - 任何时候搞不清某个 Layout 到底把坐标映射到了哪块内存，直接在 Host 端写一句 `cute::print_layout(layout);`，它会直接给你打印出一张整齐的二维偏移表！
4. **核心世界观：什么是 `Layout`？**
   - 在 CuTe 里，**`Layout` 就是一个数学函数**：$L: \text{逻辑坐标 } c \longmapsto \text{一维物理内存偏移 } \text{offset}$。
   - 它由两个同样嵌套结构的元组组成：**`Layout = Shape : Stride`**。
   - 计算规则极其统一：**先按列主序（Colexicographical）把 1D 编号展开成多维坐标，再与 `Stride` 做内积**！

```
示例 1：4×8 行主序矩阵
  Shape  = (_4, _8)      // 4 行 8 列
  Stride = (_8, _1)      // 行跨步 8，列跨步 1
  映射：L(r, c) = r * 8 + c * 1

示例 2：4×8 列主序矩阵（CuTe 省略 Stride 时的默认约定！）
  Shape  = (_4, _8)
  Stride = (_1, _4)      // 列主序：左边维度变化最快！
  映射：L(r, c) = r * 1 + c * 4
```

---

## 二、第一性原理：CuTe 的四大布局代数运算

在 Lab 10–11 里，每次分块（Tiling）、转置、重排线程、加 Swizzle，你都要手写一堆 `/ 8`、`% 32`、`^ (row & 7)`。CuTe 把它们全部统一成了**四种封闭的代数运算**：

1. **复合（`composition(A, B)`）**：数学上的函数复合 $(A \circ B)(c) = A(B(c))$！
   - 比如 $B$ 把“逻辑坐标”映射成“一维线性编号”，$A$ 再把“线性编号”映射成“分块/Swizzle 后的物理地址”，复合一次就合二为一！
2. **切分（`logical_divide` / `zipped_divide(L, Tile)`）**：**这就是 Tiling！**
   - 把一个 `8 × 8` 矩阵按 `2 × 4` 的 Tile 切开：`zipped_divide(L, make_tile(_2{}, _4{}))` 会产出一个二维嵌套布局：
     - **第 0 维（内层）**：单个 `2 × 4` Tile 内部的元素坐标 `(m, n)`；
     - **第 1 维（外层）**：全部 `4 × 2` 个 Tile 之间的块坐标 `(tm, tn)`！
   - 访问第 `(tm, tn)` 个 Tile 的第 `(m, n)` 个元素？只需写 `tiled(make_coord(m, n), make_coord(tm, tn))`！
3. **平铺（`logical_product` / `tile_to_shape`）**：把一个小原子（如 1 个 `8×8` Swizzle 块或 1 个 MMA 原子）像贴瓷砖一样平铺成 `128 × 64` 大块！
4. **Swizzle 布局（`composition(Swizzle<B, M, S>{}, smem_layout)`）**：
   - `Swizzle<B, M, S>` 的三个编译期参数含义一眼看穿：
     ```
     物理元素下标的二进制位：
     ... [  yyy (B位)  ] ... [  zzz (B位)  ] [ 保持不动 (M位) ]
              |                    ^
              +------ XOR ---------+  （两段位域相距 S 位！）
     ```
   - 记住 Tensor Core 最常用的黄金组合 **`Swizzle<3, 3, 3>`**（针对 FP16）：
     - `M = 3`：最低 3 位不动 → 连续 $2^3 = 8$ 个 `half`（= **16 字节**）保持连续，满足 `cp.async` 128-bit 要求！
     - `B = 3`：对接下来 3 位（共 $2^3 = 8$ 个 16B 块，正好覆盖一整行 `128 Bytes` = 32 个 4B Bank）做异或！
     - `S = 3`：用行号的低 3 位（`row % 8`，与列块位域恰好相距 3 位）去异或列块号！
     - **结果**：和 Lab 11 里手写的 `chunk ^ (row & 7)` 数学上完全等价，但现在它是一个**一等公民对象**，可以直接传给 `Tensor`、`TiledCopy`、`TiledMMA` 自动生效！

---

## 三、渐进式动手关卡（TODO 清单）

打开 `labs/13_cute_layout_algebra/exercises.cpp`（纯 Host C++20，无需写任何 `__global__`！）：

1. **Exercise 1 (`eval_layout_row_major_4x8`)**：
   - 用 `cute::make_layout(cute::make_shape(cute::_4{}, cute::_8{}), cute::make_stride(cute::_8{}, cute::_1{}))` 构造 4×8 行主序布局；
   - 按 `r = 0..3, c = 0..7` 依次把 `static_cast<int>(layout(r, c))` 推进 `offsets_out`；
   - 顺手试试在本地调用一次 `cute::print_layout(layout);` 感受可视化输出！
2. **Exercise 2 (`eval_composition_12`)**：
   - 构造 `A = make_layout(make_shape(_6{}, _2{}), make_stride(_8{}, _2{}))` 与 `B = make_layout(make_shape(_4{}, _3{}), make_stride(_3{}, _1{}))`；
   - 计算 `auto R = cute::composition(A, B);`，依次把 `static_cast<int>(R(i))`（`i = 0..11`）填入 `offsets_out`。
3. **Exercise 3 (`eval_zipped_divide_8x8`)**：
   - 构造 `8 × 8` 行主序矩阵布局，调用 `cute::zipped_divide(mat, cute::make_tile(cute::_2{}, cute::_4{}))`；
   - 按外层 Tile `(tm = 0..3, tn = 0..1)`、内层元素 `(m = 0..1, n = 0..3)` 的顺序，把 `tiled(make_coord(m, n), make_coord(tm, tn))` 填入 `offsets_out`。
4. **Exercise 4 (`eval_swizzle_banks_8rows`)**：
   - 构造 `8 × 64` 行主序 FP16 SMEM 布局（每行 64 个 `half` = 128 字节）；
   - 用 `cute::composition(cute::Swizzle<3, 3, 3>{}, smem_layout)` 生成 Swizzle 后的布局 `swizzled`；
   - 对 `r = 0..7`，计算 `col = 0` 的元素偏移 `off = swizzled(r, 0)`，换算成 4 字节 Bank 编号 `bank = ((off * 2) / 4) % 32` 填入 `banks_out`——验证 8 行全部落在 8 个互不冲突的 Bank 组上！

---

## 四、构建与秒级验证

```bash
cmake --build --preset cuda-release --target lab13_cute_layout_algebra --parallel
./build/cuda-release/bin/lab13_cute_layout_algebra --verify
```

---

## 五、思考题

1. 在 Exercise 2 中，如果不调用 `cute::composition(A, B)`，手工心算 `A(B(5))` 等于多少？对照 `cute::print(R)` 打印出的化简后的 `Shape : Stride`，看看 CuTe 为什么能把两步映射合并成一个更紧凑的 Layout。
2. 如果把 Exercise 4 中的数据类型从 FP16（2 字节）换成 FP32（4 字节），每行 32 个 `float`（依然是 128 字节），并且希望 4 个 `float`（16 字节 `float4`）保持连续，那么 `Swizzle<B, M, S>` 的三个参数 `(B, M, S)` 应该改成哪三个数字？（提示：`2^M = 4`！）
