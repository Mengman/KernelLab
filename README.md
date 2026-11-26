# KernelLab

A hands-on, zero-boilerplate GPU kernel learning lab built around three core resources:

1. ***Programming Massively Parallel Processors (PMPP, 5th Edition)*** — hardware model & parallel primitives
2. ***LeetCUDA: CUDA Kernel 优化之路*** — LLM operators, Tensor Core PTX, and FlashAttention-2
3. ***CuTe 知乎专栏合集*** — modern CUTLASS 3.x / CuTe layout algebra and pipelined GEMM

## Why This Architecture?

You should spend **95% of your time writing CUDA / CuTe kernels**, not writing C++ benchmark harnesses or CMake boilerplate.

```
KernelLab/
├── framework/          # Unified C++20 verification, CUDA Event bench, RAII buffer, device_inspect
├── labs/               # 16 progressive labs (01_roofline_fma ~ 16_cute_hgemm)
│   └── XX_xxx/
│       ├── kernel.h    # Clean CUDA-free interface (fixed)
│       ├── kernel.cu   # <-- The ONLY file you edit!
│       └── harness.cpp # Pre-built CPU fp64 reference, edge-case verify, --bench & --profile
├── docs/assignments/   # Textbook-style lecture notes & profiling guide
├── reports/            # Your personal experiment notes & preserved P01/P02 logs
└── sync.sh             # Rsync helper for Linux GPU servers (RTX 5090D / DGX Spark GB10)
```

## Quick Start (Sync & Run on Linux GPU Servers)

Edit your lab's `kernel.cu` locally, sync to your Linux GPU server, and run:

```bash
# 1. Sync from local machine (WSL / Git Bash / macOS / Linux) to GPU server
bash sync.sh user@gpu-server:/path/to/KernelLab

# 2. Configure & build on the Linux GPU server
cmake --preset cuda-release           # auto-detects local GPU (or cuda-sm120 / cuda-sm121)
cmake --build --preset cuda-release --parallel

# 3. Inspect hardware parameters (SMs, L2, Shared Mem, bandwidth ceiling)
./build/cuda-release/bin/device_inspect

# 4. Run correctness verification, performance comparison, or Nsight Compute profiling
./build/cuda-release/bin/lab03_transpose_bank_conflict --verify
./build/cuda-release/bin/lab03_transpose_bank_conflict --bench
ncu --set default ./build/cuda-release/bin/lab03_transpose_bank_conflict --profile --impl smem_pad
```

### Presets

| Preset | Target | Notes |
| :--- | :--- | :--- |
| `cuda-release` | Auto-detect (`native`) | Recommended on any Linux GPU server |
| `cuda-debug` | Auto-detect (`RelWithDebInfo`) | Use with `compute-sanitizer` / `ncu` source view |
| `cuda-sm120` | RTX 5090D (`sm_120`) | Blackwell consumer discrete GPU |
| `cuda-sm121` | DGX Spark GB10 (`sm_121`) | Blackwell unified-memory workstation |
| `cuda-sm89` | RTX 4090D (`sm_89`) | Ada Lovelace discrete GPU |
| `cpu-debug` / `cpu-release` | Linux CPU-only | Builds `framework`, unit tests, and Lab 13 (if CuTe present) |

### Enabling Stage 3 (CuTe Labs 13–16)

Stage 1 & 2 (Labs 01–12) build with **zero external dependencies**. To enable Stage 3 (Labs 13–16), clone NVIDIA CUTLASS (header-only for CuTe) on your server and reconfigure:

```bash
git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake --preset cuda-release
```

## Course Syllabus

Start here: **[KernelLab 16 讲完整课程大纲](docs/assignments/README.md)** · **[GPU 调试与性能剖析指南](docs/assignments/PROFILING_GUIDE.md)**

- **Stage 1 — PMPP 筑基篇**：Lab 01 Roofline & FMA · Lab 02 Elementwise `float4` · Lab 03 Transpose & Bank Conflict · Lab 04 Reduction & Warp Shuffle · Lab 05 Atomic Histogram · Lab 06 Parallel Scan
- **Stage 2 — LeetCUDA 算子实战篇**：Lab 07 Online Softmax · Lab 08 RMSNorm & LayerNorm · Lab 09 SGEMV · Lab 10 SGEMM Tiling · Lab 11 HGEMM Tensor Core (`mma.sync` + `cp.async` + Swizzle) · Lab 12 FlashAttention-2
- **Stage 3 — CuTe 布局代数篇**：Lab 13 Layout Algebra (Host-only) · Lab 14 `TiledCopy` & Transpose · Lab 15 Swizzle SMEM & `TiledMMA` · Lab 16 CuTe Multistage HGEMM
