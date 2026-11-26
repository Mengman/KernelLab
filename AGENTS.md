# KernelLab Agent Guide

KernelLab is a hands-on GPU kernel learning repository organized around 16 progressive labs (`labs/01_roofline_fma` through `labs/16_cute_hgemm`) grounded in *PMPP 5th Ed.*, *LeetCUDA*, and the *CuTe Zhihu articles*.

## Read before working

- [Course Syllabus](docs/assignments/README.md) and the current lab guide in `docs/assignments/XX_xxx.md`.
- [Profiling Guide](docs/assignments/PROFILING_GUIDE.md) for `compute-sanitizer`, `nsys`, and `ncu`.
- Relevant notes in `reports/` for prior hardware measurements on RTX 5090D (`sm_120`), DGX Spark GB10 (`sm_121`), or RTX 4090D (`sm_89`).

## Teaching workflow

- **The learner writes all kernel implementations** in `labs/XX_xxx/kernel.cu` (or `exercises.cpp` for Lab 13). Explain hardware first principles, memory layouts, APIs, and local hints; provide complete kernel solutions only when explicitly requested.
- Advance one level at a time (`Level 1 Baseline` → `--verify` → `--bench` / `ncu` → `Level 2/3 Optimization`).
- Diagnose bugs and performance bottlenecks from actual `--verify`, `compute-sanitizer`, `--bench`, or `ncu` output before suggesting changes.
- Explain in concise Chinese unless requested otherwise; define unfamiliar GPU terms on first use. Preserve the learner's edits and avoid unrelated refactoring.

## Code and build conventions

- Target Linux (`CMake >= 3.24`, `C++20`, `CUDA C++20`). Code is authored locally and synced via `sync.sh` to Linux GPU servers (RTX 5090D / DGX Spark GB10).
- Two-layer layout:
  - `framework/`: shared verification (`verify.h`), CUDA Event timing (`bench.h`), RAII device buffers (`cuda_buffer.h`), `CUDA_CHECK` (`cuda_check.h`), CUDA/PTX helpers (`common.cuh`), unified CLI runner (`lab_runner.h`), and `device_inspect`.
  - `labs/XX_xxx/`: each lab has exactly `kernel.h` (CUDA-free), `kernel.cu` (learner's code), and `harness.cpp` (pre-built verify/bench/profile driver).
- List all sources explicitly in CMake (no `GLOB`). Guard GPU labs with `KERNELLAB_ENABLE_CUDA` and Stage 3 CuTe labs with `KERNELLAB_ENABLE_CUTE`.
- Unimplemented lab levels return `kernellab::LabStatus::NotImplemented`; CTest treats exit code `77` as skipped/TODO, never as passed.
- Check every CUDA API call with `CUDA_CHECK(...)` and every kernel launch with `CUDA_KERNEL_CHECK()`.
- Format edited C++/CUDA code with root `.clang-format` (4 spaces, 100-column limit, attached braces).

```bash
# On Linux GPU server (cuda-release auto-detects GPU; or cuda-sm120 / cuda-sm121)
cmake --preset cuda-release
cmake --build --preset cuda-release --parallel
./build/cuda-release/bin/labXX_xxx --verify
./build/cuda-release/bin/labXX_xxx --bench
```
