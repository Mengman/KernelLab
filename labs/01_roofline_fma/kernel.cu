// Lab 01: GPU Execution Model, Roofline & FMA (Migrated from completed P01)
// Guide: docs/assignments/01_roofline_fma.md
//
// This lab contains your completed grid-stride FMA kernel from P01.
// Run `./bin/lab01_roofline_fma --bench` on RTX 5090D and DGX Spark GB10 to measure
// H2D / D2H / D2D bandwidth and FMA effective bandwidth for your Roofline baseline.

#include "kernel.h"
#include "kernellab/cuda_check.h"

#include <algorithm>

namespace lab01 {

__global__ void fma_kernel(const float* a, const float* b, float* c, std::size_t n) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = start; i < n; i += stride) {
        c[i] += a[i] * b[i];
    }
}

kernellab::LabStatus launch_fma_grid_stride(
    const float* d_a, const float* d_b, float* d_c, std::size_t n) {
    if (n == 0) {
        return kernellab::LabStatus::Ok;
    }
    constexpr int kBlockSize = 256;
    const std::size_t needed_blocks = (n + kBlockSize - 1) / kBlockSize;
    const int grid_size = static_cast<int>(std::min<std::size_t>(needed_blocks, 65535));

    fma_kernel<<<grid_size, kBlockSize>>>(d_a, d_b, d_c, n);
    CUDA_KERNEL_CHECK();
    return kernellab::LabStatus::Ok;
}

} // namespace lab01
