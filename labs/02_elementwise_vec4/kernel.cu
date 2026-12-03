// Lab 02: Elementwise Operations & float4 Vectorization
// Guide: docs/assignments/02_elementwise_vec4.md
//
// Level 1 (plain)       : Done (migrated from your completed P02)
// Level 2 (grid_stride) : Done (migrated from your completed P02)
// Level 3 (vec4)        : TODO — implement 128-bit float4 vectorized load/store + tail handling!

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

#include <algorithm>

namespace lab02 {

__global__ void axpby_plain_kernel(
    const float* x,
    const float* y,
    float* o,
    float alpha,
    float beta,
    std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        o[i] = alpha * x[i] + beta * y[i];
    }
}

kernellab::LabStatus launch_axpby_plain(
    const float* d_x,
    const float* d_y,
    float* d_o,
    float alpha,
    float beta,
    std::size_t n) {
    if (n == 0) {
        return kernellab::LabStatus::Ok;
    }
    constexpr int kBlockSize = 256;
    const int grid_size = static_cast<int>((n + kBlockSize - 1) / kBlockSize);
    axpby_plain_kernel<<<grid_size, kBlockSize>>>(d_x, d_y, d_o, alpha, beta, n);
    CUDA_KERNEL_CHECK();
    return kernellab::LabStatus::Ok;
}

__global__ void axpby_grid_stride_kernel(
    const float* x,
    const float* y,
    float* o,
    float alpha,
    float beta,
    std::size_t n) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < n; i += stride) {
        o[i] = alpha * x[i] + beta * y[i];
    }
}

kernellab::LabStatus launch_axpby_grid_stride(
    const float* d_x,
    const float* d_y,
    float* d_o,
    float alpha,
    float beta,
    std::size_t n) {
    if (n == 0) {
        return kernellab::LabStatus::Ok;
    }
    constexpr int kBlockSize = 256;
    const std::size_t needed = (n + kBlockSize - 1) / kBlockSize;
    const int grid_size = static_cast<int>(std::min<std::size_t>(needed, 4096));
    axpby_grid_stride_kernel<<<grid_size, kBlockSize>>>(d_x, d_y, d_o, alpha, beta, n);
    CUDA_KERNEL_CHECK();
    return kernellab::LabStatus::Ok;
}

// ============================================================================
// Level 3 TODO: 128-bit Vectorized AXPBY (float4)
//   - Process 4 floats per thread using CONST_FLOAT4 / FLOAT4 (LDG.E.128 / STG.E.128).
//   - Carefully handle the tail elements when n is not a multiple of 4!
//   - See docs/assignments/02_elementwise_vec4.md for details.
// ============================================================================

__global__ void axpby_vec4_kernel(
    const float* x,
    const float* y,
    float* o,
    float alpha,
    float beta,
    std::size_t n) {
    const std::size_t vec_n = n / 4;
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t v = start; v < vec_n; v += stride) {
        float4 vx = CONST_FLOAT4(x[v * 4]);
        float4 vy = CONST_FLOAT4(y[v * 4]);
        float4 vo;
        vo.x = alpha * vx.x + beta * vy.x;
        vo.y = alpha * vx.y + beta * vy.y;
        vo.z = alpha * vx.z + beta * vy.z;
        vo.w = alpha * vx.w + beta * vy.w;
        FLOAT4(o[v * 4]) = vo;
    }

    for (std::size_t i = vec_n * 4 + start; i < n; i += stride) {
        o[i] = alpha * x[i] + beta * y[i];
    }
}

kernellab::LabStatus launch_axpby_vec4(
    const float* d_x,
    const float* d_y,
    float* d_o,
    float alpha,
    float beta,
    std::size_t n) {

    if (n == 0) {
        return kernellab::LabStatus::Ok;
    }

    constexpr int kBlockSize = 256;

    const std::size_t needed = (n + kBlockSize * 4 - 1) / (kBlockSize * 4);
    // const int grid_size = static_cast<int>(std::min<std::size_t>(needed, 4096));
    const int grid_size = needed;
    axpby_vec4_kernel<<<grid_size, kBlockSize>>>(d_x, d_y, d_o, alpha, beta, n);
    CUDA_KERNEL_CHECK();
    return kernellab::LabStatus::Ok;
}

} // namespace lab02
