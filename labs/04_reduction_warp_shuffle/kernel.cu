// Lab 04: Parallel Reduction, Warp Shuffle & Dot Product
// Guide: docs/assignments/04_reduction_warp_shuffle.md
//
// Level 1 (sum_smem)         : TODO — shared memory binary tree reduction (sequential addressing)
// Level 2 (sum_warp_shuffle) : TODO — 2-level reduction using __shfl_xor_sync + tiny smem (32 floats)
// Level 3 (dot_warp_shuffle) : TODO — fused dot product with warp shuffle reduction
// Level 4 (dot_vec4)         : TODO — float4 vectorized dot product + grid-stride + warp shuffle

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab04 {

kernellab::LabStatus launch_reduce_sum_smem(const float* d_in, float* d_out, std::size_t n) {
    (void)d_in;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_reduce_sum_warp_shuffle(const float* d_in, float* d_out, std::size_t n) {
    (void)d_in;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_dot_warp_shuffle(
    const float* d_a, const float* d_b, float* d_out, std::size_t n) {
    (void)d_a;
    (void)d_b;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_dot_vec4(
    const float* d_a, const float* d_b, float* d_out, std::size_t n) {
    (void)d_a;
    (void)d_b;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab04
