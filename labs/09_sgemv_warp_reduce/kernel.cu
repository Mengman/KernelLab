// Lab 09: SGEMV & Warp-Level Reduction (LLM Decode Bottleneck)
// Guide: docs/assignments/09_sgemv_warp_reduce.md
//
// Level 1 (warp_k32)      : TODO — 1 warp per output row, stride-32 loop + warp_reduce_sum
// Level 2 (warp_vec4)     : TODO — 1 warp per row with float4 vectorized loads (128 floats/iter)
// Level 3 (k16_multi_row) : TODO — 2 rows per warp for small K (e.g. K=16), segmented warp shuffle

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab09 {

kernellab::LabStatus launch_sgemv_warp_k32(
    const float* d_a, const float* d_x, float* d_y, int M, int K) {
    (void)d_a;
    (void)d_x;
    (void)d_y;
    (void)M;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_sgemv_warp_vec4(
    const float* d_a, const float* d_x, float* d_y, int M, int K) {
    (void)d_a;
    (void)d_x;
    (void)d_y;
    (void)M;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_sgemv_k16_multi_row(
    const float* d_a, const float* d_x, float* d_y, int M, int K) {
    (void)d_a;
    (void)d_x;
    (void)d_y;
    (void)M;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab09
