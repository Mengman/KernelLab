// Lab 08: RMSNorm & LayerNorm (Fused Reduction + Vectorized Load/Store)
// Guide: docs/assignments/08_rmsnorm_layernorm.md
//
// Level 1 (rmsnorm)        : TODO — 1 block per row, warp-shuffle sum of squares + rsqrtf
// Level 2 (rmsnorm_vec4)   : TODO — float4 vectorized RMSNorm (handle tail when N % 4 != 0)
// Level 3 (layernorm)      : TODO — 1 block per row LayerNorm (mean + variance)
// Level 4 (layernorm_vec4) : TODO — float4 vectorized LayerNorm (bonus: Welford single-pass)

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab08 {

kernellab::LabStatus launch_rmsnorm(
    const float* d_x, const float* d_gamma, float* d_y, int M, int N, float eps) {
    (void)d_x;
    (void)d_gamma;
    (void)d_y;
    (void)M;
    (void)N;
    (void)eps;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_rmsnorm_vec4(
    const float* d_x, const float* d_gamma, float* d_y, int M, int N, float eps) {
    (void)d_x;
    (void)d_gamma;
    (void)d_y;
    (void)M;
    (void)N;
    (void)eps;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_layernorm(
    const float* d_x, const float* d_gamma, const float* d_beta, float* d_y, int M, int N, float eps) {
    (void)d_x;
    (void)d_gamma;
    (void)d_beta;
    (void)d_y;
    (void)M;
    (void)N;
    (void)eps;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_layernorm_vec4(
    const float* d_x, const float* d_gamma, const float* d_beta, float* d_y, int M, int N, float eps) {
    (void)d_x;
    (void)d_gamma;
    (void)d_beta;
    (void)d_y;
    (void)M;
    (void)N;
    (void)eps;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab08
