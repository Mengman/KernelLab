#pragma once

#include "kernellab/lab_runner.h"

namespace lab08 {

// Row-wise RMSNorm on [M, N]:
//   y[r, c] = x[r, c] * rsqrt(mean_k(x[r, k]^2) + eps) * gamma[c]
kernellab::LabStatus launch_rmsnorm(
    const float* d_x, const float* d_gamma, float* d_y, int M, int N, float eps);
kernellab::LabStatus launch_rmsnorm_vec4(
    const float* d_x, const float* d_gamma, float* d_y, int M, int N, float eps);

// Row-wise LayerNorm on [M, N]:
//   y[r, c] = (x[r, c] - mean) * rsqrt(var + eps) * gamma[c] + beta[c]
kernellab::LabStatus launch_layernorm(
    const float* d_x, const float* d_gamma, const float* d_beta, float* d_y, int M, int N, float eps);
kernellab::LabStatus launch_layernorm_vec4(
    const float* d_x, const float* d_gamma, const float* d_beta, float* d_y, int M, int N, float eps);

} // namespace lab08
