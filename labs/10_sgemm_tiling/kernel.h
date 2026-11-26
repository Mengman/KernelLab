#pragma once

#include "kernellab/lab_runner.h"

namespace lab10 {

// Computes C = A * B (FP32, all row-major): A[M, K], B[K, N], C[M, N].
kernellab::LabStatus launch_sgemm_naive(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K);
kernellab::LabStatus launch_sgemm_block_tile(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K);
kernellab::LabStatus launch_sgemm_thread_tile_vec4(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K);
kernellab::LabStatus launch_sgemm_double_buffer(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K);

} // namespace lab10
