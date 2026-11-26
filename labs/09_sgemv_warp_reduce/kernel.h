#pragma once

#include "kernellab/lab_runner.h"

namespace lab09 {

// Computes y = A * x, where A is [M, K] row-major, x is [K], y is [M].
kernellab::LabStatus launch_sgemv_warp_k32(
    const float* d_a, const float* d_x, float* d_y, int M, int K);
kernellab::LabStatus launch_sgemv_warp_vec4(
    const float* d_a, const float* d_x, float* d_y, int M, int K);
kernellab::LabStatus launch_sgemv_k16_multi_row(
    const float* d_a, const float* d_x, float* d_y, int M, int K);

} // namespace lab09
