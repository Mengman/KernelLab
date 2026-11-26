#pragma once

#include "kernellab/lab_runner.h"

#include <cstdint>

namespace lab15 {

// Single-stage CuTe TiledMMA FP16 GEMM (TN layout):
//   C[M, N] (row-major FP16) = A[M, K] (row-major FP16) * B_col[N, K] (row-major FP16, i.e. B col-major)
kernellab::LabStatus launch_cute_mma_single_warp(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);

kernellab::LabStatus launch_cute_mma_swizzle_smem(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);

} // namespace lab15
