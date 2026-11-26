#pragma once

#include "kernellab/lab_runner.h"

#include <cstdint>

namespace lab16 {

// Production-style CuTe HGEMM (TN layout, same contract as Lab 11 for direct A/B benchmarking):
//   C[M, N] (row-major FP16) = A[M, K] (row-major FP16) * B_col[N, K] (row-major FP16)
kernellab::LabStatus launch_cute_hgemm_multistage(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);

kernellab::LabStatus launch_cute_hgemm_epilogue_opt(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);

} // namespace lab16
