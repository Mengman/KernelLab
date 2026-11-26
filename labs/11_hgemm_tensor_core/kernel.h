#pragma once

#include "kernellab/lab_runner.h"

#include <cstdint>

namespace lab11 {

// FP16 Tensor Core GEMM (TN layout):
//   C[M, N] (row-major FP16) = A[M, K] (row-major FP16) * B[K, N] (col-major FP16, i.e. B_col[N, K] row-major)
// Pointers are passed as raw IEEE-754 half bits (uint16_t*) to keep this header CUDA-free.
kernellab::LabStatus launch_hgemm_wmma(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);
kernellab::LabStatus launch_hgemm_mma_ldmatrix(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);
kernellab::LabStatus launch_hgemm_mma_stages_swizzle(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K);

} // namespace lab11
