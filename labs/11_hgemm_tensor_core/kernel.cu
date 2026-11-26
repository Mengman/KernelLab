// Lab 11: HGEMM on Tensor Cores (WMMA -> PTX mma.sync + ldmatrix -> cp.async Multistage + Swizzle)
// Guide: docs/assignments/11_hgemm_tensor_core.md
//
// Input layout (TN):
//   - A     : [M, K] row-major FP16  (reinterpret_cast<const half*>(d_a))
//   - B_col : [N, K] row-major FP16  (i.e. B[K, N] column-major, reinterpret_cast<const half*>(d_b_col))
//   - C     : [M, N] row-major FP16  (reinterpret_cast<half*>(d_c))
//
// Level 1 (wmma)               : TODO — nvcuda::wmma 16x16x16 baseline
// Level 2 (mma_ldmatrix)       : TODO — PTX mma.sync.m16n8k16 + ldmatrix + SMEM tiling
// Level 3 (mma_stages_swizzle) : TODO — cp.async multistage pipeline + XOR Swizzle + reg prefetch

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

#include <mma.h>

namespace lab11 {

kernellab::LabStatus launch_hgemm_wmma(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_hgemm_mma_ldmatrix(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_hgemm_mma_stages_swizzle(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab11
