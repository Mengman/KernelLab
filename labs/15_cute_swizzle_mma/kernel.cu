// Lab 15: CuTe Swizzle SMEM, ldmatrix & TiledMMA Micro-Kernel
// Guide: docs/assignments/15_cute_swizzle_mma.md
//
// Level 1 (single_warp)  : TODO — 1-warp TiledMMA (SM80_16x8x16_F16F16F16F16_TN) directly from GMEM/SMEM
// Level 2 (swizzle_smem) : TODO — CTA-level Swizzle<3,3,3> SMEM + TiledCopy (ldmatrix) + retile + cute::gemm

#include "kernel.h"
#include "kernellab/cuda_check.h"

#include <cute/tensor.hpp>

namespace lab15 {

kernellab::LabStatus launch_cute_mma_single_warp(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_cute_mma_swizzle_smem(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab15
