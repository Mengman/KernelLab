// Lab 16: Capstone — Production-Style CuTe Multistage Pipelined HGEMM
// Guide: docs/assignments/16_cute_hgemm.md
//
// Level 1 (multistage)   : TODO — 3-stage cp.async pipeline + Swizzle<3,3,3> SMEM + TiledCopy + TiledMMA
// Level 2 (epilogue_opt) : TODO — Register double buffering + R2S/S2G coalesced epilogue + block swizzle

#include "kernel.h"
#include "kernellab/cuda_check.h"

#include <cute/tensor.hpp>

namespace lab16 {

kernellab::LabStatus launch_cute_hgemm_multistage(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_cute_hgemm_epilogue_opt(
    const uint16_t* d_a, const uint16_t* d_b_col, uint16_t* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b_col;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab16
