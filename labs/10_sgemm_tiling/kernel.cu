// Lab 10: SGEMM Progressive Optimization (Naive -> Block Tile -> Thread Tile + float4 -> Double Buffer)
// Guide: docs/assignments/10_sgemm_tiling.md
//
// Level 1 (naive)            : TODO — 1 thread computes 1 output element C[row, col]
// Level 2 (block_tile)       : TODO — 32x32 Shared Memory tiling (PMPP Ch.5)
// Level 3 (thread_tile_vec4) : TODO — 128x128 block tile, 8x8 thread tile, float4 loads + transpose s_a
// Level 4 (double_buffer)    : TODO — 2-stage Shared Memory double buffering (hide GMEM latency)

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab10 {

kernellab::LabStatus launch_sgemm_naive(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_sgemm_block_tile(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_sgemm_thread_tile_vec4(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_sgemm_double_buffer(
    const float* d_a, const float* d_b, float* d_c, int M, int N, int K) {
    (void)d_a;
    (void)d_b;
    (void)d_c;
    (void)M;
    (void)N;
    (void)K;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab10
