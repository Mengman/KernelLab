// Lab 05: Atomic Histogram & Shared Memory Privatization
// Guide: docs/assignments/05_histogram_atomic.md
//
// Level 1 (global_atomic)   : TODO — direct atomicAdd(&hist[val], 1) in global memory
// Level 2 (smem_privatized) : TODO — per-block shared memory histogram + final global merge
// Level 3 (smem_vec4)       : TODO — uint4 vectorized loads + grid-stride + smem privatization

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab05 {

kernellab::LabStatus launch_hist_global_atomic(
    const uint32_t* d_in, uint32_t* d_hist, std::size_t n) {
    (void)d_in;
    (void)d_hist;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_hist_smem_privatized(
    const uint32_t* d_in, uint32_t* d_hist, std::size_t n) {
    (void)d_in;
    (void)d_hist;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_hist_smem_vec4(
    const uint32_t* d_in, uint32_t* d_hist, std::size_t n) {
    (void)d_in;
    (void)d_hist;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab05
