// Lab 03: Matrix Transpose — Global Memory Coalescing vs Shared Memory Bank Conflict
// Guide: docs/assignments/03_transpose_bank_conflict.md
//
// Level 1 (naive)    : TODO — coalesced read, strided write (or vice versa)
// Level 2 (smem)     : TODO — 32x32 shared memory tile (coalesced read & write, 32-way bank conflict)
// Level 3 (smem_pad) : TODO — 32x33 padded shared memory tile (zero bank conflicts!)
// Level 4 (vec4)     : TODO — optional float4 coalesced / coarsened tile

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab03 {

kernellab::LabStatus launch_transpose_naive(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_transpose_smem(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_transpose_smem_pad(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_transpose_vec4(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab03
