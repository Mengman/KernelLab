// Lab 14: CuTe Tensor, Partitioning & TiledCopy (G2S cp.async & Swizzled Transpose)
// Guide: docs/assignments/14_cute_tiled_copy.md
//
// Level 1 (copy_basic)     : TODO — make_tensor + local_tile + local_partition + cute::copy
// Level 2 (tiled_copy_g2s) : TODO — make_tiled_copy + SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>
// Level 3 (cute_transpose) : TODO — Swizzled SMEM transpose in CuTe (compare against Lab 03!)

#include "kernel.h"
#include "kernellab/cuda_check.h"

#include <cute/tensor.hpp>

namespace lab14 {

kernellab::LabStatus launch_cute_copy_basic(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_cute_tiled_copy_g2s(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_cute_transpose(const float* d_in, float* d_out, int M, int N) {
    (void)d_in;
    (void)d_out;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab14
