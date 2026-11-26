// Lab 07: Safe Softmax & Online Softmax (Foundation of FlashAttention)
// Guide: docs/assignments/07_softmax_online.md
//
// Level 1 (safe_2pass)   : TODO — 1 block per row, pass 1 finds row max, pass 2 sums exp(x-m), pass 3 writes
// Level 2 (online_1pass) : TODO — Online Softmax maintaining (m, d) pair with warp-shuffle merge!
// Level 3 (online_vec4)  : TODO — float4 vectorized Online Softmax for high memory bandwidth

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab07 {

kernellab::LabStatus launch_softmax_safe_2pass(const float* d_x, float* d_y, int M, int N) {
    (void)d_x;
    (void)d_y;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_softmax_online_1pass(const float* d_x, float* d_y, int M, int N) {
    (void)d_x;
    (void)d_y;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_softmax_online_vec4(const float* d_x, float* d_y, int M, int N) {
    (void)d_x;
    (void)d_y;
    (void)M;
    (void)N;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab07
