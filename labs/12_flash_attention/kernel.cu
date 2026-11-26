// Lab 12: FlashAttention-2 (IO-Aware Tiled Attention + Online Softmax Rescaling)
// Guide: docs/assignments/12_flash_attention.md
//
// Shape: Q, K, V, O are [B, H, N, d] contiguous FP32 tensors (d = 64).
//
// Level 1 (naive)          : TODO — straightforward attention (materialize row scores or per-row loop)
// Level 2 (flash_v2)       : TODO — FlashAttention-2 Split-Q outer loop, K/V inner tiles in SMEM,
//                                   online (m, l) rescaling without materializing N x N matrix!
// Level 3 (flash_v2_opt)   : TODO — float4 loads + warp-level tuning / register reuse

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab12 {

kernellab::LabStatus launch_attention_naive(
    const float* d_q, const float* d_k, const float* d_v, float* d_o, int B, int H, int N, int d) {
    (void)d_q;
    (void)d_k;
    (void)d_v;
    (void)d_o;
    (void)B;
    (void)H;
    (void)N;
    (void)d;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_flash_attention_v2(
    const float* d_q, const float* d_k, const float* d_v, float* d_o, int B, int H, int N, int d) {
    (void)d_q;
    (void)d_k;
    (void)d_v;
    (void)d_o;
    (void)B;
    (void)H;
    (void)N;
    (void)d;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_flash_attention_v2_opt(
    const float* d_q, const float* d_k, const float* d_v, float* d_o, int B, int H, int N, int d) {
    (void)d_q;
    (void)d_k;
    (void)d_v;
    (void)d_o;
    (void)B;
    (void)H;
    (void)N;
    (void)d;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab12
