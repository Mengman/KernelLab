#pragma once

#include "kernellab/lab_runner.h"

namespace lab12 {

// Scaled Dot-Product Attention (non-causal):
//   Q, K, V, O have shape [B, H, N, d] contiguous row-major (FP32).
//   O = softmax(Q * K^T / sqrt(d)) * V
kernellab::LabStatus launch_attention_naive(
    const float* d_q, const float* d_k, const float* d_v, float* d_o, int B, int H, int N, int d);

kernellab::LabStatus launch_flash_attention_v2(
    const float* d_q, const float* d_k, const float* d_v, float* d_o, int B, int H, int N, int d);

kernellab::LabStatus launch_flash_attention_v2_opt(
    const float* d_q, const float* d_k, const float* d_v, float* d_o, int B, int H, int N, int d);

} // namespace lab12
