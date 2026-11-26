#pragma once

#include "kernellab/lab_runner.h"

namespace lab07 {

// Row-wise Softmax on an M x N row-major FP32 matrix:
//   y[r, c] = exp(x[r, c] - max_k x[r, k]) / sum_k exp(x[r, k] - max_k x[r, k])
kernellab::LabStatus launch_softmax_safe_2pass(const float* d_x, float* d_y, int M, int N);
kernellab::LabStatus launch_softmax_online_1pass(const float* d_x, float* d_y, int M, int N);
kernellab::LabStatus launch_softmax_online_vec4(const float* d_x, float* d_y, int M, int N);

} // namespace lab07
