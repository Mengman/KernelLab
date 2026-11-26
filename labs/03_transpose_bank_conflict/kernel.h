#pragma once

#include "kernellab/lab_runner.h"

namespace lab03 {

// Out-of-place transpose: B[col * M + row] = A[row * N + col], where A is M x N (row-major).
kernellab::LabStatus launch_transpose_naive(const float* d_in, float* d_out, int M, int N);
kernellab::LabStatus launch_transpose_smem(const float* d_in, float* d_out, int M, int N);
kernellab::LabStatus launch_transpose_smem_pad(const float* d_in, float* d_out, int M, int N);
kernellab::LabStatus launch_transpose_vec4(const float* d_in, float* d_out, int M, int N);

} // namespace lab03
