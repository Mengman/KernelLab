#pragma once

#include "kernellab/lab_runner.h"

namespace lab14 {

// Level 1 & 2: Matrix copy B[M, N] = A[M, N] (row-major FP32) using CuTe Tensor + TiledCopy.
kernellab::LabStatus launch_cute_copy_basic(const float* d_in, float* d_out, int M, int N);
kernellab::LabStatus launch_cute_tiled_copy_g2s(const float* d_in, float* d_out, int M, int N);

// Level 3: Matrix transpose B[N, M] = A[M, N]^T using CuTe Swizzled SMEM + TiledCopy.
kernellab::LabStatus launch_cute_transpose(const float* d_in, float* d_out, int M, int N);

} // namespace lab14
