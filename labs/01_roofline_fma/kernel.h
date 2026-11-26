#pragma once

#include "kernellab/lab_runner.h"

#include <cstddef>

namespace lab01 {

// Computes c[i] += a[i] * b[i] for i in [0, n).
kernellab::LabStatus launch_fma_grid_stride(
    const float* d_a, const float* d_b, float* d_c, std::size_t n);

} // namespace lab01
