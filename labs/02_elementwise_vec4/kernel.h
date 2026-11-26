#pragma once

#include "kernellab/lab_runner.h"

#include <cstddef>

namespace lab02 {

// Computes o[i] = alpha * x[i] + beta * y[i] for i in [0, n).
kernellab::LabStatus launch_axpby_plain(
    const float* d_x, const float* d_y, float* d_o, float alpha, float beta, std::size_t n);

kernellab::LabStatus launch_axpby_grid_stride(
    const float* d_x, const float* d_y, float* d_o, float alpha, float beta, std::size_t n);

kernellab::LabStatus launch_axpby_vec4(
    const float* d_x, const float* d_y, float* d_o, float alpha, float beta, std::size_t n);

} // namespace lab02
