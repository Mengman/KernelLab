#pragma once

#include "kernellab/lab_runner.h"

#include <cstddef>

namespace lab04 {

// Computes scalar sum of d_in[0..n) into d_out[0] (caller zeroes d_out before launch).
kernellab::LabStatus launch_reduce_sum_smem(const float* d_in, float* d_out, std::size_t n);
kernellab::LabStatus launch_reduce_sum_warp_shuffle(const float* d_in, float* d_out, std::size_t n);

// Computes dot product sum_i(d_a[i] * d_b[i]) into d_out[0] (caller zeroes d_out before launch).
kernellab::LabStatus launch_dot_warp_shuffle(
    const float* d_a, const float* d_b, float* d_out, std::size_t n);
kernellab::LabStatus launch_dot_vec4(
    const float* d_a, const float* d_b, float* d_out, std::size_t n);

} // namespace lab04
