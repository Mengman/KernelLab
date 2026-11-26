#pragma once

#include "kernellab/lab_runner.h"

#include <cstddef>
#include <cstdint>

namespace lab05 {

inline constexpr int kNumBins = 256;

// Computes 256-bin histogram over d_in[0..n), where each element is in [0, 255].
// Caller zeroes d_hist[0..256) before each launch.
kernellab::LabStatus launch_hist_global_atomic(
    const uint32_t* d_in, uint32_t* d_hist, std::size_t n);
kernellab::LabStatus launch_hist_smem_privatized(
    const uint32_t* d_in, uint32_t* d_hist, std::size_t n);
kernellab::LabStatus launch_hist_smem_vec4(
    const uint32_t* d_in, uint32_t* d_hist, std::size_t n);

} // namespace lab05
