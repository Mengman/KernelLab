#pragma once

#include "kernellab/lab_runner.h"

#include <cstddef>
#include <cstdint>

namespace lab06 {

// Inclusive prefix sum: d_out[i] = sum_{j=0..i} d_in[j].
// Level 1 & 2 support single-block inputs (n <= 1024).
// Level 3 supports arbitrary n (multi-block scan).
kernellab::LabStatus launch_scan_kogge_stone_block(
    const int32_t* d_in, int32_t* d_out, std::size_t n);
kernellab::LabStatus launch_scan_blelloch_block(
    const int32_t* d_in, int32_t* d_out, std::size_t n);
kernellab::LabStatus launch_scan_multiblock(
    const int32_t* d_in, int32_t* d_out, std::size_t n);

} // namespace lab06
