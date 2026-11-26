// Lab 06: Parallel Prefix Sum (Scan) — Kogge-Stone, Blelloch & Multi-Block
// Guide: docs/assignments/06_scan_prefix_sum.md
//
// Level 1 (kogge_stone) : TODO — single-block inclusive scan (O(N log N) work, n <= 1024)
// Level 2 (blelloch)    : TODO — single-block work-efficient Up/Down-Sweep scan (O(N) work, n <= 1024)
// Level 3 (multiblock)  : TODO — arbitrary-length multi-block hierarchical inclusive scan

#include "kernel.h"
#include "kernellab/common.cuh"
#include "kernellab/cuda_check.h"

namespace lab06 {

kernellab::LabStatus launch_scan_kogge_stone_block(
    const int32_t* d_in, int32_t* d_out, std::size_t n) {
    (void)d_in;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_scan_blelloch_block(
    const int32_t* d_in, int32_t* d_out, std::size_t n) {
    (void)d_in;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

kernellab::LabStatus launch_scan_multiblock(
    const int32_t* d_in, int32_t* d_out, std::size_t n) {
    (void)d_in;
    (void)d_out;
    (void)n;
    return kernellab::LabStatus::NotImplemented;
}

} // namespace lab06
