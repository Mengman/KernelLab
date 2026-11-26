#pragma once

#include "kernellab/lab_runner.h"

#include <vector>

namespace lab13 {

// Exercise 1: Build a 4x8 row-major layout and evaluate offsets for every (r, c) in row-major order.
kernellab::LabStatus eval_layout_row_major_4x8(std::vector<int>& offsets_out);

// Exercise 2: Compute composition(A, B) where A = Layout<(6, 2), (8, 2)>, B = Layout<(4, 3), (3, 1)>,
// and evaluate R(i) for i in [0, 12).
kernellab::LabStatus eval_composition_12(std::vector<int>& offsets_out);

// Exercise 3: Use zipped_divide to tile an 8x8 row-major matrix into 2x4 tiles; return the flat
// memory offsets when iterating tile (tm, tn) in row-major and within-tile (m, n) in row-major.
kernellab::LabStatus eval_zipped_divide_8x8(std::vector<int>& offsets_out);

// Exercise 4: Compose Swizzle<3, 3, 3> with an 8x64 row-major FP16 SMEM layout (128B per row),
// and return the SMEM bank ID (0..31, 4-byte banks) accessed for each row r in [0, 8) at col = 0
// (each element is 2 bytes, so bank = ((offset_elems * 2) / 4) % 32).
kernellab::LabStatus eval_swizzle_banks_8rows(std::vector<int>& banks_out);

} // namespace lab13
