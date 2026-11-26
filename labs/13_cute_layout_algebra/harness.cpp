#include "kernel.h"

#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 13: CuTe Layout Algebra & Swizzle (Host-Only)";
constexpr const char* kDocPath = "docs/assignments/13_cute_layout_algebra.md";

std::vector<int> ref_row_major_4x8() {
    std::vector<int> out;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 8; ++c) {
            out.push_back(r * 8 + c);
        }
    }
    return out;
}

// A = (6, 2):(8, 2), B = (4, 3):(3, 1), evaluated at i = 0..11 in colex order of B.
std::vector<int> ref_composition_12() {
    std::vector<int> out;
    for (int i = 0; i < 12; ++i) {
        const int b0 = i % 4;
        const int b1 = i / 4;
        const int b_val = b0 * 3 + b1 * 1;
        const int a0 = b_val % 6;
        const int a1 = b_val / 6;
        out.push_back(a0 * 8 + a1 * 2);
    }
    return out;
}

std::vector<int> ref_zipped_divide_8x8() {
    std::vector<int> out;
    for (int tm = 0; tm < 4; ++tm) {
        for (int tn = 0; tn < 2; ++tn) {
            for (int m = 0; m < 2; ++m) {
                for (int n = 0; n < 4; ++n) {
                    const int r = tm * 2 + m;
                    const int c = tn * 4 + n;
                    out.push_back(r * 8 + c);
                }
            }
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = kernellab::parse_lab_args(argc, argv, kLabTitle, kDocPath);
        if (args.mode == kernellab::LabMode::Help) {
            return 0;
        }
        const std::vector<kernellab::KernelSpec> specs = {
            {"layout_basics", "Exercise 1: 4x8 row-major CuTe Layout mapping"},
            {"composition", "Exercise 2: Layout composition(A, B)"},
            {"zipped_divide", "Exercise 3: zipped_divide 8x8 into 2x4 tiles"},
            {"swizzle_banks", "Exercise 4: Swizzle<3,3,3> bank-conflict-free SMEM check"},
        };
        if (args.mode == kernellab::LabMode::List) {
            kernellab::print_kernel_list(specs);
            return 0;
        }

        kernellab::print_lab_header(kLabTitle, kDocPath);
        kernellab::VerifyTracker tracker{};

        if (kernellab::impl_selected(args, "layout_basics")) {
            std::vector<int> got;
            const auto st = lab13::eval_layout_row_major_4x8(got);
            const auto ref = ref_row_major_4x8();
            kernellab::CheckResult chk{};
            if (st == kernellab::LabStatus::Ok) {
                chk = (got.size() == ref.size())
                          ? kernellab::check_exact(got.data(), ref.data(), ref.size())
                          : kernellab::CheckResult{false, 1.0, 1.0, 0,
                                                   static_cast<double>(got.size()),
                                                   static_cast<double>(ref.size()), 1, 0};
            }
            kernellab::print_verify_row("layout_basics", "4x8_row_major", st, chk);
            tracker.record_impl(st == kernellab::LabStatus::NotImplemented, chk.passed);
        }

        if (kernellab::impl_selected(args, "composition")) {
            std::vector<int> got;
            const auto st = lab13::eval_composition_12(got);
            const auto ref = ref_composition_12();
            kernellab::CheckResult chk{};
            if (st == kernellab::LabStatus::Ok) {
                chk = (got.size() == ref.size())
                          ? kernellab::check_exact(got.data(), ref.data(), ref.size())
                          : kernellab::CheckResult{false, 1.0, 1.0, 0,
                                                   static_cast<double>(got.size()),
                                                   static_cast<double>(ref.size()), 1, 0};
            }
            kernellab::print_verify_row("composition", "A_comp_B_12", st, chk);
            tracker.record_impl(st == kernellab::LabStatus::NotImplemented, chk.passed);
        }

        if (kernellab::impl_selected(args, "zipped_divide")) {
            std::vector<int> got;
            const auto st = lab13::eval_zipped_divide_8x8(got);
            const auto ref = ref_zipped_divide_8x8();
            kernellab::CheckResult chk{};
            if (st == kernellab::LabStatus::Ok) {
                chk = (got.size() == ref.size())
                          ? kernellab::check_exact(got.data(), ref.data(), ref.size())
                          : kernellab::CheckResult{false, 1.0, 1.0, 0,
                                                   static_cast<double>(got.size()),
                                                   static_cast<double>(ref.size()), 1, 0};
            }
            kernellab::print_verify_row("zipped_divide", "8x8_by_2x4", st, chk);
            tracker.record_impl(st == kernellab::LabStatus::NotImplemented, chk.passed);
        }

        if (kernellab::impl_selected(args, "swizzle_banks")) {
            std::vector<int> banks;
            const auto st = lab13::eval_swizzle_banks_8rows(banks);
            kernellab::CheckResult chk{};
            if (st == kernellab::LabStatus::Ok) {
                std::set<int> uniq(banks.begin(), banks.end());
                // All 8 rows must land on 8 distinct 4-byte bank groups (every 4 banks apart).
                chk.passed = (banks.size() == 8 && uniq.size() == 8);
                if (!chk.passed) {
                    chk.got_val = static_cast<double>(uniq.size());
                    chk.ref_val = 8.0;
                    chk.bad_count = 1;
                }
            }
            kernellab::print_verify_row("swizzle_banks", "Swizzle<3,3,3>_8rows", st, chk);
            tracker.record_impl(st == kernellab::LabStatus::NotImplemented, chk.passed);
        }

        tracker.print_summary(kLabTitle);
        return tracker.exit_code();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
