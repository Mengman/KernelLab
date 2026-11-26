#pragma once

#include "kernellab/stats.h"
#include "kernellab/verify.h"

#include <cstddef>
#include <string>
#include <vector>

namespace kernellab {

enum class LabStatus {
    Ok = 0,
    NotImplemented = 1,
};

enum class LabMode {
    Verify,
    Bench,
    Profile,
    List,
    Help,
};

struct LabArgs {
    LabMode mode = LabMode::Verify;
    std::string impl = "all";
    int warmup = 10;
    int iters = 50;
    std::size_t size_override = 0;
};

struct KernelSpec {
    std::string name;
    std::string description;
};

// Parses standard lab CLI flags:
//   --verify (default) | --bench | --profile | --list | --help
//   --impl <name> | --warmup <W> | --iters <I> | --size <N>
LabArgs parse_lab_args(
    int argc, char** argv, const std::string& lab_title, const std::string& doc_path);

bool impl_selected(const LabArgs& args, const std::string& name);

void print_lab_header(const std::string& lab_title, const std::string& doc_path);
void print_kernel_list(const std::vector<KernelSpec>& specs);

void print_verify_row(
    const std::string& impl_name,
    const std::string& case_name,
    LabStatus status,
    const CheckResult& check);

void print_bench_header();
void print_bench_row(
    const std::string& impl_name,
    const std::string& shape_desc,
    const Stats& ms_stats,
    double bytes_moved,
    double flops,
    double baseline_median_ms = 0.0);

// Tracks verification outcomes across all implementations and computes the proper exit code:
//   - Exit 1: at least one implemented kernel failed verification.
//   - Exit 77: all checked kernels are NotImplemented (CTest SKIP_RETURN_CODE).
//   - Exit 0: at least one kernel is implemented and all implemented kernels passed.
struct VerifyTracker {
    int passed_impls = 0;
    int failed_impls = 0;
    int todo_impls = 0;

    void record_impl(bool is_todo, bool all_cases_passed) {
        if (is_todo) {
            ++todo_impls;
        } else if (all_cases_passed) {
            ++passed_impls;
        } else {
            ++failed_impls;
        }
    }

    int exit_code() const;
    void print_summary(const std::string& lab_title) const;
};

} // namespace kernellab
