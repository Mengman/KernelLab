#include "kernellab/lab_runner.h"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace kernellab {

namespace {

void print_usage(const std::string& lab_title, const std::string& doc_path) {
    std::cout
        << lab_title << "\n"
        << "Docs: " << doc_path << "\n\n"
        << "Usage:\n"
        << "  --verify            Run correctness tests against CPU reference (default)\n"
        << "  --bench             Benchmark all implemented kernel levels\n"
        << "  --profile           Run single kernel cleanly for ncu / nsys profiling\n"
        << "  --impl <name>       Select one implementation (default: all)\n"
        << "  --size <N>          Override primary benchmark problem size\n"
        << "  --warmup <W>        Benchmark warmup iterations (default: 10)\n"
        << "  --iters <I>         Benchmark timed iterations (default: 50)\n"
        << "  --list              List all kernel levels in this lab\n"
        << "  --help              Show this help message\n";
}

} // namespace

LabArgs parse_lab_args(
    int argc, char** argv, const std::string& lab_title, const std::string& doc_path) {
    LabArgs args{};
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag{argv[i]};
        if (flag == "--verify") {
            args.mode = LabMode::Verify;
        } else if (flag == "--bench") {
            args.mode = LabMode::Bench;
        } else if (flag == "--profile") {
            args.mode = LabMode::Profile;
        } else if (flag == "--list") {
            args.mode = LabMode::List;
        } else if (flag == "--help" || flag == "-h") {
            print_usage(lab_title, doc_path);
            args.mode = LabMode::Help;
            return args;
        } else if (flag == "--impl" && i + 1 < argc) {
            args.impl = argv[++i];
        } else if (flag == "--warmup" && i + 1 < argc) {
            args.warmup = std::stoi(argv[++i]);
        } else if (flag == "--iters" && i + 1 < argc) {
            args.iters = std::stoi(argv[++i]);
        } else if (flag == "--size" && i + 1 < argc) {
            args.size_override = std::stoull(argv[++i]);
        } else {
            throw std::invalid_argument("Unknown or incomplete argument: " + std::string(flag));
        }
    }
    return args;
}

bool impl_selected(const LabArgs& args, const std::string& name) {
    return args.impl == "all" || args.impl == name;
}

void print_lab_header(const std::string& lab_title, const std::string& doc_path) {
    std::cout << "========================================================================\n"
              << "  " << lab_title << "\n"
              << "  Guide: " << doc_path << "\n"
              << "========================================================================\n";
}

void print_kernel_list(const std::vector<KernelSpec>& specs) {
    std::cout << "Available implementations:\n";
    for (const auto& s : specs) {
        std::cout << "  - " << std::left << std::setw(22) << s.name << " " << s.description << "\n";
    }
}

void print_verify_row(
    const std::string& impl_name,
    const std::string& case_name,
    LabStatus status,
    const CheckResult& check) {
    std::cout << "  " << std::left << std::setw(20) << impl_name << " | " << std::setw(22)
              << case_name << " | ";
    if (status == LabStatus::NotImplemented) {
        std::cout << "[TODO]\n";
        return;
    }
    if (check.passed) {
        std::cout << "[PASS]  max_abs=" << std::scientific << std::setprecision(2)
                  << check.max_abs_err << "  max_rel=" << check.max_rel_err << std::defaultfloat
                  << "\n";
    } else {
        std::cout << "[FAIL]  idx=" << check.first_bad_idx << " got=" << check.got_val
                  << " ref=" << check.ref_val << " (bad=" << check.bad_count
                  << ", nan/inf=" << check.nan_or_inf_count << ")\n";
    }
}

void print_bench_header() {
    std::cout << "\n  " << std::left << std::setw(20) << "Impl"
              << " | " << std::setw(18) << "Shape"
              << " | " << std::right << std::setw(9) << "Med (ms)"
              << " | " << std::setw(9) << "Min (ms)"
              << " | " << std::setw(10) << "BW (GB/s)"
              << " | " << std::setw(12) << "Compute"
              << " | " << std::setw(8) << "Speedup"
              << "\n"
              << "  " << std::string(100, '-') << "\n";
}

void print_bench_row(
    const std::string& impl_name,
    const std::string& shape_desc,
    const Stats& ms_stats,
    double bytes_moved,
    double flops,
    double baseline_median_ms) {
    const double sec = ms_stats.median * 1e-3;
    const double gbps = (sec > 0.0 && bytes_moved > 0.0) ? (bytes_moved / 1e9) / sec : 0.0;
    const double gflops = (sec > 0.0 && flops > 0.0) ? (flops / 1e9) / sec : 0.0;

    std::cout << "  " << std::left << std::setw(20) << impl_name
              << " | " << std::setw(18) << shape_desc
              << " | " << std::right << std::fixed << std::setprecision(3) << std::setw(9)
              << ms_stats.median
              << " | " << std::setw(9) << ms_stats.min
              << " | " << std::setprecision(1) << std::setw(10) << gbps
              << " | ";
    if (gflops >= 1000.0) {
        std::cout << std::setprecision(2) << std::setw(7) << (gflops / 1000.0) << " TF/s";
    } else if (gflops > 0.0) {
        std::cout << std::setprecision(1) << std::setw(7) << gflops << " GF/s";
    } else {
        std::cout << std::setw(12) << "-";
    }
    std::cout << " | ";
    if (baseline_median_ms > 0.0 && ms_stats.median > 0.0) {
        std::cout << std::setprecision(2) << std::setw(7) << (baseline_median_ms / ms_stats.median)
                  << "x";
    } else {
        std::cout << std::setw(8) << "1.00x";
    }
    std::cout << std::defaultfloat << "\n";
}

int VerifyTracker::exit_code() const {
    if (failed_impls > 0) {
        return 1;
    }
    if (passed_impls == 0 && todo_impls > 0) {
        return 77; // CTest SKIP_RETURN_CODE: lab not implemented yet.
    }
    return 0;
}

void VerifyTracker::print_summary(const std::string& lab_title) const {
    std::cout << "\nSummary (" << lab_title << "): "
              << passed_impls << " passed, "
              << failed_impls << " failed, "
              << todo_impls << " TODO.\n";
    if (failed_impls == 0 && passed_impls == 0 && todo_impls > 0) {
        std::cout << "Hint: Open kernel.cu in this lab directory and implement Level 1 to begin!\n";
    }
}

} // namespace kernellab
