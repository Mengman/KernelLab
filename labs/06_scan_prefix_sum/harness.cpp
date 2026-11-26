#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 06: Parallel Prefix Sum (Scan)";
constexpr const char* kDocPath = "docs/assignments/06_scan_prefix_sum.md";

struct Impl {
    std::string name;
    std::string desc;
    bool supports_multiblock;
    std::function<kernellab::LabStatus(const int32_t*, int32_t*, std::size_t)> fn;
};

void fill_small_ints(std::vector<int32_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(-3, 5);
    for (auto& x : v) {
        x = dist(rng);
    }
}

void scan_cpu_ref(const std::vector<int32_t>& in, std::vector<int32_t>& out) {
    int32_t acc = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        acc += in[i];
        out[i] = acc;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = kernellab::parse_lab_args(argc, argv, kLabTitle, kDocPath);
        if (args.mode == kernellab::LabMode::Help) {
            return 0;
        }
        const std::vector<Impl> impls = {
            {"kogge_stone", "Level 1: Single-block Kogge-Stone inclusive scan (N<=1024)", false,
             lab06::launch_scan_kogge_stone_block},
            {"blelloch", "Level 2: Single-block Blelloch work-efficient scan (N<=1024)", false,
             lab06::launch_scan_blelloch_block},
            {"multiblock", "Level 3: Arbitrary-length multi-block inclusive scan", true,
             lab06::launch_scan_multiblock},
        };
        if (args.mode == kernellab::LabMode::List) {
            std::vector<kernellab::KernelSpec> specs;
            for (const auto& m : impls) {
                specs.push_back({m.name, m.desc});
            }
            kernellab::print_kernel_list(specs);
            return 0;
        }

        kernellab::print_lab_header(kLabTitle, kDocPath);

        if (args.mode == kernellab::LabMode::Verify) {
            kernellab::VerifyTracker tracker{};
            const std::vector<std::size_t> block_sizes = {1, 2, 17, 32, 255, 512, 1024};
            const std::vector<std::size_t> large_sizes = {1025, 4096, 65537, 1000003};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                std::vector<std::size_t> sizes = block_sizes;
                if (impl.supports_multiblock) {
                    sizes.insert(sizes.end(), large_sizes.begin(), large_sizes.end());
                }

                bool all_ok = true;
                bool is_todo = false;
                for (const std::size_t n : sizes) {
                    std::vector<int32_t> h_in(n), h_ref(n), h_out(n, -999999);
                    fill_small_ints(h_in, 601u + static_cast<uint32_t>(n));
                    scan_cpu_ref(h_in, h_ref);

                    kernellab::DeviceBuffer<int32_t> d_in(n), d_out(n);
                    d_in.copy_from_host(h_in);
                    d_out.copy_from_host(h_out);

                    const auto st = impl.fn(d_in.data(), d_out.data(), n);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, "N=" + std::to_string(n), st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_out.copy_to_host(h_out);

                    const auto chk = kernellab::check_exact(h_out.data(), h_ref.data(), n);
                    kernellab::print_verify_row(impl.name, "N=" + std::to_string(n), st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const std::size_t n = args.size_override > 0 ? args.size_override : (1u << 22); // 4M ints
        std::vector<int32_t> h_in(n, 1);
        kernellab::DeviceBuffer<int32_t> d_in(n), d_out(n);
        d_in.copy_from_host(h_in);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "multiblock" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const std::size_t run_n = impl.supports_multiblock ? n : 1024;
                    const auto st = impl.fn(d_in.data(), d_out.data(), run_n);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::cout << "Profiled " << impl.name << " (N=" << run_n << "), status="
                              << (st == kernellab::LabStatus::Ok ? "OK" : "TODO") << "\n";
                    return 0;
                }
            }
            std::cerr << "Unknown impl: " << target << "\n";
            return 1;
        }

        kernellab::print_bench_header();
        for (const auto& impl : impls) {
            if (!kernellab::impl_selected(args, impl.name)) {
                continue;
            }
            const std::size_t run_n = impl.supports_multiblock ? n : 1024;
            if (impl.fn(d_in.data(), d_out.data(), run_n) == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_in.data(), d_out.data(), run_n); }, args.warmup, args.iters);
            kernellab::print_bench_row(
                impl.name,
                "N=" + std::to_string(run_n),
                stats,
                2.0 * static_cast<double>(run_n) * sizeof(int32_t),
                static_cast<double>(run_n),
                stats.median);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
