#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 04: Parallel Reduction, Warp Shuffle & Dot Product";
constexpr const char* kDocPath = "docs/assignments/04_reduction_warp_shuffle.md";

struct Impl {
    std::string name;
    std::string desc;
    bool is_dot;
    std::function<kernellab::LabStatus(const float*, const float*, float*, std::size_t)> fn;
};

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = kernellab::parse_lab_args(argc, argv, kLabTitle, kDocPath);
        if (args.mode == kernellab::LabMode::Help) {
            return 0;
        }
        const std::vector<Impl> impls = {
            {"sum_smem",
             "Level 1: Shared memory tree reduction (sum)",
             false,
             [](const float* a, const float*, float* o, std::size_t n) {
                 return lab04::launch_reduce_sum_smem(a, o, n);
             }},
            {"sum_warp_shuffle",
             "Level 2: Two-stage warp shuffle reduction (sum)",
             false,
             [](const float* a, const float*, float* o, std::size_t n) {
                 return lab04::launch_reduce_sum_warp_shuffle(a, o, n);
             }},
            {"dot_warp_shuffle",
             "Level 3: Dot product with warp shuffle reduction",
             true,
             lab04::launch_dot_warp_shuffle},
            {"dot_vec4",
             "Level 4: Vectorized float4 dot product",
             true,
             lab04::launch_dot_vec4},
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
            const std::vector<std::size_t> sizes = {1, 3, 31, 32, 33, 255, 256, 1025, 100003};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const std::size_t n : sizes) {
                    std::vector<float> h_a(n), h_b(n);
                    kernellab::fill_random_uniform(h_a, -1.0f, 1.0f, 401u + static_cast<uint32_t>(n));
                    kernellab::fill_random_uniform(h_b, -1.0f, 1.0f, 402u + static_cast<uint32_t>(n));

                    double ref = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        ref += impl.is_dot ? static_cast<double>(h_a[i]) * h_b[i]
                                           : static_cast<double>(h_a[i]);
                    }

                    kernellab::DeviceBuffer<float> d_a(n), d_b(n), d_out(1);
                    d_a.copy_from_host(h_a);
                    d_b.copy_from_host(h_b);
                    d_out.zero();

                    const auto st = impl.fn(d_a.data(), d_b.data(), d_out.data(), n);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, "N=" + std::to_string(n), st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    float got = 0.0f;
                    d_out.copy_to_host(&got, 1);

                    // Reduction accumulates up to 100k floats in arbitrary order; allow FP32 drift.
                    const auto chk = kernellab::check_allclose(&got, &ref, 1, 1e-2, 1e-4);
                    kernellab::print_verify_row(impl.name, "N=" + std::to_string(n), st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const std::size_t n = args.size_override > 0 ? args.size_override : (1u << 24); // 16M floats
        std::vector<float> h_a(n, 0.5f), h_b(n, 0.25f);
        kernellab::DeviceBuffer<float> d_a(n), d_b(n), d_out(1);
        d_a.copy_from_host(h_a);
        d_b.copy_from_host(h_b);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "sum_warp_shuffle" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    d_out.zero();
                    const auto st = impl.fn(d_a.data(), d_b.data(), d_out.data(), n);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::cout << "Profiled " << impl.name << " (N=" << n << "), status="
                              << (st == kernellab::LabStatus::Ok ? "OK" : "TODO") << "\n";
                    return 0;
                }
            }
            std::cerr << "Unknown impl: " << target << "\n";
            return 1;
        }

        kernellab::print_bench_header();
        double baseline_sum_ms = 0.0;
        double baseline_dot_ms = 0.0;
        for (const auto& impl : impls) {
            if (!kernellab::impl_selected(args, impl.name)) {
                continue;
            }
            d_out.zero();
            if (impl.fn(d_a.data(), d_b.data(), d_out.data(), n)
                == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() {
                    d_out.zero();
                    impl.fn(d_a.data(), d_b.data(), d_out.data(), n);
                },
                args.warmup,
                args.iters);
            double& base = impl.is_dot ? baseline_dot_ms : baseline_sum_ms;
            if (base == 0.0) {
                base = stats.median;
            }
            const double bytes = (impl.is_dot ? 2.0 : 1.0) * static_cast<double>(n) * sizeof(float);
            const double flops = (impl.is_dot ? 2.0 : 1.0) * static_cast<double>(n);
            kernellab::print_bench_row(impl.name, "N=" + std::to_string(n), stats, bytes, flops, base);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
