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

constexpr const char* kLabTitle = "Lab 02: Elementwise Operations & float4 Vectorization";
constexpr const char* kDocPath = "docs/assignments/02_elementwise_vec4.md";

using LaunchFn = std::function<kernellab::LabStatus(
    const float*, const float*, float*, float, float, std::size_t)>;

struct Impl {
    std::string name;
    std::string desc;
    LaunchFn fn;
};

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = kernellab::parse_lab_args(argc, argv, kLabTitle, kDocPath);
        if (args.mode == kernellab::LabMode::Help) {
            return 0;
        }
        const std::vector<Impl> impls = {
            {"plain", "Level 1: 1 thread per element (migrated from P02)", lab02::launch_axpby_plain},
            {"grid_stride", "Level 2: Grid-stride loop (migrated from P02)", lab02::launch_axpby_grid_stride},
            {"vec4", "Level 3 [TODO]: float4 128-bit vectorized + tail", lab02::launch_axpby_vec4},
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
            const std::vector<std::size_t> sizes = {0, 1, 3, 4, 5, 31, 255, 256, 257, 100003};
            constexpr float kAlpha = 1.75f;
            constexpr float kBeta = -0.625f;

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const std::size_t n : sizes) {
                    std::vector<float> h_x(n), h_y(n), h_out(n);
                    kernellab::fill_random_uniform(h_x, -5.0f, 5.0f, 11u + static_cast<uint32_t>(n));
                    kernellab::fill_random_uniform(h_y, -5.0f, 5.0f, 22u + static_cast<uint32_t>(n));
                    kernellab::fill_sentinel(h_out);

                    std::vector<double> ref(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        ref[i] = static_cast<double>(kAlpha) * h_x[i]
                                 + static_cast<double>(kBeta) * h_y[i];
                    }

                    kernellab::DeviceBuffer<float> d_x(n), d_y(n), d_o(n);
                    d_x.copy_from_host(h_x);
                    d_y.copy_from_host(h_y);
                    d_o.copy_from_host(h_out);

                    const auto st = impl.fn(d_x.data(), d_y.data(), d_o.data(), kAlpha, kBeta, n);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, "N=" + std::to_string(n), st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_o.copy_to_host(h_out);

                    const auto chk = kernellab::check_allclose(h_out.data(), ref.data(), n, 1e-5, 1e-5);
                    kernellab::print_verify_row(impl.name, "N=" + std::to_string(n), st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const std::size_t n = args.size_override > 0 ? args.size_override : (1u << 25); // 32M floats (128 MiB/vec)
        std::vector<float> h_x(n, 1.25f), h_y(n, -0.75f);
        kernellab::DeviceBuffer<float> d_x(n), d_y(n), d_o(n);
        d_x.copy_from_host(h_x);
        d_y.copy_from_host(h_y);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "plain" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const auto st = impl.fn(d_x.data(), d_y.data(), d_o.data(), 1.5f, -0.5f, n);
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
        double baseline_ms = 0.0;
        for (const auto& impl : impls) {
            if (!kernellab::impl_selected(args, impl.name)) {
                continue;
            }
            if (impl.fn(d_x.data(), d_y.data(), d_o.data(), 1.5f, -0.5f, n)
                == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_x.data(), d_y.data(), d_o.data(), 1.5f, -0.5f, n); },
                args.warmup,
                args.iters);
            if (baseline_ms == 0.0) {
                baseline_ms = stats.median;
            }
            // Reads x, y and writes o -> 3 * N * sizeof(float) bytes, 3 * N FLOPs.
            kernellab::print_bench_row(
                impl.name,
                "N=" + std::to_string(n),
                stats,
                3.0 * static_cast<double>(n) * sizeof(float),
                3.0 * static_cast<double>(n),
                baseline_ms);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
