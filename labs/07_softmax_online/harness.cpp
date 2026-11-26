#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 07: Safe Softmax & Online Softmax";
constexpr const char* kDocPath = "docs/assignments/07_softmax_online.md";

using LaunchFn = std::function<kernellab::LabStatus(const float*, float*, int, int)>;

struct Impl {
    std::string name;
    std::string desc;
    LaunchFn fn;
};

void softmax_cpu_ref(const std::vector<float>& x, std::vector<double>& y, int M, int N) {
    for (int r = 0; r < M; ++r) {
        const std::size_t off = static_cast<std::size_t>(r) * N;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int c = 0; c < N; ++c) {
            max_v = std::max(max_v, static_cast<double>(x[off + c]));
        }
        double sum = 0.0;
        for (int c = 0; c < N; ++c) {
            const double e = std::exp(static_cast<double>(x[off + c]) - max_v);
            y[off + c] = e;
            sum += e;
        }
        for (int c = 0; c < N; ++c) {
            y[off + c] /= sum;
        }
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
            {"safe_2pass", "Level 1: Safe Softmax (max pass + exp/sum pass)", lab07::launch_softmax_safe_2pass},
            {"online_1pass", "Level 2: Online Softmax (single-pass m,d merge)", lab07::launch_softmax_online_1pass},
            {"online_vec4", "Level 3: float4 vectorized Online Softmax", lab07::launch_softmax_online_vec4},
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
            struct Case {
                std::string label;
                int M;
                int N;
                float lo;
                float hi;
            };
            const std::vector<Case> cases = {
                {"1x32_normal", 1, 32, -5.0f, 5.0f},
                {"16x128_normal", 16, 128, -5.0f, 5.0f},
                {"32x1024_normal", 32, 1024, -10.0f, 10.0f},
                {"17x777_odd", 17, 777, -5.0f, 5.0f},
                {"8x4096_overflow", 8, 4096, 80.0f, 120.0f},
            };

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& c : cases) {
                    const std::size_t total = static_cast<std::size_t>(c.M) * c.N;
                    std::vector<float> h_x(total), h_y(total);
                    std::vector<double> h_ref(total);
                    kernellab::fill_random_uniform(h_x, c.lo, c.hi, 701u + static_cast<uint32_t>(c.N));
                    kernellab::fill_sentinel(h_y);
                    softmax_cpu_ref(h_x, h_ref, c.M, c.N);

                    kernellab::DeviceBuffer<float> d_x(total), d_y(total);
                    d_x.copy_from_host(h_x);
                    d_y.copy_from_host(h_y);

                    const auto st = impl.fn(d_x.data(), d_y.data(), c.M, c.N);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, c.label, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_y.copy_to_host(h_y);

                    const auto chk = kernellab::check_allclose(h_y.data(), h_ref.data(), total, 1e-5, 1e-4);
                    kernellab::print_verify_row(impl.name, c.label, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int M = 4096;
        const int N = args.size_override > 0 ? static_cast<int>(args.size_override) : 4096;
        const std::size_t total = static_cast<std::size_t>(M) * N;
        std::vector<float> h_x(total);
        kernellab::fill_random_uniform(h_x, -5.0f, 5.0f, 777u);
        kernellab::DeviceBuffer<float> d_x(total), d_y(total);
        d_x.copy_from_host(h_x);
        const std::string shape_str = std::to_string(M) + "x" + std::to_string(N);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "online_1pass" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const auto st = impl.fn(d_x.data(), d_y.data(), M, N);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::cout << "Profiled " << impl.name << " (" << shape_str << "), status="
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
            if (impl.fn(d_x.data(), d_y.data(), M, N) == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_x.data(), d_y.data(), M, N); }, args.warmup, args.iters);
            if (baseline_ms == 0.0) {
                baseline_ms = stats.median;
            }
            kernellab::print_bench_row(
                impl.name,
                shape_str,
                stats,
                2.0 * static_cast<double>(total) * sizeof(float),
                5.0 * static_cast<double>(total),
                baseline_ms);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
