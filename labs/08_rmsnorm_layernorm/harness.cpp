#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 08: RMSNorm & LayerNorm";
constexpr const char* kDocPath = "docs/assignments/08_rmsnorm_layernorm.md";
constexpr float kEps = 1e-5f;

struct Impl {
    std::string name;
    std::string desc;
    bool is_layernorm;
    std::function<kernellab::LabStatus(const float*, const float*, const float*, float*, int, int, float)> fn;
};

void rmsnorm_cpu_ref(
    const std::vector<float>& x, const std::vector<float>& g, std::vector<double>& y, int M, int N) {
    for (int r = 0; r < M; ++r) {
        const std::size_t off = static_cast<std::size_t>(r) * N;
        double sq = 0.0;
        for (int c = 0; c < N; ++c) {
            const double v = x[off + c];
            sq += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(N) + static_cast<double>(kEps));
        for (int c = 0; c < N; ++c) {
            y[off + c] = static_cast<double>(x[off + c]) * inv_rms * static_cast<double>(g[c]);
        }
    }
}

void layernorm_cpu_ref(
    const std::vector<float>& x,
    const std::vector<float>& g,
    const std::vector<float>& b,
    std::vector<double>& y,
    int M,
    int N) {
    for (int r = 0; r < M; ++r) {
        const std::size_t off = static_cast<std::size_t>(r) * N;
        double mean = 0.0;
        for (int c = 0; c < N; ++c) {
            mean += static_cast<double>(x[off + c]);
        }
        mean /= static_cast<double>(N);
        double var = 0.0;
        for (int c = 0; c < N; ++c) {
            const double d = static_cast<double>(x[off + c]) - mean;
            var += d * d;
        }
        var /= static_cast<double>(N);
        const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(kEps));
        for (int c = 0; c < N; ++c) {
            y[off + c] = (static_cast<double>(x[off + c]) - mean) * inv_std * static_cast<double>(g[c])
                         + static_cast<double>(b[c]);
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
            {"rmsnorm",
             "Level 1: RMSNorm (warp-shuffle block reduction)",
             false,
             [](const float* x, const float* g, const float*, float* y, int M, int N, float eps) {
                 return lab08::launch_rmsnorm(x, g, y, M, N, eps);
             }},
            {"rmsnorm_vec4",
             "Level 2: float4 vectorized RMSNorm",
             false,
             [](const float* x, const float* g, const float*, float* y, int M, int N, float eps) {
                 return lab08::launch_rmsnorm_vec4(x, g, y, M, N, eps);
             }},
            {"layernorm",
             "Level 3: LayerNorm (mean + variance block reduction)",
             true,
             lab08::launch_layernorm},
            {"layernorm_vec4",
             "Level 4: float4 vectorized LayerNorm",
             true,
             lab08::launch_layernorm_vec4},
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
            const std::vector<std::pair<int, int>> shapes = {
                {1, 32}, {8, 128}, {16, 768}, {17, 777}, {32, 4096}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [M, N] : shapes) {
                    const std::size_t total = static_cast<std::size_t>(M) * N;
                    std::vector<float> h_x(total), h_g(N), h_b(N), h_y(total);
                    std::vector<double> h_ref(total);
                    kernellab::fill_random_uniform(h_x, -3.0f, 3.0f, 801u + static_cast<uint32_t>(N));
                    kernellab::fill_random_uniform(h_g, 0.5f, 1.5f, 802u + static_cast<uint32_t>(N));
                    kernellab::fill_random_uniform(h_b, -0.5f, 0.5f, 803u + static_cast<uint32_t>(N));
                    kernellab::fill_sentinel(h_y);

                    if (impl.is_layernorm) {
                        layernorm_cpu_ref(h_x, h_g, h_b, h_ref, M, N);
                    } else {
                        rmsnorm_cpu_ref(h_x, h_g, h_ref, M, N);
                    }

                    kernellab::DeviceBuffer<float> d_x(total), d_g(N), d_b(N), d_y(total);
                    d_x.copy_from_host(h_x);
                    d_g.copy_from_host(h_g);
                    d_b.copy_from_host(h_b);
                    d_y.copy_from_host(h_y);

                    const auto st = impl.fn(d_x.data(), d_g.data(), d_b.data(), d_y.data(), M, N, kEps);
                    const std::string shape_str = std::to_string(M) + "x" + std::to_string(N);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, shape_str, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_y.copy_to_host(h_y);

                    const auto chk = kernellab::check_allclose(h_y.data(), h_ref.data(), total, 1e-4, 1e-4);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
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
        std::vector<float> h_x(total), h_g(N, 1.0f), h_b(N, 0.0f);
        kernellab::fill_random_uniform(h_x, -2.0f, 2.0f, 888u);
        kernellab::DeviceBuffer<float> d_x(total), d_g(N), d_b(N), d_y(total);
        d_x.copy_from_host(h_x);
        d_g.copy_from_host(h_g);
        d_b.copy_from_host(h_b);
        const std::string shape_str = std::to_string(M) + "x" + std::to_string(N);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "rmsnorm" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const auto st = impl.fn(d_x.data(), d_g.data(), d_b.data(), d_y.data(), M, N, kEps);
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
        double base_rms = 0.0;
        double base_ln = 0.0;
        for (const auto& impl : impls) {
            if (!kernellab::impl_selected(args, impl.name)) {
                continue;
            }
            if (impl.fn(d_x.data(), d_g.data(), d_b.data(), d_y.data(), M, N, kEps)
                == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_x.data(), d_g.data(), d_b.data(), d_y.data(), M, N, kEps); },
                args.warmup,
                args.iters);
            double& base = impl.is_layernorm ? base_ln : base_rms;
            if (base == 0.0) {
                base = stats.median;
            }
            kernellab::print_bench_row(
                impl.name,
                shape_str,
                stats,
                2.0 * static_cast<double>(total) * sizeof(float),
                (impl.is_layernorm ? 6.0 : 4.0) * static_cast<double>(total),
                base);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
