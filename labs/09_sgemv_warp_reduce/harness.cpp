#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 09: SGEMV & Warp-Level Reduction";
constexpr const char* kDocPath = "docs/assignments/09_sgemv_warp_reduce.md";

struct Impl {
    std::string name;
    std::string desc;
    bool small_k_only;
    std::function<kernellab::LabStatus(const float*, const float*, float*, int, int)> fn;
};

void sgemv_cpu_ref(
    const std::vector<float>& a, const std::vector<float>& x, std::vector<double>& y, int M, int K) {
    for (int r = 0; r < M; ++r) {
        double acc = 0.0;
        const std::size_t off = static_cast<std::size_t>(r) * K;
        for (int c = 0; c < K; ++c) {
            acc += static_cast<double>(a[off + c]) * static_cast<double>(x[c]);
        }
        y[r] = acc;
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
            {"warp_k32", "Level 1: 1 warp per row (stride 32)", false, lab09::launch_sgemv_warp_k32},
            {"warp_vec4", "Level 2: 1 warp per row + float4 (stride 128)", false, lab09::launch_sgemv_warp_vec4},
            {"k16_multi_row", "Level 3: 2 rows per warp for K=16", true, lab09::launch_sgemv_k16_multi_row},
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
            const std::vector<std::pair<int, int>> general_shapes = {
                {16, 32}, {64, 128}, {128, 1024}, {512, 4096}};
            const std::vector<std::pair<int, int>> k16_shapes = {{16, 16}, {128, 16}, {1024, 16}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                const auto& shapes = impl.small_k_only ? k16_shapes : general_shapes;
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [M, K] : shapes) {
                    const std::size_t a_sz = static_cast<std::size_t>(M) * K;
                    std::vector<float> h_a(a_sz), h_x(K), h_y(M);
                    std::vector<double> h_ref(M);
                    kernellab::fill_random_uniform(h_a, -1.0f, 1.0f, 901u + static_cast<uint32_t>(K));
                    kernellab::fill_random_uniform(h_x, -1.0f, 1.0f, 902u + static_cast<uint32_t>(M));
                    kernellab::fill_sentinel(h_y);
                    sgemv_cpu_ref(h_a, h_x, h_ref, M, K);

                    kernellab::DeviceBuffer<float> d_a(a_sz), d_x(K), d_y(M);
                    d_a.copy_from_host(h_a);
                    d_x.copy_from_host(h_x);
                    d_y.copy_from_host(h_y);

                    const auto st = impl.fn(d_a.data(), d_x.data(), d_y.data(), M, K);
                    const std::string shape_str = std::to_string(M) + "x" + std::to_string(K);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, shape_str, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_y.copy_to_host(h_y);

                    const auto chk = kernellab::check_allclose(h_y.data(), h_ref.data(), M, 1e-3, 1e-4);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int M = args.size_override > 0 ? static_cast<int>(args.size_override) : 4096;
        const int K = 4096;
        std::vector<float> h_a(static_cast<std::size_t>(M) * K, 0.5f), h_x(K, 0.5f);
        kernellab::DeviceBuffer<float> d_a(h_a.size()), d_x(K), d_y(M);
        d_a.copy_from_host(h_a);
        d_x.copy_from_host(h_x);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "warp_vec4" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const int run_k = impl.small_k_only ? 16 : K;
                    const auto st = impl.fn(d_a.data(), d_x.data(), d_y.data(), M, run_k);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::cout << "Profiled " << impl.name << " (" << M << "x" << run_k << "), status="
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
            const int run_k = impl.small_k_only ? 16 : K;
            if (impl.fn(d_a.data(), d_x.data(), d_y.data(), M, run_k)
                == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_a.data(), d_x.data(), d_y.data(), M, run_k); },
                args.warmup,
                args.iters);
            if (!impl.small_k_only && baseline_ms == 0.0) {
                baseline_ms = stats.median;
            }
            const double bytes =
                (static_cast<double>(M) * run_k + run_k + M) * static_cast<double>(sizeof(float));
            const double flops = 2.0 * static_cast<double>(M) * run_k;
            kernellab::print_bench_row(
                impl.name,
                std::to_string(M) + "x" + std::to_string(run_k),
                stats,
                bytes,
                flops,
                impl.small_k_only ? stats.median : baseline_ms);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
