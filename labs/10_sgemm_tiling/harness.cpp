#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 10: SGEMM Tiling, Register Blocking & Double Buffering";
constexpr const char* kDocPath = "docs/assignments/10_sgemm_tiling.md";

struct Impl {
    std::string name;
    std::string desc;
    bool aligned_only;
    std::function<kernellab::LabStatus(const float*, const float*, float*, int, int, int)> fn;
};

void sgemm_cpu_ref(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<double>& c,
    int M,
    int N,
    int K) {
    std::fill(c.begin(), c.end(), 0.0);
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            const double aik = a[static_cast<std::size_t>(i) * K + k];
            const std::size_t b_row = static_cast<std::size_t>(k) * N;
            const std::size_t c_row = static_cast<std::size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                c[c_row + j] += aik * static_cast<double>(b[b_row + j]);
            }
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
            {"naive", "Level 1: Naive 1-thread-per-element SGEMM", false, lab10::launch_sgemm_naive},
            {"block_tile", "Level 2: 32x32 Shared Memory tiled SGEMM", false, lab10::launch_sgemm_block_tile},
            {"thread_tile_vec4", "Level 3: 128x128 block + 8x8 thread tile + float4", true,
             lab10::launch_sgemm_thread_tile_vec4},
            {"double_buffer", "Level 4: 2-stage SMEM double-buffered SGEMM", true,
             lab10::launch_sgemm_double_buffer},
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
            const std::vector<std::tuple<int, int, int>> aligned_shapes = {
                {128, 128, 64}, {256, 256, 128}, {256, 128, 256}};
            const std::vector<std::tuple<int, int, int>> edge_shapes = {
                {37, 53, 41}, {128, 128, 64}, {256, 256, 128}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                const auto& shapes = impl.aligned_only ? aligned_shapes : edge_shapes;
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [M, N, K] : shapes) {
                    const std::size_t a_sz = static_cast<std::size_t>(M) * K;
                    const std::size_t b_sz = static_cast<std::size_t>(K) * N;
                    const std::size_t c_sz = static_cast<std::size_t>(M) * N;
                    std::vector<float> h_a(a_sz), h_b(b_sz), h_c(c_sz);
                    std::vector<double> h_ref(c_sz);
                    kernellab::fill_random_uniform(h_a, -1.0f, 1.0f, 1001u + static_cast<uint32_t>(M));
                    kernellab::fill_random_uniform(h_b, -1.0f, 1.0f, 1002u + static_cast<uint32_t>(N));
                    kernellab::fill_sentinel(h_c);
                    sgemm_cpu_ref(h_a, h_b, h_ref, M, N, K);

                    kernellab::DeviceBuffer<float> d_a(a_sz), d_b(b_sz), d_c(c_sz);
                    d_a.copy_from_host(h_a);
                    d_b.copy_from_host(h_b);
                    d_c.copy_from_host(h_c);

                    const auto st = impl.fn(d_a.data(), d_b.data(), d_c.data(), M, N, K);
                    const std::string shape_str =
                        std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, shape_str, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_c.copy_to_host(h_c);

                    const auto chk = kernellab::check_allclose(h_c.data(), h_ref.data(), c_sz, 1e-3, 1e-4);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int dim = args.size_override > 0 ? static_cast<int>(args.size_override) : 2048;
        const int M = dim, N = dim, K = dim;
        const std::size_t sz = static_cast<std::size_t>(dim) * dim;
        std::vector<float> h_a(sz, 0.25f), h_b(sz, 0.25f);
        kernellab::DeviceBuffer<float> d_a(sz), d_b(sz), d_c(sz);
        d_a.copy_from_host(h_a);
        d_b.copy_from_host(h_b);
        const std::string shape_str = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "thread_tile_vec4" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const auto st = impl.fn(d_a.data(), d_b.data(), d_c.data(), M, N, K);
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
        const double bytes = 3.0 * static_cast<double>(sz) * sizeof(float);
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        for (const auto& impl : impls) {
            if (!kernellab::impl_selected(args, impl.name)) {
                continue;
            }
            if (impl.fn(d_a.data(), d_b.data(), d_c.data(), M, N, K)
                == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_a.data(), d_b.data(), d_c.data(), M, N, K); },
                args.warmup,
                args.iters);
            if (baseline_ms == 0.0) {
                baseline_ms = stats.median;
            }
            kernellab::print_bench_row(impl.name, shape_str, stats, bytes, flops, baseline_ms);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
