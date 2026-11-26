#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <functional>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 11: HGEMM on Tensor Cores (WMMA -> mma.sync + cp.async)";
constexpr const char* kDocPath = "docs/assignments/11_hgemm_tensor_core.md";

struct Impl {
    std::string name;
    std::string desc;
    std::function<kernellab::LabStatus(const uint16_t*, const uint16_t*, uint16_t*, int, int, int)> fn;
};

// TN GEMM CPU reference: A[M, K] row-major, B_col[N, K] row-major -> C[M, N] row-major.
void hgemm_tn_cpu_ref(
    const std::vector<uint16_t>& a,
    const std::vector<uint16_t>& b_col,
    std::vector<double>& c,
    int M,
    int N,
    int K) {
    for (int i = 0; i < M; ++i) {
        const std::size_t a_row = static_cast<std::size_t>(i) * K;
        for (int j = 0; j < N; ++j) {
            const std::size_t b_row = static_cast<std::size_t>(j) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(kernellab::fp16_to_fp32(a[a_row + k]))
                       * static_cast<double>(kernellab::fp16_to_fp32(b_col[b_row + k]));
            }
            c[static_cast<std::size_t>(i) * N + j] = acc;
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
            {"wmma", "Level 1: nvcuda::wmma 16x16x16 Tensor Core baseline", lab11::launch_hgemm_wmma},
            {"mma_ldmatrix", "Level 2: PTX mma.sync.m16n8k16 + ldmatrix", lab11::launch_hgemm_mma_ldmatrix},
            {"mma_stages_swizzle", "Level 3: cp.async multistage + XOR Swizzle + prefetch",
             lab11::launch_hgemm_mma_stages_swizzle},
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
            const std::vector<std::tuple<int, int, int>> shapes = {
                {128, 128, 64}, {256, 256, 128}, {256, 128, 256}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [M, N, K] : shapes) {
                    const std::size_t a_sz = static_cast<std::size_t>(M) * K;
                    const std::size_t b_sz = static_cast<std::size_t>(N) * K;
                    const std::size_t c_sz = static_cast<std::size_t>(M) * N;
                    std::vector<uint16_t> h_a(a_sz), h_b(b_sz), h_c(c_sz, kernellab::fp32_to_fp16(-99.0f));
                    std::vector<double> h_ref(c_sz);
                    kernellab::fill_random_fp16(h_a, -0.5f, 0.5f, 1101u + static_cast<uint32_t>(M));
                    kernellab::fill_random_fp16(h_b, -0.5f, 0.5f, 1102u + static_cast<uint32_t>(N));
                    hgemm_tn_cpu_ref(h_a, h_b, h_ref, M, N, K);

                    kernellab::DeviceBuffer<uint16_t> d_a(a_sz), d_b(b_sz), d_c(c_sz);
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

                    std::vector<float> h_c_f32(c_sz);
                    for (std::size_t i = 0; i < c_sz; ++i) {
                        h_c_f32[i] = kernellab::fp16_to_fp32(h_c[i]);
                    }
                    // FP16 accumulation & truncation tolerance.
                    const auto chk = kernellab::check_allclose(h_c_f32.data(), h_ref.data(), c_sz, 5e-2, 2e-2);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int dim = args.size_override > 0 ? static_cast<int>(args.size_override) : 4096;
        const int M = dim, N = dim, K = dim;
        const std::size_t sz = static_cast<std::size_t>(dim) * dim;
        std::vector<uint16_t> h_a(sz, kernellab::fp32_to_fp16(0.125f));
        std::vector<uint16_t> h_b(sz, kernellab::fp32_to_fp16(0.125f));
        kernellab::DeviceBuffer<uint16_t> d_a(sz), d_b(sz), d_c(sz);
        d_a.copy_from_host(h_a);
        d_b.copy_from_host(h_b);
        const std::string shape_str = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "mma_stages_swizzle" : args.impl;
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
        const double bytes = 3.0 * static_cast<double>(sz) * sizeof(uint16_t);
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
