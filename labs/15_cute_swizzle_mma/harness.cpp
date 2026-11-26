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

constexpr const char* kLabTitle = "Lab 15: CuTe Swizzle SMEM, ldmatrix & TiledMMA";
constexpr const char* kDocPath = "docs/assignments/15_cute_swizzle_mma.md";

struct Impl {
    std::string name;
    std::string desc;
    bool small_only;
    std::function<kernellab::LabStatus(const uint16_t*, const uint16_t*, uint16_t*, int, int, int)> fn;
};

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
            {"single_warp", "Level 1: Single-warp TiledMMA (16x8x16) micro-GEMM", true,
             lab15::launch_cute_mma_single_warp},
            {"swizzle_smem", "Level 2: CTA Swizzle SMEM + ldmatrix + TiledMMA", false,
             lab15::launch_cute_mma_swizzle_smem},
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
            const std::vector<std::tuple<int, int, int>> warp_shapes = {{16, 8, 16}, {16, 16, 32}};
            const std::vector<std::tuple<int, int, int>> cta_shapes = {{128, 128, 64}, {256, 256, 128}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                const auto& shapes = impl.small_only ? warp_shapes : cta_shapes;
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [M, N, K] : shapes) {
                    const std::size_t a_sz = static_cast<std::size_t>(M) * K;
                    const std::size_t b_sz = static_cast<std::size_t>(N) * K;
                    const std::size_t c_sz = static_cast<std::size_t>(M) * N;
                    std::vector<uint16_t> h_a(a_sz), h_b(b_sz), h_c(c_sz, kernellab::fp32_to_fp16(-99.0f));
                    std::vector<double> h_ref(c_sz);
                    kernellab::fill_random_fp16(h_a, -0.5f, 0.5f, 1501u + static_cast<uint32_t>(M));
                    kernellab::fill_random_fp16(h_b, -0.5f, 0.5f, 1502u + static_cast<uint32_t>(N));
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
                    const auto chk = kernellab::check_allclose(h_c_f32.data(), h_ref.data(), c_sz, 5e-2, 2e-2);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int dim = args.size_override > 0 ? static_cast<int>(args.size_override) : 2048;
        const std::size_t sz = static_cast<std::size_t>(dim) * dim;
        std::vector<uint16_t> h_mat(sz, kernellab::fp32_to_fp16(0.125f));
        kernellab::DeviceBuffer<uint16_t> d_a(sz), d_b(sz), d_c(sz);
        d_a.copy_from_host(h_mat);
        d_b.copy_from_host(h_mat);
        const std::string shape_str =
            std::to_string(dim) + "x" + std::to_string(dim) + "x" + std::to_string(dim);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "swizzle_smem" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const int m = impl.small_only ? 16 : dim;
                    const int n = impl.small_only ? 16 : dim;
                    const int k = impl.small_only ? 32 : dim;
                    const auto st = impl.fn(d_a.data(), d_b.data(), d_c.data(), m, n, k);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::cout << "Profiled " << impl.name << " (" << m << "x" << n << "x" << k
                              << "), status=" << (st == kernellab::LabStatus::Ok ? "OK" : "TODO")
                              << "\n";
                    return 0;
                }
            }
            std::cerr << "Unknown impl: " << target << "\n";
            return 1;
        }

        kernellab::print_bench_header();
        if (lab15::launch_cute_mma_swizzle_smem(d_a.data(), d_b.data(), d_c.data(), dim, dim, dim)
            == kernellab::LabStatus::NotImplemented) {
            std::cout << "  swizzle_smem  [TODO]\n";
            return 0;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto stats = kernellab::benchmark_cuda(
            [&]() { lab15::launch_cute_mma_swizzle_smem(d_a.data(), d_b.data(), d_c.data(), dim, dim, dim); },
            args.warmup,
            args.iters);
        kernellab::print_bench_row(
            "swizzle_smem",
            shape_str,
            stats,
            3.0 * static_cast<double>(sz) * sizeof(uint16_t),
            2.0 * static_cast<double>(dim) * dim * dim,
            stats.median);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
