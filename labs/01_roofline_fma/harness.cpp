#include "kernel.h"

#include "kernellab/bench.h"
#include "kernellab/cuda_buffer.h"
#include "kernellab/cuda_check.h"
#include "kernellab/lab_runner.h"
#include "kernellab/verify.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 01: GPU Execution Model, Roofline & FMA";
constexpr const char* kDocPath = "docs/assignments/01_roofline_fma.md";

void fma_cpu_ref(const std::vector<float>& a, const std::vector<float>& b, std::vector<double>& c) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        c[i] += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
}

void bench_memcpy_ceilings(std::size_t n, int warmup, int iters) {
    const std::size_t bytes = n * sizeof(float);
    std::vector<float> h_src(n, 1.25f);
    std::vector<float> h_dst(n, 0.0f);
    kernellab::DeviceBuffer<float> d_src(n);
    kernellab::DeviceBuffer<float> d_dst(n);

    const auto d2d = kernellab::benchmark_cuda(
        [&]() {
            CUDA_CHECK(cudaMemcpy(d_dst.data(), d_src.data(), bytes, cudaMemcpyDeviceToDevice));
        },
        warmup,
        iters);
    kernellab::print_bench_row(
        "memcpy_d2d",
        std::to_string(bytes / (1024 * 1024)) + " MiB",
        d2d,
        2.0 * static_cast<double>(bytes),
        0.0,
        d2d.median);

    const auto h2d = kernellab::benchmark_cuda(
        [&]() {
            CUDA_CHECK(cudaMemcpy(d_src.data(), h_src.data(), bytes, cudaMemcpyHostToDevice));
        },
        std::min(warmup, 3),
        std::min(iters, 15));
    kernellab::print_bench_row(
        "memcpy_h2d_page",
        std::to_string(bytes / (1024 * 1024)) + " MiB",
        h2d,
        static_cast<double>(bytes),
        0.0,
        d2d.median);

    const auto d2h = kernellab::benchmark_cuda(
        [&]() {
            CUDA_CHECK(cudaMemcpy(h_dst.data(), d_src.data(), bytes, cudaMemcpyDeviceToHost));
        },
        std::min(warmup, 3),
        std::min(iters, 15));
    kernellab::print_bench_row(
        "memcpy_d2h_page",
        std::to_string(bytes / (1024 * 1024)) + " MiB",
        d2h,
        static_cast<double>(bytes),
        0.0,
        d2d.median);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = kernellab::parse_lab_args(argc, argv, kLabTitle, kDocPath);
        if (args.mode == kernellab::LabMode::Help) {
            return 0;
        }
        const std::vector<kernellab::KernelSpec> specs = {
            {"fma_grid_stride", "Grid-stride FMA: c[i] += a[i] * b[i] (migrated from P01)"},
        };
        if (args.mode == kernellab::LabMode::List) {
            kernellab::print_kernel_list(specs);
            return 0;
        }

        kernellab::print_lab_header(kLabTitle, kDocPath);

        if (args.mode == kernellab::LabMode::Verify) {
            kernellab::VerifyTracker tracker{};
            const std::vector<std::size_t> sizes = {0, 1, 31, 255, 256, 257, 100003};
            if (kernellab::impl_selected(args, "fma_grid_stride")) {
                bool all_ok = true;
                bool is_todo = false;
                for (const std::size_t n : sizes) {
                    std::vector<float> h_a(n), h_b(n), h_c0(n), h_out(n);
                    kernellab::fill_random_uniform(h_a, -2.0f, 2.0f, 101u + static_cast<uint32_t>(n));
                    kernellab::fill_random_uniform(h_b, -2.0f, 2.0f, 202u + static_cast<uint32_t>(n));
                    kernellab::fill_random_uniform(h_c0, -2.0f, 2.0f, 303u + static_cast<uint32_t>(n));

                    std::vector<double> ref(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        ref[i] = static_cast<double>(h_c0[i]);
                    }
                    fma_cpu_ref(h_a, h_b, ref);

                    kernellab::DeviceBuffer<float> d_a(n), d_b(n), d_c(n);
                    d_a.copy_from_host(h_a);
                    d_b.copy_from_host(h_b);
                    d_c.copy_from_host(h_c0);

                    const auto st = lab01::launch_fma_grid_stride(d_a.data(), d_b.data(), d_c.data(), n);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row("fma_grid_stride", "N=" + std::to_string(n), st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_c.copy_to_host(h_out);

                    const auto chk = kernellab::check_allclose(h_out.data(), ref.data(), n, 1e-5, 1e-5);
                    kernellab::print_verify_row("fma_grid_stride", "N=" + std::to_string(n), st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const std::size_t n = args.size_override > 0 ? args.size_override : (1u << 24); // 16M floats (64 MiB/vec)
        std::vector<float> h_a(n, 1.5f), h_b(n, 0.5f), h_c(n, 0.25f);
        kernellab::DeviceBuffer<float> d_a(n), d_b(n), d_c(n);
        d_a.copy_from_host(h_a);
        d_b.copy_from_host(h_b);
        d_c.copy_from_host(h_c);

        if (args.mode == kernellab::LabMode::Profile) {
            const auto st = lab01::launch_fma_grid_stride(d_a.data(), d_b.data(), d_c.data(), n);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::cout << "Profiled fma_grid_stride (N=" << n << "), status="
                      << (st == kernellab::LabStatus::Ok ? "OK" : "TODO") << "\n";
            return 0;
        }

        // Benchmark mode: show empirical H2D/D2H/D2D ceilings + FMA effective bandwidth.
        kernellab::print_bench_header();
        bench_memcpy_ceilings(n, args.warmup, args.iters);

        const auto fma_stats = kernellab::benchmark_cuda(
            [&]() {
                lab01::launch_fma_grid_stride(d_a.data(), d_b.data(), d_c.data(), n);
            },
            args.warmup,
            args.iters);
        // Reads a, b, c and writes c -> 4 * N * sizeof(float) bytes, 2 * N FLOPs.
        kernellab::print_bench_row(
            "fma_grid_stride",
            "N=" + std::to_string(n),
            fma_stats,
            4.0 * static_cast<double>(n) * sizeof(float),
            2.0 * static_cast<double>(n),
            fma_stats.median);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
