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

constexpr const char* kLabTitle = "Lab 14: CuTe Tensor, Partitioning & TiledCopy";
constexpr const char* kDocPath = "docs/assignments/14_cute_tiled_copy.md";

struct Impl {
    std::string name;
    std::string desc;
    bool is_transpose;
    std::function<kernellab::LabStatus(const float*, float*, int, int)> fn;
};

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = kernellab::parse_lab_args(argc, argv, kLabTitle, kDocPath);
        if (args.mode == kernellab::LabMode::Help) {
            return 0;
        }
        const std::vector<Impl> impls = {
            {"copy_basic", "Level 1: CuTe make_tensor + local_tile + copy", false,
             lab14::launch_cute_copy_basic},
            {"tiled_copy_g2s", "Level 2: CuTe TiledCopy + 128-bit cp.async G2S->S2G", false,
             lab14::launch_cute_tiled_copy_g2s},
            {"cute_transpose", "Level 3: CuTe Swizzled SMEM Transpose", true,
             lab14::launch_cute_transpose},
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
            const std::vector<std::pair<int, int>> shapes = {{64, 64}, {128, 256}, {512, 512}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [M, N] : shapes) {
                    const std::size_t total = static_cast<std::size_t>(M) * N;
                    std::vector<float> h_in(total), h_out(total), h_ref(total);
                    kernellab::fill_random_uniform(h_in, -10.0f, 10.0f, 1401u + static_cast<uint32_t>(M));
                    kernellab::fill_sentinel(h_out);
                    if (impl.is_transpose) {
                        for (int r = 0; r < M; ++r) {
                            for (int c = 0; c < N; ++c) {
                                h_ref[static_cast<std::size_t>(c) * M + r] =
                                    h_in[static_cast<std::size_t>(r) * N + c];
                            }
                        }
                    } else {
                        h_ref = h_in;
                    }

                    kernellab::DeviceBuffer<float> d_in(total), d_out(total);
                    d_in.copy_from_host(h_in);
                    d_out.copy_from_host(h_out);

                    const auto st = impl.fn(d_in.data(), d_out.data(), M, N);
                    const std::string shape_str = std::to_string(M) + "x" + std::to_string(N);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, shape_str, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_out.copy_to_host(h_out);

                    const auto chk = kernellab::check_allclose(h_out.data(), h_ref.data(), total, 0.0, 0.0);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int dim = args.size_override > 0 ? static_cast<int>(args.size_override) : 4096;
        const std::size_t total = static_cast<std::size_t>(dim) * dim;
        std::vector<float> h_in(total, 1.0f);
        kernellab::DeviceBuffer<float> d_in(total), d_out(total);
        d_in.copy_from_host(h_in);
        const std::string shape_str = std::to_string(dim) + "x" + std::to_string(dim);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "cute_transpose" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const auto st = impl.fn(d_in.data(), d_out.data(), dim, dim);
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
            if (impl.fn(d_in.data(), d_out.data(), dim, dim) == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_in.data(), d_out.data(), dim, dim); }, args.warmup, args.iters);
            if (baseline_ms == 0.0) {
                baseline_ms = stats.median;
            }
            kernellab::print_bench_row(
                impl.name,
                shape_str,
                stats,
                2.0 * static_cast<double>(total) * sizeof(float),
                0.0,
                baseline_ms);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
