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
#include <tuple>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 12: FlashAttention-2 (IO-Aware Online Attention)";
constexpr const char* kDocPath = "docs/assignments/12_flash_attention.md";

struct Impl {
    std::string name;
    std::string desc;
    std::function<kernellab::LabStatus(const float*, const float*, const float*, float*, int, int, int, int)>
        fn;
};

void attention_cpu_ref(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    std::vector<double>& o,
    int B,
    int H,
    int N,
    int d) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    std::vector<double> scores(N);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const std::size_t bh_off = static_cast<std::size_t>(b * H + h) * N * d;
            for (int i = 0; i < N; ++i) {
                double max_s = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < N; ++j) {
                    double dot = 0.0;
                    for (int c = 0; c < d; ++c) {
                        dot += static_cast<double>(q[bh_off + static_cast<std::size_t>(i) * d + c])
                               * static_cast<double>(k[bh_off + static_cast<std::size_t>(j) * d + c]);
                    }
                    scores[j] = dot * scale;
                    max_s = std::max(max_s, scores[j]);
                }
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    scores[j] = std::exp(scores[j] - max_s);
                    sum += scores[j];
                }
                for (int c = 0; c < d; ++c) {
                    double acc = 0.0;
                    for (int j = 0; j < N; ++j) {
                        acc += (scores[j] / sum)
                               * static_cast<double>(v[bh_off + static_cast<std::size_t>(j) * d + c]);
                    }
                    o[bh_off + static_cast<std::size_t>(i) * d + c] = acc;
                }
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
            {"naive", "Level 1: Reference GPU Attention baseline", lab12::launch_attention_naive},
            {"flash_v2", "Level 2: FlashAttention-2 Split-Q + Online Softmax tiling",
             lab12::launch_flash_attention_v2},
            {"flash_v2_opt", "Level 3: Vectorized / register-tuned FlashAttention-2",
             lab12::launch_flash_attention_v2_opt},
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
            const std::vector<std::tuple<int, int, int, int>> shapes = {
                {1, 1, 64, 64}, {2, 2, 128, 64}, {2, 4, 256, 64}};

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& [B, H, N, d] : shapes) {
                    const std::size_t total = static_cast<std::size_t>(B) * H * N * d;
                    std::vector<float> h_q(total), h_k(total), h_v(total), h_o(total);
                    std::vector<double> h_ref(total);
                    kernellab::fill_random_uniform(h_q, -1.0f, 1.0f, 1201u + static_cast<uint32_t>(N));
                    kernellab::fill_random_uniform(h_k, -1.0f, 1.0f, 1202u + static_cast<uint32_t>(N));
                    kernellab::fill_random_uniform(h_v, -1.0f, 1.0f, 1203u + static_cast<uint32_t>(N));
                    kernellab::fill_sentinel(h_o);
                    attention_cpu_ref(h_q, h_k, h_v, h_ref, B, H, N, d);

                    kernellab::DeviceBuffer<float> d_q(total), d_k(total), d_v(total), d_o(total);
                    d_q.copy_from_host(h_q);
                    d_k.copy_from_host(h_k);
                    d_v.copy_from_host(h_v);
                    d_o.copy_from_host(h_o);

                    const auto st = impl.fn(d_q.data(), d_k.data(), d_v.data(), d_o.data(), B, H, N, d);
                    const std::string shape_str = "B" + std::to_string(B) + "H" + std::to_string(H)
                                                  + "N" + std::to_string(N) + "d" + std::to_string(d);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, shape_str, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_o.copy_to_host(h_o);

                    const auto chk = kernellab::check_allclose(h_o.data(), h_ref.data(), total, 1e-3, 1e-3);
                    kernellab::print_verify_row(impl.name, shape_str, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const int B = 4, H = 8, d = 64;
        const int N = args.size_override > 0 ? static_cast<int>(args.size_override) : 1024;
        const std::size_t total = static_cast<std::size_t>(B) * H * N * d;
        std::vector<float> h_buf(total);
        kernellab::fill_random_uniform(h_buf, -0.5f, 0.5f, 1299u);
        kernellab::DeviceBuffer<float> d_q(total), d_k(total), d_v(total), d_o(total);
        d_q.copy_from_host(h_buf);
        d_k.copy_from_host(h_buf);
        d_v.copy_from_host(h_buf);
        const std::string shape_str = "4x8x" + std::to_string(N) + "x64";

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "flash_v2" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    const auto st = impl.fn(d_q.data(), d_k.data(), d_v.data(), d_o.data(), B, H, N, d);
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
        const double bytes = 4.0 * static_cast<double>(total) * sizeof(float);
        const double flops = 4.0 * static_cast<double>(B) * H * N * N * d;
        for (const auto& impl : impls) {
            if (!kernellab::impl_selected(args, impl.name)) {
                continue;
            }
            if (impl.fn(d_q.data(), d_k.data(), d_v.data(), d_o.data(), B, H, N, d)
                == kernellab::LabStatus::NotImplemented) {
                std::cout << "  " << impl.name << "  [TODO]\n";
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto stats = kernellab::benchmark_cuda(
                [&]() { impl.fn(d_q.data(), d_k.data(), d_v.data(), d_o.data(), B, H, N, d); },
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
