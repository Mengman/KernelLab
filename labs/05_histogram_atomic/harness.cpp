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
#include <utility>
#include <vector>

namespace {

constexpr const char* kLabTitle = "Lab 05: Atomic Histogram & Shared Memory Privatization";
constexpr const char* kDocPath = "docs/assignments/05_histogram_atomic.md";

using LaunchFn = std::function<kernellab::LabStatus(const uint32_t*, uint32_t*, std::size_t)>;

struct Impl {
    std::string name;
    std::string desc;
    LaunchFn fn;
};

void hist_cpu_ref(const std::vector<uint32_t>& in, std::vector<uint32_t>& hist) {
    std::fill(hist.begin(), hist.end(), 0u);
    for (uint32_t v : in) {
        ++hist[v];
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
            {"global_atomic", "Level 1: Direct global memory atomicAdd", lab05::launch_hist_global_atomic},
            {"smem_privatized", "Level 2: Per-block shared memory privatization", lab05::launch_hist_smem_privatized},
            {"smem_vec4", "Level 3: uint4 vectorized + grid-stride + smem", lab05::launch_hist_smem_vec4},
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
                std::size_t n;
                uint32_t max_bin;
            };
            const std::vector<Case> cases = {
                {"uniform_1", 1, 255},
                {"uniform_37", 37, 255},
                {"uniform_100003", 100003, 255},
                {"hotspot_4bins", 100003, 3},
                {"single_bin_all0", 50001, 0},
            };

            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                bool all_ok = true;
                bool is_todo = false;
                for (const auto& c : cases) {
                    std::vector<uint32_t> h_in(c.n);
                    kernellab::fill_random_int(h_in.data(), c.n, 0u, c.max_bin, 501u + static_cast<uint32_t>(c.n));
                    std::vector<uint32_t> h_ref(lab05::kNumBins, 0u), h_out(lab05::kNumBins, 0u);
                    hist_cpu_ref(h_in, h_ref);

                    kernellab::DeviceBuffer<uint32_t> d_in(c.n), d_hist(lab05::kNumBins);
                    d_in.copy_from_host(h_in);
                    d_hist.zero();

                    const auto st = impl.fn(d_in.data(), d_hist.data(), c.n);
                    if (st == kernellab::LabStatus::NotImplemented) {
                        is_todo = true;
                        kernellab::print_verify_row(impl.name, c.label, st, {});
                        break;
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_hist.copy_to_host(h_out);

                    const auto chk = kernellab::check_exact(h_out.data(), h_ref.data(), lab05::kNumBins);
                    kernellab::print_verify_row(impl.name, c.label, st, chk);
                    all_ok = all_ok && chk.passed;
                }
                tracker.record_impl(is_todo, all_ok);
            }
            tracker.print_summary(kLabTitle);
            return tracker.exit_code();
        }

        const std::size_t n = args.size_override > 0 ? args.size_override : (1u << 24);
        std::vector<uint32_t> h_uniform(n), h_hotspot(n);
        kernellab::fill_random_int(h_uniform.data(), n, 0u, 255u, 555u);
        kernellab::fill_random_int(h_hotspot.data(), n, 0u, 3u, 556u);

        kernellab::DeviceBuffer<uint32_t> d_uniform(n), d_hotspot(n), d_hist(lab05::kNumBins);
        d_uniform.copy_from_host(h_uniform);
        d_hotspot.copy_from_host(h_hotspot);

        if (args.mode == kernellab::LabMode::Profile) {
            const std::string target = (args.impl == "all") ? "smem_privatized" : args.impl;
            for (const auto& impl : impls) {
                if (impl.name == target) {
                    d_hist.zero();
                    const auto st = impl.fn(d_hotspot.data(), d_hist.data(), n);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::cout << "Profiled " << impl.name << " (hotspot N=" << n << "), status="
                              << (st == kernellab::LabStatus::Ok ? "OK" : "TODO") << "\n";
                    return 0;
                }
            }
            std::cerr << "Unknown impl: " << target << "\n";
            return 1;
        }

        kernellab::print_bench_header();
        const double bytes = static_cast<double>(n) * sizeof(uint32_t);
        for (const auto& [dist_name, d_buf] :
             std::vector<std::pair<std::string, kernellab::DeviceBuffer<uint32_t>*>>{
                 {"uniform", &d_uniform}, {"hotspot4", &d_hotspot}}) {
            double baseline_ms = 0.0;
            for (const auto& impl : impls) {
                if (!kernellab::impl_selected(args, impl.name)) {
                    continue;
                }
                d_hist.zero();
                if (impl.fn(d_buf->data(), d_hist.data(), n) == kernellab::LabStatus::NotImplemented) {
                    std::cout << "  " << impl.name << " (" << dist_name << ")  [TODO]\n";
                    continue;
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto stats = kernellab::benchmark_cuda(
                    [&]() {
                        d_hist.zero();
                        impl.fn(d_buf->data(), d_hist.data(), n);
                    },
                    args.warmup,
                    args.iters);
                if (baseline_ms == 0.0) {
                    baseline_ms = stats.median;
                }
                kernellab::print_bench_row(impl.name, dist_name + " 16M", stats, bytes, 0.0, baseline_ms);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
