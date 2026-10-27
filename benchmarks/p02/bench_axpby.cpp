#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

#include "axpby.h"
#include "gpulab/bench/stats.h"
#include "gpulab/cuda_check.h"
#include "gpulab/testing/random.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr auto kSeed = 20260803u;
constexpr int kBlockSize = 256;
constexpr float eps = 1e-5;
} // namespace

bool benchmark_axpby(std::size_t bytes) {
    constexpr float alpha = 1.5f, beta = -0.5f;
    bool ok = true;
    std::size_t n = bytes / sizeof(float);
    const int gridSize = static_cast<int>((n + kBlockSize - 1) / kBlockSize);

    std::cout << "axpby plain kernel benchmark." << std::endl;

    float *dx, *dy, *dout;
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dy, bytes));
    CUDA_CHECK(cudaMalloc(&dout, bytes));

    std::vector<float> hx(n), hy(n), hout(n);

    std::mt19937 rng(kSeed);
    gpulab::testing::fill_random_interleaved({hx, hy}, rng);
    constexpr int warmup = 20;
    constexpr int iteration = 100;

    // test axpby cpu
    std::cout << "axpby CPU benchmark\n";
    for (int i = 0; i < warmup; ++i) {
        axpby_host(hx.data(), hy.data(), hout.data(), alpha, beta, n);
    }

    std::vector<double> samples_cpu(iteration);

    for (int i = 0; i < iteration; i++) {
        const auto start = Clock::now();
        axpby_host(hx.data(), hy.data(), hout.data(), alpha, beta, n);
        const auto stop = Clock::now();
        samples_cpu[i] = std::chrono::duration<double, std::milli>(stop - start).count();
    }

    const auto stats_cpu = gpulab::bench::summarize(samples_cpu);
    std::cout << "Min: " << stats_cpu.min << "ms\nMedian: " << stats_cpu.median << "ms"
              << std::endl;
    const double bandwidth_cpu = 3 * bytes / (stats_cpu.median * 1e6);
    const double gflops_cpu = 3 * n / (stats_cpu.median * 1e6);
    std::cout << "kernel bandwidth: " << bandwidth_cpu << " GB/s\n";
    std::cout << "kernel operations: " << gflops_cpu << " GFLOP/s\n";
    // CPU benchmark end

    // GPU axpby plain kernel benchmark
    std::cout << "Benchmark axpby_plain_kernel benchmark\n";
    CUDA_CHECK(cudaMemcpyAsync(dx, hx.data(), bytes, cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(dy, hy.data(), bytes, cudaMemcpyHostToDevice, 0));

    CUDA_CHECK(cudaStreamSynchronize(0));

    for (int i = 0; i < warmup; ++i) {
        launch_axpby_plain_kernel(dx, dy, dout, alpha, beta, n, gridSize, kBlockSize);
    }

    CUDA_CHECK(cudaStreamSynchronize(0));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> samples;
    samples.reserve(iteration);

    for (int i = 0; i < iteration; ++i) {
        CUDA_CHECK(cudaEventRecord(start, 0));

        launch_axpby_plain_kernel(dx, dy, dout, alpha, beta, n, gridSize, kBlockSize);

        CUDA_CHECK(cudaEventRecord(stop, 0));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        samples.push_back(elapsed_ms);
    }

    std::vector<float> kernelResult(n);

    CUDA_CHECK(cudaMemcpy(kernelResult.data(), dout, bytes, cudaMemcpyDeviceToHost));

    for (std::size_t i = 0; i < n; i++) {
        if (!std::isfinite(kernelResult[i])
            || std::abs(hout[i] - kernelResult[i]) > eps + eps * std::abs(hout[i])) {
            std::cout << "axpby_plain_kernel result not equal to cpu result" << std::endl;
            ok = false;
            break;
        }
    }

    if (ok) {
        const auto stats = gpulab::bench::summarize(samples);

        std::cout << "Min: " << stats.min << "ms\nMedian: " << stats.median << "ms" << std::endl;

        const double bandwidth = 3 * bytes / (stats.median * 1e6);
        const double gflops = 3 * n / (stats.median * 1e6);

        std::cout << "kernel bandwidth: " << bandwidth << " GB/s\n";
        std::cout << "kernel operations: " << gflops << " GFLOP/s\n";
    }

    // benchmark axpby grid stride kernel
    std::cout << "Benchmark axpby_grid_stride_kernel benchmark\n";
    constexpr int kGridSize = 256;
    CUDA_CHECK(cudaMemset(dout, 0, bytes));

    for (int i = 0; i < warmup; ++i) {
        launch_axpby_grid_stride_kernel(dx, dy, dout, alpha, beta, n, kGridSize, kBlockSize);
    }

    CUDA_CHECK(cudaStreamSynchronize(0));

    std::vector<double> samples_grid_stride(iteration);
    for (int i = 0; i < iteration; ++i) {
        CUDA_CHECK(cudaEventRecord(start, 0));

        launch_axpby_grid_stride_kernel(dx, dy, dout, alpha, beta, n, kGridSize, kBlockSize);

        CUDA_CHECK(cudaEventRecord(stop, 0));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        samples_grid_stride[i] = elapsed_ms;
    }

    CUDA_CHECK(cudaMemcpy(kernelResult.data(), dout, bytes, cudaMemcpyDeviceToHost));

    for (std::size_t i = 0; i < n; i++) {
        if (!std::isfinite(kernelResult[i])
            || std::abs(hout[i] - kernelResult[i]) > eps + eps * std::abs(hout[i])) {
            std::cout << "axpby_grid_stride_kernel result not equal to cpu result" << std::endl;
            ok = false;
            break;
        }
    }

    if (ok) {
        const auto stats_gs = gpulab::bench::summarize(samples_grid_stride);

        std::cout << "Min: " << stats_gs.min << "ms\nMedian: " << stats_gs.median << "ms"
                  << std::endl;

        const double bandwidth_gs = 3 * bytes / (stats_gs.median * 1e6);
        const double gflops_gs = 3 * n / (stats_gs.median * 1e6);

        std::cout << "kernel bandwidth: " << bandwidth_gs << " GB/s\n";
        std::cout << "kernel operations: " << gflops_gs << " GFLOP/s\n";
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    CUDA_CHECK(cudaFree(dout));

    return ok;
}

// 小输入独立于大输入配置：32 threads/block，普通索引向上取整，跨步固定 2 blocks。
bool benchmark_axpby_small(std::size_t n) {
    constexpr int block_size = 32;
    constexpr int warmup = 20;
    constexpr int iterations = 100;
    constexpr float alpha = 1.5f, beta = -0.5f;
    const std::size_t bytes = n * sizeof(float);
    std::vector<float> x(n), y(n), expected(n), actual(n);
    std::mt19937 rng(kSeed);
    gpulab::testing::fill_random_interleaved({x, y}, rng);
    axpby_host(x.data(), y.data(), expected.data(), alpha, beta, n);

    float *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    bool all_passed = true;
    for (bool grid_stride : {false, true}) {
        const char* name = grid_stride ? "grid_stride" : "plain";
        const int grid = grid_stride ? 2 : static_cast<int>((n + block_size - 1) / block_size);
        const auto launch =
            grid_stride ? launch_axpby_grid_stride_kernel : launch_axpby_plain_kernel;
        // 用不属于输入结果范围的哨兵，防止漏写输出碰巧通过。
        std::fill(actual.begin(), actual.end(), 12345.0f);
        CUDA_CHECK(cudaMemcpy(d_out, actual.data(), bytes, cudaMemcpyHostToDevice));
        for (int i = 0; i < warmup; ++i) {
            launch(d_x, d_y, d_out, alpha, beta, n, grid, block_size);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> samples;
        samples.reserve(iterations);
        for (int i = 0; i < iterations; ++i) {
            CUDA_CHECK(cudaEventRecord(start));
            launch(d_x, d_y, d_out, alpha, beta, n, grid, block_size);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float elapsed_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
            samples.push_back(elapsed_ms);
        }

        CUDA_CHECK(cudaMemcpy(actual.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        bool valid = true;
        for (std::size_t i = 0; i < n; ++i) {
            const float tolerance = eps + eps * std::abs(expected[i]);
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > tolerance) {
                std::cerr << "FAIL impl=" << name << " n=" << n << " grid=" << grid
                          << " block=" << block_size << " index=" << i
                          << " expected=" << expected[i] << " actual=" << actual[i]
                          << " tolerance=" << tolerance << '\n';
                valid = false;
                break;
            }
        }
        all_passed = valid && all_passed;
        const auto stats = gpulab::bench::summarize(samples);
        std::cout << "small impl=" << name << " n=" << n << " bytes_per_array=" << bytes
                  << " grid=" << grid << " block=" << block_size << " seed=" << kSeed
                  << " alpha=" << alpha << " beta=" << beta << " warmup=" << warmup
                  << " iterations=" << iterations << " min_ms=" << stats.min
                  << " median_ms=" << stats.median << " validation=" << (valid ? "PASS" : "FAIL");
        if (valid && stats.median > 0.0) {
            std::cout << " GB/s=" << 3.0 * bytes / (stats.median * 1e6)
                      << " GFLOP/s=" << 3.0 * n / (stats.median * 1e6);
        }
        std::cout << '\n';
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_out));
    return all_passed;
}

// 检查点 B：只改变 grid，所有配置共用相同输入，保持普通索引基线。
bool benchmark_grid_sweep(bool reverse) {
    constexpr std::size_t bytes = 256u * 1024 * 1024;
    constexpr std::size_t n = bytes / sizeof(float);
    constexpr int block = 256;
    constexpr int warmup = 20;
    constexpr int iterations = 100;
    constexpr float alpha = 1.5f, beta = -0.5f;
    std::vector<float> x(n), y(n), expected(n), actual(n);
    std::mt19937 rng(kSeed);
    gpulab::testing::fill_random_interleaved({x, y}, rng);
    axpby_host(x.data(), y.data(), expected.data(), alpha, beta, n);

    float *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    struct Config {
        bool grid_stride;
        int grid;
    };
    std::vector<Config> configs = {
        {false, static_cast<int>((n + block - 1) / block)},
        {true, 128},
        {true, 256},
        {true, 512},
        {true, 1024}};
    // 反转整个配置列表，包括普通索引基线，便于观察执行先后的影响。
    if (reverse) {
        std::reverse(configs.begin(), configs.end());
    }

    bool all_passed = true;
    for (const auto& config : configs) {
        const char* name = config.grid_stride ? "grid_stride" : "plain";
        const auto launch =
            config.grid_stride ? launch_axpby_grid_stride_kernel : launch_axpby_plain_kernel;
        std::fill(actual.begin(), actual.end(), 12345.0f);
        CUDA_CHECK(cudaMemcpy(d_out, actual.data(), bytes, cudaMemcpyHostToDevice));
        for (int i = 0; i < warmup; ++i) {
            launch(d_x, d_y, d_out, alpha, beta, n, config.grid, block);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> samples;
        samples.reserve(iterations);
        for (int i = 0; i < iterations; ++i) {
            CUDA_CHECK(cudaEventRecord(start));
            launch(d_x, d_y, d_out, alpha, beta, n, config.grid, block);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float elapsed_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
            samples.push_back(elapsed_ms);
        }
        CUDA_CHECK(cudaMemcpy(actual.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        bool valid = true;
        for (std::size_t i = 0; i < n; ++i) {
            const float tolerance = eps + eps * std::abs(expected[i]);
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > tolerance) {
                std::cerr << "FAIL sweep impl=" << name << " n=" << n << " grid=" << config.grid
                          << " block=" << block << " index=" << i << " expected=" << expected[i]
                          << " actual=" << actual[i] << " tolerance=" << tolerance << '\n';
                valid = false;
                break;
            }
        }
        const auto stats = gpulab::bench::summarize(samples);
        const bool timing_valid = std::isfinite(stats.median) && stats.median > 0.0;
        all_passed = valid && timing_valid && all_passed;
        std::cout << "sweep order=" << (reverse ? "reverse" : "forward") << " impl=" << name
                  << " n=" << n << " bytes_per_array=" << bytes << " grid=" << config.grid
                  << " block=" << block << " seed=" << kSeed << " alpha=" << alpha
                  << " beta=" << beta << " warmup=" << warmup << " iterations=" << iterations
                  << " samples=" << stats.count << " min_ms=" << stats.min
                  << " median_ms=" << stats.median << " validation=" << (valid ? "PASS" : "FAIL")
                  << " timing=" << (timing_valid ? "PASS" : "FAIL");
        if (valid && timing_valid) {
            std::cout << " GB/s=" << 3.0 * bytes / (stats.median * 1e6)
                      << " GFLOP/s=" << 3.0 * n / (stats.median * 1e6);
        }
        std::cout << std::endl;
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_out));
    return all_passed;
}

int main(int argc, char** argv) {
    const bool sweep = (argc == 2 || argc == 3) && std::string_view(argv[1]) == "--grid-sweep";
    if (sweep && (argc == 2 || std::string_view(argv[2]) == "--reverse")) {
        return benchmark_grid_sweep(argc == 3) ? 0 : 1;
    }
    const bool small_only = argc == 2 && std::string_view(argv[1]) == "--small-only";
    if (argc != 1 && !small_only) {
        std::cerr << "Usage: p02_bench_axpby [--small-only | --grid-sweep [--reverse]]\n";
        return 1;
    }
    bool all_pass = true;
    std::cout << "Small-input single-launch CUDA Event measurements; "
                 "fixed overhead and timer resolution may dominate.\n";
    for (std::size_t n : {31u, 32u, 33u}) {
        all_pass = benchmark_axpby_small(n) && all_pass;
    }
    if (small_only) {
        return all_pass ? 0 : 1;
    }
    std::cout << "test 1MiB\n";
    if (!benchmark_axpby(1024 * 1024)) {
        all_pass = false;
    }

    std::cout << "test 16MiB\n";
    if (!benchmark_axpby(16 * 1024 * 1024)) {
        all_pass = false;
    }

    std::cout << "test 256MiB\n";
    if (!benchmark_axpby(256 * 1024 * 1024)) {
        all_pass = false;
    }

    return all_pass ? 0 : 1;
}
