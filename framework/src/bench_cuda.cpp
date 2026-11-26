#include "kernellab/bench.h"
#include "kernellab/cuda_check.h"

#include <cuda_runtime.h>

#include <vector>

namespace kernellab {

Stats benchmark_cuda(const std::function<void()>& launch_fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        launch_fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    try {
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaEventRecord(start));
            launch_fn();
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            samples.push_back(static_cast<double>(ms));
        }
    } catch (...) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        throw;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return summarize(std::move(samples));
}

} // namespace kernellab
