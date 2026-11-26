#pragma once

#include "kernellab/stats.h"

#include <chrono>
#include <functional>

namespace kernellab {

class HostTimer {
public:
    void start() { start_ = std::chrono::steady_clock::now(); }

    double elapsed_ms() const {
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_{};
};

// Times a CUDA launch functor using CUDA Events (returns latency distribution in ms).
// Available when compiled with KERNELLAB_ENABLE_CUDA=ON.
Stats benchmark_cuda(const std::function<void()>& launch_fn, int warmup = 10, int iters = 50);

} // namespace kernellab
