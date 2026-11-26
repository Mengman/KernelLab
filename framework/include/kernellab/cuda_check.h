#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace kernellab {

inline void cuda_check_impl(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << file << ':' << line << ": CUDA error in `" << expr
            << "`: " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

} // namespace kernellab

#define CUDA_CHECK(expr) ::kernellab::cuda_check_impl((expr), #expr, __FILE__, __LINE__)
#define CUDA_KERNEL_CHECK() ::kernellab::cuda_check_impl(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)
