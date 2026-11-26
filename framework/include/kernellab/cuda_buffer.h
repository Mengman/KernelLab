#pragma once

#include "kernellab/cuda_check.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace kernellab {

// Lightweight RAII wrapper around CUDA device memory.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            CUDA_CHECK(cudaMalloc(&ptr_, count_ * sizeof(T)));
        }
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_ != nullptr) {
                cudaFree(ptr_);
            }
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    std::size_t size() const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

    void copy_from_host(const T* src, std::size_t count) {
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void copy_from_host(const std::vector<T>& src) {
        copy_from_host(src.data(), src.size());
    }

    void copy_to_host(T* dst, std::size_t count) const {
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void copy_to_host(std::vector<T>& dst) const {
        copy_to_host(dst.data(), dst.size());
    }

    void zero() {
        if (count_ > 0) {
            CUDA_CHECK(cudaMemset(ptr_, 0, bytes()));
        }
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

} // namespace kernellab
