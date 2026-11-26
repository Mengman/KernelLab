#include "kernellab/device.h"
#include "kernellab/cuda_check.h"

#include <cuda_runtime.h>

namespace kernellab {

namespace {

int get_optional_attr(cudaDeviceAttr attr, int dev) {
    int val = 0;
    if (cudaDeviceGetAttribute(&val, attr, dev) == cudaSuccess) {
        return val;
    }
    return 0;
}

} // namespace

DeviceInventory query_devices() {
    int count = 0;
    const auto err = cudaGetDeviceCount(&count);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return DeviceInventory{"unavailable", cudaGetErrorString(err), std::nullopt, std::nullopt, {}};
    }
    CUDA_CHECK(err);
    if (count == 0) {
        return DeviceInventory{"unavailable", "No CUDA devices detected.", std::nullopt, std::nullopt, {}};
    }

    int driver_ver = 0;
    if (const auto derr = cudaDriverGetVersion(&driver_ver); derr != cudaSuccess) {
        return DeviceInventory{"unavailable", cudaGetErrorString(derr), std::nullopt, std::nullopt, {}};
    }
    int runtime_ver = 0;
    if (const auto rerr = cudaRuntimeGetVersion(&runtime_ver); rerr != cudaSuccess) {
        return DeviceInventory{"unavailable", cudaGetErrorString(rerr), driver_ver, std::nullopt, {}};
    }

    DeviceInventory inv{"ready", "CUDA devices detected.", driver_ver, runtime_ver, {}};
    inv.devices.reserve(static_cast<std::size_t>(count));

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));

        DeviceInfo info{};
        info.index = i;
        info.name = prop.name;
        info.compute_major = prop.major;
        info.compute_minor = prop.minor;
        info.sm_count = prop.multiProcessorCount;
        info.warp_size = prop.warpSize;
        info.max_threads_per_block = prop.maxThreadsPerBlock;
        info.total_memory_bytes = prop.totalGlobalMem;
        info.shared_mem_per_block_bytes = prop.sharedMemPerBlock;
        info.shared_mem_per_block_optin_bytes = static_cast<std::size_t>(
            get_optional_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, i));
        info.l2_cache_bytes = prop.l2CacheSize;
        info.memory_bus_width_bits = prop.memoryBusWidth;
        info.memory_clock_khz = get_optional_attr(cudaDevAttrMemoryClockRate, i);
        info.core_clock_khz = get_optional_attr(cudaDevAttrClockRate, i);
        inv.devices.push_back(std::move(info));
    }
    return inv;
}

} // namespace kernellab
