#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace kernellab {

struct DeviceInfo {
    int index = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    int sm_count = 0;
    int warp_size = 32;
    int max_threads_per_block = 0;
    std::size_t total_memory_bytes = 0;
    std::size_t shared_mem_per_block_bytes = 0;
    std::size_t shared_mem_per_block_optin_bytes = 0;
    int l2_cache_bytes = 0;
    int memory_bus_width_bits = 0;
    int memory_clock_khz = 0;
    int core_clock_khz = 0;
};

struct DeviceInventory {
    std::string status;  // "ready", "unavailable", or "disabled"
    std::string message;
    std::optional<int> cuda_driver_version;
    std::optional<int> cuda_runtime_version;
    std::vector<DeviceInfo> devices;
};

DeviceInventory query_devices();

} // namespace kernellab
