#include "kernellab/build_config.h"
#include "kernellab/device.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

std::string json_quote(std::string_view input) {
    std::string out = "\"";
    for (const char ch : input) {
        switch (ch) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out += ch; break;
        }
    }
    out += '"';
    return out;
}

} // namespace

int main(int argc, char** argv) {
    bool as_json = false;
    bool require_gpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg == "--json") {
            as_json = true;
        } else if (arg == "--require-gpu") {
            require_gpu = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: device_inspect [--json] [--require-gpu]\n"
                      << "Exit: 0=ok, 1=error, 2=required GPU unavailable.\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            return 1;
        }
    }

    try {
        const auto inv = kernellab::query_devices();
        if (as_json) {
            std::cout << "{\"schema_version\":2,\"kernellab_version\":"
                      << json_quote(KERNELLAB_VERSION)
                      << ",\"cuda_compiled\":" << (KERNELLAB_ENABLE_CUDA ? "true" : "false")
                      << ",\"cute_enabled\":" << (KERNELLAB_ENABLE_CUTE ? "true" : "false")
                      << ",\"status\":" << json_quote(inv.status)
                      << ",\"message\":" << json_quote(inv.message)
                      << ",\"cuda_driver_version\":"
                      << (inv.cuda_driver_version ? std::to_string(*inv.cuda_driver_version) : "null")
                      << ",\"cuda_runtime_version\":"
                      << (inv.cuda_runtime_version ? std::to_string(*inv.cuda_runtime_version) : "null")
                      << ",\"devices\":[";
            for (std::size_t i = 0; i < inv.devices.size(); ++i) {
                const auto& d = inv.devices[i];
                if (i > 0) {
                    std::cout << ',';
                }
                std::cout << "{\"index\":" << d.index
                          << ",\"name\":" << json_quote(d.name)
                          << ",\"compute_major\":" << d.compute_major
                          << ",\"compute_minor\":" << d.compute_minor
                          << ",\"sm_count\":" << d.sm_count
                          << ",\"warp_size\":" << d.warp_size
                          << ",\"max_threads_per_block\":" << d.max_threads_per_block
                          << ",\"total_memory_bytes\":" << d.total_memory_bytes
                          << ",\"shared_mem_per_block_bytes\":" << d.shared_mem_per_block_bytes
                          << ",\"shared_mem_per_block_optin_bytes\":" << d.shared_mem_per_block_optin_bytes
                          << ",\"l2_cache_bytes\":" << d.l2_cache_bytes
                          << ",\"memory_bus_width_bits\":" << d.memory_bus_width_bits
                          << ",\"memory_clock_khz\":" << d.memory_clock_khz
                          << ",\"core_clock_khz\":" << d.core_clock_khz << '}';
            }
            std::cout << "]}\n";
        } else {
            std::cout << "KernelLab " << KERNELLAB_VERSION << " | status=" << inv.status
                      << " | CUDA=" << (KERNELLAB_ENABLE_CUDA ? "ON" : "OFF")
                      << " | CuTe=" << (KERNELLAB_ENABLE_CUTE ? "ON" : "OFF") << "\n"
                      << inv.message << "\n";
            if (inv.cuda_driver_version && inv.cuda_runtime_version) {
                std::cout << "CUDA Driver=" << *inv.cuda_driver_version
                          << " | Runtime=" << *inv.cuda_runtime_version << "\n";
            }
            for (const auto& d : inv.devices) {
                const double mem_gb = static_cast<double>(d.total_memory_bytes) / (1024.0 * 1024.0 * 1024.0);
                const double l2_mb = static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0);
                std::cout << "\n[" << d.index << "] " << d.name << " (sm_" << d.compute_major
                          << d.compute_minor << ")\n"
                          << "    SMs=" << d.sm_count
                          << " | Warp=" << d.warp_size
                          << " | MaxThreads/Block=" << d.max_threads_per_block << "\n"
                          << std::fixed << std::setprecision(2)
                          << "    GlobalMem=" << mem_gb << " GiB"
                          << " | L2=" << l2_mb << " MiB"
                          << " | BusWidth=" << d.memory_bus_width_bits << " bits\n"
                          << "    SharedMem/Block=" << (d.shared_mem_per_block_bytes / 1024) << " KiB"
                          << " (opt-in: " << (d.shared_mem_per_block_optin_bytes / 1024) << " KiB)\n";
                if (d.memory_clock_khz > 0 && d.memory_bus_width_bits > 0) {
                    const double peak_bw_gbs = 2.0 * static_cast<double>(d.memory_clock_khz) * 1e3
                                               * (static_cast<double>(d.memory_bus_width_bits) / 8.0)
                                               / 1e9;
                    std::cout << "    Theoretical Mem BW (DDR estimate)=" << std::setprecision(1)
                              << peak_bw_gbs << " GB/s\n";
                }
            }
        }
        return (require_gpu && inv.devices.empty()) ? 2 : 0;
    } catch (const std::exception& e) {
        std::cerr << "device_inspect error: " << e.what() << '\n';
        return 1;
    }
}
