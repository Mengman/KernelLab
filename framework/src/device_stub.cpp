#include "kernellab/device.h"

namespace kernellab {

DeviceInventory query_devices() {
    return DeviceInventory{
        "disabled",
        "CPU-only build; configure a cuda-* preset on a Linux GPU host to inspect GPUs.",
        std::nullopt,
        std::nullopt,
        {}};
}

} // namespace kernellab
