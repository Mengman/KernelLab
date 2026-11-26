# Locate CUTLASS / CuTe headers (optional, required only for Stage 3 Labs 13-16).
set(KERNELLAB_CUTLASS_DIR "" CACHE PATH
    "Path to CUTLASS root or include directory containing cute/tensor.hpp")

set(_cute_search_paths "")
if(KERNELLAB_CUTLASS_DIR)
    list(APPEND _cute_search_paths
        "${KERNELLAB_CUTLASS_DIR}/include"
        "${KERNELLAB_CUTLASS_DIR}"
    )
endif()
if(DEFINED ENV{CUTLASS_DIR} AND NOT "$ENV{CUTLASS_DIR}" STREQUAL "")
    list(APPEND _cute_search_paths
        "$ENV{CUTLASS_DIR}/include"
        "$ENV{CUTLASS_DIR}"
    )
endif()
list(APPEND _cute_search_paths
    "${CMAKE_SOURCE_DIR}/third_party/cutlass/include"
    "/usr/local/include"
)

find_path(KERNELLAB_CUTE_INCLUDE_DIR
    NAMES cute/tensor.hpp
    PATHS ${_cute_search_paths}
    NO_DEFAULT_PATH
)

if(KERNELLAB_CUTE_INCLUDE_DIR)
    set(KERNELLAB_ENABLE_CUTE ON)
    add_library(kernellab_cute INTERFACE)
    add_library(kernellab::cute ALIAS kernellab_cute)
    target_include_directories(kernellab_cute SYSTEM INTERFACE "${KERNELLAB_CUTE_INCLUDE_DIR}")
    if(KERNELLAB_ENABLE_CUDA)
        target_compile_options(kernellab_cute INTERFACE
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        )
    endif()
    message(STATUS "CuTe headers found: ${KERNELLAB_CUTE_INCLUDE_DIR} (Stage 3 labs enabled)")
else()
    set(KERNELLAB_ENABLE_CUTE OFF)
    message(STATUS
        "CuTe headers not found (Stage 3 Labs 13-16 skipped). "
        "To enable: git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass "
        "or pass -DKERNELLAB_CUTLASS_DIR=/path/to/cutlass")
endif()
