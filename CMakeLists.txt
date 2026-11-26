cmake_minimum_required(VERSION 3.24)
project(KernelLab VERSION 0.2.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "KernelLab targets Linux. Run CMake on your Linux GPU server or WSL2.")
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Use an out-of-source build: cmake --preset cuda-release")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

option(KERNELLAB_ENABLE_CUDA "Build CUDA labs and runtime (requires CUDA Toolkit)" ON)
option(KERNELLAB_ENABLE_GPU_TESTS "Register GPU lab tests in CTest (exit 77 = skipped/TODO)" OFF)

include(CTest)
include(cmake/ProjectOptions.cmake)

if(KERNELLAB_ENABLE_GPU_TESTS AND NOT KERNELLAB_ENABLE_CUDA)
    message(FATAL_ERROR "KERNELLAB_ENABLE_GPU_TESTS requires KERNELLAB_ENABLE_CUDA=ON.")
endif()

if(KERNELLAB_ENABLE_CUDA)
    include(cmake/EnableCUDA.cmake)
endif()

include(cmake/FindCuTe.cmake)
include(cmake/LabHelpers.cmake)

configure_file(cmake/build_config.h.in generated/kernellab/build_config.h @ONLY)

add_subdirectory(framework)
add_subdirectory(labs)

message(STATUS "KernelLab ${PROJECT_VERSION}: ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS
    "CUDA=${KERNELLAB_ENABLE_CUDA}; CuTe=${KERNELLAB_ENABLE_CUTE}; "
    "tests=${BUILD_TESTING}; GPU tests=${KERNELLAB_ENABLE_GPU_TESTS}")
