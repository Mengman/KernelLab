set(FRAMEWORK_SOURCES
    src/stats.cpp
    src/lab_runner.cpp
)

if(KERNELLAB_ENABLE_CUDA)
    list(APPEND FRAMEWORK_SOURCES
        src/device_cuda.cpp
        src/bench_cuda.cpp
    )
else()
    list(APPEND FRAMEWORK_SOURCES
        src/device_stub.cpp
    )
endif()

add_library(kernellab_framework STATIC ${FRAMEWORK_SOURCES})
add_library(kernellab::framework ALIAS kernellab_framework)

target_include_directories(kernellab_framework PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${PROJECT_BINARY_DIR}/generated"
)

if(KERNELLAB_ENABLE_CUDA)
    target_link_libraries(kernellab_framework PUBLIC CUDA::cudart)
endif()

kernellab_target_options(kernellab_framework)

add_executable(device_inspect tools/device_inspect.cpp)
target_link_libraries(device_inspect PRIVATE kernellab::framework)
kernellab_target_options(device_inspect)

if(BUILD_TESTING)
    add_executable(test_framework tests/test_framework.cpp)
    target_link_libraries(test_framework PRIVATE kernellab::framework)
    kernellab_target_options(test_framework)
    add_test(NAME framework_unit COMMAND $<TARGET_FILE:test_framework>)
    add_test(NAME device_inspect_smoke COMMAND $<TARGET_FILE:device_inspect> --json)
endif()
