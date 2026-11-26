function(kernellab_add_cuda_lab)
    cmake_parse_arguments(LAB "" "NAME" "SOURCES;EXTRA_LIBS" ${ARGN})
    if(NOT KERNELLAB_ENABLE_CUDA)
        return()
    endif()

    add_executable(${LAB_NAME} ${LAB_SOURCES})
    target_link_libraries(${LAB_NAME} PRIVATE
        kernellab::framework
        CUDA::cudart
        ${LAB_EXTRA_LIBS}
    )
    kernellab_target_options(${LAB_NAME})

    if(BUILD_TESTING AND KERNELLAB_ENABLE_GPU_TESTS)
        add_test(NAME ${LAB_NAME} COMMAND $<TARGET_FILE:${LAB_NAME}> --verify)
        set_tests_properties(${LAB_NAME} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()

function(kernellab_add_cute_host_lab)
    cmake_parse_arguments(LAB "" "NAME" "SOURCES" ${ARGN})
    if(NOT KERNELLAB_ENABLE_CUTE)
        return()
    endif()

    add_executable(${LAB_NAME} ${LAB_SOURCES})
    target_link_libraries(${LAB_NAME} PRIVATE
        kernellab::framework
        kernellab::cute
    )
    kernellab_target_options(${LAB_NAME})

    if(BUILD_TESTING)
        add_test(NAME ${LAB_NAME} COMMAND $<TARGET_FILE:${LAB_NAME}> --verify)
        set_tests_properties(${LAB_NAME} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()

function(kernellab_add_cute_cuda_lab)
    cmake_parse_arguments(LAB "" "NAME" "SOURCES" ${ARGN})
    if(NOT KERNELLAB_ENABLE_CUDA OR NOT KERNELLAB_ENABLE_CUTE)
        return()
    endif()

    add_executable(${LAB_NAME} ${LAB_SOURCES})
    target_link_libraries(${LAB_NAME} PRIVATE
        kernellab::framework
        kernellab::cute
        CUDA::cudart
    )
    kernellab_target_options(${LAB_NAME})

    if(BUILD_TESTING AND KERNELLAB_ENABLE_GPU_TESTS)
        add_test(NAME ${LAB_NAME} COMMAND $<TARGET_FILE:${LAB_NAME}> --verify)
        set_tests_properties(${LAB_NAME} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()
