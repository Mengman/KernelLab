# Stage 1: PMPP Fundamentals (Labs 01-06)
kernellab_add_cuda_lab(NAME lab01_roofline_fma
    SOURCES 01_roofline_fma/harness.cpp 01_roofline_fma/kernel.cu)
kernellab_add_cuda_lab(NAME lab02_elementwise_vec4
    SOURCES 02_elementwise_vec4/harness.cpp 02_elementwise_vec4/kernel.cu)
kernellab_add_cuda_lab(NAME lab03_transpose_bank_conflict
    SOURCES 03_transpose_bank_conflict/harness.cpp 03_transpose_bank_conflict/kernel.cu)
kernellab_add_cuda_lab(NAME lab04_reduction_warp_shuffle
    SOURCES 04_reduction_warp_shuffle/harness.cpp 04_reduction_warp_shuffle/kernel.cu)
kernellab_add_cuda_lab(NAME lab05_histogram_atomic
    SOURCES 05_histogram_atomic/harness.cpp 05_histogram_atomic/kernel.cu)
kernellab_add_cuda_lab(NAME lab06_scan_prefix_sum
    SOURCES 06_scan_prefix_sum/harness.cpp 06_scan_prefix_sum/kernel.cu)

# Stage 2: LeetCUDA LLM & GEMM Operators (Labs 07-12)
kernellab_add_cuda_lab(NAME lab07_softmax_online
    SOURCES 07_softmax_online/harness.cpp 07_softmax_online/kernel.cu)
kernellab_add_cuda_lab(NAME lab08_rmsnorm_layernorm
    SOURCES 08_rmsnorm_layernorm/harness.cpp 08_rmsnorm_layernorm/kernel.cu)
kernellab_add_cuda_lab(NAME lab09_sgemv_warp_reduce
    SOURCES 09_sgemv_warp_reduce/harness.cpp 09_sgemv_warp_reduce/kernel.cu)
kernellab_add_cuda_lab(NAME lab10_sgemm_tiling
    SOURCES 10_sgemm_tiling/harness.cpp 10_sgemm_tiling/kernel.cu)
kernellab_add_cuda_lab(NAME lab11_hgemm_tensor_core
    SOURCES 11_hgemm_tensor_core/harness.cpp 11_hgemm_tensor_core/kernel.cu)
kernellab_add_cuda_lab(NAME lab12_flash_attention
    SOURCES 12_flash_attention/harness.cpp 12_flash_attention/kernel.cu)

# Stage 3: CuTe Layout Algebra & Modern Kernel Engineering (Labs 13-16, requires CUTLASS)
kernellab_add_cute_host_lab(NAME lab13_cute_layout_algebra
    SOURCES 13_cute_layout_algebra/harness.cpp 13_cute_layout_algebra/exercises.cpp)
kernellab_add_cute_cuda_lab(NAME lab14_cute_tiled_copy
    SOURCES 14_cute_tiled_copy/harness.cpp 14_cute_tiled_copy/kernel.cu)
kernellab_add_cute_cuda_lab(NAME lab15_cute_swizzle_mma
    SOURCES 15_cute_swizzle_mma/harness.cpp 15_cute_swizzle_mma/kernel.cu)
kernellab_add_cute_cuda_lab(NAME lab16_cute_hgemm
    SOURCES 16_cute_hgemm/harness.cpp 16_cute_hgemm/kernel.cu)
