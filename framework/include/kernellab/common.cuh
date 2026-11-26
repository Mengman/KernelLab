#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace kernellab {

inline constexpr int kWarpSize = 32;

__host__ __device__ inline constexpr int div_ceil(int a, int b) {
    return (a + b - 1) / b;
}

__host__ __device__ inline constexpr std::size_t div_ceil_sz(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

} // namespace kernellab

// Vectorized load/store reinterpret helpers (require 16-byte / 4-byte alignment).
#define FLOAT4(value) (reinterpret_cast<float4*>(&(value))[0])
#define CONST_FLOAT4(value) (reinterpret_cast<const float4*>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2*>(&(value))[0])
#define CONST_HALF2(value) (reinterpret_cast<const half2*>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4*>(&(value))[0])

// Warp-level shuffle reduction helpers (full active mask).
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// Ampere+ (sm_80+) PTX primitives for Stage 2 Tensor Core & FlashAttention labs.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))

// Cache-global (bypass L1) asynchronous copy from global to shared memory (bytes = 16).
#define CP_ASYNC_CG(dst_smem_addr, src_gmem_ptr, bytes)                                            \
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst_smem_addr),      \
                 "l"(src_gmem_ptr), "n"(bytes))

// Cache-all (L1+L2) asynchronous copy from global to shared memory (bytes = 4, 8, or 16).
#define CP_ASYNC_CA(dst_smem_addr, src_gmem_ptr, bytes)                                            \
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst_smem_addr),      \
                 "l"(src_gmem_ptr), "n"(bytes))

// Shared memory -> Tensor Core fragment loads (ldmatrix).
#define LDMATRIX_X1(R, addr)                                                                       \
    asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];\n"                          \
                 : "=r"(R)                                                                         \
                 : "r"(addr))

#define LDMATRIX_X2(R0, R1, addr)                                                                  \
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"                      \
                 : "=r"(R0), "=r"(R1)                                                              \
                 : "r"(addr))

#define LDMATRIX_X4(R0, R1, R2, R3, addr)                                                          \
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"              \
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                                          \
                 : "r"(addr))

#define LDMATRIX_X2_T(R0, R1, addr)                                                                \
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"                \
                 : "=r"(R0), "=r"(R1)                                                              \
                 : "r"(addr))

#define LDMATRIX_X4_T(R0, R1, R2, R3, addr)                                                        \
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"        \
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                                          \
                 : "r"(addr))

// Warp-level FP16 MMA: D(16x8) = A(16x16) * B(16x8) + C(16x8), FP16 accumulate.
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1)                                \
    asm volatile(                                                                                  \
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "                                       \
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"                                        \
        : "=r"(RD0), "=r"(RD1)                                                                     \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

// Warp-level FP16 MMA with FP32 accumulation.
#define HMMA16816_F32(RD0, RD1, RD2, RD3, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1, RC2, RC3)        \
    asm volatile(                                                                                  \
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                                       \
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"                    \
        : "=f"(RD0), "=f"(RD1), "=f"(RD2), "=f"(RD3)                                               \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1),                              \
          "f"(RC0), "f"(RC1), "f"(RC2), "f"(RC3))

#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
