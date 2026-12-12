/**
 * @file probe_transform_wgmma.cu
 * @brief Encoder step 1: the transform tile on wgmma (include/probe_transform.hpp)
 *
 * One warpgroup (128 threads, one CTA). The threads write the blocks and both halves of B into shared
 * memory with ordinary stores, in the K-major 128 B swizzled layout the descriptors describe, make
 * them visible to the async proxy (fence.proxy.async), issue eight wgmma m64n64k16 (B_hi then B_lo,
 * K = 0..63 in steps of 16) into one set of f32 accumulators, round, and store D and Q from the
 * register fragment.
 *
 * Shared memory (dynamic, aligned to the 1024 B swizzle atom by hand):
 *   A     at 0      64 rows (blocks) of 128 B: 8 KB
 *   B_hi  at 8 KB   64 rows (columns of B, n) of 128 B, K contiguous: 8 KB
 *   B_lo  at 16 KB  the same: 8 KB
 *
 * Arch guard: the body compiles only for sm_90a (__CUDA_ARCH_FEAT_SM90_ALL); available() probes which
 * code the runtime loaded.
 * HJPG_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HJPG_NVRTC
#include <common.hpp>
#include <probe_transform.hpp>

#include <cuda_runtime.h>
#endif

#include <cuda_fp16.h>

#ifdef HJPG_NVRTC
typedef unsigned int uint32_t; // NVRTC of the planning toolchain has no <cstdint>
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
#else
#include <cstdint>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HJPG_DEVICE_CODE 1 ///< this device pass may use wgmma
#else
#define HJPG_DEVICE_CODE 0 ///< host pass or not sm_90a: the kernels compile to stubs
#endif

namespace HJPG {

namespace {

constexpr int A_OFFSET = 0;
constexpr int BHI_OFFSET = 8192;
constexpr int BLO_OFFSET = 16384;
constexpr int SWIZZLE_ATOM_BYTES = 1024;
constexpr int SMEM_BYTES = 24576 + SWIZZLE_ATOM_BYTES; ///< + slack for the 1024 B alignment

#if HJPG_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

/// Matrix descriptor for a 128 B swizzled operand
__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo)
{
    auto desc = uint64_t{0};
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
    desc |= static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16;
    desc |= static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32;
    desc |= 1ull << 62; // swizzle mode 1: 128 B
    return desc;
}

__device__ __forceinline__ void fence_operand(float &r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }

/// D += A . B, m64n64k16, f32 accumulators (32 per thread), A and B K-major (tnspA = tnspB = 0)
__device__ __forceinline__ void wgmma_m64n64k16(float (&d)[32], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %34, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16\n"
        "  {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,\n"
        "   %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31},\n"
        "  %32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(1));
}

/// Byte offset of element (row, k) in a K-major 128 B swizzled layout (rows of 64 halves)
__device__ __forceinline__ uint32_t k_major_offset(int row, int k)
{
    const auto r = row & 7;
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15);
}

/// Round half away from zero (libjpeg's quantization rounding)
__device__ __forceinline__ int round_away(float x)
{
    return int(copysignf(floorf(fabsf(x) + 0.5f), x));
}

#endif // HJPG_DEVICE_CODE

} // namespace

/// The probe kernel (one CTA of 128 threads)
extern "C" __global__ void __launch_bounds__(128, 1)
    hjpg_probe_transform_kernel(const __half *__restrict__ X, const __half *__restrict__ B_hi,
                                const __half *__restrict__ B_lo, float *__restrict__ D, int *__restrict__ Q)
{
#if HJPG_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn_smem) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
    auto *sa = smem + A_OFFSET;
    auto *bhi = smem + BHI_OFFSET;
    auto *blo = smem + BLO_OFFSET;
    const auto t = int(threadIdx.x);
    for (auto i = t; i < 64 * 64; i += 128) {
        const auto row = i >> 6; // block (A) or column n (B)
        const auto k = i & 63;
        *reinterpret_cast<__half *>(sa + k_major_offset(row, k)) = X[i];
        // B is K x N row-major in global memory: B[k][n] goes to row n, element k
        *reinterpret_cast<__half *>(bhi + k_major_offset(row, k)) = B_hi[(k << 6) + row];
        *reinterpret_cast<__half *>(blo + k_major_offset(row, k)) = B_lo[(k << 6) + row];
    }
    // the ordinary stores above, then reads by the async proxy (wgmma): fence, then make every
    // thread's stores visible to the warpgroup
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    float d[32];
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        d[i] = 0.f;
        fence_operand(d[i]);
    }
    wgmma_fence();
#pragma unroll
    for (auto u = 0; u < 4; ++u) {
        wgmma_m64n64k16(d, make_desc(smem_u32(sa) + (u << 5), 16, SWIZZLE_ATOM_BYTES),
                        make_desc(smem_u32(bhi) + (u << 5), 16, SWIZZLE_ATOM_BYTES));
    }
#pragma unroll
    for (auto u = 0; u < 4; ++u) {
        wgmma_m64n64k16(d, make_desc(smem_u32(sa) + (u << 5), 16, SWIZZLE_ATOM_BYTES),
                        make_desc(smem_u32(blo) + (u << 5), 16, SWIZZLE_ATOM_BYTES));
    }
    wgmma_commit();
    wgmma_wait0();
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        fence_operand(d[i]);
    }
    // D fragment of m64nNk16: warp w rows 16 w .. 16 w + 15; register i: row 16 w + lane / 4 +
    // 8 ((i / 2) % 2), column 8 (i / 4) + 2 (lane % 4) + i % 2
    const auto w = t >> 5;
    const auto lane = t & 31;
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        const auto row = (w << 4) + (lane >> 2) + (((i >> 1) & 1) << 3);
        const auto col = ((i >> 2) << 3) + ((lane & 3) << 1) + (i & 1);
        D[(row << 6) + col] = d[i];
        Q[(row << 6) + col] = round_away(d[i]);
    }
#endif
}

/// Writes 1 when this device pass contains the real kernel (sm_90a), 0 otherwise
extern "C" __global__ void hjpg_probe_transform_flag_kernel(int *out)
{
    *out = HJPG_DEVICE_CODE;
}

#ifndef HJPG_NVRTC

bool probe_transform_t::available(std::string &why)
{
    auto device = 0;
    auto major = 0;
    auto minor = 0;
    if (cudaSuccess != cudaGetDevice(&device)
        || cudaSuccess != cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)
        || cudaSuccess != cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) {
        cudaGetLastError();
        why = "no CUDA device";
        return false;
    }
    if (9 != major || 0 != minor) {
        why = "needs compute capability 9.0 (H100 / H200), this GPU is " + std::to_string(major) + "." + std::to_string(minor);
        return false;
    }
    int *flag = nullptr;
    auto value = 0;
    if (cudaSuccess != cudaMalloc(&flag, sizeof(int))) {
        cudaGetLastError();
        why = "cudaMalloc failed";
        return false;
    }
    hjpg_probe_transform_flag_kernel<<<1, 1>>>(flag);
    const auto launched = cudaGetLastError();
    const auto copied = cudaMemcpy(&value, flag, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(flag);
    if (cudaSuccess != launched || cudaSuccess != copied) {
        cudaGetLastError();
        why = "probe kernel failed: no code for this GPU in the build";
        return false;
    }
    if (1 != value) {
        why = "the build has no sm_90a code (CMake CUDA_ARCH must contain 90a-real)";
        return false;
    }
    return true;
}

void probe_transform_t::run(const __half *X, const __half *B_hi, const __half *B_lo, float *D, int *Q,
                            cudaStream_t stream)
{
    hjpg_probe_transform_kernel<<<1, 128, SMEM_BYTES, stream>>>(X, B_hi, B_lo, D, Q);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

#endif // HJPG_NVRTC

} // namespace HJPG
