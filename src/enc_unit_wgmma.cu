/**
 * @file enc_unit_wgmma.cu
 * @brief Encoder step 2: TMA load, edge expansion, colour + 4:2:0 into the A tiles, transform GEMM
 *        (include/enc_unit.hpp; py/jpeg_enc_dataflow.py DESIGN)
 *
 * Two kernels, the same output. hjpg_enc_unit_persist_kernel (the default; py/jpeg_enc_unit_persist.py DESIGN):
 * persistent, 2 CTAs per SM, a TMA producer warp, 2 staging slots, B loaded once, Q out by TMA stores; see below.
 * hjpg_enc_unit_kernel (a_dump, tests): one CTA of 128 threads (one warpgroup) per unit, no pipeline. Thread 0
 * starts the TMA load while all threads copy the B operands (laid out by the host) into shared memory; after
 * the load the partial units expand their edges, the four warps convert the 32 tasks of the unit (8 each),
 * and the warpgroup runs the three tiles one after another. Column 0 (DC) is not the GEMM's: every DC is the integer
 * round_half_away(sum / (8 q0)) of its block, summed from the A tiles (exact; the GEMM decides exact ties x.5
 * arbitrarily, and step 3 recomputes the DC of a neighbouring MCU from its pixels, which must give the same value;
 * py/jpeg_enc_entropy.py DESIGN, "DC").
 *
 * Shared memory (dynamic, aligned to 1024 B by hand):
 *   staging  at 0      16 rows x 1536 B (TMA box, no swizzle): 24 KB
 *   A        at 24 KB  3 tiles of 64 rows x 128 B, K-major, 128 B swizzle: 24 KB
 *   B        at 48 KB  luma hi, luma lo, chroma hi, chroma lo: 32 KB
 *   barrier  at 80 KB, the integer DCs of the 192 blocks (int16) after it
 * HJPG_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HJPG_NVRTC
#include <common.hpp>
#include <enc_unit.hpp>
#include <jpeg_tables.hpp>
#include <tensor_map.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>
#endif

#include "jpeg_enc_common.cuh"
#include "jpeg_entropy_common.cuh"

namespace HJPG {

namespace {

constexpr int STAGING_OFFSET = 0;
constexpr int A_OFFSET = STAGING_BYTES;                 // 24 KB
constexpr int B_OFFSET = A_OFFSET + A_BYTES;            // 48 KB
constexpr int BAR_OFFSET = B_OFFSET + B_BYTES;          // 80 KB
constexpr int DC_OFFSET = BAR_OFFSET + 64;              // 192 x int16
constexpr int SMEM_BYTES = DC_OFFSET + 2 * BLOCKS + SWIZZLE_ATOM_BYTES; ///< + slack for the 1024 B alignment

} // namespace

extern "C" __global__ void __launch_bounds__(128, 1)
    hjpg_enc_unit_kernel(const __grid_constant__ CUtensorMap map, const uint4 *__restrict__ b_layout, int width,
                         int height, int q0_luma, int q0_chroma, int16_t *__restrict__ Q, uint8_t *__restrict__ a_dump)
{
#if HJPG_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn_smem) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
    auto *staging = smem + STAGING_OFFSET;
    auto *a = smem + A_OFFSET;
    auto *b = smem + B_OFFSET;
    auto *bar = reinterpret_cast<uint64_t *>(smem + BAR_OFFSET);
    auto *dc = reinterpret_cast<int16_t *>(smem + DC_OFFSET);
    const auto t = int(threadIdx.x);
    const auto ux = int(blockIdx.x);
    const auto uy = int(blockIdx.y);
    const auto image = int(blockIdx.z);
    const auto x0 = ux * UNIT_W;
    const auto y0 = uy * UNIT_H;

    if (0 == t) {
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (0 == t) {
        mbar_arrive_expect_tx(bar, STAGING_BYTES);
        tma_load_3d(staging, &map, bar, (x0 * 3) >> 3, y0, image); // 8 B elements: 1536 / 8 = 192 per unit
    }
    // the B operands, already in shared memory order: a plain 16 B copy
    for (auto i = t; i < (B_BYTES >> 4); i += 128) {
        reinterpret_cast<uint4 *>(b)[i] = b_layout[i];
    }
    mbar_wait(bar, 0);

    const auto valid_w = min(UNIT_W, width - x0);
    const auto valid_h = min(UNIT_H, height - y0);
    if (UNIT_W > valid_w || UNIT_H > valid_h) { // uniform over the CTA
        edge_fixup(staging, valid_w, valid_h, t, 128);
    }
    colour_stage(staging, a, t >> 5, 4, t & 31);
    // ordinary stores to A and B, then reads by the async proxy (wgmma)
    fence_proxy_async();
    __syncthreads();

    const auto unit = (size_t(image) * gridDim.y + uy) * gridDim.x + ux;
    if (nullptr != a_dump) {
        auto *dst = reinterpret_cast<uint4 *>(a_dump + unit * A_BYTES);
        for (auto i = t; i < (A_BYTES >> 4); i += 128) {
            dst[i] = reinterpret_cast<const uint4 *>(a)[i];
        }
    }
    unit_dcs(a, dc, t, 128, q0_luma, q0_chroma); // the integer DCs
    __syncthreads();
    auto *q = Q + unit * (BLOCKS * 64);
#pragma unroll 1
    for (auto tile = 0; tile < 3; ++tile) {
        float d[32];
        const auto bt = 2 > tile ? 0 : 2 * TILE_BYTES; // luma or chroma B
        transform_tile(d, smem_u32(a + tile * TILE_BYTES), smem_u32(b + bt), smem_u32(b + bt + TILE_BYTES));
#pragma unroll
        for (auto i = 0; i < 32; ++i) {
            const auto row = (tile << 6) + fragment_row(t, i);
            const auto col = fragment_col(t, i);
            q[row * 64 + col] = 0 == col ? dc[row] : int16_t(round_away(d[i]));
        }
    }
#endif
}

// ---------------------------------------------------------------- the persistent, pipelined kernel
// py/jpeg_enc_unit_persist.py DESIGN: warps 0..3 transform, warp 4 lane 0 loads; 2 staging slots; B resident; the
// coefficients go into A (its layout is TMA's 128 B swizzle) and out by one TMA tensor store per unit.

namespace {

#if 2 == HJPG_ENC_TRANSFORM_CUDA_CORES
#include "dct8_tables.cuh" // the ablation's separable transform

#if HJPG_DEVICE_CODE
/// The ablation's separable forward transform on the CUDA cores for the persistent kernel: Y = C X C^T of every block
/// of the unit's three tiles, two threads per block (Y rows 4 h .. 4 h + 3), X row by row from the A tiles; acc[tile]
/// [8 uu + v] holds Y[4 h + uu][v] (not yet divided by the step)
__device__ __forceinline__ void separable_tiles(float (&acc)[3][32], const uint8_t *a, int t)
{
    const auto blk = t >> 1;
    const auto h = t & 1;
#pragma unroll
    for (auto tile = 0; tile < 3; ++tile) {
#pragma unroll
        for (auto i = 0; i < 32; ++i) {
            acc[tile][i] = 0.f;
        }
#pragma unroll 1
        for (auto r = 0; r < 8; ++r) {
            float x[8];
            halves8(*reinterpret_cast<const uint4 *>(a + tile * TILE_BYTES + k_major_offset(blk, 8 * r)), x);
            float T[8]; // T[v] = sum_c X[r][c] C[v][c]
#pragma unroll
            for (auto v = 0; v < 8; ++v) {
                auto s = 0.f;
#pragma unroll
                for (auto c = 0; c < 8; ++c) {
                    s = fmaf(x[c], DCT_C[v][c], s);
                }
                T[v] = s;
            }
#pragma unroll
            for (auto uu = 0; uu < 4; ++uu) {
                const auto cu = DCT_C[4 * h + uu][r];
#pragma unroll
                for (auto v = 0; v < 8; ++v) {
                    acc[tile][8 * uu + v] = fmaf(cu, T[v], acc[tile][8 * uu + v]);
                }
            }
        }
    }
}
#endif // HJPG_DEVICE_CODE
#endif

constexpr int P_THREADS = 160;
constexpr int P_STAGES = 2;
constexpr int P_A_OFFSET = P_STAGES * STAGING_BYTES;     // 48 KB
constexpr int P_B_OFFSET = P_A_OFFSET + A_BYTES;         // 72 KB
constexpr int P_BAR_OFFSET = P_B_OFFSET + B_BYTES;       // 104 KB: full[2], empty[2]
constexpr int P_DC_OFFSET = P_BAR_OFFSET + 64;           // 192 x int16
constexpr int P_SMEM_BYTES = P_DC_OFFSET + 2 * BLOCKS + SWIZZLE_ATOM_BYTES; ///< 107968: two CTAs per SM

static_assert(107968 == P_SMEM_BYTES, "shared memory differs from py/jpeg_enc_unit_persist.py");

__device__ unsigned long long hjpg_unit_phases[8]; ///< HJPG_PHASE_STAMPS builds: cycles per phase, units

#if HJPG_DEVICE_CODE
__device__ __forceinline__ void tma_store_2d(const CUtensorMap *map, const void *src, int x, int y)
{
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(map), "r"(x),
                 "r"(y), "r"(smem_u32(src))
                 : "memory");
}
#endif

} // namespace

extern "C" __global__ void __launch_bounds__(P_THREADS, 2)
    hjpg_enc_unit_persist_kernel(const __grid_constant__ CUtensorMap map, const __grid_constant__ CUtensorMap q_map,
                                 const uint4 *__restrict__ b_layout, int width, int height, int batch, int q0_luma,
                                 int q0_chroma)
{
#if HJPG_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn_smem) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
    auto *a = smem + P_A_OFFSET;
    auto *b = smem + P_B_OFFSET;
    auto *full = reinterpret_cast<uint64_t *>(smem + P_BAR_OFFSET);
    auto *empty = full + P_STAGES;
    auto *dc = reinterpret_cast<int16_t *>(smem + P_DC_OFFSET);
    auto *q = reinterpret_cast<uint32_t *>(a);
    const auto t = int(threadIdx.x);
    const auto ux_n = (((width + 15) >> 4) + 31) >> 5;
    const auto uy_n = (height + 15) >> 4;
    const auto units = ux_n * uy_n * batch;
#if 2 == HJPG_ENC_TRANSFORM_CUDA_CORES
    __shared__ float s_step[2][64]; // the ablation: quantization steps by row-major position (luma, chroma), from B
#endif

    if (0 == t) {
        for (auto i = 0; i < 2 * P_STAGES; ++i) {
            mbar_init(full + i, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (128 > t) { // the B operands, once per CTA
        for (auto i = t; i < (B_BYTES >> 4); i += 128) {
            reinterpret_cast<uint4 *>(b)[i] = b_layout[i];
        }
        fence_proxy_async(); // generic stores, read by wgmma
    }
#if 2 == HJPG_ENC_TRANSFORM_CUDA_CORES
    __syncthreads();
    if (128 > t) { // B[0][z] = C[u][0] C[v][0] / s_z (operand row n = z, element k = 0)
        const auto tb = t >> 6;
        const auto z = t & 63;
        const auto uv = int(ZZ_NAT[z]);
        const auto off = k_major_offset(z, 0);
        const auto *bb = b + tb * 2 * TILE_BYTES;
        const auto b0 = __half2float(*reinterpret_cast<const __half *>(bb + off)) +
                        __half2float(*reinterpret_cast<const __half *>(bb + TILE_BYTES + off));
        s_step[tb][uv] = rintf(DCT_C[uv >> 3][0] * DCT_C[uv & 7][0] / b0);
    }
#endif
    __syncthreads(); // the last CTA-wide barrier

    if (128 <= t) {
        // ------------------------------------------------------------ producer
        if (128 == t) {
            auto k = 0;
            for (auto u = int(blockIdx.x); u < units; u += int(gridDim.x), ++k) {
                const auto s = k & 1;
                mbar_wait(empty + s, ((k >> 1) & 1) ^ 1);
                const auto ux = u % ux_n;
                const auto r = u / ux_n;
                mbar_arrive_expect_tx(full + s, STAGING_BYTES);
                tma_load_3d(smem + s * STAGING_BYTES, &map, full + s, (ux * UNIT_W * 3) >> 3, (r % uy_n) * UNIT_H,
                            r / uy_n);
            }
        }
        return;
    }
    // ---------------------------------------------------------------- transform (warpgroup 0)
    const auto warp = t >> 5;
    const auto lane = t & 31;
    phase_clock_t pc; // phases (HJPG_PHASE_STAMPS): 0 wait full, 1 wait store read, 2 colour, 3 DCs, 4 GEMM, 5 Q out
    if (HJPG_PHASE_STAMPS && 0 == t) {
        pc.start();
    }
#define HJPG_MARK(p)                                                                                                   \
    if (HJPG_PHASE_STAMPS && 0 == t) {                                                                                 \
        pc.mark(p);                                                                                                    \
    }
    auto k = 0;
    for (auto u = int(blockIdx.x); u < units; u += int(gridDim.x), ++k) {
        const auto s = k & 1;
        auto *staging = smem + s * STAGING_BYTES;
        const auto ux = u % ux_n;
        const auto uy = (u / ux_n) % uy_n;
        mbar_wait(full + s, (k >> 1) & 1);
        HJPG_MARK(0)
        if (0 == t) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); // the last Q store has read A
        }
        named_bar(1, 128);
        HJPG_MARK(1)
        const auto valid_w = min(UNIT_W, width - ux * UNIT_W);
        const auto valid_h = min(UNIT_H, height - uy * UNIT_H);
        if (UNIT_W > valid_w || UNIT_H > valid_h) { // uniform over the warpgroup
            edge_fixup(staging, valid_w, valid_h, t, 128, [] { named_bar(1, 128); });
        }
        colour_stage(staging, a, warp, 4, lane);
        fence_proxy_async(); // A: generic stores, read by wgmma
        named_bar(1, 128);   // every read of the staging slot is done
        if (0 == t) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(empty + s)) : "memory");
        }
        HJPG_MARK(2)
        unit_dcs(a, dc, t, 128, q0_luma, q0_chroma); // the integer DCs
        HJPG_MARK(3)
        float d[3][32];
#if 2 == HJPG_ENC_TRANSFORM_CUDA_CORES
        separable_tiles(d, a, t);
        named_bar(1, 128); // every read of A done, dc[] complete
        HJPG_MARK(4)
        {
            auto *q16 = reinterpret_cast<uint16_t *>(q);
#pragma unroll
            for (auto tile = 0; tile < 3; ++tile) {
                const auto row = (tile << 6) + (t >> 1);
                const auto *st = s_step[2 > tile ? 0 : 1];
#pragma unroll
                for (auto i = 0; i < 32; ++i) {
                    const auto nat = ((4 * (t & 1) + (i >> 3)) << 3) + (i & 7);
                    const auto z = int(NAT_ZZ[nat]);
                    const auto v = 0 == z ? int(dc[row]) : round_away(d[tile][i] / st[nat]);
                    q16[2 * q_word<true>(row, z >> 1) + (z & 1)] = uint16_t(int16_t(v));
                }
            }
        }
#else
#pragma unroll
        for (auto tile = 0; tile < 3; ++tile) {
            const auto bt = 2 > tile ? 0 : 2 * TILE_BYTES; // luma or chroma B
            transform_tile(d[tile], smem_u32(a + tile * TILE_BYTES), smem_u32(b + bt), smem_u32(b + bt + TILE_BYTES));
        }
        named_bar(1, 128); // every wgmma read of A done, dc[] complete
        HJPG_MARK(4)
#pragma unroll
        for (auto tile = 0; tile < 3; ++tile) {
#pragma unroll
            for (auto i = 0; i < 32; i += 2) {
                const auto row = (tile << 6) + fragment_row(t, i);
                const auto col = fragment_col(t, i); // even: columns col, col + 1 in one 4 B store
                const auto lo = 0 == col ? int(dc[row]) : round_away(d[tile][i]);
                const auto hi = round_away(d[tile][i + 1]);
                q[q_word<true>(row, col >> 1)] = uint32_t(uint16_t(int16_t(lo))) | (uint32_t(uint16_t(int16_t(hi))) << 16);
            }
        }
#endif // 2 == HJPG_ENC_TRANSFORM_CUDA_CORES
        fence_proxy_async(); // Q: generic stores, read by the TMA store
        named_bar(1, 128);
        if (0 == t) {
            tma_store_2d(&q_map, a, 0, u * BLOCKS);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
        HJPG_MARK(5)
    }
#undef HJPG_MARK
    if (0 == t) {
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); // nothing reads shared memory after the exit
        if (HJPG_PHASE_STAMPS) {
            pc.acc[7] = k;
            pc.flush(hjpg_unit_phases);
        }
    }
#endif
}

/// Writes 1 when this device pass contains the real kernel (sm_90a), 0 otherwise
extern "C" __global__ void hjpg_enc_unit_flag_kernel(int *out)
{
    *out = HJPG_DEVICE_CODE;
}

#ifndef HJPG_NVRTC

bool enc_unit_t::phase_cycles(unsigned long long out[8])
{
    CUDA_CHECK(cudaMemcpyFromSymbol(out, hjpg_unit_phases, 8 * sizeof(unsigned long long)));
    const unsigned long long zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyToSymbol(hjpg_unit_phases, zero, sizeof(zero)));
    return 0 != HJPG_PHASE_STAMPS;
}

int enc_unit_t::ctas_per_sm(bool persistent)
{
    auto n = 0;
    if (persistent) {
        CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_unit_persist_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        P_SMEM_BYTES));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, hjpg_enc_unit_persist_kernel, P_THREADS,
                                                                 P_SMEM_BYTES));
    } else {
        CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_unit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, hjpg_enc_unit_kernel, 128, SMEM_BYTES));
    }
    return n;
}

bool enc_unit_t::available(std::string &why)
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
    hjpg_enc_unit_flag_kernel<<<1, 1>>>(flag);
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

void enc_unit_t::launch(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality,
                        const void *device_b, int16_t *Q, uint8_t *a_dump, cudaStream_t stream, bool persistent)
{
    if (0 >= width || 0 >= height || 0 >= batch) {
        HJPG_ERROR("width, height and batch must be positive");
    }
    if (0 != (pitch & 15) || size_t(3) * width > pitch || 0 != (reinterpret_cast<uintptr_t>(rgb) & 15)) {
        HJPG_ERROR("the row pitch must be a multiple of 16 B and at least 3 width; the base 16 B aligned");
    }
    const auto map = rgb_tensor_map(rgb, width, height, pitch, batch);
    const auto q0_luma = quant_table(LUMA_QUANT, quality)[0];
    const auto q0_chroma = quant_table(CHROMA_QUANT, quality)[0];
    if (persistent && nullptr == a_dump) {
        if (0 != (reinterpret_cast<uintptr_t>(Q) & 15)) {
            HJPG_ERROR("Q must be 16 B aligned");
        }
        const auto units = static_cast<long long>(units_x(width)) * units_y(height) * batch;
        if (units * BLOCKS > 0x7fffffffLL) {
            HJPG_ERROR("too many units for one launch");
        }
        // Q as rows of 64 int16 (128 B), one box = one unit's 192 rows, 128 B swizzle (A's own layout)
        const uint64_t dims[2] = {64, uint64_t(units) * BLOCKS};
        const uint64_t strides[1] = {128};
        const uint32_t box[2] = {64, BLOCKS};
        const auto q_map = make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, Q, dims, strides, box,
                                           CU_TENSOR_MAP_SWIZZLE_128B);
        auto device = 0;
        auto sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        const auto grid = int(std::min<long long>(static_cast<long long>(ctas_per_sm(true)) * sms, units));
        hjpg_enc_unit_persist_kernel<<<grid, P_THREADS, P_SMEM_BYTES, stream>>>(
            map, q_map, static_cast<const uint4 *>(device_b), width, height, batch, q0_luma, q0_chroma);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_unit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    const dim3 grid(units_x(width), units_y(height), batch);
    hjpg_enc_unit_kernel<<<grid, 128, SMEM_BYTES, stream>>>(map, static_cast<const uint4 *>(device_b), width, height,
                                                             q0_luma, q0_chroma, Q, a_dump);
    CUDA_CHECK(cudaGetLastError());
}

CUtensorMap enc_unit_t::rgb_tensor_map(const uint8_t *rgb, int width, int height, size_t pitch, int batch)
{
    // 8 B elements: the inner extent covers the row (the bytes past 3 width are the pitch's, and are
    // overwritten by the edge expansion); TMA writes zeros outside the tensor
    const uint64_t dims[3] = {(uint64_t(3) * width + 7) / 8, uint64_t(height), uint64_t(batch)};
    const uint64_t strides[2] = {pitch, pitch * height};
    const uint32_t box[3] = {UNIT_W * 3 / 8, UNIT_H, 1};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, rgb, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
}

void enc_unit_t::run(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality, int16_t *Q,
                     uint8_t *a_dump, cudaStream_t stream, bool persistent)
{
    static unsigned char host_b[B_LAYOUT_BYTES];
    transform_b_layout(quality, host_b);
    uint4 *device_b = nullptr;
    CUDA_CHECK(cudaMalloc(&device_b, B_LAYOUT_BYTES));
    CUDA_CHECK(cudaMemcpyAsync(device_b, host_b, B_LAYOUT_BYTES, cudaMemcpyHostToDevice, stream));
    try {
        launch(rgb, width, height, pitch, batch, quality, device_b, Q, a_dump, stream, persistent);
    } catch (...) {
        cudaStreamSynchronize(stream);
        cudaFree(device_b);
        throw;
    }
    const auto done = cudaStreamSynchronize(stream);
    cudaFree(device_b);
    CUDA_CHECK(done);
}

#endif // HJPG_NVRTC

} // namespace HJPG
