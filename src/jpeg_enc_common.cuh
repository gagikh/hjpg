/**
 * @file jpeg_enc_common.cuh
 * @brief Device code shared by the encoder kernels: the TMA / mbarrier / wgmma helpers, the K-major
 *        operand layout, libjpeg's integer colour conversion, and the A tile slots of a unit
 *        (py/jpeg_enc_dataflow.py DESIGN).
 *
 * Included by the *_wgmma.cu files after their host includes; everything is in an anonymous namespace
 * (each kernel file is its own translation unit, no relocatable device code).
 * HJPG_NVRTC: device code only (the planning toolchain compiles the kernel files with NVRTC + ptxas).
 */

#pragma once

#include <cuda_fp16.h>

#ifdef HJPG_NVRTC
typedef unsigned int uint32_t; // NVRTC of the planning toolchain has no <cstdint>
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
typedef short int16_t;
struct alignas(64) CUtensorMap
{
    unsigned long long opaque[16];
};
#else
#include <cstdint>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HJPG_DEVICE_CODE 1 ///< this device pass may use wgmma / TMA / setmaxnreg / clusters
#else
#define HJPG_DEVICE_CODE 0 ///< host pass or not sm_90a: the kernels compile to stubs
#endif

/// HJPG_HOST_EMULATION (planning toolchain, g++): the layout and colour functions below also compile on the
/// host, so the kernel's own code can be run lane by lane against the reference (no wgmma / TMA there)
#ifdef HJPG_HOST_EMULATION
#define HJPG_FN inline
#define HJPG_SYNC()
#else
#define HJPG_FN __device__ __forceinline__
#define HJPG_SYNC() __syncthreads()
#endif

/// Phase breakdown builds only (-DHJPG_PHASE_STAMPS=1, never the timed ones): one thread per CTA sums clock64
/// deltas per phase and adds them to a global array at its end
#ifndef HJPG_PHASE_STAMPS
#define HJPG_PHASE_STAMPS 0
#endif

namespace HJPG {

namespace {

constexpr int UNIT_W = 512;                     ///< pixels of a unit: 32 MCUs of one MCU row
constexpr int UNIT_H = 16;
constexpr int ROW_BYTES = 3 * UNIT_W;           ///< 1536: one staging row (RGB)
constexpr int STAGING_BYTES = UNIT_H * ROW_BYTES; ///< 24 KB
constexpr int TILE_BYTES = 8192;                ///< one A tile: 64 blocks of 128 B
constexpr int A_BYTES = 3 * TILE_BYTES;         ///< Y MCUs 0..15, Y MCUs 16..31, Cb + Cr
constexpr int B_BYTES = 4 * TILE_BYTES;         ///< luma hi, luma lo, chroma hi, chroma lo
constexpr int BLOCKS = 192;                     ///< blocks of a unit
constexpr int SWIZZLE_ATOM_BYTES = 1024;

#if HJPG_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---------------------------------------------------------------- TMA and mbarrier

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t parity)
{
    auto done = 0u;
    do {
        asm volatile("{\n"
                     "  .reg .pred p;\n"
                     "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                     "  selp.u32 %0, 1, 0, p;\n"
                     "}\n"
                     : "=r"(done)
                     : "r"(smem_u32(bar)), "r"(parity)
                     : "memory");
    } while (!done);
}

__device__ __forceinline__ void tma_load_3d(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1, int c2)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar))
                 : "memory");
}

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// ---------------------------------------------------------------- wgmma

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

#ifndef HJPG_ENC_TRANSFORM_CUDA_CORES
/// 1: the transform GEMM on the CUDA cores (fp32 FMA, the same operands and fragment) instead of wgmma: the paper's
/// ablation of the tensor cores. Never in the timed builds of the codec (a separate build, CMAKE_CUDA_FLAGS)
#define HJPG_ENC_TRANSFORM_CUDA_CORES 0
#endif

/// 16 B from shared memory at a 32-bit shared address
__device__ __forceinline__ uint4 lds128(uint32_t addr)
{
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

/// Eight halves -> floats
__device__ __forceinline__ void halves8(const uint4 &v, float (&f)[8])
{
    const auto *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
    for (auto e = 0; e < 4; ++e) {
        const auto x = __half22float2(h[e]);
        f[2 * e] = x.x;
        f[2 * e + 1] = x.y;
    }
}

/// transform_tile on the CUDA cores: every thread of the warpgroup computes its own 32 accumulators of the
/// m64n64 fragment (rows 16 w + lane / 4 (+ 8), columns 8 a + 2 (lane % 4) + c) as fp32 dot products of the A row
/// with B_hi + B_lo, read from the same swizzled K-major tiles (64 x 64 x 64 FMA per tile, as the tensor cores do)
__device__ __forceinline__ void transform_tile_cuda_cores(float (&d)[32], uint32_t a_addr, uint32_t bhi_addr,
                                                          uint32_t blo_addr)
{
    const auto off = [](int row, int k) { // k_major_offset
        const auto r = row & 7;
        return uint32_t(((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15));
    };
    const auto t = int(threadIdx.x & 127);
    const auto r0 = ((t >> 5) << 4) + ((t & 31) >> 2);
    const auto c0 = (t & 3) << 1;
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        d[i] = 0.f;
    }
#pragma unroll 1
    for (auto k = 0; k < 64; k += 8) {
        float x0[8], x1[8];
        halves8(lds128(a_addr + off(r0, k)), x0);
        halves8(lds128(a_addr + off(r0 + 8, k)), x1);
#pragma unroll
        for (auto j = 0; j < 16; ++j) {
            const auto n = ((j >> 1) << 3) + c0 + (j & 1);
            float h[8], l[8];
            halves8(lds128(bhi_addr + off(n, k)), h);
            halves8(lds128(blo_addr + off(n, k)), l);
            auto s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (auto e = 0; e < 8; ++e) {
                const auto b = h[e] + l[e];
                s0 = fmaf(x0[e], b, s0);
                s1 = fmaf(x1[e], b, s1);
            }
            d[((j >> 1) << 2) + (j & 1)] += s0;
            d[((j >> 1) << 2) + (j & 1) + 2] += s1;
        }
    }
}

/// One A tile (64 blocks) times B = B_hi + B_lo: eight wgmma, K = 64 in steps of 16 (+32 B)
__device__ __forceinline__ void transform_tile(float (&d)[32], uint32_t a_addr, uint32_t bhi_addr, uint32_t blo_addr)
{
    if (HJPG_ENC_TRANSFORM_CUDA_CORES) {
        transform_tile_cuda_cores(d, a_addr, bhi_addr, blo_addr);
        return;
    }
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        d[i] = 0.f;
        fence_operand(d[i]);
    }
    wgmma_fence();
#pragma unroll
    for (auto u = 0; u < 4; ++u) {
        wgmma_m64n64k16(d, make_desc(a_addr + (u << 5), 16, SWIZZLE_ATOM_BYTES),
                        make_desc(bhi_addr + (u << 5), 16, SWIZZLE_ATOM_BYTES));
    }
#pragma unroll
    for (auto u = 0; u < 4; ++u) {
        wgmma_m64n64k16(d, make_desc(a_addr + (u << 5), 16, SWIZZLE_ATOM_BYTES),
                        make_desc(blo_addr + (u << 5), 16, SWIZZLE_ATOM_BYTES));
    }
    wgmma_commit();
    wgmma_wait0();
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        fence_operand(d[i]);
    }
}

/// Row and column of accumulator register i of the m64nNk16 fragment (thread t of the warpgroup)
__device__ __forceinline__ int fragment_row(int t, int i) { return ((t >> 5) << 4) + ((t & 31) >> 2) + (((i >> 1) & 1) << 3); }
__device__ __forceinline__ int fragment_col(int t, int i) { return ((i >> 2) << 3) + ((t & 3) << 1) + (i & 1); }

/// Round half away from zero (libjpeg's quantization rounding): floor(|x| + 0.5) without the quarter-rate FRND and
/// F2I: |x| + 0.5 < 2^23 added to 2^23 rounding toward zero leaves its floor in the low mantissa bits
__device__ __forceinline__ int round_away(float x)
{
    const auto n = __float_as_int(__fadd_rz(fabsf(x) + 0.5f, 8388608.0f)) - 0x4B000000;
    return 0 > __float_as_int(x) ? -n : n;
}

/// Named barrier id over nthreads threads (one warpgroup: 128)
__device__ __forceinline__ void named_bar(int id, int nthreads)
{
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory");
}

/// Cycles per phase of one thread (HJPG_PHASE_STAMPS builds); slot 7 counts units
struct phase_clock_t
{
    long long last = 0;
    long long acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    __device__ __forceinline__ void start() { last = clock64(); }
    __device__ __forceinline__ void mark(int p)
    {
        const auto now = clock64();
        acc[p] += now - last;
        last = now;
    }
    __device__ __forceinline__ void flush(unsigned long long *g) const
    {
        for (auto p = 0; p < 8; ++p) {
            atomicAdd(g + p, static_cast<unsigned long long>(acc[p]));
        }
    }
};

/// Integer DC: round_half_away(s / (8 q0)), s = sum of the block's 64 values (include/jpeg_tables.hpp int_dc)
__device__ __forceinline__ int int_dc_device(int s, int q0)
{
    return 0 > s ? -((-2 * s + 8 * q0) / (16 * q0)) : (2 * s + 8 * q0) / (16 * q0);
}

/**
 * @brief The integer DCs of the unit's 192 blocks from the A tiles into dc[]: thread t of nthreads sums rows t,
 *        t + nthreads, ... itself (job 442243: a warp-reduction per row was 62 % of step 2). A row is 128 B in 8
 *        chunks of 8 halves (any order: a sum); lane l starts at chunk l & 7, so a warp's 16 B loads hit 8 chunk
 *        positions, 4 wavefronts. The values are integers of magnitude <= 128: a chunk's 8 halves summed in fp16
 *        (exact to 2048: at most 1024 here), then in fp32 (at most 8192: exact).
 */
__device__ __forceinline__ void unit_dcs(const uint8_t *a, int16_t *dc, int t, int nthreads, int q0_luma,
                                         int q0_chroma)
{
#pragma unroll 1
    for (auto row = t; row < BLOCKS; row += nthreads) {
        const auto *r = a + ((row >> 6) << 13) + ((row & 63) << 7);
        auto sum = 0.0f;
#pragma unroll
        for (auto i = 0; i < 8; ++i) {
            const auto c = reinterpret_cast<const uint4 *>(r)[(i + t) & 7];
            const auto h = __hadd2(__hadd2(*reinterpret_cast<const __half2 *>(&c.x), *reinterpret_cast<const __half2 *>(&c.y)),
                                   __hadd2(*reinterpret_cast<const __half2 *>(&c.z), *reinterpret_cast<const __half2 *>(&c.w)));
            const auto f = __half22float2(h);
            sum += f.x + f.y;
        }
        dc[row] = int16_t(int_dc_device(int(sum), 128 > row ? q0_luma : q0_chroma));
    }
}

#endif // HJPG_DEVICE_CODE

#if HJPG_DEVICE_CODE || defined(HJPG_HOST_EMULATION)

// ---------------------------------------------------------------- layout of the A tiles

/// Byte offset of element (row, k) in a K-major 128 B swizzled layout (rows of 64 halves)
HJPG_FN uint32_t k_major_offset(int row, int k)
{
    const auto r = row & 7;
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15);
}

/// Byte offset in the A tiles of luma sample (x, y) of the unit: tile MCU / 16, row 32 by + 2 (MCU % 16) + bx
HJPG_FN uint32_t y_slot(int x, int y)
{
    const auto mcu = x >> 4;
    const auto row = ((y >> 3) << 5) + ((mcu & 15) << 1) + ((x >> 3) & 1);
    return ((mcu >> 4) << 13) + k_major_offset(row, ((y & 7) << 3) + (x & 7));
}

/// Byte offset of chroma sample (cx, cy), comp 0 = Cb (rows 0..31 of tile 2), 1 = Cr (rows 32..63)
HJPG_FN uint32_t c_slot(int cx, int cy, int comp)
{
    return (2 << 13) + k_major_offset((comp << 5) + (cx >> 3), ((cy & 7) << 3) + (cx & 7));
}

// ---------------------------------------------------------------- libjpeg's colour conversion (jccolor.c)

constexpr int ONE_HALF = 1 << 15;
constexpr int CBCR_OFFSET = 128 << 16;

HJPG_FN int rgb_y(int r, int g, int b) { return (19595 * r + 38470 * g + 7471 * b + ONE_HALF) >> 16; }
HJPG_FN int rgb_cb(int r, int g, int b)
{
    return (-11059 * r - 21709 * g + 32768 * b + CBCR_OFFSET + ONE_HALF - 1) >> 16;
}
HJPG_FN int rgb_cr(int r, int g, int b)
{
    return (32768 * r - 27439 * g - 5329 * b + CBCR_OFFSET + ONE_HALF - 1) >> 16;
}

/// rgb_y, rgb_cb, rgb_cr of the pixel with bytes (r, g, b, b) in p: integer dot products of 16-bit coefficient
/// pairs with byte pairs (dp2a, exact): Cr from its negation, whose coefficient -32768 fits 16 bits
__device__ __forceinline__ void rgb_ycc_dp2a(uint32_t p, int &y, int &cb, int &cr)
{
    uint32_t t;
    asm("dp2a.hi.u32.u32 %0, %1, %2, %3;" : "=r"(t) : "r"(7471u), "r"(p), "r"(uint32_t(ONE_HALF)));
    asm("dp2a.lo.u32.u32 %0, %1, %2, %3;" : "=r"(t) : "r"(19595u | (38470u << 16)), "r"(p), "r"(t));
    y = int(t >> 16);
    int u;
    asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(u) : "r"(0x40004000), "r"(p), "r"(CBCR_OFFSET + ONE_HALF - 1));
    asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(u) : "r"(int((uint32_t(-11059) & 0xFFFFu) | (uint32_t(-21709) << 16))), "r"(p), "r"(u));
    cb = u >> 16;
    int n;
    asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(n) : "r"(5329), "r"(p), "r"(0));
    asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(n) : "r"(int((uint32_t(-32768) & 0xFFFFu) | (27439u << 16))), "r"(p), "r"(n));
    cr = (CBCR_OFFSET + ONE_HALF - 1 - n) >> 16;
}

/// Two integers as a half2 bit pattern (exact for |v| <= 2048), low half first
HJPG_FN uint32_t pack_int_half2(int lo, int hi)
{
    const auto l = __half_as_ushort(__int2half_rn(lo));
    const auto h = __half_as_ushort(__int2half_rn(hi));
    return uint32_t(l) | (uint32_t(h) << 16);
}

/// Two integers in [-512, 511] as a half2 bit pattern without conversions: v + 1536 lies in [1024, 2048), where
/// the half's mantissa is v + 512 (bits 0x6600 + v), and one exact HADD2 subtracts 1536 (same bits as
/// pack_int_half2: +0 for 0)
HJPG_FN uint32_t pack_small_half2(int lo, int hi)
{
    const auto bits = uint32_t(lo + (hi << 16) + 0x66006600);
    const auto h = __hsub2(*reinterpret_cast<const __half2 *>(&bits), __half2(__ushort_as_half(0x6600u), __ushort_as_half(0x6600u)));
    return *reinterpret_cast<const uint32_t *>(&h);
}

/**
 * @brief The colour stage of one unit (py/jpeg_enc_dataflow.py): staging (RGB rows of 1536 B, edges already
 *        expanded) -> the A tiles. Task (row pair p, segment s), lane L: pixels 128 s + 4 L .. + 3 of rows 2p, 2p+1;
 *        3 word loads per row (one wavefront each), Y as one 8 B store per row, Cb and Cr as one 4 B store each
 * @param first_task, task_step  the tasks 0..31 this warp does: first_task, first_task + task_step, ...
 */
HJPG_FN void colour_stage(const uint8_t *staging, uint8_t *a, int first_task, int task_step, int lane)
{
    const auto *words = reinterpret_cast<const uint32_t *>(staging);
    for (auto task = first_task; task < 32; task += task_step) {
        const auto p = task >> 2;
        const auto x0 = ((task & 3) << 7) + (lane << 2);
        int cb[2][4];
        int cr[2][4];
#pragma unroll
        for (auto rr = 0; rr < 2; ++rr) {
            const auto y = (p << 1) + rr;
            const auto w = (y * ROW_BYTES + 3 * x0) >> 2;
            const uint32_t v[3] = {words[w], words[w + 1], words[w + 2]};
            int yv[4];
#if defined(__CUDA_ARCH__)
            // pixel i: bytes 3 i .. 3 i + 2 of v as (r, g, b, b)
            const uint32_t px[4] = {__byte_perm(v[0], v[1], 0x2210), __byte_perm(v[0], v[1], 0x5543),
                                    __byte_perm(v[1], v[2], 0x4432), __byte_perm(v[2], 0, 0x3321)};
#pragma unroll
            for (auto i = 0; i < 4; ++i) {
                rgb_ycc_dp2a(px[i], yv[i], cb[rr][i], cr[rr][i]);
                yv[i] -= 128;
            }
#else
#pragma unroll
            for (auto i = 0; i < 4; ++i) {
                const auto byte = [&](int j) { return int((v[j >> 2] >> ((j & 3) << 3)) & 0xFF); };
                const auto r = byte(3 * i);
                const auto g = byte(3 * i + 1);
                const auto b = byte(3 * i + 2);
                yv[i] = rgb_y(r, g, b) - 128;
                cb[rr][i] = rgb_cb(r, g, b);
                cr[rr][i] = rgb_cr(r, g, b);
            }
#endif
            const auto off = y_slot(x0, y);
            *reinterpret_cast<uint2 *>(a + off) =
                make_uint2(pack_small_half2(yv[0], yv[1]), pack_small_half2(yv[2], yv[3]));
        }
        // h2v2 (jcsample.c): (sum of the 2x2 quad + bias) >> 2, bias 1 for even output columns, 2 for odd;
        // the output columns of this lane are x0 / 2 (even) and x0 / 2 + 1
        const auto cx = x0 >> 1;
        const auto cb0 = ((cb[0][0] + cb[0][1] + cb[1][0] + cb[1][1] + 1) >> 2) - 128;
        const auto cb1 = ((cb[0][2] + cb[0][3] + cb[1][2] + cb[1][3] + 2) >> 2) - 128;
        const auto cr0 = ((cr[0][0] + cr[0][1] + cr[1][0] + cr[1][1] + 1) >> 2) - 128;
        const auto cr1 = ((cr[0][2] + cr[0][3] + cr[1][2] + cr[1][3] + 2) >> 2) - 128;
        *reinterpret_cast<uint32_t *>(a + c_slot(cx, p, 0)) = pack_small_half2(cb0, cb1);
        *reinterpret_cast<uint32_t *>(a + c_slot(cx, p, 1)) = pack_small_half2(cr0, cr1);
    }
}

/**
 * @brief libjpeg's edge expansion inside the staging buffer of a partial unit: pixel valid_w - 1 of every
 *        row into the columns right of it, then row valid_h - 1 into the rows below. All threads of the CTA
 *        (nthreads), two barriers: sync() (__syncthreads, or the fused kernel's named barrier of its warpgroup)
 */
template <typename Sync> HJPG_FN void edge_fixup(uint8_t *staging, int valid_w, int valid_h, int t, int nthreads, Sync sync)
{
    if (UNIT_W > valid_w) {
        const auto from = 3 * valid_w;
        const auto n = ROW_BYTES - from;
        for (auto i = t; i < UNIT_H * n; i += nthreads) {
            const auto y = i / n;
            const auto b = i - y * n;
            staging[y * ROW_BYTES + from + b] = staging[y * ROW_BYTES + from - 3 + b % 3];
        }
    }
    sync();
    if (UNIT_H > valid_h) {
        auto *w = reinterpret_cast<uint32_t *>(staging);
        constexpr auto row_words = ROW_BYTES >> 2;
        for (auto i = t; i < (UNIT_H - valid_h) * row_words; i += nthreads) {
            const auto y = valid_h + i / row_words;
            const auto c = i % row_words;
            w[y * row_words + c] = w[(valid_h - 1) * row_words + c];
        }
    }
    sync();
}

HJPG_FN void edge_fixup(uint8_t *staging, int valid_w, int valid_h, int t, int nthreads)
{
    edge_fixup(staging, valid_w, valid_h, t, nthreads, [] { HJPG_SYNC(); });
}

#endif // HJPG_DEVICE_CODE || HJPG_HOST_EMULATION

} // namespace

} // namespace HJPG
