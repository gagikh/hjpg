/**
 * @file dec_transform_wgmma.cu
 * @brief Decoder step D3: the transform tiles on wgmma and the colour stage (include/dec_transform.hpp)
 *
 * transform: one warpgroup per tile. Shared memory (dynamic, aligned to the 1024 B swizzle atom by hand), the layout
 * of encoder step 1 (probe_transform_wgmma.cu):
 *   A     at 0      64 rows (blocks) of 64 halves, K-major 128 B swizzle: 8 KB
 *   B_hi  at 8 KB   64 rows (sample n), K contiguous: 8 KB, copied as stored (the host wrote the swizzled layout)
 *   B_lo  at 16 KB  8 KB
 */

#include <common.hpp>
#include <dec_transform.hpp>
#include <jpeg_tables.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef HJPG_DEC_TRANSFORM_CUDA_CORES
#define HJPG_DEC_TRANSFORM_CUDA_CORES 0 ///< 1 / 2: the transform on the CUDA cores, dense / separable C X C^T (the paper's ablation)
#endif

#include <algorithm>
#include <cmath>
#include <map>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HJPG_DEVICE_CODE 1
#else
#define HJPG_DEVICE_CODE 0
#endif

namespace HJPG {

namespace {

#if 2 == HJPG_DEC_TRANSFORM_CUDA_CORES
#include "dct8_tables.cuh" // the ablation's separable transform
#endif

constexpr int SWIZZLE_ATOM_BYTES = 1024;
constexpr int SMEM_BYTES = 24576 + SWIZZLE_ATOM_BYTES;

#if HJPG_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo)
{
    auto desc = uint64_t{0};
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
    desc |= static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16;
    desc |= static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32;
    desc |= 1ull << 62;
    return desc;
}

__device__ __forceinline__ void fence_operand(float &r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }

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

__device__ __forceinline__ uint32_t k_major_offset(int row, int k)
{
    const auto r = row & 7;
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15);
}

#endif // HJPG_DEVICE_CODE

/// D2's index of tile row r (the block in the scan's decode order)
__device__ __forceinline__ unsigned long long source_block(const dec_tile_t &t, uint32_t g)
{
    const auto by = g / t.grid_w;
    const auto bx = g - by * t.grid_w;
    const auto mcu = (by / t.v) * t.mcus_x + bx / t.h;
    const auto within = (by % t.v) * t.h + bx % t.h;
    return t.scan_block_base + (unsigned long long)mcu * t.nbl + t.first + within;
}

__global__ void __launch_bounds__(128, 1)
    transform_kernel(const int16_t *__restrict__ coef, const dec_tile_t *__restrict__ tiles,
                     const uint8_t *__restrict__ bprime, uint8_t *__restrict__ planes)
{
#if HJPG_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem +
                 ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn_smem) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
    auto *sa = smem;
    auto *sb = smem + 8192; // B_hi, B_lo
    const auto tile = tiles[blockIdx.x];
    const auto t = int(threadIdx.x);
    // B': 16 KB as stored, 16 B per load
    const auto *src = reinterpret_cast<const uint4 *>(bprime + size_t(tile.table) * 16384);
    for (auto i = t; i < 1024; i += 128) {
        reinterpret_cast<uint4 *>(sb)[i] = __ldg(src + i);
    }
    // A: thread pairs per row, 32 coefficients each (int16 -> fp16, exact for |Q| <= 2048)
    {
        const auto row = t >> 1;
        const auto k0 = (t & 1) << 5;
        alignas(16) __half v[32];
        if (uint32_t(row) < tile.count) {
            const auto *q = reinterpret_cast<const int4 *>(coef + source_block(tile, tile.g0 + row) * 64 + k0);
#pragma unroll
            for (auto c = 0; c < 4; ++c) {
                const auto w = __ldg(q + c);
                const int16_t *e = reinterpret_cast<const int16_t *>(&w);
#pragma unroll
                for (auto j = 0; j < 8; ++j) {
                    v[8 * c + j] = __short2half_rn(e[j]);
                }
            }
        } else {
#pragma unroll
            for (auto j = 0; j < 32; ++j) {
                v[j] = __float2half(0.f);
            }
        }
#pragma unroll
        for (auto c = 0; c < 4; ++c) { // 16 B chunks of 8 halves
            *reinterpret_cast<uint4 *>(sa + k_major_offset(row, k0 + 8 * c)) = *reinterpret_cast<uint4 *>(v + 8 * c);
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
#if 2 == HJPG_DEC_TRANSFORM_CUDA_CORES
    // the ablation's separable transform on the CUDA cores: x = C^T (s . Q) C, two threads per block (four sample
    // rows each), T_u = row u of (s . Q) C one u at a time; the steps s come from B' (B'[z][0] = s_z C[u][0] C[v][0])
    __shared__ float s_nat[64];
    if (t < 64) {
        const auto uv = int(ZZ_NAT[t]);
        const auto off = k_major_offset(0, t);
        const auto b0 = __half2float(*reinterpret_cast<const __half *>(sb + off)) +
                        __half2float(*reinterpret_cast<const __half *>(sb + 8192 + off));
        s_nat[uv] = rintf(b0 / (DCT_C[uv >> 3][0] * DCT_C[uv & 7][0]));
    }
    __syncthreads();
    {
        const auto blk = t >> 1;
        const auto h = t & 1;
        if (uint32_t(blk) < tile.count) {
            float acc[32]; // acc[8 rr + c]: sample row 4 h + rr, column c
#pragma unroll
            for (auto i = 0; i < 32; ++i) {
                acc[i] = 0.f;
            }
#pragma unroll
            for (auto u = 0; u < 8; ++u) {
                float T[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (auto v = 0; v < 8; ++v) {
                    const auto nat = 8 * u + v;
                    const auto f = s_nat[nat] * __half2float(*reinterpret_cast<const __half *>(
                                                     sa + k_major_offset(blk, int(NAT_ZZ[nat]))));
#pragma unroll
                    for (auto c = 0; c < 8; ++c) {
                        T[c] = fmaf(f, DCT_C[v][c], T[c]);
                    }
                }
#pragma unroll
                for (auto rr = 0; rr < 4; ++rr) {
                    const auto cu = DCT_C[u][4 * h + rr];
#pragma unroll
                    for (auto c = 0; c < 8; ++c) {
                        acc[8 * rr + c] = fmaf(cu, T[c], acc[8 * rr + c]);
                    }
                }
            }
            const auto g = tile.g0 + blk;
            const auto by = g / tile.grid_w;
            const auto bx = g - by * tile.grid_w;
#pragma unroll
            for (auto rr = 0; rr < 4; ++rr) {
                uint8_t px[8];
#pragma unroll
                for (auto c = 0; c < 8; ++c) {
                    px[c] = uint8_t(fminf(fmaxf(floorf(acc[8 * rr + c] + 128.5f), 0.f), 255.f));
                }
                *reinterpret_cast<uint2 *>(planes + tile.plane + size_t(8 * by + 4 * h + rr) * tile.pitch + 8 * bx) =
                    *reinterpret_cast<const uint2 *>(px);
            }
        }
    }
#else
    float d[32];
#if HJPG_DEC_TRANSFORM_CUDA_CORES
    // the ablation: the same product on the CUDA cores (fp32 FMA, B'_hi + B'_lo), the same fragment
    {
        const auto r0 = ((t >> 5) << 4) + ((t & 31) >> 2);
        const auto c0 = (t & 3) << 1;
#pragma unroll
        for (auto i = 0; i < 32; ++i) {
            d[i] = 0.f;
        }
        const auto f8 = [](const uint8_t *p, float (&f)[8]) {
            const auto v = *reinterpret_cast<const uint4 *>(p);
            const auto *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
            for (auto e = 0; e < 4; ++e) {
                const auto x = __half22float2(h[e]);
                f[2 * e] = x.x;
                f[2 * e + 1] = x.y;
            }
        };
#pragma unroll 1
        for (auto k = 0; k < 64; k += 8) {
            float x0[8], x1[8];
            f8(sa + k_major_offset(r0, k), x0);
            f8(sa + k_major_offset(r0 + 8, k), x1);
#pragma unroll
            for (auto j = 0; j < 16; ++j) {
                const auto n = ((j >> 1) << 3) + c0 + (j & 1);
                float h[8], l[8];
                f8(sb + k_major_offset(n, k), h);
                f8(sb + 8192 + k_major_offset(n, k), l);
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
#else
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        d[i] = 0.f;
        fence_operand(d[i]);
    }
    wgmma_fence();
#pragma unroll
    for (auto part = 0; part < 2; ++part) {
#pragma unroll
        for (auto u = 0; u < 4; ++u) {
            wgmma_m64n64k16(d, make_desc(smem_u32(sa) + (u << 5), 16, SWIZZLE_ATOM_BYTES),
                            make_desc(smem_u32(sb) + part * 8192 + (u << 5), 16, SWIZZLE_ATOM_BYTES));
        }
    }
    wgmma_commit();
    wgmma_wait0();
#pragma unroll
    for (auto i = 0; i < 32; ++i) {
        fence_operand(d[i]);
    }
#endif
    // fragment: row 16 w + lane / 4 + 8 ((i / 2) % 2), column (sample) 8 (i / 4) + 2 (lane % 4) + i % 2
    const auto w = t >> 5;
    const auto lane = t & 31;
#pragma unroll
    for (auto h = 0; h < 2; ++h) {
        const auto row = (w << 4) + (lane >> 2) + (h << 3);
        if (uint32_t(row) >= tile.count) {
            continue;
        }
        const auto g = tile.g0 + row;
        const auto by = g / tile.grid_w;
        const auto bx = g - by * tile.grid_w;
        auto *dst = planes + tile.plane + size_t(8 * by) * tile.pitch + 8 * bx + ((lane & 3) << 1);
#pragma unroll
        for (auto y = 0; y < 8; ++y) { // sample row y = i / 4: registers 4 y + 2 h + {0, 1}
            const auto i = 4 * y + 2 * h;
            const auto s0 = int(fminf(fmaxf(floorf(d[i] + 128.5f), 0.f), 255.f));
            const auto s1 = int(fminf(fmaxf(floorf(d[i + 1] + 128.5f), 0.f), 255.f));
            *reinterpret_cast<uint16_t *>(dst + size_t(y) * tile.pitch) = uint16_t(s0 | (s1 << 8));
        }
    }
#endif // 2 == HJPG_DEC_TRANSFORM_CUDA_CORES
#endif
}

__device__ __forceinline__ int plane_at(const uint8_t *p, uint32_t pitch, int y, int x)
{
    return p[size_t(y) * pitch + x];
}

/// Component c's sample for output pixel (x, y): libjpeg's fancy upsampling (py/jpeg_dec_model.py upsample)
__device__ __forceinline__ int upsampled(const uint8_t *planes, const dec_image_t &im, int c, int x, int y)
{
    const auto *P = planes + im.plane[c];
    const auto pitch = im.pitch[c];
    const auto fh = int(im.fh[c]), fv = int(im.fv[c]);
    const auto cw = int(im.cw[c]), ch = int(im.ch[c]);
    if (1 == fh && 1 == fv) {
        return plane_at(P, pitch, y, x);
    }
    if (2 == fh && 1 == fv) {
        const auto cx = x >> 1;
        if (0 == (x & 1)) {
            return 0 == cx ? plane_at(P, pitch, y, cx)
                           : (3 * plane_at(P, pitch, y, cx) + plane_at(P, pitch, y, cx - 1) + 1) >> 2;
        }
        return cw - 1 == cx ? plane_at(P, pitch, y, cx)
                            : (3 * plane_at(P, pitch, y, cx) + plane_at(P, pitch, y, cx + 1) + 2) >> 2;
    }
    if (2 == fh && 2 == fv) {
        const auto cy = y >> 1;
        const auto ny = min(max(cy + ((y & 1) ? 1 : -1), 0), ch - 1);
        const auto cx = x >> 1;
        const auto sum = [&](int xx) { return 3 * plane_at(P, pitch, cy, xx) + plane_at(P, pitch, ny, xx); };
        const auto s = sum(cx);
        if (1 == cw) {
            return (4 * s + 8) >> 4;
        }
        if (0 == (x & 1)) {
            return 0 == cx ? (4 * s + 8) >> 4 : (3 * s + sum(cx - 1) + 8) >> 4;
        }
        return cw - 1 == cx ? (4 * s + 7) >> 4 : (3 * s + sum(cx + 1) + 7) >> 4;
    }
    return plane_at(P, pitch, y / fv, x / fh);
}

/// One output pixel's RGB (libjpeg jdcolor.c: FIX(x) = x 65536 + 0.5)
__device__ __forceinline__ void pixel_rgb(const uint8_t *planes, const dec_image_t &im, int x, int y, uint8_t *o)
{
    const auto Y = upsampled(planes, im, 0, x, y);
    if (1 == im.ncomp) {
        o[0] = o[1] = o[2] = uint8_t(Y);
        return;
    }
    const auto cb = upsampled(planes, im, 1, x, y) - 128;
    const auto cr = upsampled(planes, im, 2, x, y) - 128;
    o[0] = uint8_t(min(max(Y + ((91881 * cr + 32768) >> 16), 0), 255));
    o[1] = uint8_t(min(max(Y + ((-22554 * cb - 46802 * cr + 32768) >> 16), 0), 255));
    o[2] = uint8_t(min(max(Y + ((116130 * cb + 32768) >> 16), 0), 255));
}

__device__ __forceinline__ uint8_t ycc_r(int Y, int cr) { return uint8_t(min(max(Y + ((91881 * cr + 32768) >> 16), 0), 255)); }
__device__ __forceinline__ uint8_t ycc_g(int Y, int cb, int cr)
{
    return uint8_t(min(max(Y + ((-22554 * cb - 46802 * cr + 32768) >> 16), 0), 255));
}
__device__ __forceinline__ uint8_t ycc_b(int Y, int cb) { return uint8_t(min(max(Y + ((116130 * cb + 32768) >> 16), 0), 255)); }

/// One CTA per output row (blockIdx.y) of one image (blockIdx.z); a thread does 8 neighbouring pixels (24 bytes: 3
/// 8-byte stores, rows are 16 B aligned). 4:2:0 (h2v2 chroma) has its own path: the 4 chroma columns of the 8 pixels and
/// their two neighbours are loaded once and shared; libjpeg's edge cases (first / last column, one-column planes) are
/// the general formula with the neighbour column clamped. Other samplings go pixel by pixel through upsampled().
__global__ void __launch_bounds__(128) colour_kernel(const uint8_t *__restrict__ planes,
                                                      const dec_image_t *__restrict__ images, uint8_t *__restrict__ rgb)
{
    const auto &im = images[blockIdx.z];
    const auto y = int(blockIdx.y);
    const auto height = int(im.height);
    if (y >= height) {
        return;
    }
    const auto width = int(im.width);
    auto *row = rgb + im.out + size_t(y) * im.out_pitch;
    const auto h2v2 = 3 == im.ncomp && 1 == im.fh[0] && 1 == im.fv[0] && 2 == im.fh[1] && 2 == im.fv[1] &&
                      2 == im.fh[2] && 2 == im.fv[2] && im.cw[1] == im.cw[2] && im.ch[1] == im.ch[2];
    const uint8_t *Yr = planes + im.plane[0] + size_t(y) * im.pitch[0];
    const uint8_t *B0 = nullptr, *B1 = nullptr, *R0 = nullptr, *R1 = nullptr;
    auto cw = 0;
    if (h2v2) {
        const auto cy = y >> 1;
        const auto ny = min(max(cy + ((y & 1) ? 1 : -1), 0), int(im.ch[1]) - 1);
        cw = int(im.cw[1]);
        B0 = planes + im.plane[1] + size_t(cy) * im.pitch[1];
        B1 = planes + im.plane[1] + size_t(ny) * im.pitch[1];
        R0 = planes + im.plane[2] + size_t(cy) * im.pitch[2];
        R1 = planes + im.plane[2] + size_t(ny) * im.pitch[2];
    }
    for (auto x0 = 8 * int(threadIdx.x); x0 < width; x0 += 8 * int(blockDim.x)) {
        alignas(8) uint8_t px[24];
        const auto n = min(8, width - x0);
        if (h2v2) {
            const auto c0 = x0 >> 1;
            int sb[6], sr[6]; // 3 row + neighbour row, chroma columns c0 - 1 .. c0 + 4 (clamped)
#pragma unroll
            for (auto j = 0; j < 6; ++j) {
                const auto cx = min(max(c0 - 1 + j, 0), cw - 1);
                sb[j] = 3 * B0[cx] + B1[cx];
                sr[j] = 3 * R0[cx] + R1[cx];
            }
#pragma unroll
            for (auto j = 0; j < 8; ++j) {
                if (j < n) {
                    const auto Y = int(Yr[x0 + j]);
                    const auto k = 1 + (j >> 1); // own chroma column in s[]
                    const auto o = (j & 1) ? k + 1 : k - 1;
                    const auto r = ((j & 1) && cw > 1) ? 7 : 8; // libjpeg: a one-column plane rounds with 8
                    const auto cb = ((3 * sb[k] + sb[o] + r) >> 4) - 128;
                    const auto cr = ((3 * sr[k] + sr[o] + r) >> 4) - 128;
                    px[3 * j] = ycc_r(Y, cr);
                    px[3 * j + 1] = ycc_g(Y, cb, cr);
                    px[3 * j + 2] = ycc_b(Y, cb);
                }
            }
        } else {
            for (auto j = 0; j < n; ++j) {
                pixel_rgb(planes, im, x0 + j, y, px + 3 * j);
            }
        }
        if (8 == n) {
            auto *w = reinterpret_cast<uint2 *>(row + 3 * x0);
            const auto *v = reinterpret_cast<const uint2 *>(px);
            w[0] = v[0];
            w[1] = v[1];
            w[2] = v[2];
        } else {
            for (auto j = 0; j < 3 * n; ++j) {
                row[3 * x0 + j] = px[j];
            }
        }
    }
}

} // namespace

namespace {

/// Makes @p p at least @p bytes large (contents not kept)
template <typename T> void grow_bytes(T *&p, size_t &cap, size_t bytes)
{
    bytes = std::max<size_t>(16, bytes);
    if (bytes > cap) {
        CUDA_CHECK(cudaFree(p));
        p = nullptr;
        void *q = nullptr;
        CUDA_CHECK(cudaMalloc(&q, bytes));
        p = static_cast<T *>(q);
        cap = bytes;
    }
}

/// B'_hi, B'_lo of one quantization table (natural order) in the swizzled operand layout, 16 KB
std::vector<uint8_t> bprime_pair(const std::array<int, 64> &qt)
{
    // B'[j][n] = q[zz_j] K64[zz_j][n]; K64[(u, v)][(r, c)] = C[u][r] C[v][c]
    double C[8][8];
    for (auto u = 0; u < 8; ++u) {
        for (auto x = 0; x < 8; ++x) {
            C[u][x] = (0 == u ? std::sqrt(1.0 / 8) : std::sqrt(2.0 / 8)) * std::cos(M_PI * (2 * x + 1) * u / 16.0);
        }
    }
    std::array<double, 64 * 64> b{};
    for (auto j = 0; j < 64; ++j) {
        const auto uv = ZIGZAG[j];
        const auto q = double(qt[uv]);
        for (auto n = 0; n < 64; ++n) {
            b[j * 64 + n] = q * C[uv >> 3][n >> 3] * C[uv & 7][n & 7];
            if (65504.0 < std::fabs(b[j * 64 + n])) {
                HJPG_ERROR("quantization step too large for fp16");
            }
        }
    }
    std::array<__half, 64 * 64> hi{}, lo{};
    split_halves(b, hi, lo);
    std::vector<uint8_t> bp(16384);
    for (auto part = 0; part < 2; ++part) {
        const auto &h = 0 == part ? hi : lo;
        for (auto k = 0; k < 64; ++k) {
            for (auto n = 0; n < 64; ++n) {
                *reinterpret_cast<__half *>(bp.data() + part * 8192 + operand_offset(n, k)) = h[k * 64 + n];
            }
        }
    }
    return bp;
}

} // namespace

dec_transform_t::device_t::device_t(const dec_plan_t &plan)
{
    prepare(plan, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void dec_transform_t::device_t::prepare(const dec_plan_t &plan, cudaStream_t stream)
{
    std::map<std::array<int, 64>, int> table_of; // steps -> B' pair of this plan
    auto &bp = host_bprime;
    auto &tiles = host_tiles;
    auto &images = host_images;
    bp.clear();
    tiles.clear();
    images.clear();
    out_offset.clear();
    max_pixels = 0;
    max_height = 0;
    {
        auto n = size_t(0); // tiles of the batch, for one allocation
        for (const auto &f : plan.files) {
            for (const auto &sc : f.scans) {
                const auto nonint = 1 == sc.comps.size();
                for (const auto ci : sc.comps) {
                    const auto &comp = f.comps[ci];
                    const auto g = size_t(sc.mcus_x) * (nonint ? 1 : comp.h) * size_t(sc.mcus_y) * (nonint ? 1 : comp.v);
                    n += (g + 63) / 64;
                }
            }
        }
        tiles.reserve(n);
        images.reserve(plan.files.size());
        out_offset.reserve(plan.files.size());
    }
    size_t plane_off = 0, out_off = 0;
    for (size_t fi = 0; fi < plan.files.size(); ++fi) {
        const auto &f = plan.files[fi];
        dec_image_t im{};
        im.width = uint32_t(f.width);
        im.height = uint32_t(f.height);
        im.out_pitch = uint32_t(rgb_pitch(f.width));
        im.ncomp = uint32_t(f.comps.size());
        im.out = out_off;
        out_offset.push_back(out_off);
        out_off += size_t(im.out_pitch) * f.height;
        max_pixels = std::max(max_pixels, uint32_t(f.width) * uint32_t(f.height));
        max_height = std::max(max_height, uint32_t(f.height));
        int tab[4] = {-1, -1, -1, -1}; // B' pair per component
        for (size_t c = 0; c < f.comps.size(); ++c) {
            const auto &comp = f.comps[c];
            im.plane[c] = plane_off;
            im.pitch[c] = uint32_t(8 * comp.blocks_x);
            im.cw[c] = uint32_t(comp.width);
            im.ch[c] = uint32_t(comp.height);
            im.fh[c] = uint32_t(f.hmax / comp.h);
            im.fv[c] = uint32_t(f.vmax / comp.v);
            plane_off += size_t(im.pitch[c]) * 8 * comp.blocks_y;
            plane_off = (plane_off + 15) & ~size_t(15);
            const auto &qt = f.qt[comp.tq];
            auto t = table_of.find(qt);
            if (table_of.end() == t) {
                auto cached = bprime_cache.find(qt);
                if (bprime_cache.end() == cached) {
                    try {
                        cached = bprime_cache.emplace(qt, bprime_pair(qt)).first;
                    } catch (const std::exception &e) {
                        HJPG_ERROR("file " + std::to_string(fi) + ": " + e.what());
                    }
                }
                const auto base = bp.size();
                bp.insert(bp.end(), cached->second.begin(), cached->second.end());
                t = table_of.emplace(qt, int(base / 16384)).first;
            }
            tab[c] = t->second;
        }
        images.push_back(im);
        for (const auto &sc : f.scans) {
            const auto nonint = 1 == sc.comps.size();
            auto first = 0;
            for (const auto ci : sc.comps) {
                const auto &comp = f.comps[ci];
                const auto h = nonint ? 1 : comp.h;
                const auto v = nonint ? 1 : comp.v;
                const auto gw = uint32_t(sc.mcus_x * h);
                const auto gh = uint32_t(sc.mcus_y * v);
                for (uint32_t g0 = 0; g0 < gw * gh; g0 += 64) {
                    dec_tile_t t{};
                    t.scan_block_base = sc.block_base;
                    t.plane = im.plane[ci];
                    t.g0 = g0;
                    t.count = std::min<uint32_t>(64, gw * gh - g0);
                    t.grid_w = gw;
                    t.mcus_x = uint32_t(sc.mcus_x);
                    t.pitch = im.pitch[ci];
                    t.table = uint16_t(tab[ci]);
                    t.h = uint8_t(h);
                    t.v = uint8_t(v);
                    t.nbl = uint8_t(sc.nbl);
                    t.first = uint8_t(first);
                    tiles.push_back(t);
                }
                first += h * v;
            }
        }
    }
    tiles_n = tiles.size();
    images_n = images.size();
    plane_bytes = std::max<size_t>(16, plane_off);
    rgb_bytes = std::max<size_t>(16, out_off);
    grow_bytes(bprime, cap_bprime, bp.size());
    grow_bytes(this->tiles, cap_tiles, tiles_n * sizeof(dec_tile_t));
    grow_bytes(this->images, cap_images, images_n * sizeof(dec_image_t));
    grow_bytes(planes, cap_planes, plane_bytes);
    grow_bytes(rgb, cap_rgb, rgb_bytes);
    if (!bp.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(bprime, bp.data(), bp.size(), cudaMemcpyHostToDevice, stream));
    }
    if (tiles_n) {
        CUDA_CHECK(cudaMemcpyAsync(this->tiles, tiles.data(), tiles_n * sizeof(dec_tile_t), cudaMemcpyHostToDevice,
                                   stream));
    }
    if (images_n) {
        CUDA_CHECK(cudaMemcpyAsync(this->images, images.data(), images_n * sizeof(dec_image_t), cudaMemcpyHostToDevice,
                                   stream));
    }
    static const auto smem_set = [] {
        CUDA_CHECK(cudaFuncSetAttribute(transform_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
        return true;
    }();
    (void)smem_set;
}

dec_transform_t::device_t::~device_t()
{
    cudaFree(bprime);
    cudaFree(tiles);
    cudaFree(images);
    cudaFree(planes);
    cudaFree(rgb);
}

void dec_transform_t::launch(const int16_t *coef, device_t &dev, cudaStream_t stream, bool colour)
{
    if (0 == dev.tiles_n) {
        return;
    }
    transform_kernel<<<unsigned(dev.tiles_n), 128, SMEM_BYTES, stream>>>(
        coef, dev.tiles, static_cast<const uint8_t *>(dev.bprime), dev.planes);
    CUDA_CHECK(cudaGetLastError());
    if (!colour) {
        return;
    }
    launch_colour(dev, stream);
}

void dec_transform_t::launch_colour(device_t &dev, cudaStream_t stream)
{
    if (0 == dev.images_n) {
        return;
    }
    colour_kernel<<<dim3(1, dev.max_height, unsigned(dev.images_n)), 128, 0, stream>>>(dev.planes, dev.images, dev.rgb);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace HJPG
