/**
 * @file enc_fused_wgmma.cu
 * @brief Encoder step 5: steps 2 and 3 in one persistent, warp-specialized kernel (include/enc_fused.hpp;
 *        py/jpeg_enc_fused2.py DESIGN, its protocol checked there with random interleavings and mutations)
 *
 * G = min(SMs, units) CTAs of 544 threads; CTA b codes units b, b + G, ... (k = its k-th unit; S = E + 1 = 4 slots):
 *   warp 16 lane 0  producer   wait stage_empty[k & 1] (parity ((k >> 1) & 1) ^ 1), arm stage_full[k & 1], TMA load
 *   WG0             transform  wait stage_full[k & 1], wait aq_empty[k % S] (parity ((k / S) & 1) ^ 1); edge fix-up,
 *                              colour -> AQ[k % S]; fence.proxy.async; bar 1; arrive stage_empty; integer DCs -> dc[];
 *                              bar 1; per tile: wgmma, bar 1, its coefficients over its A rows (q_word<true>); bar 1;
 *                              arrive aq_full[k % S]
 *   WG1 .. WG3      entropy    WG e codes units k = e, e + 3, ...: halo predictors; wait aq_full[k % S] (parity
 *                              (k / S) & 1); code (512-word warp buffers); bar 2 + e; a unit that does not fit: its
 *                              coefficients to q_over and the worklist (enc_entropy_t::launch_list codes it after the
 *                              kernel); bar; arrive aq_empty[k % S]; join into the unit's slot; bar; zero; bar
 * The output equals step 3's (enc_entropy_t): unit slots and bit lengths; step 4 (enc_assembly_t) follows.
 *
 * Shared memory (dynamic, aligned to 1024 B by hand), py/jpeg_enc_fused2.py (1):
 *   staging 0, 1 at 0, 24576   B at 49152   AQ 0..3 at 81920 + 24576 i   tables at 180224   warp buffers at 182400
 *   dc[192] at 206976   barriers at 207360   per entropy WG: predictors, warp bits at 207456 + 32 e
 * HJPG_NVRTC: device code only.
 */

#ifndef HJPG_NVRTC
#include <common.hpp>
#include <enc_entropy.hpp>
#include <enc_fused.hpp>
#include <enc_unit.hpp>
#include <jpeg_tables.hpp>
#include <tensor_map.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#endif

#include "jpeg_enc_common.cuh"
#include "jpeg_entropy_common.cuh"

namespace HJPG {

namespace {

constexpr int F_E = 3;                                 ///< entropy warpgroups
constexpr int F_S = F_E + 1;                           ///< A / Q slots
constexpr int F_CAP = 512;                             ///< warp buffer words (py/jpeg_enc_entropy_cap.py)
constexpr int F_STAGE_OFFSET = 0;                      // 2 x 24576
constexpr int F_B_OFFSET = 2 * STAGING_BYTES;          // 49152
constexpr int F_AQ_OFFSET = F_B_OFFSET + B_BYTES;      // 81920, F_S x 24576
constexpr int F_HUFF_OFFSET = F_AQ_OFFSET + F_S * A_BYTES;            // 180224
constexpr int F_BUF_OFFSET = F_HUFF_OFFSET + 4 * HUFF_TABLE_WORDS;    // 182400
constexpr int F_DC_OFFSET = F_BUF_OFFSET + 4 * F_E * WARPS * F_CAP;   // 206976
constexpr int F_BAR_OFFSET = F_DC_OFFSET + 2 * BLOCKS;                // 207360: 4 + 2 F_S barriers
constexpr int F_PW_OFFSET = F_BAR_OFFSET + 8 * (4 + 2 * F_S);         // 207456: per WG 4 predictors, 4 warp bits
constexpr int F_SMEM_BYTES = F_PW_OFFSET + 32 * F_E + SWIZZLE_ATOM_BYTES; ///< 208576, + slack for the alignment
constexpr int F_THREADS = 128 * (F_E + 1) + 32;        ///< 544: 120 registers per thread

static_assert(207552 + SWIZZLE_ATOM_BYTES == F_SMEM_BYTES, "shared memory differs from py/jpeg_enc_fused2.py (1)");
static_assert(Q_UNIT_BYTES == A_BYTES, "the coefficients overwrite the A tiles they came from");
static_assert(0 == F_AQ_OFFSET % 1024 && 0 == A_BYTES % 1024, "the A tiles' 128 B swizzle needs 1 KB alignment");

/// Position of unit u (linear: (image units_y + uy) units_x + ux)
struct unit_pos_t
{
    int ux, uy, image;
    __device__ __forceinline__ unit_pos_t(int u, int ux_n, int uy_n)
    {
        ux = u % ux_n;
        const auto r = u / ux_n;
        uy = r % uy_n;
        image = r / uy_n;
    }
};

} // namespace

extern "C" __global__ void __launch_bounds__(F_THREADS, 1)
    hjpg_enc_fused_kernel(const __grid_constant__ CUtensorMap map, const uint8_t *__restrict__ rgb, int width,
                          int height, size_t pitch, int batch, int q0_luma, int q0_chroma, int restart_rows,
                          const uint4 *__restrict__ b_layout, const uint32_t *__restrict__ huff,
                          uint32_t *__restrict__ streams, uint32_t *__restrict__ stream_bits,
                          int16_t *__restrict__ q_over, uint32_t *__restrict__ worklist)
{
#if HJPG_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn_smem) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
    auto *b = smem + F_B_OFFSET;
    auto *tables = reinterpret_cast<uint32_t *>(smem + F_HUFF_OFFSET);
    auto *dc = reinterpret_cast<int16_t *>(smem + F_DC_OFFSET);
    auto *bars = reinterpret_cast<uint64_t *>(smem + F_BAR_OFFSET);
    auto *stage_full = bars;          // [2]
    auto *stage_empty = bars + 2;     // [2]
    auto *aq_full = bars + 4;         // [F_S]
    auto *aq_empty = bars + 4 + F_S;  // [F_S]
    const auto t = int(threadIdx.x);
    const auto wg = t >> 7;           // 0 transform, 1 .. F_E entropy, F_E + 1 the producer warp
    const auto tw = t & 127;
    const auto lane = t & 31;
    const auto warp = tw >> 5;        // warp inside the warpgroup
    const auto ux_n = (((width + 15) >> 4) + 31) >> 5;
    const auto uy_n = (height + 15) >> 4;
    const auto units = ux_n * uy_n * batch;
    const auto mx = (width + 15) >> 4;
    const auto G = int(gridDim.x);

    if (0 == t) {
        for (auto i = 0; i < 4 + 2 * F_S; ++i) {
            mbar_init(bars + i, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (0 == wg) { // the B operands, once per CTA
        for (auto i = tw; i < (B_BYTES >> 4); i += 128) {
            reinterpret_cast<uint4 *>(b)[i] = b_layout[i];
        }
        fence_proxy_async(); // generic stores, read by wgmma
    } else if (F_E >= wg) {
        const auto te = t - 128;
        for (auto i = te; i < HUFF_TABLE_WORDS; i += 128 * F_E) {
            tables[i] = huff[i];
        }
        for (auto i = te; i < F_E * WARPS * F_CAP; i += 128 * F_E) {
            reinterpret_cast<uint32_t *>(smem + F_BUF_OFFSET)[i] = 0;
        }
    }
    __syncthreads(); // the last CTA-wide barrier: from here on the roles meet only at the mbarriers

    if (F_E < wg) {
        // ------------------------------------------------------------ producer
        if (0 == lane) {
            auto k = 0;
            for (auto u = int(blockIdx.x); u < units; u += G, ++k) {
                const auto s = k & 1;
                mbar_wait(stage_empty + s, ((k >> 1) & 1) ^ 1);
                const unit_pos_t p(u, ux_n, uy_n);
                mbar_arrive_expect_tx(stage_full + s, STAGING_BYTES);
                tma_load_3d(smem + F_STAGE_OFFSET + s * STAGING_BYTES, &map, stage_full + s, (p.ux * UNIT_W * 3) >> 3,
                            p.uy * UNIT_H, p.image);
            }
        }
    } else if (0 == wg) {
        // ------------------------------------------------------------ transform (step 2)
        auto k = 0;
        for (auto u = int(blockIdx.x); u < units; u += G, ++k) {
            const auto s = k & 1;
            const auto slot = k % F_S;
            const unit_pos_t p(u, ux_n, uy_n);
            auto *staging = smem + F_STAGE_OFFSET + s * STAGING_BYTES;
            auto *aq = smem + F_AQ_OFFSET + slot * A_BYTES;
            auto *q = reinterpret_cast<uint32_t *>(aq);
            mbar_wait(stage_full + s, (k >> 1) & 1);
            mbar_wait(aq_empty + slot, ((k / F_S) & 1) ^ 1);
            const auto valid_w = min(UNIT_W, width - p.ux * UNIT_W);
            const auto valid_h = min(UNIT_H, height - p.uy * UNIT_H);
            if (UNIT_W > valid_w || UNIT_H > valid_h) { // uniform over the warpgroup
                edge_fixup(staging, valid_w, valid_h, tw, 128, [] { named_bar(1, 128); });
            }
            colour_stage(staging, aq, warp, 4, lane);
            fence_proxy_async(); // A: generic stores, read by wgmma
            named_bar(1, 128);   // every read of the staging slot is done
            if (0 == tw) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(stage_empty + s)) : "memory");
            }
            unit_dcs(aq, dc, tw, 128, q0_luma, q0_chroma); // the integer DCs (as step 2)
            named_bar(1, 128);
#pragma unroll 1
            for (auto tile = 0; tile < 3; ++tile) {
                float d[32];
                const auto bt = 2 > tile ? 0 : 2 * TILE_BYTES; // luma or chroma B
                transform_tile(d, smem_u32(aq + tile * TILE_BYTES), smem_u32(b + bt), smem_u32(b + bt + TILE_BYTES));
                named_bar(1, 128); // the tile's wgmma (all four warps) has read its A rows: Q may overwrite them
#pragma unroll
                for (auto i = 0; i < 32; i += 2) {
                    const auto row = (tile << 6) + fragment_row(tw, i);
                    const auto col = fragment_col(tw, i); // even: columns col, col + 1 in one 4 B store
                    const auto lo = 0 == col ? int(dc[row]) : round_away(d[i]);
                    const auto hi = round_away(d[i + 1]);
                    q[q_word<true>(row, col >> 1)] = (uint32_t(uint16_t(int16_t(lo)))) | (uint32_t(uint16_t(int16_t(hi))) << 16);
                }
            }
            named_bar(1, 128); // Q written; also: dc[] read by everyone before the next unit writes it
            if (0 == tw) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(aq_full + slot)) : "memory");
            }
        }
    } else {
        // ------------------------------------------------------------ entropy (step 3), WG e: units e, e + F_E, ...
        const auto e = wg - 1;
        auto *bufs = reinterpret_cast<uint32_t *>(smem + F_BUF_OFFSET) + e * WARPS * F_CAP;
        auto *pred_in = reinterpret_cast<int *>(smem + F_PW_OFFSET + 32 * e);
        auto *warp_bits = pred_in + 4;
        const auto bar_id = 2 + e;
        for (auto k = e;; k += F_E) {
            const auto u = int(blockIdx.x) + k * G;
            if (u >= units) {
                break;
            }
            const auto slot = k % F_S;
            const unit_pos_t p(u, ux_n, uy_n);
            const auto *qs = reinterpret_cast<const int16_t *>(smem + F_AQ_OFFSET + slot * A_BYTES);
            const auto valid = min(32, mx - (p.ux << 5));
            if (0 == warp) { // only warp 0 reads pred_in (code_warp: the first MCU's predictors)
                unit_predictors(rgb, pitch, width, height, p.image, p.ux, p.uy, mx, restart_rows, q0_luma, q0_chroma,
                                lane, pred_in);
            }
            mbar_wait(aq_full + slot, (k / F_S) & 1);
            const auto bits = code_warp<true, F_CAP>(qs, bufs + warp * F_CAP, tables, pred_in, warp, lane, valid);
            if (0 == lane) {
                warp_bits[warp] = bits;
            }
            named_bar(bar_id, 128); // every warp buffer complete
            const auto overflow = 0 > (warp_bits[0] | warp_bits[1] | warp_bits[2] | warp_bits[3]);
            if (overflow) { // the unit's coefficients (row-major, as step 2 writes them) for the list kernel
                const auto *qw = reinterpret_cast<const uint32_t *>(qs);
                auto *out = reinterpret_cast<uint32_t *>(q_over + size_t(u) * (BLOCKS * 64));
                for (auto i = tw; i < BLOCKS * 32; i += 128) {
                    out[i] = qw[q_word<true>(i >> 5, i & 31)];
                }
                if (0 == tw) {
                    const auto n = atomicAdd(worklist, 1u);
                    worklist[1 + n] = uint32_t(u);
                }
            }
            named_bar(bar_id, 128); // every read of the slot is done
            if (0 == tw) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(aq_empty + slot)) : "memory");
            }
            if (!overflow) {
                const auto total = join_streams<F_CAP>(bufs, warp_bits, streams + size_t(u) * (WARPS * WARP_WORDS),
                                                       tw, 128);
                if (0 == tw) {
                    stream_bits[u] = uint32_t(total);
                }
            }
            named_bar(bar_id, 128); // the buffers and warp_bits are read
            for (auto i = tw; i < WARPS * F_CAP; i += 128) {
                bufs[i] = 0;
            }
            named_bar(bar_id, 128); // zeroed before the next unit's atomics
        }
    }
#endif
}

/// Writes 1 when this device pass contains the real kernel (sm_90a), 0 otherwise
extern "C" __global__ void hjpg_enc_fused_flag_kernel(int *out)
{
    *out = HJPG_DEVICE_CODE;
}

#ifndef HJPG_NVRTC

int enc_fused_t::ctas_per_sm()
{
    CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, F_SMEM_BYTES));
    auto n = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, hjpg_enc_fused_kernel, F_THREADS, F_SMEM_BYTES));
    return n;
}

bool enc_fused_t::available(std::string &why)
{
#if HJPG_ENC_TRANSFORM_CUDA_CORES
    // the fused kernel's transform warpgroup is built around the wgmma fragment layout
    why = "the fused encoder needs the tensor-core transform (HJPG_ENC_TRANSFORM_CUDA_CORES = 0)";
    return false;
#else
    // the same requirements as step 2's kernel, which lives in the same library
    return enc_unit_t::available(why);
#endif
}

int enc_fused_t::grid_size(int width, int height, int batch)
{
    auto device = 0;
    auto sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const auto units = static_cast<long long>(enc_unit_t::units_x(width)) * enc_unit_t::units_y(height) * batch;
    return int(std::min<long long>(sms, units));
}

void enc_fused_t::launch(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality,
                         bool restart_rows, const void *device_b, const uint32_t *device_huff, uint32_t *streams,
                         uint32_t *bits, int16_t *q_over, uint32_t *worklist, cudaStream_t stream, int ctas)
{
    if (0 >= width || 0 >= height || 0 >= batch) {
        HJPG_ERROR("width, height and batch must be positive");
    }
    if (0 != (pitch & 15) || size_t(3) * width > pitch || 0 != (reinterpret_cast<uintptr_t>(rgb) & 15)) {
        HJPG_ERROR("the row pitch must be a multiple of 16 B and at least 3 width; the base 16 B aligned");
    }
    const auto map = enc_unit_t::rgb_tensor_map(rgb, width, height, pitch, batch);
    CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, F_SMEM_BYTES));
    const auto q0_luma = quant_table(LUMA_QUANT, quality)[0];
    const auto q0_chroma = quant_table(CHROMA_QUANT, quality)[0];
    const auto grid = 0 < ctas ? ctas : grid_size(width, height, batch);
    CUDA_CHECK(cudaMemsetAsync(worklist, 0, sizeof(uint32_t), stream));
    hjpg_enc_fused_kernel<<<grid, F_THREADS, F_SMEM_BYTES, stream>>>(
        map, rgb, width, height, pitch, batch, q0_luma, q0_chroma, restart_rows ? 1 : 0,
        static_cast<const uint4 *>(device_b), device_huff, streams, bits, q_over, worklist);
    CUDA_CHECK(cudaGetLastError());
    // the units whose streams did not fit the warp buffers: step 3's full-buffer kernel from q_over
    enc_entropy_t::launch_list(q_over, rgb, width, height, pitch, batch, quality, restart_rows, device_huff, streams,
                               bits, worklist, stream);
}

void enc_fused_t::run(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality,
                      bool restart_rows, uint32_t *streams, uint32_t *bits, cudaStream_t stream, int ctas,
                      uint32_t *fallback_units)
{
    const auto units = size_t(batch) * enc_unit_t::units_x(width) * enc_unit_t::units_y(height);
    int16_t *q_over = nullptr;
    uint32_t *worklist = nullptr;
    CUDA_CHECK(cudaMalloc(&q_over, units * Q_UNIT_BYTES));
    CUDA_CHECK(cudaMalloc(&worklist, enc_entropy_t::worklist_words(units) * sizeof(uint32_t)));
    static unsigned char host_b[B_LAYOUT_BYTES];
    static unsigned host_huff[HUFF_WORDS];
    transform_b_layout(quality, host_b);
    huffman_layout(host_huff);
    void *device_b = nullptr;
    uint32_t *device_huff = nullptr;
    CUDA_CHECK(cudaMalloc(&device_b, B_LAYOUT_BYTES));
    CUDA_CHECK(cudaMalloc(&device_huff, sizeof(host_huff)));
    CUDA_CHECK(cudaMemcpyAsync(device_b, host_b, B_LAYOUT_BYTES, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(device_huff, host_huff, sizeof(host_huff), cudaMemcpyHostToDevice, stream));
    auto launched = cudaSuccess;
    try {
        launch(rgb, width, height, pitch, batch, quality, restart_rows, device_b, device_huff, streams, bits, q_over,
               worklist, stream, ctas);
    } catch (...) {
        launched = cudaErrorLaunchFailure;
    }
    const auto done = cudaStreamSynchronize(stream);
    if (nullptr != fallback_units && cudaSuccess == launched && cudaSuccess == done) {
        CUDA_CHECK(cudaMemcpy(fallback_units, worklist, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    cudaFree(device_b);
    cudaFree(device_huff);
    cudaFree(q_over);
    cudaFree(worklist);
    CUDA_CHECK(launched);
    CUDA_CHECK(done);
}

#endif // HJPG_NVRTC

} // namespace HJPG
