/**
 * @file enc_entropy_wgmma.cu
 * @brief Encoder step 3: warp entropy coding of a unit (include/enc_entropy.hpp; py/jpeg_enc_entropy.py DESIGN)
 *
 * One CTA of 128 threads (one warpgroup) per unit, no pipeline yet (step 5 fuses it with step 2). Thread 0 starts
 * the bulk copy of the unit's coefficients while all threads copy the Huffman tables and zero the warp buffers,
 * and warp 0 computes the halo predictors. Then warp w codes MCUs 8 w .. 8 w + 7 into its own buffer, and after a
 * barrier the CTA writes the four warp streams joined into the unit's output slot.
 * No tensor cores here; the file is a *_wgmma.cu so that it lands in hjpg_wgmma with the other sm_90a kernels.
 *
 * Shared memory (dynamic, aligned to 128 B by hand):
 *   Q        at 0         192 rows x 64 int16 (tile order, zigzag): 24 KB
 *   tables   at 24576     AC luma, AC chroma (256 u32 each), DC luma, DC chroma (16 each): 2176 B
 *   buffers  at 26752     4 warps x WARP_WORDS u32: 39840 B
 *   barrier, the halo predictors, the warp bit counts after them
 * HJPG_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HJPG_NVRTC
#include <common.hpp>
#include <enc_entropy.hpp>
#include <enc_unit.hpp>
#include <jpeg_tables.hpp>

#include <cuda.h> // CUtensorMap (jpeg_enc_common.cuh's TMA helpers)
#include <cuda_runtime.h>
#endif

#include "jpeg_enc_common.cuh"
#include "jpeg_entropy_common.cuh"

namespace HJPG {

namespace {

constexpr int E_WARPS = WARPS;
constexpr int E_WARP_WORDS = WARP_WORDS; ///< enc_entropy_t::WARP_WORDS (checked by a static_assert below)
constexpr int E_HUFF_WORDS = HUFF_TABLE_WORDS;
constexpr int E_Q_BYTES = Q_UNIT_BYTES;
constexpr int E_HUFF_OFFSET = E_Q_BYTES;
constexpr int E_BUF_OFFSET = E_HUFF_OFFSET + 4 * E_HUFF_WORDS; // 26752
constexpr int E_CAP = 512;                                     ///< the main kernel's warp buffers (words)

__device__ unsigned long long hjpg_entropy_phases[8]; ///< HJPG_PHASE_STAMPS builds: cycles per phase, units

/// Shared memory of a kernel with warp buffers of CAP words: Q, tables, buffers, barrier, predictors, warp bits
template <int CAP> __host__ __device__ constexpr int e_bar_offset() { return E_BUF_OFFSET + 4 * E_WARPS * CAP; }
template <int CAP> __host__ __device__ constexpr int e_smem_bytes() { return e_bar_offset<CAP>() + 8 + 16 + 16 + 128; }

static_assert(35112 == e_smem_bytes<E_CAP>(), "shared memory differs from py/jpeg_enc_entropy_cap.py (C = 512)");

/**
 * @brief Step 3 with warp buffers of CAP words. LIST = false: one unit per CTA (blockIdx = ux, uy, image); with
 *        CAP < E_WARP_WORDS a unit whose stream does not fit is appended to the worklist (word 0 its count, then the
 *        units) and its slot is not written. LIST = true: CTA b codes worklist entries b, b + G, ...
 */
template <int CAP, bool LIST>
__device__ __forceinline__ void entropy_body(const int16_t *__restrict__ Q, const uint8_t *__restrict__ rgb,
                                             int width, int height, size_t pitch, int batch, int q0_luma,
                                             int q0_chroma, int restart_rows, const uint32_t *__restrict__ huff,
                                             uint32_t *__restrict__ streams, uint32_t *__restrict__ stream_bits,
                                             uint32_t *__restrict__ worklist)
{
#if HJPG_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem + ((128 - (smem_u32(dyn_smem) & 127)) & 127);
    const auto *qs = reinterpret_cast<const int16_t *>(smem);
    auto *tables = reinterpret_cast<uint32_t *>(smem + E_HUFF_OFFSET);
    auto *bufs = reinterpret_cast<uint32_t *>(smem + E_BUF_OFFSET);
    auto *bar = reinterpret_cast<uint64_t *>(smem + e_bar_offset<CAP>());
    auto *pred_in = reinterpret_cast<int *>(smem + e_bar_offset<CAP>() + 8);
    auto *warp_bits = reinterpret_cast<int *>(smem + e_bar_offset<CAP>() + 24);
    const auto t = int(threadIdx.x);
    const auto lane = t & 31;
    const auto warp = t >> 5;
    const auto ux_n = (((width + 15) >> 4) + 31) >> 5;
    const auto uy_n = (height + 15) >> 4;
    const auto mx = (width + 15) >> 4;
    auto first = 0;
    auto end = 0;
    auto step = 1;
    if (LIST) {
        first = int(blockIdx.x);
        end = int(worklist[0]); // the main kernel's appends: ordered by the kernel boundary
        step = int(gridDim.x);
    } else {
        first = (int(blockIdx.z) * uy_n + int(blockIdx.y)) * ux_n + int(blockIdx.x);
        end = first + 1;
    }
    if (first >= end) {
        return;
    }
    if (0 == t) {
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    for (auto i = t; i < E_HUFF_WORDS; i += 128) {
        tables[i] = huff[i];
    }
    __syncthreads();
    // phases (HJPG_PHASE_STAMPS, capped kernel, thread 0): 0 issue, zero, predictors; 1 wait + barrier; 2 coding
    // (to the barrier after it: the slowest warp); 3 join; 4 warp 0's atomicOr writes (part of 2)
    phase_clock_t pc;
    long long put_cycles = 0;
    const auto stamps = HJPG_PHASE_STAMPS && 0 == t && CAP < E_WARP_WORDS && !LIST;
    if (stamps) {
        pc.start();
    }
    auto k = 0;
    for (auto e = first; e < end; e += step, ++k) {
        const auto unit = LIST ? int(worklist[1 + e]) : e;
        const auto ux = unit % ux_n;
        const auto uy = (unit / ux_n) % uy_n;
        const auto image = unit / (ux_n * uy_n);
        const auto valid = min(32, mx - (ux << 5)); // MCUs of this unit inside the image
        if (0 == t) {
            mbar_arrive_expect_tx(bar, E_Q_BYTES);
            bulk_copy(smem, Q + size_t(unit) * (BLOCKS * 64), E_Q_BYTES, bar);
        }
        for (auto i = t; i < E_WARPS * CAP; i += 128) {
            bufs[i] = 0;
        }
        if (0 == warp) {
            unit_predictors(rgb, pitch, width, height, image, ux, uy, mx, restart_rows, q0_luma, q0_chroma, lane,
                            pred_in);
        }
        if (stamps) {
            pc.mark(0);
        }
        mbar_wait(bar, k & 1);
        __syncthreads();
        if (stamps) {
            pc.mark(1);
        }

        // ------------------------------------------------------------ warp w: MCUs 8 w .. 8 w + 7
        const auto bits = code_warp<false, CAP>(qs, bufs + warp * CAP, tables, pred_in, warp, lane, valid,
                                                stamps || (HJPG_PHASE_STAMPS && 0 == warp) ? &put_cycles : nullptr);
        if (0 == lane) {
            warp_bits[warp] = bits;
        }
        __syncthreads();
        if (stamps) {
            pc.mark(2);
        }
        const auto overflow = 0 > (warp_bits[0] | warp_bits[1] | warp_bits[2] | warp_bits[3]);
        if (CAP < E_WARP_WORDS && overflow) {
            if (0 == t) {
                const auto i = atomicAdd(worklist, 1u);
                worklist[1 + i] = uint32_t(unit);
            }
        } else {
            const auto total = join_streams<CAP>(bufs, warp_bits, streams + size_t(unit) * (E_WARPS * E_WARP_WORDS),
                                                 t, 128);
            if (0 == t) {
                stream_bits[unit] = uint32_t(total);
            }
        }
        __syncthreads(); // Q, the buffers and the predictors are read before the next unit
        if (stamps) {
            pc.mark(3);
        }
    }
    if (stamps) {
        pc.acc[4] = put_cycles;
        pc.acc[7] = k;
        pc.flush(hjpg_entropy_phases);
    }
#endif
}

} // namespace

/// The main kernel: warp buffers of E_CAP words, one unit per CTA, the units that do not fit to the worklist
extern "C" __global__ void __launch_bounds__(128)
    hjpg_enc_entropy_kernel(const int16_t *__restrict__ Q, const uint8_t *__restrict__ rgb, int width, int height,
                            size_t pitch, int batch, int q0_luma, int q0_chroma, int restart_rows,
                            const uint32_t *__restrict__ huff, uint32_t *__restrict__ streams,
                            uint32_t *__restrict__ stream_bits, uint32_t *__restrict__ worklist)
{
    entropy_body<E_CAP, false>(Q, rgb, width, height, pitch, batch, q0_luma, q0_chroma, restart_rows, huff, streams,
                               stream_bits, worklist);
}

/// Full (worst-case) warp buffers, one unit per CTA: every unit (quality >= 98, or no worklist)
extern "C" __global__ void __launch_bounds__(128)
    hjpg_enc_entropy_full_kernel(const int16_t *__restrict__ Q, const uint8_t *__restrict__ rgb, int width,
                                 int height, size_t pitch, int batch, int q0_luma, int q0_chroma, int restart_rows,
                                 const uint32_t *__restrict__ huff, uint32_t *__restrict__ streams,
                                 uint32_t *__restrict__ stream_bits, uint32_t *__restrict__ worklist)
{
    entropy_body<E_WARP_WORDS, false>(Q, rgb, width, height, pitch, batch, q0_luma, q0_chroma, restart_rows, huff,
                                      streams, stream_bits, worklist);
}

/// The fallback: full warp buffers, the worklist's units
extern "C" __global__ void __launch_bounds__(128)
    hjpg_enc_entropy_list_kernel(const int16_t *__restrict__ Q, const uint8_t *__restrict__ rgb, int width,
                                 int height, size_t pitch, int batch, int q0_luma, int q0_chroma, int restart_rows,
                                 const uint32_t *__restrict__ huff, uint32_t *__restrict__ streams,
                                 uint32_t *__restrict__ stream_bits, uint32_t *__restrict__ worklist)
{
    entropy_body<E_WARP_WORDS, true>(Q, rgb, width, height, pitch, batch, q0_luma, q0_chroma, restart_rows, huff,
                                     streams, stream_bits, worklist);
}

/// Writes 1 when this device pass contains the real kernel (sm_90a), 0 otherwise
extern "C" __global__ void hjpg_enc_entropy_flag_kernel(int *out)
{
    *out = HJPG_DEVICE_CODE;
}

#ifndef HJPG_NVRTC

static_assert(E_WARP_WORDS == enc_entropy_t::WARP_WORDS, "warp buffer size differs from the header");
static_assert(E_HUFF_WORDS == HUFF_WORDS, "Huffman table layout differs from include/jpeg_tables.hpp");

bool enc_entropy_t::phase_cycles(unsigned long long out[8])
{
    CUDA_CHECK(cudaMemcpyFromSymbol(out, hjpg_entropy_phases, 8 * sizeof(unsigned long long)));
    const unsigned long long zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyToSymbol(hjpg_entropy_phases, zero, sizeof(zero)));
    return 0 != HJPG_PHASE_STAMPS;
}

int enc_entropy_t::ctas_per_sm(int path)
{
    const auto full = PATH_FULL == path;
    const auto kernel = full ? hjpg_enc_entropy_full_kernel : hjpg_enc_entropy_kernel;
    const auto bytes = full ? e_smem_bytes<E_WARP_WORDS>() : e_smem_bytes<E_CAP>();
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    auto n = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, 128, bytes));
    return n;
}

bool enc_entropy_t::available(std::string &why)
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
    hjpg_enc_entropy_flag_kernel<<<1, 1>>>(flag);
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

void enc_entropy_t::launch(const int16_t *Q, const uint8_t *rgb, int width, int height, size_t pitch, int batch,
                           int quality, bool restart_rows, const uint32_t *device_huff, uint32_t *streams,
                           uint32_t *bits, uint32_t *worklist, cudaStream_t stream, int path)
{
    if (0 >= width || 0 >= height || 0 >= batch) {
        HJPG_ERROR("width, height and batch must be positive");
    }
    if (size_t(3) * width > pitch || 0 != (reinterpret_cast<uintptr_t>(Q) & 15)) {
        HJPG_ERROR("the row pitch must be at least 3 width; Q 16 B aligned");
    }
    if (PATH_AUTO == path) {
        path = (FULL_QUALITY <= quality || nullptr == worklist) ? PATH_FULL : PATH_CAPPED;
    }
    if (PATH_CAPPED == path && nullptr == worklist) {
        HJPG_ERROR("the capped path needs a worklist");
    }
    const auto q0_luma = quant_table(LUMA_QUANT, quality)[0];
    const auto q0_chroma = quant_table(CHROMA_QUANT, quality)[0];
    const dim3 grid(enc_unit_t::units_x(width), enc_unit_t::units_y(height), batch);
    const auto r = restart_rows ? 1 : 0;
    constexpr auto full_bytes = e_smem_bytes<E_WARP_WORDS>();
    if (PATH_FULL == path) {
        CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_entropy_full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        full_bytes));
        hjpg_enc_entropy_full_kernel<<<grid, 128, full_bytes, stream>>>(Q, rgb, width, height, pitch, batch, q0_luma,
                                                                         q0_chroma, r, device_huff, streams, bits,
                                                                         worklist);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr auto bytes = e_smem_bytes<E_CAP>();
    CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_entropy_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_entropy_list_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    full_bytes));
    CUDA_CHECK(cudaMemsetAsync(worklist, 0, sizeof(uint32_t), stream));
    hjpg_enc_entropy_kernel<<<grid, 128, bytes, stream>>>(Q, rgb, width, height, pitch, batch, q0_luma, q0_chroma, r,
                                                          device_huff, streams, bits, worklist);
    launch_list(Q, rgb, width, height, pitch, batch, quality, restart_rows, device_huff, streams, bits, worklist, stream);
}

void enc_entropy_t::launch_list(const int16_t *Q, const uint8_t *rgb, int width, int height, size_t pitch, int batch,
                                int quality, bool restart_rows, const uint32_t *device_huff, uint32_t *streams,
                                uint32_t *bits, const uint32_t *worklist, cudaStream_t stream)
{
    constexpr auto full_bytes = e_smem_bytes<E_WARP_WORDS>();
    CUDA_CHECK(cudaFuncSetAttribute(hjpg_enc_entropy_list_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    full_bytes));
    auto device = 0;
    auto sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    hjpg_enc_entropy_list_kernel<<<sms * ctas_per_sm(PATH_FULL), 128, full_bytes, stream>>>(
        Q, rgb, width, height, pitch, batch, quant_table(LUMA_QUANT, quality)[0], quant_table(CHROMA_QUANT, quality)[0],
        restart_rows ? 1 : 0, device_huff, streams, bits, const_cast<uint32_t *>(worklist));
    CUDA_CHECK(cudaGetLastError());
}

void enc_entropy_t::run(const int16_t *Q, const uint8_t *rgb, int width, int height, size_t pitch, int batch,
                        int quality, bool restart_rows, uint32_t *streams, uint32_t *bits, cudaStream_t stream, int path,
                        uint32_t *fallback_units)
{
    static unsigned host_huff[HUFF_WORDS];
    huffman_layout(host_huff);
    uint32_t *device_huff = nullptr;
    uint32_t *worklist = nullptr;
    const auto units = size_t(batch) * enc_unit_t::units_x(width) * enc_unit_t::units_y(height);
    CUDA_CHECK(cudaMalloc(&device_huff, sizeof(host_huff)));
    CUDA_CHECK(cudaMalloc(&worklist, worklist_words(units) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyAsync(device_huff, host_huff, sizeof(host_huff), cudaMemcpyHostToDevice, stream));
    auto launched = cudaSuccess;
    try {
        launch(Q, rgb, width, height, pitch, batch, quality, restart_rows, device_huff, streams, bits, worklist, stream,
               path);
    } catch (...) {
        launched = cudaErrorLaunchFailure;
    }
    auto done = cudaStreamSynchronize(stream);
    if (cudaSuccess == launched && cudaSuccess == done && nullptr != fallback_units) {
        done = cudaMemcpy(fallback_units, worklist, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    }
    cudaFree(device_huff);
    cudaFree(worklist);
    CUDA_CHECK(launched);
    CUDA_CHECK(done);
}

#endif // HJPG_NVRTC

} // namespace HJPG
