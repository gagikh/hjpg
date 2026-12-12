/**
 * @file enc_assembly.cu
 * @brief Encoder step 4: the JFIF files from the unit streams (include/enc_assembly.hpp; py/jpeg_enc_assembly.py
 *        DESIGN). Plain CUDA (no tensor cores, no TMA): any architecture.
 */

#include <common.hpp>
#include <enc_assembly.hpp>
#include <enc_entropy.hpp>
#include <enc_unit.hpp>
#include <jpeg_tables.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace HJPG {

namespace {

constexpr int SCAN_THREADS = 512;
constexpr int UNIT_THREADS = 128;
constexpr int SLOT_WORDS = enc_entropy_t::SLOT_WORDS;
/// staging of the write kernel: the stuffed bytes of the largest unit (raw <= 4 SLOT_WORDS + 1, doubled), plus the
/// 15 B of alignment in front
constexpr int STAGE_BYTES = 2 * (4 * SLOT_WORDS + 1) + 16;

/// Geometry of a batch, shared by the kernels
struct geometry_t
{
    int ux_n;          ///< units per unit row
    int units;         ///< units per image
    int restart_rows;  ///< 1: one segment per unit row
    int segments;      ///< segments per image
};

/// Bits pos .. pos + 31 of a stream of n bits in its slot (zeros before 0 and from n on; the slot's words after
/// ceil(n / 32) are not read)
__device__ __forceinline__ uint32_t read_bits32(const uint32_t *words, uint32_t n, long long pos)
{
    const auto nw = (long long)((n + 31) >> 5);
    if (-32 >= pos || (nw << 5) <= pos) {
        return 0;
    }
    if (0 > pos) {
        return words[0] >> int(-pos);
    }
    const auto idx = pos >> 5;
    const auto sh = int(pos & 31);
    const auto w0 = words[idx];
    const auto w1 = (sh && nw > idx + 1) ? words[idx + 1] : 0u;
    return sh ? (w0 << sh) | (w1 >> (32 - sh)) : w0;
}

/// What a unit kernel knows about its unit
struct unit_view_t
{
    const uint32_t *self;
    const uint32_t *next; ///< nullptr for the last unit of a segment
    uint32_t n;
    uint32_t n_next;
    unsigned long long o; ///< bit offset in the segment
    unsigned long long b0; ///< first owned byte of the segment
    int count;            ///< owned bytes
    bool last;

    __device__ unit_view_t(const uint32_t *streams, const uint32_t *bits, const unsigned long long *bit_off,
                           const geometry_t &g, size_t unit, int u)
    {
        self = streams + unit * SLOT_WORDS;
        n = bits[unit];
        o = bit_off[unit];
        last = g.restart_rows ? (g.ux_n - 1 == u % g.ux_n) : (g.units - 1 == u);
        next = last ? nullptr : self + SLOT_WORDS;
        n_next = last ? 0 : bits[unit + 1];
        b0 = (o + 7) >> 3;
        count = int(((o + n + 7) >> 3) - b0);
    }

    /// Raw word k: segment bytes b0 + 4 k .. + 3, MSB first
    __device__ uint32_t word(int k) const
    {
        const auto pos = (long long)(b0 << 3) - (long long)o + 32ll * k;
        auto w = read_bits32(self, n, pos);
        if (last) {
            const auto tail = pos + 32 - (long long)n; // bits of this word past the segment's end: padding 1s
            if (0 < tail) {
                w |= 32 <= tail ? 0xFFFFFFFFu : (1u << tail) - 1;
            }
        } else {
            w |= read_bits32(next, n_next, pos - (long long)n);
        }
        return w;
    }
};

/// Owned bytes of word k that are 0xFF
__device__ __forceinline__ int ff_in_word(uint32_t w, int valid)
{
    auto c = 0;
#pragma unroll
    for (auto j = 0; j < 4; ++j) {
        c += (j < valid && 0xFFu == ((w >> (24 - 8 * j)) & 0xFFu)) ? 1 : 0;
    }
    return c;
}

/// Exclusive scan of the unit values over an image (in chunks of the block), into P (unsigned long long)
template <typename Load>
__device__ unsigned long long block_exclusive_scan(int units, unsigned long long *P, Load load)
{
    using scan_t = cub::BlockScan<unsigned long long, SCAN_THREADS>;
    __shared__ typename scan_t::TempStorage temp;
    __shared__ unsigned long long carry;
    if (0 == threadIdx.x) {
        carry = 0;
    }
    __syncthreads();
    for (auto base = 0; base < units; base += SCAN_THREADS) {
        const auto u = base + int(threadIdx.x);
        const auto v = u < units ? load(u) : 0ull;
        unsigned long long excl = 0;
        unsigned long long total = 0;
        scan_t(temp).ExclusiveSum(v, excl, total);
        if (u < units) {
            P[u] = carry + excl;
        }
        __syncthreads();
        if (0 == threadIdx.x) {
            carry += total;
        }
        __syncthreads();
    }
    return carry;
}

__global__ void __launch_bounds__(SCAN_THREADS) scan_bits_kernel(const uint32_t *bits, geometry_t g,
                                                                  unsigned long long *bit_off, int *status)
{
    const auto image = int(blockIdx.x);
    const auto *b = bits + size_t(image) * g.units;
    auto *P = bit_off + size_t(image) * g.units;
    __shared__ int slot_overflow;
    if (0 == threadIdx.x) {
        slot_overflow = 0;
    }
    __syncthreads();
    block_exclusive_scan(g.units, P, [&](int u) {
        const auto n = b[u];
        if (uint32_t(32 * SLOT_WORDS) < n) {
            slot_overflow = 1;
        }
        return (unsigned long long)n;
    });
    // offsets inside the segment, chunks from the last one back: a segment's first unit is in this chunk or an
    // earlier one, so its P is still unchanged when it is read
    for (auto base = (g.units - 1) / SCAN_THREADS * SCAN_THREADS; base >= 0; base -= SCAN_THREADS) {
        const auto u = base + int(threadIdx.x);
        unsigned long long v = 0;
        if (u < g.units) {
            const auto first = g.restart_rows ? u - u % g.ux_n : 0;
            v = P[u] - P[first];
        }
        __syncthreads();
        if (u < g.units) {
            P[u] = v;
        }
        __syncthreads();
    }
    if (0 == threadIdx.x) {
        status[image] = slot_overflow ? enc_assembly_t::STATUS_SLOT : enc_assembly_t::STATUS_OK;
    }
}

__global__ void __launch_bounds__(UNIT_THREADS) count_kernel(const uint32_t *streams, const uint32_t *bits,
                                                              const unsigned long long *bit_off, geometry_t g,
                                                              uint32_t *nbytes, const int *status)
{
    const auto u = int(blockIdx.x);
    const auto image = int(blockIdx.y);
    if (enc_assembly_t::STATUS_OK != status[image]) {
        return;
    }
    const auto unit = size_t(image) * g.units + u;
    const unit_view_t v(streams, bits, bit_off, g, unit, u);
    auto ff = 0;
    for (auto k = int(threadIdx.x); 4 * k < v.count; k += UNIT_THREADS) {
        ff += ff_in_word(v.word(k), v.count - 4 * k);
    }
    using reduce_t = cub::BlockReduce<int, UNIT_THREADS>;
    __shared__ typename reduce_t::TempStorage temp;
    const auto total = reduce_t(temp).Sum(ff);
    if (0 == threadIdx.x) {
        nbytes[unit] = uint32_t(v.count + total);
    }
}

__global__ void __launch_bounds__(SCAN_THREADS) scan_bytes_kernel(const uint32_t *nbytes, geometry_t g,
                                                                   unsigned long long *file_off, const uint8_t *header,
                                                                   int header_len, uint8_t *out, size_t capacity,
                                                                   uint64_t *sizes, int *status)
{
    const auto image = int(blockIdx.x);
    if (enc_assembly_t::STATUS_OK != status[image]) {
        if (0 == threadIdx.x) {
            sizes[image] = 0;
        }
        return;
    }
    const auto *nb = nbytes + size_t(image) * g.units;
    auto *F = file_off + size_t(image) * g.units;
    const auto total = block_exclusive_scan(g.units, F, [&](int u) { return (unsigned long long)nb[u]; });
    const auto size = (unsigned long long)header_len + total + 2ull * (g.segments - 1) + 2;
    for (auto u = int(threadIdx.x); u < g.units; u += SCAN_THREADS) {
        const auto seg = g.restart_rows ? u / g.ux_n : 0;
        F[u] += (unsigned long long)header_len + 2ull * seg;
    }
    if (0 == threadIdx.x) {
        sizes[image] = size;
        if (capacity < size) {
            status[image] = enc_assembly_t::STATUS_CAPACITY;
        }
    }
    if (capacity >= size) {
        auto *dst = out + size_t(image) * capacity;
        for (auto i = int(threadIdx.x); i < header_len; i += SCAN_THREADS) {
            dst[i] = header[i];
        }
    }
}

__global__ void __launch_bounds__(UNIT_THREADS) write_kernel(const uint32_t *streams, const uint32_t *bits,
                                                              const unsigned long long *bit_off,
                                                              const unsigned long long *file_off, geometry_t g,
                                                              uint8_t *out, size_t capacity, const int *status)
{
    extern __shared__ uint8_t stage_raw[];
    const auto u = int(blockIdx.x);
    const auto image = int(blockIdx.y);
    if (enc_assembly_t::STATUS_OK != status[image]) {
        return;
    }
    const auto unit = size_t(image) * g.units + u;
    const unit_view_t v(streams, bits, bit_off, g, unit, u);
    auto *file = out + size_t(image) * capacity;
    const auto a0 = file_off[unit];        // first byte of the unit in the file
    auto *stage = stage_raw + (a0 & 15);   // stage[i] is file byte a0 + i: the same alignment mod 16

    using scan_t = cub::BlockScan<int, UNIT_THREADS>;
    __shared__ typename scan_t::TempStorage temp;
    auto carry = 0; // stuffed bytes of the earlier rounds (every thread keeps the same value)
    const auto words = (v.count + 3) >> 2;
    for (auto base = 0; base < words; base += UNIT_THREADS) {
        const auto k = base + int(threadIdx.x);
        const auto valid = k < words ? min(4, v.count - 4 * k) : 0;
        const auto w = k < words ? v.word(k) : 0u;
        const auto ff = ff_in_word(w, valid);
        auto excl = 0;
        auto round_ff = 0;
        scan_t(temp).ExclusiveSum(ff, excl, round_ff);
        auto p = 4 * k + carry + excl;
        for (auto j = 0; j < valid; ++j) {
            const auto byte = uint8_t((w >> (24 - 8 * j)) & 0xFFu);
            stage[p++] = byte;
            if (0xFF == byte) {
                stage[p++] = 0x00;
            }
        }
        carry += round_ff;
        __syncthreads(); // temp is reused
    }
    const auto len = (unsigned long long)(v.count + carry);
    // copy: byte stores up to the first 16 B boundary, 16 B stores, byte stores after the last boundary
    const auto a1 = a0 + len;
    auto m0 = (a0 + 15) & ~15ull;
    auto m1 = a1 & ~15ull;
    if (m0 > m1) {
        m0 = m1 = a1;
    }
    for (auto i = a0 + threadIdx.x; i < m0; i += UNIT_THREADS) {
        file[i] = stage[i - a0];
    }
    for (auto i = m0 + 16ull * threadIdx.x; i < m1; i += 16ull * UNIT_THREADS) {
        *reinterpret_cast<uint4 *>(file + i) = *reinterpret_cast<const uint4 *>(stage + (i - a0));
    }
    for (auto i = m1 + threadIdx.x; i < a1; i += UNIT_THREADS) {
        file[i] = stage[i - a0];
    }
    if (v.last && 0 == threadIdx.x) {
        const auto seg = g.restart_rows ? u / g.ux_n : 0;
        file[a1] = 0xFF;
        file[a1 + 1] = uint8_t(g.segments - 1 == seg ? 0xD9 : 0xD0 + (seg & 7));
    }
}

} // namespace

void enc_assembly_t::ctas_per_sm(int out[4])
{
    CUDA_CHECK(cudaFuncSetAttribute(write_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE_BYTES));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(out + 0, scan_bits_kernel, SCAN_THREADS, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(out + 1, count_kernel, UNIT_THREADS, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(out + 2, scan_bytes_kernel, SCAN_THREADS, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(out + 3, write_kernel, UNIT_THREADS, STAGE_BYTES));
}

std::vector<uint8_t> enc_assembly_t::header(int width, int height, int quality, bool restart_rows)
{
    return jfif_header(width, height, quality, restart_rows ? (width + 15) / 16 : 0);
}

size_t enc_assembly_t::max_bytes(int width, int height, bool restart_rows)
{
    const auto ux_n = enc_unit_t::units_x(width);
    const auto uy_n = enc_unit_t::units_y(height);
    const auto worst = size_t(enc_entropy_t::BLOCK_BOUND_BITS) * 6 * std::min(32, (width + 15) / 16);
    return header(width, height, 75, restart_rows).size() + size_t(ux_n) * uy_n * 2 * ((worst + 7) / 8 + 1) +
           2 * size_t(uy_n) + 2;
}

void enc_assembly_t::launch(const uint32_t *streams, const uint32_t *bits, int width, int height, int batch,
                            bool restart_rows, const uint8_t *device_header, int header_len, uint8_t *out,
                            size_t capacity, uint64_t *sizes, int *status, const scratch_t &scratch,
                            cudaStream_t stream, unsigned stages)
{
    if (0 >= width || 0 >= height || 0 >= batch || 65535 < width || 65535 < height) {
        HJPG_ERROR("width and height must be 1..65535, batch positive");
    }
    geometry_t g;
    g.ux_n = enc_unit_t::units_x(width);
    g.units = g.ux_n * enc_unit_t::units_y(height);
    g.restart_rows = restart_rows ? 1 : 0;
    g.segments = restart_rows ? enc_unit_t::units_y(height) : 1;
    CUDA_CHECK(cudaFuncSetAttribute(write_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE_BYTES));
    const dim3 unit_grid(g.units, batch);
    if (stages & 1) {
        scan_bits_kernel<<<batch, SCAN_THREADS, 0, stream>>>(bits, g, scratch.bit_off, status);
    }
    if (stages & 2) {
        count_kernel<<<unit_grid, UNIT_THREADS, 0, stream>>>(streams, bits, scratch.bit_off, g, scratch.nbytes,
                                                             status);
    }
    if (stages & 4) {
        scan_bytes_kernel<<<batch, SCAN_THREADS, 0, stream>>>(scratch.nbytes, g, scratch.file_off, device_header,
                                                               header_len, out, capacity, sizes, status);
    }
    if (stages & 8) {
        write_kernel<<<unit_grid, UNIT_THREADS, STAGE_BYTES, stream>>>(streams, bits, scratch.bit_off,
                                                                        scratch.file_off, g, out, capacity, status);
    }
    CUDA_CHECK(cudaGetLastError());
}

void enc_assembly_t::run(const uint32_t *streams, const uint32_t *bits, int width, int height, int batch, int quality,
                         bool restart_rows, uint8_t *out, size_t capacity, uint64_t *sizes, int *status,
                         cudaStream_t stream)
{
    const auto h = header(width, height, quality, restart_rows);
    const auto units = size_t(batch) * enc_unit_t::units_x(width) * enc_unit_t::units_y(height);
    uint8_t *device_header = nullptr;
    scratch_t scratch;
    CUDA_CHECK(cudaMalloc(&device_header, h.size()));
    CUDA_CHECK(cudaMalloc(&scratch.bit_off, units * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&scratch.file_off, units * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&scratch.nbytes, units * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyAsync(device_header, h.data(), h.size(), cudaMemcpyHostToDevice, stream));
    auto launched = cudaSuccess;
    try {
        launch(streams, bits, width, height, batch, restart_rows, device_header, int(h.size()), out, capacity, sizes,
               status, scratch, stream);
    } catch (...) {
        launched = cudaErrorLaunchFailure;
    }
    const auto done = cudaStreamSynchronize(stream);
    cudaFree(device_header);
    cudaFree(scratch.bit_off);
    cudaFree(scratch.file_off);
    cudaFree(scratch.nbytes);
    CUDA_CHECK(launched);
    CUDA_CHECK(done);
}

} // namespace HJPG
