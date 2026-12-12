/**
 * @file enc_assembly.hpp
 * @brief Encoder step 4: the JFIF files from the unit streams (src/enc_assembly.cu; py/jpeg_enc_assembly.py DESIGN)
 *
 * Input: step 3's unit slots and bit lengths (enc_entropy_t::run). A segment is the whole image, or with restarts one
 * MCU row (restart interval = MCUs per row). Four launches (step 5 fuses them):
 *   scan_bits   one CTA per image: exclusive scan of the unit bit lengths; offset in the segment = P[u] - P[first]
 *   count       one CTA per unit: the raw bytes it owns (o <= 8 b < o + n; bits past its end from the next unit, or
 *               1s at the segment's end) and their 0xFF count
 *   scan_bytes  one CTA per image: the file offset of every unit (header + scan + 2 per RST before it), the size,
 *               the status; copies the header
 *   write       one CTA per unit: the stuffed bytes staged in shared memory (aligned as in the file), copied with
 *               16 B stores in the middle and byte stores at the ends; RSTn or EOI after the last unit of a segment
 * Overflow: a unit cannot overflow its slot (the slot is the worst case; checked, status 2). A file larger than the
 * capacity is not written: its size is stored and its status is 1, so the caller can enlarge the buffer and rerun
 * this step alone. max_bytes() is a capacity that never overflows.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace HJPG {

struct enc_assembly_t
{
    static constexpr int STATUS_OK = 0;
    static constexpr int STATUS_CAPACITY = 1; ///< the file did not fit: not written, sizes[image] is its size
    static constexpr int STATUS_SLOT = 2;     ///< a unit's bit length exceeds its slot (cannot happen; not written)

    /// SOI .. SOS of the batch's files (the same for every image)
    static std::vector<uint8_t> header(int width, int height, int quality, bool restart_rows);

    /// A capacity per file that can never overflow: every unit at its slot's worst case, every byte stuffed
    static size_t max_bytes(int width, int height, bool restart_rows);

    /**
     * @brief Runs step 4 on every image (synchronous)
     * @param streams, bits  step 3's output for the batch
     * @param out            batch x capacity bytes: file i at out + i capacity
     * @param sizes          batch file sizes (also of files that did not fit)
     * @param status         batch STATUS_* values
     */
    static void run(const uint32_t *streams, const uint32_t *bits, int width, int height, int batch, int quality,
                    bool restart_rows, uint8_t *out, size_t capacity, uint64_t *sizes, int *status,
                    cudaStream_t stream);

    /// Device scratch of a batch: units entries each
    struct scratch_t
    {
        unsigned long long *bit_off = nullptr;
        unsigned long long *file_off = nullptr;
        uint32_t *nbytes = nullptr;
    };

    /// The same, enqueued only: device_header = header() in device memory
    static void launch(const uint32_t *streams, const uint32_t *bits, int width, int height, int batch,
                       bool restart_rows, const uint8_t *device_header, int header_len, uint8_t *out, size_t capacity,
                       uint64_t *sizes, int *status, const scratch_t &scratch, cudaStream_t stream,
                       unsigned stages = 0xF);

    /// Resident CTAs per SM of the 4 kernels (scan_bits, count, scan_bytes, write); launch's stages bits in this
    /// order (timing one kernel alone needs the earlier ones' output from a full launch)
    static void ctas_per_sm(int out[4]);
};

} // namespace HJPG
