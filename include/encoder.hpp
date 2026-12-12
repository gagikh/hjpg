/**
 * @file encoder.hpp
 * @brief The batched JPEG encoder end to end: RGB images on the device in, JFIF files on the device out
 *
 *     HJPG::encoder_t enc(width, height, pitch, batch, quality, restart_rows);   // allocates everything once
 *     enc.encode(rgb, out, capacity, sizes, status, stream);                    // enqueues, no synchronization
 *
 * fused = false (the default, the faster on the H100): steps 2, 3 and 4 as separate kernels (enc_unit_t,
 * enc_entropy_t, enc_assembly_t), with the coefficients in global memory; fused = true: the persistent kernel of
 * step 5 (enc_fused_t), then step 4's assembly. Both write the same bytes. Files: baseline, 4:2:0, standard Huffman tables, quality-scaled Annex K quantization,
 * optionally one restart segment per MCU row.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace HJPG {

class encoder_t
{
public:
    encoder_t(int width, int height, size_t pitch, int batch, int quality, bool restart_rows, bool fused = false);
    ~encoder_t();
    encoder_t(const encoder_t &) = delete;
    encoder_t &operator=(const encoder_t &) = delete;

    /// A capacity per file that can never overflow (enc_assembly_t::max_bytes)
    size_t max_bytes() const;

    /**
     * @brief Enqueues the encode of the batch: image i at rgb + i pitch height; file i at out + i capacity, its size
     *        in sizes[i] and enc_assembly_t::STATUS_* in status[i] (device memory)
     */
    void encode(const uint8_t *rgb, uint8_t *out, size_t capacity, uint64_t *sizes, int *status,
                cudaStream_t stream) const;

private:
    int m_width, m_height, m_batch, m_quality;
    size_t m_pitch;
    bool m_restart_rows, m_fused;
    int m_header_len = 0;
    void *m_b = nullptr;              ///< the B operands (step 2 / fused)
    uint32_t *m_huff = nullptr;       ///< the Huffman tables
    uint8_t *m_header = nullptr;      ///< the JFIF header
    int16_t *m_q = nullptr;           ///< coefficients (unfused; fused: the overflowing units')
    uint32_t *m_streams = nullptr;    ///< unit slots
    uint32_t *m_bits = nullptr;       ///< unit bit lengths
    uint32_t *m_worklist = nullptr;   ///< step 3's / the fused kernel's overflow worklist
    unsigned long long *m_bit_off = nullptr;
    unsigned long long *m_file_off = nullptr;
    uint32_t *m_nbytes = nullptr;
};

} // namespace HJPG
