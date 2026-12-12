/**
 * @file enc_unit.hpp
 * @brief Encoder step 2: units of an image through TMA, edge expansion, colour conversion, 4:2:0 and the
 *        transform GEMM to quantized coefficients (src/enc_unit_wgmma.cu; py/jpeg_enc_dataflow.py DESIGN)
 *
 * One CTA (one warpgroup) per unit = 32 MCUs of one MCU row (16 x 512 pixels):
 *   load       TMA 3-dim tiled map over the batch, elements of 8 B: box 192 x 16 x 1 = 16 rows of 1536 B
 *   fix-up     partial units: libjpeg's edge expansion inside the staging buffer
 *   colour     libjpeg's integer RGB -> YCbCr and h2v2 downsampling, written as halves (value - 128) into the
 *              three A tiles: Y of MCUs 0..15, Y of MCUs 16..31 (row 32 by + 2 (MCU % 16) + bx), Cb + Cr
 *   transform  per tile eight wgmma m64n64k16 with B = B_hi + B_lo (include/jpeg_tables.hpp), luma B for
 *              tiles 0, 1, chroma B for tile 2; round half away from zero
 * The output is the step's test data: the quantized coefficients of every block of every unit, in tile order
 * (192 rows of 64, zigzag order), and on request the A tiles as bytes (the shared memory layout).
 *
 * Input: interleaved RGB, 8 bit, row pitch a multiple of 16 B, base 16 B aligned, images back to back
 * (image i at rgb + i pitch height).
 */

#pragma once

#include <cuda.h> // CUtensorMap
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace HJPG {

struct enc_unit_t
{
    static constexpr int UNIT_W = 512;     ///< pixels of a unit (32 MCUs)
    static constexpr int UNIT_H = 16;      ///< one MCU row
    static constexpr int BLOCKS = 192;     ///< blocks of a unit, tile order: 3 tiles of 64 rows
    static constexpr int A_BYTES = 24576;  ///< the three A tiles of a unit (debug dump)

    /// Units per MCU row and MCU rows of an image
    static int units_x(int width) { return ((width + 15) / 16 + 31) / 32; }
    static int units_y(int height) { return (height + 15) / 16; }

    /// True when the current device has compute capability 9.0 and the build has sm_90a code
    static bool available(std::string &why);

    /// Resident CTAs per SM of the kernel (occupancy calculator: registers, shared memory, threads): the persistent
    /// one, or the one CTA per unit kernel
    static int ctas_per_sm(bool persistent = true);

    /// Builds with -DHJPG_PHASE_STAMPS=1: the persistent kernel's cycles per phase summed over CTAs since the last
    /// call (wait full, wait store read, colour, DCs, GEMM, Q out; [7] = units), reset; false in other builds
    static bool phase_cycles(unsigned long long out[8]);

    /**
     * @brief Runs step 2 on every unit of every image (synchronous)
     * @param Q      batch x units_y x units_x x 192 x 64 coefficients (int16), unit (image, uy, ux) at
     *               ((image units_y + uy) units_x + ux) 192 64
     * @param a_dump nullptr, or batch x units_y x units_x x A_BYTES bytes: the A tiles of every unit (only the one
     *               CTA per unit kernel writes them: a_dump forces it)
     * @param persistent the persistent, pipelined kernel (py/jpeg_enc_unit_persist.py), else one CTA per unit; the
     *               same Q
     * Throws error_t on a misaligned or too small pitch, or a bad size.
     */
    static void run(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality, int16_t *Q,
                    uint8_t *a_dump, cudaStream_t stream, bool persistent = true);

    /// The same, enqueued only: device_b = transform_b_layout(quality) in device memory (B_LAYOUT_BYTES)
    static void launch(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality,
                       const void *device_b, int16_t *Q, uint8_t *a_dump, cudaStream_t stream,
                       bool persistent = true);

    /// The TMA map of the images: 8 B elements, box of one unit (16 rows x 1536 B), zeros outside
    static CUtensorMap rgb_tensor_map(const uint8_t *rgb, int width, int height, size_t pitch, int batch);
};

} // namespace HJPG
