/**
 * @file enc_entropy.hpp
 * @brief Encoder step 3: warp entropy coding of the units (src/enc_entropy_wgmma.cu; py/jpeg_enc_entropy.py DESIGN)
 *
 * One CTA (one warpgroup, 128 threads) per unit, as step 2, so that the two stages can be fused later:
 *   load      the unit's 24 KB of coefficients (step 2's Q, tile order, zigzag, integer DCs) with one bulk copy
 *   halo      the DC predictors (Y11, Cb, Cr) of the unit's first MCU from the 16 x 16 pixels of the previous MCU in
 *             scan order (the left unit's last MCU, or with no restarts the last MCU of the MCU row above),
 *             edge-expanded, libjpeg's colour and h2v2, integer DCs: no CTA waits on another; 0 at the start of an
 *             image and of a restart segment
 *   warps     warp w codes MCUs 8 w .. 8 w + 7 (scan order Y00 Y01 Y10 Y11 Cb Cr), one block at a time; lane l owns
 *             zigzag positions 2 l, 2 l + 1: ballot of the nonzero ACs, runs from the mask, ZRL, EOB by the owner of
 *             the last nonzero AC, warp scan of the lane bit counts, atomicOr into the warp's buffer
 *   output    the four warp streams joined: the unit's bit stream (unpadded, unstuffed) in a fixed slot of
 *             SLOT_WORDS 32-bit words (stream bit i = bit 31 - (i & 31) of word i >> 5; the last word is zero after
 *             the end, the words after it are not written), and its bit length. Step 4 shifts, stuffs and joins them.
 * Huffman tables: the standard ones (Annex K.3; include/jpeg_tables.hpp), the same at every quality.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace HJPG {

struct enc_entropy_t
{
    static constexpr int WARPS = 4;
    static constexpr int MCUS_PER_WARP = 8;
    static constexpr int BLOCK_BOUND_BITS = 1660; ///< one block, standard tables: 22 (DC) + 63 x 26 (AC)
    static constexpr int WARP_WORDS = (6 * MCUS_PER_WARP * BLOCK_BOUND_BITS + 31) / 32; ///< 2490
    static constexpr int SLOT_WORDS = WARPS * WARP_WORDS; ///< output words per unit (39 KB)

    /// Paths (py/jpeg_enc_entropy_cap.py): AUTO = CAPPED below FULL_QUALITY, else FULL. CAPPED: warp buffers of 512
    /// words (6 CTAs per SM), the units that do not fit go to a worklist and a second kernel with full buffers;
    /// FULL: full buffers for every unit (3 CTAs per SM). The output is the same.
    static constexpr int PATH_AUTO = 0;
    static constexpr int PATH_CAPPED = 1;
    static constexpr int PATH_FULL = 2;
    static constexpr int FULL_QUALITY = 98;

    /// Words of the worklist of a batch of units (its count, then the units)
    static size_t worklist_words(size_t units) { return 1 + units; }

    /// True when the current device has compute capability 9.0 and the build has sm_90a code
    static bool available(std::string &why);

    /// Resident CTAs per SM of the kernel (occupancy calculator: registers, shared memory, threads)
    static int ctas_per_sm(int path = PATH_CAPPED);

    /// Builds with -DHJPG_PHASE_STAMPS=1: the capped kernel's cycles per phase summed over CTAs since the last call
    /// (issue + zero + predictors, wait, coding, join, warp 0's atomicOr writes; [7] = units), reset; false otherwise
    static bool phase_cycles(unsigned long long out[8]);

    /**
     * @brief Runs step 3 on every unit of every image (synchronous)
     * @param Q            step 2's coefficients (enc_unit_t::run), batch x units_y x units_x x 192 x 64 int16
     * @param rgb          the images step 2 read (for the halo predictors), same layout as enc_unit_t::run
     * @param restart_rows true: one restart segment per MCU row (the first unit of each row starts with predictors 0)
     * @param streams      batch x units_y x units_x x SLOT_WORDS words, unit (image, uy, ux) at
     *                     ((image units_y + uy) units_x + ux) SLOT_WORDS
     * @param bits         batch x units_y x units_x bit lengths
     */
    static void run(const int16_t *Q, const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality,
                    bool restart_rows, uint32_t *streams, uint32_t *bits, cudaStream_t stream, int path = PATH_AUTO,
                    uint32_t *fallback_units = nullptr);

    /// The same, enqueued only: device_huff = huffman_layout() in device memory (HUFF_WORDS words), worklist =
    /// worklist_words(units) words of device memory (nullptr: the FULL path); fallback_units (run): the units the
    /// CAPPED path sent to the second kernel
    static void launch(const int16_t *Q, const uint8_t *rgb, int width, int height, size_t pitch, int batch,
                       int quality, bool restart_rows, const uint32_t *device_huff, uint32_t *streams, uint32_t *bits,
                       uint32_t *worklist, cudaStream_t stream, int path = PATH_AUTO);

    /// Only the second kernel of the CAPPED path: the units on the worklist (its count first), from Q, full buffers
    /// (the fused kernel's overflow, enc_fused_t)
    static void launch_list(const int16_t *Q, const uint8_t *rgb, int width, int height, size_t pitch, int batch,
                            int quality, bool restart_rows, const uint32_t *device_huff, uint32_t *streams,
                            uint32_t *bits, const uint32_t *worklist, cudaStream_t stream);
};

} // namespace HJPG
