/**
 * @file enc_fused.hpp
 * @brief Encoder step 5: steps 2 (transform) and 3 (entropy coding) in one persistent, warp-specialized kernel
 *        (src/enc_fused_wgmma.cu; py/jpeg_enc_fused.py DESIGN)
 *
 * G = min(SMs, units) CTAs of 544 threads (py/jpeg_enc_fused2.py), units b, b + G, ... per CTA: a TMA producer
 * thread, a transform warpgroup (edge fix-up, colour, 4:2:0, integer DCs, wgmma; the coefficients overwrite the A
 * tiles they came from) and three entropy warpgroups with step 3's 512-word warp buffers, joined by mbarriers (two
 * staging slots, four A / Q slots). The output is step 3's: a slot of enc_entropy_t::SLOT_WORDS words and a bit
 * length per unit, so step 4 (enc_assembly_t) is unchanged. The coefficients leave shared memory only for a unit whose
 * stream does not fit the warp buffers (q_over, the worklist and step 3's full-buffer kernel after the fused one).
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace HJPG {

struct enc_fused_t
{
    /// True when the current device has compute capability 9.0 and the build has sm_90a code
    static bool available(std::string &why);

    /// Resident CTAs per SM of the kernel (occupancy calculator: registers, shared memory, threads)
    static int ctas_per_sm();

    /// CTAs of a batch: min(SMs, units)
    static int grid_size(int width, int height, int batch);

    /// Steps 2 + 3 on the batch (synchronous); same arguments and output as enc_entropy_t::run, from the images.
    /// ctas > 0 forces the grid size (tests: several units per CTA)
    static void run(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality, bool restart_rows,
                    uint32_t *streams, uint32_t *bits, cudaStream_t stream, int ctas = 0,
                    uint32_t *fallback_units = nullptr);

    /// The same, enqueued only: device_b = transform_b_layout(quality), device_huff = huffman_layout(), in device
    /// memory; q_over: batch x units_y x units_x x 192 x 64 int16 (the coefficients of the units that do not fit the
    /// warp buffers), worklist: enc_entropy_t::worklist_words(units) words; fallback_units (run): their count
    static void launch(const uint8_t *rgb, int width, int height, size_t pitch, int batch, int quality,
                       bool restart_rows, const void *device_b, const uint32_t *device_huff, uint32_t *streams,
                       uint32_t *bits, int16_t *q_over, uint32_t *worklist, cudaStream_t stream, int ctas = 0);
};

} // namespace HJPG
