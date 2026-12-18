/**
 * @file dec_transform.hpp
 * @brief Decoder step D3: dequantization + IDCT on wgmma, then upsampling and colour, for a batch decoded by D2
 *        (src/dec_transform_wgmma.cu; py/jpeg_dec_transform.py; docs/decoder_plan.md)
 *
 *   transform  one CTA (one warpgroup) per tile of 64 blocks of one component: the blocks gathered from D2's decode
 *              order, int16 -> fp16 (exact) into shared memory, X = Q . (B'_hi + B'_lo) (B' = the IDCT matrix with
 *              the quantization steps folded into its zigzag rows), 8 wgmma m64n64k16, samples = floor(X + 128.5)
 *              clamped, stored into the component's 8-bit plane (padded to whole blocks)
 *   colour     per output pixel: libjpeg's fancy upsampling (h2v1, h2v2; replication for other factors), its
 *              integer YCbCr -> RGB; gray: R = G = B = Y. Interleaved RGB, rgb_pitch(width) bytes per row.
 * Needs sm_90a (probe_transform_t::available).
 */

#pragma once

#include <dec_entropy.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace HJPG {

/// 64 blocks of one component
struct dec_tile_t
{
    unsigned long long scan_block_base; ///< the scan's first block in D2's output
    unsigned long long plane;           ///< the component's plane in the plane buffer
    uint32_t g0;        ///< first block of the tile, raster order over the component's block grid in the scan
    uint32_t count;     ///< blocks in the tile (<= 64)
    uint32_t grid_w;    ///< the component's blocks per row in the scan (interleaved: MCUs x h)
    uint32_t mcus_x;    ///< MCUs per row of the scan
    uint32_t pitch;     ///< plane bytes per row
    uint16_t table;     ///< B' pair
    uint8_t h, v;       ///< sampling factors (interleaved; 1, 1 for a non-interleaved scan)
    uint8_t nbl, first; ///< blocks per MCU, the component's first block in the MCU
    uint8_t pad[2];
};

/// One file's planes and output
struct dec_image_t
{
    unsigned long long plane[3]; ///< plane of each component
    unsigned long long out;      ///< first byte of its RGB image in the output buffer
    uint32_t pitch[3];           ///< plane pitches
    uint32_t cw[3], ch[3];       ///< the components' own sizes in samples
    uint32_t fh[3], fv[3];       ///< upsampling factors (hmax / h, vmax / v)
    uint32_t width, height, out_pitch, ncomp;
};

struct dec_transform_t
{
    /// Row pitch of a decoded RGB image: 3 width rounded up to 16 B
    static size_t rgb_pitch(int width) { return (size_t(3) * width + 15) & ~size_t(15); }

    /// Device memory of D3: allocated for the largest plan prepared so far and reused (prepare)
    struct device_t
    {
        device_t() = default;
        explicit device_t(const dec_plan_t &plan); ///< prepare(plan, nullptr), synchronized
        ~device_t();
        device_t(const device_t &) = delete;
        device_t &operator=(const device_t &) = delete;

        /**
         * @brief Builds the tiles, images and B' operands of @p plan on the host (B' once per distinct quantization
         *        table, cached across calls), makes the buffers large enough and enqueues the uploads
         */
        void prepare(const dec_plan_t &plan, cudaStream_t stream);

        void *bprime = nullptr;       ///< B'_hi, B'_lo per table: 2 x 8 KB in the swizzled operand layout
        dec_tile_t *tiles = nullptr;
        dec_image_t *images = nullptr;
        uint8_t *planes = nullptr;
        uint8_t *rgb = nullptr;       ///< the decoded images
        size_t tiles_n = 0, images_n = 0, plane_bytes = 0, rgb_bytes = 0;
        uint32_t max_pixels = 0, max_height = 0;
        std::vector<unsigned long long> out_offset; ///< per file: its image in rgb
        std::vector<dec_image_t> host_images;       ///< per file: planes and output (host copy)
        /// allocated capacities in bytes, and the host staging the asynchronous uploads read
        size_t cap_bprime = 0, cap_tiles = 0, cap_images = 0, cap_planes = 0, cap_rgb = 0;
        std::vector<uint8_t> host_bprime;
        std::vector<dec_tile_t> host_tiles;
        std::map<std::array<int, 64>, std::vector<uint8_t>> bprime_cache; ///< natural-order steps -> B' pair
    };

    /// Enqueues D3 on the coefficients of dec_entropy_t::run; @p colour false: the transform only (planes, no RGB)
    static void launch(const int16_t *coef, device_t &dev, cudaStream_t stream, bool colour = true);

    /// Enqueues the colour kernel alone (upsampling + colour of the planes D3's transform wrote)
    static void launch_colour(device_t &dev, cudaStream_t stream);
};

} // namespace HJPG
