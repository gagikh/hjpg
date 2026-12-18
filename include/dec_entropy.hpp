/**
 * @file dec_entropy.hpp
 * @brief Decoder step D2: parallel Huffman decoding of a batch of baseline JPEG files on the GPU by
 *        self-synchronization (src/dec_entropy.cu; py/jpeg_dec_entropy.py DESIGN; docs/decoder_plan.md)
 *
 * Host (dec_plan_t::build / parse, src/dec_plan.cpp, one file per host thread): parses every file (any tables,
 * 1 or 3 components, any sampling factors, restart markers, interleaved or non-interleaved scans; progressive and
 * arithmetic coding are refused), finds the restart segments and cuts every segment into subsequences of S bits
 * (counted on the stuffed length, an upper bound).
 *
 * Device (dec_entropy_t::launch), every kernel plain CUDA:
 *   unstuff   one CTA per segment: 0xFF 0x00 -> 0xFF, written at the segment's own offset of a second buffer
 *             (the unstuffed segment is never longer); the segment's bit length
 *   pass 1    one thread per subsequence: decodes from its first bit in the guessed state (block 0 of the MCU,
 *             DC next; the first subsequence of a segment starts in the true state) and records CHECKPOINTS states:
 *             at the first symbol start at or after every S / CHECKPOINTS bits, with the blocks begun (DC symbols)
 *             and the DC differences summed per component since its entry. The last checkpoint is its exit.
 *   sync      repeated until nothing changes (the host reads a counter): a subsequence whose entry (its
 *             predecessor's exit) differs from the entry it was decoded from decodes again from the new entry,
 *             and stops at the first checkpoint where it meets its earlier decode in position and state (from there
 *             the earlier decode is right: counts are shifted); if it meets none, its exit changes
 *   scan      one CTA per segment: exclusive scans of the blocks begun and the DC sums: the first block of every
 *             subsequence and the DC predictors at its entry; status if the segment has too few blocks
 *   output    one thread per subsequence: decodes once more from its true entry and writes the coefficients
 * Output: per segment its blocks in decode order (MCU by MCU, the MCU's blocks as in the scan), 64 int16 each, zigzag
 * order, DC absolute, not dequantized, at block_base of the segment.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace HJPG {

/// One Huffman table as the device decodes it (canonical code, Annex C / F.2.2.3)
struct dec_huffman_t
{
    static constexpr int LUT_BITS = 9;
    uint16_t lut[1 << LUT_BITS]; ///< by the next 9 bits: length << 8 | symbol; 0: longer code (or none)
    int32_t maxcode[18];         ///< by length 1..16: largest code of that length, -1 none
    int32_t valoff[18];          ///< by length: index of the symbol of code c in vals = c + valoff
    uint8_t vals[256];
};

/// A restart segment (or a whole scan) as the device sees it
struct dec_segment_t
{
    static constexpr int MAX_BLOCKS = 10; ///< blocks per MCU (baseline limit)
    unsigned long long begin;      ///< first entropy byte in the batch's file buffer
    unsigned long long block_base; ///< index of its first block in the coefficient output
    uint32_t stuffed_bytes;
    uint32_t blocks;   ///< blocks of the segment (MCUs x blocks per MCU)
    uint32_t sub_base; ///< its first subsequence
    uint32_t subs;     ///< subsequences (of the stuffed length)
    uint16_t dc[MAX_BLOCKS], ac[MAX_BLOCKS]; ///< tables (into the batch's table array) per block of the MCU
    uint8_t comp[MAX_BLOCKS];                ///< component (0..2) per block of the MCU
    uint8_t nbl;                             ///< blocks per MCU
    uint8_t pad;
};

/// The entropy data of a file's only scan whose segments the GPU finds (dec_plan_t::parse with gpu_segments): its
/// segments' begin, stuffed length and subsequences are filled in on the device (dec_entropy_t::run)
struct dec_region_t
{
    unsigned long long begin; ///< first entropy byte in the batch's file buffer
    unsigned long long end;   ///< the file's end: the data end at the first marker before it that is not RSTn
    uint32_t first_segment;   ///< its first segment
    uint32_t segments;        ///< segments: 1, or ceil(MCUs / restart interval)
};

/// A component of a frame
struct dec_component_t
{
    int id = 0, h = 1, v = 1, tq = 0;
    int blocks_x = 0, blocks_y = 0; ///< padded to whole MCUs (the interleaved grid)
    int width = 0, height = 0;      ///< the component's own size in samples
};

/// One scan of a file
struct dec_scan_t
{
    std::vector<int> comps;  ///< component indices (into dec_file_t::comps), in scan order
    int mcus_x = 0, mcus_y = 0; ///< MCU grid (non-interleaved: the component's own blocks)
    int nbl = 0;             ///< blocks per MCU
    int restart_interval = 0;
    unsigned long long block_base = 0; ///< first block of the scan in the coefficient output
    int first_segment = 0, segments = 0;
};

/// One file of the batch
struct dec_file_t
{
    int width = 0, height = 0, hmax = 1, vmax = 1;
    std::vector<dec_component_t> comps;
    std::array<std::array<int, 64>, 4> qt{}; ///< quantization tables, natural (row-major) order
    std::vector<dec_scan_t> scans;
    size_t offset = 0, bytes = 0; ///< in the batch's file buffer
};

/// The host side of a batch: parsed files and the device descriptors (src/dec_plan.cpp)
struct dec_plan_t
{
    int subseq_bits = 8192;
    std::vector<uint8_t> data; ///< build(): the batch's file buffer; empty after parse() (the caller's buffer)
    size_t data_bytes = 0;     ///< size of the file buffer: each file at a 16 B aligned offset, 16 B of zeros at the end
    std::vector<dec_file_t> files;
    std::vector<dec_segment_t> segments;
    std::vector<dec_huffman_t> tables;
    std::vector<dec_region_t> regions; ///< parse with gpu_segments: the scans whose segments the GPU finds
    unsigned long long blocks = 0; ///< coefficient blocks of the batch
    uint32_t subs = 0;             ///< subsequences of the batch (with regions: an upper bound, the GPU counts them)

    /// Parses the files into a plan with its own file buffer (data); throws error_t (with the file's index) on a
    /// file it does not decode
    static dec_plan_t build(const std::vector<std::vector<uint8_t>> &files, int subseq_bits = 0); ///< 0: automatic

    /**
     * @brief Parses n files given by pointer and length, one file per task on up to @p threads host threads (0: the
     *        CPUs this process may run on); every task also copies its file into @p dst (buffer_bytes(lengths, n)
     *        bytes, e.g. pinned memory; nullptr: no copy) at the plan's offset, the padding zeroed. The plan is the
     *        same for any number of threads. @p subseq_bits 0: automatic. @p gpu_segments: a file's only scan
     *        (all components, baseline) is not read on the host: its segments get a region and the GPU finds their
     *        bounds (restart markers, the end); files with several scans are scanned on the host as without it.
     */
    static dec_plan_t parse(const uint8_t *const *files, const size_t *lengths, size_t n, int subseq_bits,
                            uint8_t *dst, int threads = 0, bool gpu_segments = false);

    /// Size of the batch's file buffer for files of these lengths (data_bytes of their plan)
    static size_t buffer_bytes(const size_t *lengths, size_t n);

    /// The host threads parse() uses by default: the CPUs this process may run on (its affinity mask)
    static int host_threads();
};

/// What the sync passes did
struct dec_stats_t
{
    int passes = 0;                ///< kernel launches of pass 1 and the sync passes
    std::vector<int> changed;      ///< per sync pass: subsequences whose exit changed
    long long redecoded = 0;       ///< subsequences decoded again in the sync passes
};

struct dec_entropy_t
{
    static constexpr int CHECKPOINTS = 8;
    static constexpr int STATUS_OK = 0;
    static constexpr int STATUS_SHORT = 1;   ///< the segment ends before its last block
    static constexpr int STATUS_INVALID = 2; ///< a code not in the table on the true decode path
    static constexpr int STATUS_LAYOUT = 3;  ///< (GPU segments) restart markers do not match the restart interval

    /// Device memory of a plan: allocated for the largest plan prepared so far and reused (prepare)
    struct device_t
    {
        device_t() = default;
        explicit device_t(const dec_plan_t &plan); ///< prepare(plan, plan.data.data(), nullptr), synchronized
        ~device_t();
        device_t(const device_t &) = delete;
        device_t &operator=(const device_t &) = delete;

        /**
         * @brief Makes the buffers large enough for @p plan (reallocating only those that are too small) and enqueues
         *        the uploads: the file buffer from @p host_files (plan.data_bytes bytes; pinned memory for an
         *        asynchronous copy; nullptr: the buffer is zeroed and the caller copies the files in), the
         *        segments, regions and tables; zeroes the unstuffed buffer. The subsequence map is made on the device.
         */
        void prepare(const dec_plan_t &plan, const uint8_t *host_files, cudaStream_t stream);

        uint8_t *files = nullptr;     ///< the batch's file buffer (plan.data)
        uint8_t *unstuffed = nullptr; ///< same size
        dec_segment_t *segments = nullptr;
        dec_huffman_t *tables = nullptr;
        dec_region_t *regions = nullptr;
        unsigned long long *seg_end = nullptr; ///< per segment: its end (the regions' marker scan)
        uint32_t *subs_count = nullptr;        ///< subsequences of the batch, counted on the device
        uint32_t *seg_bits = nullptr;
        int *status = nullptr;        ///< per segment
        uint32_t *sub_seg = nullptr;  ///< segment of every subsequence
        void *checkpoints = nullptr;  ///< subs x CHECKPOINTS states
        void *entry = nullptr;        ///< subs states: the entry each subsequence was decoded from
        void *exit_a = nullptr, *exit_b = nullptr;
        void *first = nullptr;        ///< subs: first block and DC predictors (after the scan)
        int *changed = nullptr;
        int16_t *coef = nullptr;      ///< plan.blocks x 64
        size_t segments_n = 0, subs_n = 0, regions_n = 0; ///< subs_n: the plan's (an upper bound with regions)
        /// allocated capacities (bytes / segments / tables / subsequences / blocks / regions)
        size_t cap_bytes = 0, cap_segments = 0, cap_tables = 0, cap_subs = 0, cap_regions = 0;
        unsigned long long cap_blocks = 0;
    };

    /**
     * @brief Decodes the batch: coefficients in dev.coef, status per segment in dev.status (synchronous: the sync
     *        passes read a counter on the host). @p between, if given, runs on the host once the first group of
     *        passes is enqueued and before the host first waits for the GPU: host work that overlaps D2.
     */
    static dec_stats_t run(const dec_plan_t &plan, device_t &dev, cudaStream_t stream,
                           const std::function<void()> &between = {});
};

} // namespace HJPG
