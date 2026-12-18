/**
 * @file decoder.hpp
 * @brief The batched JPEG decoder end to end: JPEG files in host memory in, interleaved RGB on the device out
 *
 *     HJPG::decoder_t dec(stream);                    // buffers grow to the largest batch seen and are reused
 *     dec.decode(files, lengths, n);                  // synchronous: parse, upload, D2, D3
 *     image i: dec.image(i), rows of dec_transform_t::rgb_pitch(width) bytes
 *
 * The same inputs and outputs as nvJPEG's batched decode (host bitstreams in, device RGB out), so the two are timed
 * alike: the host parse of the headers (src/dec_plan.cpp; a file's only scan is not read on the host, the GPU finds
 * its restart markers and end), the upload of every file from the caller's buffer, the descriptors (D3's tiles and
 * B' operands), D2 and D3 are all in decode().
 *
 * A batch of at least split_bytes() JPEG bytes is decoded as two parts of about equal bytes on two streams, so that
 * the upload of the second part (a copy from pageable memory, which the host does) overlaps the GPU's decode of the
 * first: part 0 is uploaded and its D2 enqueued, then, while the GPU runs it, the host uploads part 1 and builds both
 * parts' D3 descriptors. Two parts, not more: one copy in flight beside one decode.
 */

#pragma once

#include <dec_entropy.hpp>
#include <dec_transform.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace HJPG {

class decoder_t
{
public:
    /// Default of split_bytes(): batches of at least this many JPEG bytes are decoded in two overlapped parts
    static constexpr size_t SPLIT_BYTES = size_t(128) << 20;

    /// @p subseq_bits 0: chosen from each part's bytes; @p threads 0: dec_plan_t::host_threads()
    explicit decoder_t(cudaStream_t stream, int subseq_bits = 0, int threads = 0);
    ~decoder_t();
    decoder_t(const decoder_t &) = delete;
    decoder_t &operator=(const decoder_t &) = delete;

    /// Host times of the last decode(), milliseconds
    struct times_t
    {
        double parse_ms = 0;  ///< the host parse (headers)
        double upload_ms = 0; ///< D2's buffers and the files' upload (from pageable memory: the host waits for it)
        double setup_ms = 0;  ///< D3's descriptors (tiles and B') and their upload
    };

    /**
     * @brief Decodes @p n baseline JPEG files (file i: @p files[i], @p lengths[i] bytes, host memory) to RGB on
     *        the device; returns when the images are written. Throws error_t on a file the parser refuses; a file
     *        whose entropy data is damaged gives a nonzero status (status()). The returned statistics are part 0's.
     */
    dec_stats_t decode(const uint8_t *const *files, const size_t *lengths, size_t n);

    /// Batches of at least @p bytes JPEG bytes (and two files) are split in two parts; SIZE_MAX: never
    void set_split_bytes(size_t bytes) { m_split_bytes = bytes; }
    size_t split_bytes() const { return m_split_bytes; }

    /// Image @p i of the last decode, device memory
    const uint8_t *image(size_t i) const;
    /// Parts of the last decode (1 or 2); part p holds files [first(p), first(p) + plan(p).files.size())
    size_t parts() const { return m_parts; }
    size_t first(size_t p) const { return p ? m_first1 : 0; }
    const dec_plan_t &plan(size_t p = 0) const { return m_part[p].plan; }
    /// dec_entropy_t::STATUS_* per segment of part @p p, device memory (segments(p): their number)
    const int *status(size_t p = 0) const { return m_part[p].ent.status; }
    size_t segments(size_t p = 0) const { return m_part[p].ent.segments_n; }
    const times_t &times() const { return m_times; }
    const dec_entropy_t::device_t &entropy(size_t p = 0) const { return m_part[p].ent; }
    const dec_transform_t::device_t &transform(size_t p = 0) const { return m_part[p].tr; }

private:
    struct part_t
    {
        dec_plan_t plan;
        dec_entropy_t::device_t ent;
        dec_transform_t::device_t tr;
    };

    cudaStream_t m_stream;
    cudaStream_t m_second = nullptr; ///< part 1's stream
    cudaEvent_t m_fork = nullptr, m_join = nullptr;
    int m_subseq_bits, m_threads;
    size_t m_split_bytes = SPLIT_BYTES;
    size_t m_parts = 0, m_first1 = 0;
    part_t m_part[2];
    times_t m_times;
};

} // namespace HJPG
