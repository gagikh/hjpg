/**
 * @file decoder.cpp
 * @brief The decoder end to end (include/decoder.hpp)
 */

#include <common.hpp>
#include <decoder.hpp>

#include <cuda_runtime.h>

#include <chrono>

namespace HJPG {

decoder_t::decoder_t(cudaStream_t stream, int subseq_bits, int threads)
    : m_stream(stream), m_subseq_bits(subseq_bits), m_threads(threads)
{
    CUDA_CHECK(cudaStreamCreateWithFlags(&m_second, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_join, cudaEventDisableTiming));
}

decoder_t::~decoder_t()
{
    cudaEventDestroy(m_join);
    cudaEventDestroy(m_fork);
    cudaStreamDestroy(m_second);
}

const uint8_t *decoder_t::image(size_t i) const
{
    const auto p = (m_parts > 1 && i >= m_first1) ? size_t(1) : size_t(0);
    return m_part[p].tr.rgb + m_part[p].tr.out_offset.at(i - first(p));
}

dec_stats_t decoder_t::decode(const uint8_t *const *files, const size_t *lengths, size_t n)
{
    using clock = std::chrono::steady_clock;
    using ms = std::chrono::duration<double, std::milli>;
    m_times = times_t{};
    auto total = size_t(0);
    for (size_t i = 0; i < n; ++i) {
        total += lengths[i];
    }
    // two parts of about equal bytes, each at least one file
    m_parts = (n >= 2 && total >= m_split_bytes) ? 2 : 1;
    m_first1 = n;
    if (2 == m_parts) {
        auto sum = size_t(0);
        m_first1 = 1;
        for (; m_first1 < n - 1 && 2 * (sum + lengths[m_first1 - 1]) < total; ++m_first1) {
            sum += lengths[m_first1 - 1];
        }
    }
    const cudaStream_t streams[2] = {m_stream, m_second};
    // headers only: a file's only scan is not read on the host (the GPU finds its segments)
    const auto parse = [&](size_t p) {
        const auto t0 = clock::now();
        const auto a = first(p), b = p + 1 < m_parts ? m_first1 : n;
        m_part[p].plan = dec_plan_t::parse(files + a, lengths + a, b - a, m_subseq_bits, nullptr, m_threads, true);
        m_times.parse_ms += ms(clock::now() - t0).count();
    };
    // D2's buffers, then each file straight from the caller's pageable buffer: the driver stages it (measured
    // faster than a memcpy into our own pinned buffer, job 452362)
    const auto upload = [&](size_t p) {
        const auto t0 = clock::now();
        auto &part = m_part[p];
        part.ent.prepare(part.plan, nullptr, streams[p]); // zeroes the file buffer (the padding) before the copies
        const auto a = first(p);
        for (size_t i = 0; i < part.plan.files.size(); ++i) {
            CUDA_CHECK(cudaMemcpyAsync(part.ent.files + part.plan.files[i].offset, files[a + i], lengths[a + i],
                                       cudaMemcpyHostToDevice, streams[p]));
        }
        m_times.upload_ms += ms(clock::now() - t0).count();
    };
    const auto setup = [&](size_t p) {
        const auto t0 = clock::now();
        m_part[p].tr.prepare(m_part[p].plan, streams[p]);
        m_times.setup_ms += ms(clock::now() - t0).count();
    };
    parse(0);
    upload(0);
    if (1 == m_parts) {
        // D3's descriptors on the host while the GPU runs D2's first passes
        const auto st = dec_entropy_t::run(m_part[0].plan, m_part[0].ent, m_stream, [&] { setup(0); });
        dec_transform_t::launch(m_part[0].ent.coef, m_part[0].tr, m_stream);
        CUDA_CHECK(cudaStreamSynchronize(m_stream));
        return st;
    }
    // part 1's work starts after everything the caller enqueued before this call (its timing events)
    CUDA_CHECK(cudaEventRecord(m_fork, m_stream));
    CUDA_CHECK(cudaStreamWaitEvent(m_second, m_fork, 0));
    // while the GPU runs part 0's D2: part 1's parse and upload, both parts' D3 descriptors
    const auto st = dec_entropy_t::run(m_part[0].plan, m_part[0].ent, m_stream, [&] {
        parse(1);
        upload(1);
        setup(0);
        setup(1);
    });
    dec_transform_t::launch(m_part[0].ent.coef, m_part[0].tr, m_stream);
    dec_entropy_t::run(m_part[1].plan, m_part[1].ent, m_second);
    dec_transform_t::launch(m_part[1].ent.coef, m_part[1].tr, m_second);
    CUDA_CHECK(cudaEventRecord(m_join, m_second));
    CUDA_CHECK(cudaStreamWaitEvent(m_stream, m_join, 0));
    CUDA_CHECK(cudaStreamSynchronize(m_stream));
    return st;
}

} // namespace HJPG
