/**
 * @file encoder.cpp
 * @brief The encoder end to end (include/encoder.hpp)
 */

#include <common.hpp>
#include <enc_assembly.hpp>
#include <enc_entropy.hpp>
#include <enc_fused.hpp>
#include <enc_unit.hpp>
#include <encoder.hpp>
#include <jpeg_tables.hpp>

#include <cuda_runtime.h>

namespace HJPG {

encoder_t::encoder_t(int width, int height, size_t pitch, int batch, int quality, bool restart_rows, bool fused)
    : m_width(width), m_height(height), m_batch(batch), m_quality(quality), m_pitch(pitch),
      m_restart_rows(restart_rows), m_fused(fused)
{
    if (0 >= width || 0 >= height || 0 >= batch) {
        HJPG_ERROR("width, height and batch must be positive");
    }
#if HJPG_ENC_TRANSFORM_CUDA_CORES
    if (fused) {
        HJPG_ERROR("the fused encoder needs the tensor-core transform (build with HJPG_ENC_TRANSFORM_CUDA_CORES=0)");
    }
#endif
    static unsigned char host_b[B_LAYOUT_BYTES];
    unsigned host_huff[HUFF_WORDS];
    transform_b_layout(quality, host_b);
    huffman_layout(host_huff);
    const auto header = enc_assembly_t::header(width, height, quality, restart_rows);
    m_header_len = int(header.size());
    const auto units = size_t(batch) * enc_unit_t::units_x(width) * enc_unit_t::units_y(height);
    try {
        CUDA_CHECK(cudaMalloc(&m_b, B_LAYOUT_BYTES));
        CUDA_CHECK(cudaMalloc(&m_huff, sizeof(host_huff)));
        CUDA_CHECK(cudaMalloc(&m_header, header.size()));
        // unfused: step 2's coefficients; fused: those of the units whose streams overflow the warp buffers
        CUDA_CHECK(cudaMalloc(&m_q, units * 192 * 64 * sizeof(int16_t)));
        CUDA_CHECK(cudaMalloc(&m_worklist, enc_entropy_t::worklist_words(units) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&m_streams, units * enc_entropy_t::SLOT_WORDS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&m_bits, units * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&m_bit_off, units * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&m_file_off, units * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&m_nbytes, units * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(m_b, host_b, B_LAYOUT_BYTES, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m_huff, host_huff, sizeof(host_huff), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m_header, header.data(), header.size(), cudaMemcpyHostToDevice));
    } catch (...) {
        this->~encoder_t();
        throw;
    }
}

encoder_t::~encoder_t()
{
    cudaFree(m_b);
    cudaFree(m_huff);
    cudaFree(m_header);
    cudaFree(m_q);
    cudaFree(m_worklist);
    m_worklist = nullptr;
    cudaFree(m_streams);
    cudaFree(m_bits);
    cudaFree(m_bit_off);
    cudaFree(m_file_off);
    cudaFree(m_nbytes);
    m_b = nullptr;
    m_huff = nullptr;
    m_header = nullptr;
    m_q = nullptr;
    m_streams = m_bits = m_nbytes = nullptr;
    m_bit_off = m_file_off = nullptr;
}

size_t encoder_t::max_bytes() const
{
    return enc_assembly_t::max_bytes(m_width, m_height, m_restart_rows);
}

void encoder_t::encode(const uint8_t *rgb, uint8_t *out, size_t capacity, uint64_t *sizes, int *status,
                       cudaStream_t stream) const
{
    if (m_fused) {
        enc_fused_t::launch(rgb, m_width, m_height, m_pitch, m_batch, m_quality, m_restart_rows, m_b, m_huff,
                            m_streams, m_bits, m_q, m_worklist, stream);
    } else {
        enc_unit_t::launch(rgb, m_width, m_height, m_pitch, m_batch, m_quality, m_b, m_q, nullptr, stream);
        enc_entropy_t::launch(m_q, rgb, m_width, m_height, m_pitch, m_batch, m_quality, m_restart_rows, m_huff,
                              m_streams, m_bits, m_worklist, stream);
    }
    enc_assembly_t::scratch_t scratch;
    scratch.bit_off = m_bit_off;
    scratch.file_off = m_file_off;
    scratch.nbytes = m_nbytes;
    enc_assembly_t::launch(m_streams, m_bits, m_width, m_height, m_batch, m_restart_rows, m_header, m_header_len, out,
                           capacity, sizes, status, scratch, stream);
}

} // namespace HJPG
