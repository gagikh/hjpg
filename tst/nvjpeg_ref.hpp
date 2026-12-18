/**
 * @file nvjpeg_ref.hpp
 * @brief nvJPEG as the baseline and reference of hjpg's tests: its CUDA encoder, its four decode paths,
 *        and a host JPEG parser + baseline Huffman decoder that reads a stream back to quantized coefficients
 *
 *     HJPG::nvjpeg::encoder_t enc(stream);
 *     enc.set_quality(75);                                   // 4:2:0, baseline, standard Huffman tables
 *     enc.encode(d_rgb, width, height, pitch, image_bytes, batch);
 *     const auto jpeg = enc.bitstream(0);                    // host copy (synchronizes)
 *
 *     HJPG::nvjpeg::decoder_t dec(HJPG::nvjpeg::backend_t::hardware, stream);
 *     if (dec.available(why)) dec.decode(streams, d_out, out_pitch, out_image_bytes);
 *
 *     const auto parsed = HJPG::nvjpeg::parse(jpeg);         // tables, frame, coefficients (zigzag order)
 *
 * Header only: tst/CMakeLists.txt builds one executable per .cpp, and two of them use this file
 * (test_nvjpeg_compare and test_nvjpeg_baseline). Linked with CUDA::nvjpeg (HJPG_CLIENT_LIBRARIES).
 *
 * The decode paths are the ones nvImageCodec and DALI choose between:
 *   hardware: nvjpegDecodeBatched on an NVJPEG_BACKEND_HARDWARE handle (the H100's NVJPG engines)
 *   batched:  nvjpegDecodeBatched on the default handle (GPU Huffman for baseline streams once the batch
 *             is large enough, CPU Huffman below that; nvjpeg.h)
 *   gpu:      the decoupled API, one image at a time, NVJPEG_BACKEND_GPU_HYBRID (Huffman on the GPU)
 *   hybrid:   the decoupled API, NVJPEG_BACKEND_HYBRID (Huffman on the CPU, IDCT and colour on the GPU)
 * The decoupled loop is the one of NVIDIA's nvJPEG decoder sample: two pinned buffers, the stream
 * synchronized between the host phase and the transfer.
 */

#pragma once

#include <common.hpp>

#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <thread>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

/// Throws HJPG::error_t when the nvJPEG call @p expr does not return NVJPEG_STATUS_SUCCESS
#define NVJPEG_CHECK(expr) HJPG::nvjpeg::check((expr), #expr, __FILE__, __LINE__, __func__)

namespace HJPG {
namespace nvjpeg {

inline const char *status_name(nvjpegStatus_t s)
{
    switch (s) {
    case NVJPEG_STATUS_SUCCESS: return "SUCCESS";
    case NVJPEG_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
    case NVJPEG_STATUS_INVALID_PARAMETER: return "INVALID_PARAMETER";
    case NVJPEG_STATUS_BAD_JPEG: return "BAD_JPEG";
    case NVJPEG_STATUS_JPEG_NOT_SUPPORTED: return "JPEG_NOT_SUPPORTED";
    case NVJPEG_STATUS_ALLOCATOR_FAILURE: return "ALLOCATOR_FAILURE";
    case NVJPEG_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
    case NVJPEG_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
    case NVJPEG_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
    case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED: return "IMPLEMENTATION_NOT_SUPPORTED";
    default: return "UNKNOWN";
    }
}

inline void check(nvjpegStatus_t s, const char *expr, const char *file, int line, const char *func)
{
    if (NVJPEG_STATUS_SUCCESS != s) {
        raise_error(std::string(expr) + " failed: nvjpegStatus " + status_name(s) + " (" + std::to_string(int(s)) + ")",
                    file, line, func);
    }
}

/// "12.4.0": the nvJPEG library that is loaded (not the header)
inline std::string version()
{
    auto major = 0, minor = 0, patch = 0;
    nvjpegGetProperty(MAJOR_VERSION, &major);
    nvjpegGetProperty(MINOR_VERSION, &minor);
    nvjpegGetProperty(PATCH_LEVEL, &patch);
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

// ------------------------------------------------------------------------------------------ images

/// Row pitch of an interleaved RGB image: 3 width rounded up to 16 B (hjpg's TMA needs a multiple of 16 B)
inline size_t rgb_pitch(int width)
{
    return (size_t(3) * width + 15) & ~size_t(15);
}

/**
 * @brief A synthetic photo: smooth shading, a few hard edged shapes (edges cost the entropy coder most),
 *        fine texture and sensor-like noise; one per seed. Interleaved RGB, @p pitch bytes per row.
 *        Not the waves + sigma 25 noise of unit_tests.cpp's test_image, which is close to the worst case
 *        for the entropy coder: this one lands near a camera photo's 2-4 bits per pixel at quality 95.
 */
inline std::vector<uint8_t> test_picture(int width, int height, size_t pitch, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 3.0);
    struct shape_t
    {
        double x, y, r;
        std::array<double, 3> rgb;
    };
    std::vector<shape_t> shapes(12);
    for (auto &s : shapes) {
        s = {u(gen) * width, u(gen) * height, (0.05 + 0.2 * u(gen)) * std::min(width, height),
             {255 * u(gen), 255 * u(gen), 255 * u(gen)}};
    }
    const auto phase = u(gen) * 6.28;
    std::vector<uint8_t> img(pitch * height, 0);
    for (auto y = 0; y < height; ++y) {
        for (auto x = 0; x < width; ++x) {
            const auto fx = double(x) / width;
            const auto fy = double(y) / height;
            std::array<double, 3> v = {60 + 120 * fx, 90 + 80 * fy, 140 + 60 * std::sin(6.0 * fx + phase)};
            for (const auto &s : shapes) {
                const auto dx = x - s.x;
                const auto dy = y - s.y;
                if (s.r * s.r > dx * dx + dy * dy) {
                    for (auto c = 0; c < 3; ++c) {
                        v[c] = 0.3 * v[c] + 0.7 * s.rgb[c];
                    }
                }
            }
            const auto texture = 12 * std::sin(x * 0.9 + phase) * std::sin(y * 0.7);
            for (auto c = 0; c < 3; ++c) {
                const auto p = v[c] + texture + noise(gen);
                img[size_t(y) * pitch + 3 * x + c] = uint8_t(std::clamp(int(std::lround(p)), 0, 255));
            }
        }
    }
    return img;
}

/**
 * @brief Picture @p index of a set of real pictures prepared as binary PPM (P6, 8-bit) files of exactly
 *        width x height in @p dir/WIDTHxHEIGHT/ (py/prepare_pictures.py), in file-name order, cycling when the batch
 *        has more images than the set; interleaved RGB rows of @p pitch bytes. Throws when there is none.
 */
inline std::vector<uint8_t> real_picture(const std::string &dir, int width, int height, size_t pitch, int index)
{
    static std::map<std::string, std::vector<std::string>> lists; // directory -> its .ppm files, sorted
    const auto sub = dir + "/" + std::to_string(width) + "x" + std::to_string(height);
    auto &files = lists[sub];
    if (files.empty()) {
        std::error_code ec;
        for (const auto &e : std::filesystem::directory_iterator(sub, ec)) {
            if (".ppm" == e.path().extension()) {
                files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            HJPG_ERROR("no .ppm pictures in " + sub);
        }
    }
    const auto &path = files[size_t(index) % files.size()];
    std::ifstream f(path, std::ios::binary);
    std::string magic;
    int w = 0, h = 0, maxval = 0;
    f >> magic >> w >> h >> maxval;
    f.get(); // the one whitespace byte before the samples
    if ("P6" != magic || width != w || height != h || 255 != maxval) {
        HJPG_ERROR(path + ": not an 8-bit P6 of " + std::to_string(width) + "x" + std::to_string(height));
    }
    std::vector<uint8_t> img(pitch * height, 0);
    for (auto y = 0; y < height; ++y) {
        f.read(reinterpret_cast<char *>(img.data() + size_t(y) * pitch), std::streamsize(3) * width);
    }
    if (!f) {
        HJPG_ERROR(path + ": truncated");
    }
    return img;
}

/// Distinct synthetic pictures a batch cycles through (the benchmarks' --distinct; 4 before 18 December)
inline int &synthetic_pictures()
{
    static int n = 4;
    return n;
}

/// The benchmarks' picture @p index: a real one from @p dir when it is not empty, else test_picture
inline std::vector<uint8_t> picture(const std::string &dir, int width, int height, size_t pitch, unsigned seed, int index)
{
    return dir.empty() ? test_picture(width, height, pitch, seed + unsigned(index % std::max(1, synthetic_pictures())))
                       : real_picture(dir, width, height, pitch, index);
}

/// PSNR (dB) of two interleaved RGB images over the visible pixels; 99 when identical
inline double psnr(const uint8_t *a, size_t pitch_a, const uint8_t *b, size_t pitch_b, int width, int height)
{
    auto se = 0.0;
    for (auto y = 0; y < height; ++y) {
        for (auto x = 0; x < 3 * width; ++x) {
            const auto d = double(a[y * pitch_a + x]) - b[y * pitch_b + x];
            se += d * d;
        }
    }
    if (0.0 == se) {
        return 99.0;
    }
    return 10.0 * std::log10(255.0 * 255.0 * 3.0 * width * height / se);
}

/// Largest absolute difference of two interleaved RGB images over the visible pixels
inline int max_abs_diff(const uint8_t *a, size_t pitch_a, const uint8_t *b, size_t pitch_b, int width, int height)
{
    auto m = 0;
    for (auto y = 0; y < height; ++y) {
        for (auto x = 0; x < 3 * width; ++x) {
            m = std::max(m, std::abs(int(a[y * pitch_a + x]) - int(b[y * pitch_b + x])));
        }
    }
    return m;
}

// ----------------------------------------------------------------------------------------- encoder

/**
 * @class encoder_t
 * @brief nvJPEG's CUDA encoder (H100 has no hardware JPEG encoder): baseline, 4:2:0, standard Huffman
 *        tables (no optimized Huffman: the same tables as hjpg), no restart markers. One encoder state
 *        per image of the batch, so a batch is enqueued before the first bitstream is read back. With
 *        set_streams(k > 1) image i goes to worker stream i % k (forked from and joined back into the
 *        caller's stream), so the encodes of different images can overlap on the GPU.
 */
class encoder_t
{
public:
    explicit encoder_t(cudaStream_t stream) : m_stream(stream)
    {
        NVJPEG_CHECK(nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, 0, &m_handle));
        NVJPEG_CHECK(nvjpegEncoderParamsCreate(m_handle, &m_params, m_stream));
        NVJPEG_CHECK(nvjpegEncoderParamsSetEncoding(m_params, NVJPEG_ENCODING_BASELINE_DCT, m_stream));
        NVJPEG_CHECK(nvjpegEncoderParamsSetSamplingFactors(m_params, NVJPEG_CSS_420, m_stream));
        NVJPEG_CHECK(nvjpegEncoderParamsSetOptimizedHuffman(m_params, 0, m_stream));
        NVJPEG_CHECK(nvjpegEncoderParamsSetRestartInterval(m_params, 0, m_stream));
        set_quality(75);
    }
    ~encoder_t()
    {
        set_streams(1);
        for (auto s : m_states) {
            nvjpegEncoderStateDestroy(s);
        }
        nvjpegEncoderParamsDestroy(m_params);
        nvjpegDestroy(m_handle);
    }
    encoder_t(const encoder_t &) = delete;
    encoder_t &operator=(const encoder_t &) = delete;

    void set_quality(int quality)
    {
        NVJPEG_CHECK(nvjpegEncoderParamsSetQuality(m_params, quality, m_stream));
        m_quality = quality;
    }
    int quality() const { return m_quality; }

    /// Chroma sampling of the files (NVJPEG_CSS_420 by default; 444, 422, GRAY)
    void set_sampling(nvjpegChromaSubsampling_t css)
    {
        NVJPEG_CHECK(nvjpegEncoderParamsSetSamplingFactors(m_params, css, m_stream));
    }
    /// Restart interval in MCUs (0: none)
    void set_restart(int mcus) { NVJPEG_CHECK(nvjpegEncoderParamsSetRestartInterval(m_params, mcus, m_stream)); }
    /// Huffman tables optimized per image (false: the standard tables)
    void set_optimized_huffman(bool on)
    {
        NVJPEG_CHECK(nvjpegEncoderParamsSetOptimizedHuffman(m_params, on ? 1 : 0, m_stream));
    }

    /// Spreads the images of a batch over @p k worker streams (1: everything on the caller's stream)
    void set_streams(int k)
    {
        for (auto i = size_t(0); i < m_workers.size(); ++i) {
            cudaStreamDestroy(m_workers[i]);
            cudaEventDestroy(m_joins[i]);
        }
        m_workers.clear();
        m_joins.clear();
        if (m_fork) {
            cudaEventDestroy(m_fork);
            m_fork = nullptr;
        }
        if (k < 2) {
            return;
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&m_fork, cudaEventDisableTiming));
        for (auto i = 0; i < k; ++i) {
            cudaStream_t w = nullptr;
            cudaEvent_t e = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            m_workers.push_back(w);
            m_joins.push_back(e);
        }
    }
    int streams() const { return m_workers.empty() ? 1 : int(m_workers.size()); }

    /// Upper bound of one bitstream of a width x height image (nvjpegEncodeGetBufferSize)
    size_t max_length(int width, int height) const
    {
        size_t n = 0;
        NVJPEG_CHECK(nvjpegEncodeGetBufferSize(m_handle, m_params, width, height, &n));
        return n;
    }

    /// Enqueues the encode of @p batch device images, image i at @p rgb + i @p image_bytes
    void encode(const uint8_t *rgb, int width, int height, size_t pitch, size_t image_bytes, int batch)
    {
        while (int(m_states.size()) < batch) {
            nvjpegEncoderState_t s = nullptr;
            NVJPEG_CHECK(nvjpegEncoderStateCreate(m_handle, &s, m_stream));
            m_states.push_back(s);
        }
        if (m_fork) {
            CUDA_CHECK(cudaEventRecord(m_fork, m_stream));
            for (auto w : m_workers) {
                CUDA_CHECK(cudaStreamWaitEvent(w, m_fork, 0));
            }
        }
        for (auto i = 0; i < batch; ++i) {
            nvjpegImage_t src{};
            src.channel[0] = const_cast<uint8_t *>(rgb + i * image_bytes);
            src.pitch[0] = pitch;
            NVJPEG_CHECK(nvjpegEncodeImage(m_handle, m_states[i], m_params, &src, NVJPEG_INPUT_RGBI, width, height,
                                           stream_of(i)));
        }
        m_batch = batch;
    }

    /// Length of bitstream @p i of the last encode (waits for it)
    size_t length(int i) const
    {
        size_t n = 0;
        NVJPEG_CHECK(nvjpegEncodeRetrieveBitstream(m_handle, m_states[i], nullptr, &n, stream_of(i)));
        return n;
    }

    /// Host copy of bitstream @p i of the last encode (waits for it)
    std::vector<uint8_t> bitstream(int i) const
    {
        auto n = length(i);
        std::vector<uint8_t> out(n);
        NVJPEG_CHECK(nvjpegEncodeRetrieveBitstream(m_handle, m_states[i], out.data(), &n, stream_of(i)));
        CUDA_CHECK(cudaStreamSynchronize(stream_of(i)));
        out.resize(n);
        return out;
    }

    /**
     * @brief Copies every bitstream of the last encode into device memory, stream i at @p out + i @p stride
     *        (stride >= max_length): the end point of an encode that leaves its output on the GPU, as
     *        hjpg's does. Waits for the lengths; the copies stay enqueued on the stream.
     * @return the total bytes
     */
    size_t retrieve_device(uint8_t *out, size_t stride, std::vector<size_t> &lengths) const
    {
        lengths.resize(m_batch);
        auto total = size_t(0);
        for (auto i = 0; i < m_batch; ++i) {
            lengths[i] = length(i);
            if (lengths[i] > stride) {
                HJPG_ERROR("bitstream " + std::to_string(i) + " longer than the stride");
            }
            NVJPEG_CHECK(nvjpegEncodeRetrieveBitstreamDevice(m_handle, m_states[i], out + i * stride, &lengths[i],
                                                             stream_of(i)));
            total += lengths[i];
        }
        for (auto w = size_t(0); w < m_workers.size(); ++w) {
            CUDA_CHECK(cudaEventRecord(m_joins[w], m_workers[w]));
            CUDA_CHECK(cudaStreamWaitEvent(m_stream, m_joins[w], 0));
        }
        return total;
    }

private:
    cudaStream_t stream_of(int i) const { return m_workers.empty() ? m_stream : m_workers[i % m_workers.size()]; }

    cudaStream_t m_stream = nullptr;
    std::vector<cudaStream_t> m_workers;
    std::vector<cudaEvent_t> m_joins;
    cudaEvent_t m_fork = nullptr;
    nvjpegHandle_t m_handle = nullptr;
    nvjpegEncoderParams_t m_params = nullptr;
    std::vector<nvjpegEncoderState_t> m_states;
    int m_quality = 0;
    int m_batch = 0;
};

/**
 * @class threaded_encoder_t
 * @brief nvJPEG's CUDA encoder driven by several host threads: thread t has its own encoder_t (handle, params,
 *        states) on its own stream and encodes images t, t + T, ... of the batch, then copies their bitstreams
 *        into device memory. nvJPEG has no batched encoder and spends about 0.1 ms of host time per image, so
 *        this is its fastest batch encode with T CPU cores.
 */
class threaded_encoder_t
{
public:
    /// @p threads <= 0: the CPUs this process may run on
    threaded_encoder_t(int threads)
    {
        if (threads <= 0) {
            cpu_set_t set;
            threads = 0 == sched_getaffinity(0, sizeof(set), &set) ? CPU_COUNT(&set) : 1;
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&m_fork, cudaEventDisableTiming));
        for (auto t = 0; t < threads; ++t) {
            cudaStream_t s = nullptr;
            cudaEvent_t e = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            m_streams.push_back(s);
            m_joins.push_back(e);
            m_encoders.push_back(std::make_unique<encoder_t>(s));
        }
    }
    ~threaded_encoder_t()
    {
        m_encoders.clear();
        for (auto t = size_t(0); t < m_streams.size(); ++t) {
            cudaStreamDestroy(m_streams[t]);
            cudaEventDestroy(m_joins[t]);
        }
        cudaEventDestroy(m_fork);
    }
    threaded_encoder_t(const threaded_encoder_t &) = delete;
    threaded_encoder_t &operator=(const threaded_encoder_t &) = delete;

    int threads() const { return int(m_encoders.size()); }
    void set_quality(int quality)
    {
        for (auto &e : m_encoders) {
            e->set_quality(quality);
        }
    }

    /**
     * @brief Encodes @p batch device images (image i at @p rgb + i @p image_bytes) into device memory, bitstream i
     *        at @p out + i @p stride, forked from and joined back into @p stream; returns the total bytes
     */
    size_t encode_device(const uint8_t *rgb, int width, int height, size_t pitch, size_t image_bytes, int batch,
                         uint8_t *out, size_t stride, cudaStream_t stream)
    {
        const auto T = std::min(threads(), batch);
        CUDA_CHECK(cudaEventRecord(m_fork, stream));
        std::vector<size_t> totals(T, 0);
        std::vector<std::thread> pool;
        for (auto t = 0; t < T; ++t) {
            pool.emplace_back([&, t] {
                const auto n = (batch - t + T - 1) / T; // images t, t + T, ...
                std::vector<size_t> lengths;
                CUDA_CHECK(cudaStreamWaitEvent(m_streams[t], m_fork, 0));
                m_encoders[t]->encode(rgb + t * image_bytes, width, height, pitch, image_bytes * T, n);
                totals[t] = m_encoders[t]->retrieve_device(out + t * stride, stride * T, lengths);
                CUDA_CHECK(cudaEventRecord(m_joins[t], m_streams[t]));
            });
        }
        for (auto &th : pool) {
            th.join();
        }
        auto total = size_t(0);
        for (auto t = 0; t < T; ++t) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, m_joins[t], 0));
            total += totals[t];
        }
        return total;
    }

private:
    std::vector<cudaStream_t> m_streams;
    std::vector<cudaEvent_t> m_joins;
    std::vector<std::unique_ptr<encoder_t>> m_encoders;
    cudaEvent_t m_fork = nullptr;
};

// ----------------------------------------------------------------------------------------- decoder

enum class backend_t
{
    hardware, ///< nvjpegDecodeBatched, NVJPEG_BACKEND_HARDWARE (A100 / H100 NVJPG engines)
    batched,  ///< nvjpegDecodeBatched, NVJPEG_BACKEND_DEFAULT
    gpu,      ///< decoupled API, NVJPEG_BACKEND_GPU_HYBRID
    hybrid,   ///< decoupled API, NVJPEG_BACKEND_HYBRID
};

inline const char *backend_name(backend_t b)
{
    switch (b) {
    case backend_t::hardware: return "hardware";
    case backend_t::batched: return "batched";
    case backend_t::gpu: return "gpu";
    case backend_t::hybrid: return "hybrid";
    }
    return "?";
}

/// "hardware" -> backend_t::hardware; throws on an unknown name
inline backend_t backend_from_name(const std::string &name)
{
    for (const auto b : {backend_t::hardware, backend_t::batched, backend_t::gpu, backend_t::hybrid}) {
        if (name == backend_name(b)) {
            return b;
        }
    }
    HJPG_ERROR("unknown nvJPEG decode backend " + name + " (hardware, batched, gpu, hybrid)");
}

/**
 * @class decoder_t
 * @brief One of nvJPEG's decode paths (see the file comment), output interleaved RGB on the device
 */
class decoder_t
{
public:
    decoder_t(backend_t backend, cudaStream_t stream) : m_backend(backend), m_stream(stream)
    {
        const auto batched = backend_t::hardware == backend || backend_t::batched == backend;
        const auto handle_backend = backend_t::hardware == backend ? NVJPEG_BACKEND_HARDWARE : NVJPEG_BACKEND_DEFAULT;
        const auto s = nvjpegCreateEx(handle_backend, nullptr, nullptr, 0, &m_handle);
        if (NVJPEG_STATUS_SUCCESS != s) {
            // the hardware backend on a GPU without NVJPG engines: ARCH_MISMATCH / IMPLEMENTATION_NOT_SUPPORTED
            m_why = std::string("nvjpegCreateEx(") + backend_name(backend) + "): " + status_name(s);
            m_handle = nullptr;
            return;
        }
        if (batched) {
            NVJPEG_CHECK(nvjpegJpegStateCreate(m_handle, &m_state));
            return;
        }
        const auto impl = backend_t::gpu == backend ? NVJPEG_BACKEND_GPU_HYBRID : NVJPEG_BACKEND_HYBRID;
        NVJPEG_CHECK(nvjpegDecoderCreate(m_handle, impl, &m_decoder));
        NVJPEG_CHECK(nvjpegDecoderStateCreate(m_handle, m_decoder, &m_state));
        for (auto b = 0; b < 2; ++b) {
            NVJPEG_CHECK(nvjpegBufferPinnedCreate(m_handle, nullptr, &m_pinned[b]));
            NVJPEG_CHECK(nvjpegJpegStreamCreate(m_handle, &m_jpeg[b]));
        }
        NVJPEG_CHECK(nvjpegBufferDeviceCreate(m_handle, nullptr, &m_device));
        NVJPEG_CHECK(nvjpegStateAttachDeviceBuffer(m_state, m_device));
        NVJPEG_CHECK(nvjpegDecodeParamsCreate(m_handle, &m_params));
        NVJPEG_CHECK(nvjpegDecodeParamsSetOutputFormat(m_params, NVJPEG_OUTPUT_RGBI));
    }
    ~decoder_t()
    {
        if (m_params) nvjpegDecodeParamsDestroy(m_params);
        for (auto b = 0; b < 2; ++b) {
            if (m_jpeg[b]) nvjpegJpegStreamDestroy(m_jpeg[b]);
        }
        if (m_state) nvjpegJpegStateDestroy(m_state);
        // the buffers after the state they were attached to
        for (auto b = 0; b < 2; ++b) {
            if (m_pinned[b]) nvjpegBufferPinnedDestroy(m_pinned[b]);
        }
        if (m_device) nvjpegBufferDeviceDestroy(m_device);
        if (m_decoder) nvjpegDecoderDestroy(m_decoder);
        if (m_handle) nvjpegDestroy(m_handle);
    }
    decoder_t(const decoder_t &) = delete;
    decoder_t &operator=(const decoder_t &) = delete;

    backend_t backend() const { return m_backend; }

    /// False when this path cannot run here (@p why says why)
    bool available(std::string &why) const
    {
        why = m_why;
        return nullptr != m_handle;
    }

    /**
     * @brief Enqueues the decode of host bitstreams @p data[i] (@p lengths[i] bytes) to interleaved RGB at
     *        @p out + i @p image_bytes, rows @p pitch bytes apart. The batched paths take the whole batch in
     *        one call; the decoupled paths loop, with the host phase of image i + 1 after the device phase
     *        of image i was enqueued.
     */
    void decode(const std::vector<const uint8_t *> &data, const std::vector<size_t> &lengths, uint8_t *out,
                size_t pitch, size_t image_bytes)
    {
        if (!m_handle) {
            HJPG_ERROR("nvJPEG backend not available: " + m_why);
        }
        const auto batch = int(data.size());
        m_dest.resize(batch);
        for (auto i = 0; i < batch; ++i) {
            m_dest[i] = nvjpegImage_t{};
            m_dest[i].channel[0] = out + i * image_bytes;
            m_dest[i].pitch[0] = pitch;
        }
        if (!m_decoder) {
            if (batch != m_batch) {
                NVJPEG_CHECK(nvjpegDecodeBatchedInitialize(m_handle, m_state, batch, 1, NVJPEG_OUTPUT_RGBI));
                m_batch = batch;
            }
            NVJPEG_CHECK(nvjpegDecodeBatched(m_handle, m_state, data.data(), lengths.data(), m_dest.data(), m_stream));
            return;
        }
        for (auto i = 0; i < batch; ++i) {
            const auto b = i & 1;
            NVJPEG_CHECK(nvjpegJpegStreamParse(m_handle, data[i], lengths[i], 0, 0, m_jpeg[b]));
            NVJPEG_CHECK(nvjpegStateAttachPinnedBuffer(m_state, m_pinned[b]));
            NVJPEG_CHECK(nvjpegDecodeJpegHost(m_handle, m_decoder, m_state, m_params, m_jpeg[b]));
            CUDA_CHECK(cudaStreamSynchronize(m_stream));
            NVJPEG_CHECK(nvjpegDecodeJpegTransferToDevice(m_handle, m_decoder, m_state, m_jpeg[b], m_stream));
            NVJPEG_CHECK(nvjpegDecodeJpegDevice(m_handle, m_decoder, m_state, &m_dest[i], m_stream));
        }
    }

private:
    backend_t m_backend;
    cudaStream_t m_stream = nullptr;
    std::string m_why;
    nvjpegHandle_t m_handle = nullptr;
    nvjpegJpegState_t m_state = nullptr;
    nvjpegJpegDecoder_t m_decoder = nullptr;
    nvjpegBufferPinned_t m_pinned[2] = {nullptr, nullptr};
    nvjpegBufferDevice_t m_device = nullptr;
    nvjpegJpegStream_t m_jpeg[2] = {nullptr, nullptr};
    nvjpegDecodeParams_t m_params = nullptr;
    std::vector<nvjpegImage_t> m_dest;
    int m_batch = 0;
};

// ------------------------------------------------------------------- host parser + Huffman decoder

/// One Huffman table as in the DHT segment: BITS (codes of each length 1..16) and HUFFVAL
struct huffman_table_t
{
    std::array<int, 16> bits{};
    std::vector<int> vals;
    bool present = false;

    /// Code length of each symbol (0: not in the table): the canonical code of Annex C
    std::array<int, 256> code_lengths() const
    {
        std::array<int, 256> len{};
        auto k = size_t(0);
        for (auto l = 0; l < 16; ++l) {
            for (auto n = 0; n < bits[l]; ++n, ++k) {
                len[vals.at(k)] = l + 1;
            }
        }
        return len;
    }
};

/// A component of the frame
struct component_t
{
    int id = 0;
    int h = 1, v = 1; ///< sampling factors
    int tq = 0;       ///< quantization table
    int td = 0, ta = 0; ///< DC / AC Huffman tables (from the scan)
    int blocks_x = 0, blocks_y = 0; ///< blocks of the component, padded to whole MCUs
    std::vector<int16_t> coef;      ///< blocks_y x blocks_x x 64, zigzag order, absolute DC, not dequantized
};

/// A parsed baseline JPEG (what hjpg's tests need of it)
struct parsed_t
{
    int width = 0, height = 0;
    int mcus_x = 0, mcus_y = 0;
    int restart_interval = 0;
    std::array<std::array<int, 64>, 4> dqt{}; ///< quantization tables, zigzag order as in the file
    std::array<bool, 4> dqt_present{};
    std::array<huffman_table_t, 4> dc, ac;
    std::vector<component_t> comps;
    size_t scan_bytes = 0;      ///< entropy-coded bytes in the file (stuffing included)
    size_t stuffed_bytes = 0;   ///< 0x00 bytes stuffed after 0xFF
    long long scan_bits = 0;    ///< bits the decoder consumed (unstuffed, padding of the last byte excluded)
    std::vector<int> markers;   ///< every marker in order (0xD8, 0xE0, 0xDB, ...)
};

namespace detail {

/// Annex F.2.2.3: decodes one symbol bit by bit with the canonical code (fast enough for tests)
class huffman_decoder_t
{
public:
    explicit huffman_decoder_t(const huffman_table_t &t)
    {
        auto code = 0;
        auto k = 0;
        for (auto l = 0; l < 16; ++l) {
            m_valptr[l] = k;
            m_mincode[l] = code;
            code += t.bits[l];
            k += t.bits[l];
            m_maxcode[l] = t.bits[l] ? code - 1 : -1;
            code <<= 1;
        }
        m_vals = t.vals;
    }
    template <typename R>
    int decode(R &reader) const
    {
        auto code = 0;
        for (auto l = 0; l < 16; ++l) {
            code = (code << 1) | reader.bit();
            if (m_maxcode[l] >= code) {
                return m_vals.at(m_valptr[l] + code - m_mincode[l]);
            }
        }
        HJPG_ERROR("bad Huffman code");
    }

private:
    std::array<int, 16> m_mincode{}, m_maxcode{}, m_valptr{};
    std::vector<int> m_vals;
};

/// Bits of the entropy-coded segment, 0xFF 0x00 unstuffed; a marker ends the data (then zeros)
class bit_reader_t
{
public:
    bit_reader_t(const uint8_t *p, const uint8_t *end) : m_p(p), m_end(end) {}
    int bit()
    {
        if (0 == m_left) {
            fill();
        }
        --m_left;
        ++m_consumed;
        return (m_byte >> m_left) & 1;
    }
    int bits(int n)
    {
        auto v = 0;
        for (auto i = 0; i < n; ++i) {
            v = (v << 1) | bit();
        }
        return v;
    }
    /// Skips to the byte boundary and over an RSTn marker
    void restart()
    {
        m_left = 0;
        if (m_end > m_p + 1 && 0xFF == m_p[0] && 0xD0 <= m_p[1] && 0xD7 >= m_p[1]) {
            m_p += 2;
        }
    }
    const uint8_t *position() const { return m_p; }
    long long consumed() const { return m_consumed; }
    size_t stuffed() const { return m_stuffed; }

private:
    void fill()
    {
        m_left = 8;
        if (m_p >= m_end || (0xFF == m_p[0] && m_end > m_p + 1 && 0x00 != m_p[1])) {
            m_byte = 0; // a marker: the decoder ran past the data, feed zeros
            return;
        }
        m_byte = *m_p++;
        if (0xFF == m_byte) {
            ++m_p; // the stuffed 0x00
            ++m_stuffed;
        }
    }
    const uint8_t *m_p;
    const uint8_t *m_end;
    int m_byte = 0;
    int m_left = 0;
    long long m_consumed = 0;
    size_t m_stuffed = 0;
};

/// Annex F.2.2.1 EXTEND: a magnitude category @p s and its @p v bits to the signed value
inline int extend(int v, int s)
{
    return 0 == s ? 0 : (v < (1 << (s - 1)) ? v - (1 << s) + 1 : v);
}

} // namespace detail

/**
 * @brief Parses a baseline sequential JPEG (SOF0, one interleaved scan, 8-bit tables) and decodes its scan
 *        to quantized coefficients. Throws error_t on anything else (progressive, 12-bit, multi-scan).
 */
inline parsed_t parse(const std::vector<uint8_t> &jpeg)
{
    parsed_t r;
    const auto *p = jpeg.data();
    const auto *end = p + jpeg.size();
    const auto u16 = [](const uint8_t *q) { return (int(q[0]) << 8) | q[1]; };
    if (2 > jpeg.size() || 0xFF != p[0] || 0xD8 != p[1]) {
        HJPG_ERROR("no SOI");
    }
    r.markers.push_back(0xD8);
    p += 2;
    while (end > p + 4) {
        if (0xFF != p[0]) {
            HJPG_ERROR("marker expected");
        }
        const auto m = int(p[1]);
        if (0xFF == m) {
            ++p; // fill byte
            continue;
        }
        r.markers.push_back(m);
        if (0xD9 == m) {
            break;
        }
        const auto len = u16(p + 2);
        const auto *seg = p + 4;
        const auto *seg_end = p + 2 + len;
        if (seg_end > end) {
            HJPG_ERROR("segment past the end");
        }
        if (0xDB == m) { // DQT
            for (auto *q = seg; seg_end > q;) {
                const auto pq = *q >> 4;
                const auto tq = *q & 15;
                ++q;
                if (0 != pq || 3 < tq) {
                    HJPG_ERROR("16-bit or bad quantization table");
                }
                for (auto k = 0; k < 64; ++k) {
                    r.dqt[tq][k] = q[k];
                }
                r.dqt_present[tq] = true;
                q += 64;
            }
        } else if (0xC4 == m) { // DHT
            for (auto *q = seg; seg_end > q;) {
                const auto tc = *q >> 4;
                const auto th = *q & 15;
                ++q;
                auto &t = (0 == tc ? r.dc : r.ac).at(th);
                auto n = 0;
                for (auto l = 0; l < 16; ++l) {
                    t.bits[l] = q[l];
                    n += q[l];
                }
                q += 16;
                t.vals.assign(q, q + n);
                t.present = true;
                q += n;
            }
        } else if (0xC0 == m) { // SOF0
            if (8 != seg[0]) {
                HJPG_ERROR("not 8-bit");
            }
            r.height = u16(seg + 1);
            r.width = u16(seg + 3);
            const auto nc = seg[5];
            for (auto c = 0; c < nc; ++c) {
                component_t comp;
                comp.id = seg[6 + 3 * c];
                comp.h = seg[7 + 3 * c] >> 4;
                comp.v = seg[7 + 3 * c] & 15;
                comp.tq = seg[8 + 3 * c];
                r.comps.push_back(comp);
            }
        } else if (0xC1 <= m && 0xCF >= m && 0xC4 != m && 0xC8 != m && 0xCC != m) {
            HJPG_ERROR("not baseline sequential (SOF" + std::to_string(m - 0xC0) + ")");
        } else if (0xDD == m) { // DRI
            r.restart_interval = u16(seg);
        } else if (0xDA == m) { // SOS: decode the scan
            const auto ns = seg[0];
            if (ns != int(r.comps.size())) {
                HJPG_ERROR("not a single interleaved scan");
            }
            for (auto s = 0; s < ns; ++s) {
                for (auto &c : r.comps) {
                    if (c.id == seg[1 + 2 * s]) {
                        c.td = seg[2 + 2 * s] >> 4;
                        c.ta = seg[2 + 2 * s] & 15;
                    }
                }
            }
            auto hmax = 1, vmax = 1;
            for (const auto &c : r.comps) {
                hmax = std::max(hmax, c.h);
                vmax = std::max(vmax, c.v);
            }
            r.mcus_x = (r.width + 8 * hmax - 1) / (8 * hmax);
            r.mcus_y = (r.height + 8 * vmax - 1) / (8 * vmax);
            std::vector<detail::huffman_decoder_t> dcd, acd;
            for (auto &c : r.comps) {
                c.blocks_x = r.mcus_x * c.h;
                c.blocks_y = r.mcus_y * c.v;
                c.coef.assign(size_t(c.blocks_x) * c.blocks_y * 64, 0);
                dcd.emplace_back(r.dc.at(c.td));
                acd.emplace_back(r.ac.at(c.ta));
            }
            detail::bit_reader_t in(seg_end, end);
            std::vector<int> pred(r.comps.size(), 0);
            auto mcu = 0;
            for (auto my = 0; my < r.mcus_y; ++my) {
                for (auto mx = 0; mx < r.mcus_x; ++mx, ++mcu) {
                    if (0 < r.restart_interval && 0 < mcu && 0 == mcu % r.restart_interval) {
                        in.restart();
                        std::fill(pred.begin(), pred.end(), 0);
                    }
                    for (size_t ci = 0; ci < r.comps.size(); ++ci) {
                        auto &c = r.comps[ci];
                        for (auto by = 0; by < c.v; ++by) {
                            for (auto bx = 0; bx < c.h; ++bx) {
                                auto *blk = c.coef.data() +
                                            (size_t(my * c.v + by) * c.blocks_x + mx * c.h + bx) * 64;
                                const auto s = dcd[ci].decode(in);
                                pred[ci] += detail::extend(in.bits(s), s);
                                blk[0] = int16_t(pred[ci]);
                                for (auto k = 1; 64 > k;) {
                                    const auto rs = acd[ci].decode(in);
                                    const auto run = rs >> 4;
                                    const auto size = rs & 15;
                                    if (0 == size) {
                                        if (15 != run) {
                                            break; // EOB
                                        }
                                        k += 16; // ZRL
                                        continue;
                                    }
                                    k += run;
                                    if (63 < k) {
                                        HJPG_ERROR("AC run past the block");
                                    }
                                    blk[k++] = int16_t(detail::extend(in.bits(size), size));
                                }
                            }
                        }
                    }
                }
            }
            r.scan_bits = in.consumed();
            r.stuffed_bytes = in.stuffed();
            // the entropy-coded segment runs to the next marker that is not stuffing or RSTn
            const auto *q = seg_end;
            while (end > q + 1 && !(0xFF == q[0] && 0x00 != q[1] && !(0xD0 <= q[1] && 0xD7 >= q[1]))) {
                ++q;
            }
            r.scan_bytes = size_t(q - seg_end);
            p = q;
            continue;
        }
        p = seg_end;
    }
    return r;
}

/**
 * @brief Bits of the entropy-coded data of quantized blocks with the given tables (DC predicted in the
 *        order the blocks are given; no restart markers; no stuffing, no padding)
 * @param blocks n x 64 coefficients, zigzag order, absolute DC
 */
inline long long entropy_bits(const int16_t *blocks, size_t n, const std::array<int, 256> &dc_len,
                              const std::array<int, 256> &ac_len, int &pred)
{
    const auto category = [](int v) {
        auto a = std::abs(v);
        auto s = 0;
        while (a) {
            ++s;
            a >>= 1;
        }
        return s;
    };
    auto bits = 0LL;
    for (size_t b = 0; b < n; ++b) {
        const auto *blk = blocks + b * 64;
        const auto diff = blk[0] - pred;
        pred = blk[0];
        const auto s = category(diff);
        if (0 == dc_len[s]) {
            HJPG_ERROR("DC category not in the table");
        }
        bits += dc_len[s] + s;
        auto run = 0;
        for (auto k = 1; k < 64; ++k) {
            if (0 == blk[k]) {
                ++run;
                continue;
            }
            for (; 15 < run; run -= 16) {
                bits += ac_len[0xF0];
            }
            const auto sz = category(blk[k]);
            const auto sym = (run << 4) | sz;
            if (0 == ac_len[sym]) {
                HJPG_ERROR("AC symbol not in the table");
            }
            bits += ac_len[sym] + sz;
            run = 0;
        }
        if (0 < run) {
            bits += ac_len[0x00];
        }
    }
    return bits;
}

} // namespace nvjpeg
} // namespace HJPG
