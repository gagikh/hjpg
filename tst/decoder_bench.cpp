/**
 * @file decoder_bench.cpp
 * @brief Decoder step D4: hjpg's decoder (D2 + D3) against nvJPEG's four decode paths, the same files, by image size
 *
 * The files: nvJPEG's CUDA encoder (4:2:0, baseline, standard Huffman tables) of nvjpeg_ref.hpp's test pictures (as
 * tst/benchmark.cpp), at each quality. Timing as benchmark.cpp: --rounds alternating rounds, each op after a
 * --cool-down-ms idle pause and a warm-up, then --iterations timed calls between events; "best," = the best round.
 *   hjpg        D2 + D3: the files already in device memory -> RGB in device memory (D2's sync passes read a counter
 *               on the host, so the call is synchronous; the round trips are in the time)
 *   hjpg_h2d    the same plus the copy of the files from pinned host memory
 *   hjpg_e2e    end to end, the inputs and outputs of nvJPEG's calls: the files in host memory (one buffer each) ->
 *               RGB in device memory: decoder_t::decode (the host parse on the CPUs of the process, the copy into
 *               pinned staging and the upload, D3's descriptors, D2, D3); "e2e_host," lines: its host parts
 *   h2d_pinned, h2d_pageable, h2d_perfile   the upload of the files alone, from their host buffers (pageable, as
 *               hjpg_e2e's inputs) into the device file buffer: memcpy of all into pinned staging then one copy /
 *               cudaMemcpyAsync per file straight from the pageable buffers (the driver stages them) / per file a
 *               memcpy into pinned staging followed at once by its asynchronous copy
 *   hjpg_planes D2 + D3's transform: up to the Y / Cb / Cr planes (no upsampling or colour; what jpeggpu outputs)
 *   d2, d3      the two steps alone (d3 on d2's coefficients)
 *   colour      D3's colour kernel alone (planes -> RGB; added to jpeggpu's time to planes for an RGB comparison)
 *   hardware, batched, gpu, hybrid   nvJPEG (nvjpeg_ref.hpp decoder_t: host bitstreams in, device RGB out)
 *   hardware_yuv, batched_yuv        nvJPEG's two batched paths with NVJPEG_OUTPUT_YUV: the Y / Cb / Cr planes at
 *               the file's sampling, no upsampling or colour (the counterpart of hjpg_planes and jpeggpu)
 * The host parse of the other hjpg ops (dec_plan_t::build: markers, tables, restart segments) is timed apart
 * ("parse," lines, best of --rounds); nvJPEG's own parse is inside its calls, as hjpg's is inside hjpg_e2e.
 * Check (not a test): hjpg's RGB against nvJPEG hardware's ("check," lines: max difference, PSNR), and every segment
 * of every file decoded (status OK).
 *
 *     ./bin/test_decoder_bench
 *     ./bin/test_decoder_bench --sizes=1920x1080 --batches=64 --qualities=75 --ops=hjpg,hardware
 */

#include <common.hpp>
#include <dec_entropy.hpp>
#include <dec_transform.hpp>
#include <decoder.hpp>
#include <probe_transform.hpp>

#include "nvjpeg_ref.hpp"
#include "test_utils.hpp"

#include <QCoreApplication>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace nvj = HJPG::nvjpeg;

namespace {

/// nvJPEG's batched decode (hardware engines or the default GPU path) to planes: NVJPEG_OUTPUT_YUV
class nv_yuv_t
{
public:
    nv_yuv_t(bool hardware, cudaStream_t stream) : m_stream(stream)
    {
        const auto s = nvjpegCreateEx(hardware ? NVJPEG_BACKEND_HARDWARE : NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, 0, &m_handle);
        if (NVJPEG_STATUS_SUCCESS != s) {
            m_handle = nullptr;
            return;
        }
        NVJPEG_CHECK(nvjpegJpegStateCreate(m_handle, &m_state));
    }
    ~nv_yuv_t()
    {
        if (m_planes) cudaFree(m_planes);
        if (m_state) nvjpegJpegStateDestroy(m_state);
        if (m_handle) nvjpegDestroy(m_handle);
    }
    nv_yuv_t(const nv_yuv_t &) = delete;
    nv_yuv_t &operator=(const nv_yuv_t &) = delete;

    bool available() const { return nullptr != m_handle; }

    /// 4:2:0 files of @p width x @p height: Y full size, Cb and Cr halved (rounded up), one buffer per batch
    void decode(const std::vector<const uint8_t *> &data, const std::vector<size_t> &lengths, int width, int height)
    {
        const auto batch = int(data.size());
        const auto cw = size_t(width + 1) / 2, ch = size_t(height + 1) / 2;
        const auto per_image = size_t(width) * height + 2 * cw * ch;
        if (batch != m_batch || per_image != m_per_image) {
            if (m_planes) CUDA_CHECK(cudaFree(m_planes));
            CUDA_CHECK(cudaMalloc(&m_planes, per_image * batch));
            NVJPEG_CHECK(nvjpegDecodeBatchedInitialize(m_handle, m_state, batch, 1, NVJPEG_OUTPUT_YUV));
            m_dest.assign(batch, nvjpegImage_t{});
            for (auto i = 0; i < batch; ++i) {
                auto *p = m_planes + per_image * i;
                m_dest[i].channel[0] = p;
                m_dest[i].pitch[0] = unsigned(width);
                m_dest[i].channel[1] = p + size_t(width) * height;
                m_dest[i].pitch[1] = unsigned(cw);
                m_dest[i].channel[2] = p + size_t(width) * height + cw * ch;
                m_dest[i].pitch[2] = unsigned(cw);
            }
            m_batch = batch;
            m_per_image = per_image;
        }
        NVJPEG_CHECK(nvjpegDecodeBatched(m_handle, m_state, data.data(), lengths.data(), m_dest.data(), m_stream));
    }

private:
    cudaStream_t m_stream = nullptr;
    nvjpegHandle_t m_handle = nullptr;
    nvjpegJpegState_t m_state = nullptr;
    uint8_t *m_planes = nullptr;
    std::vector<nvjpegImage_t> m_dest;
    int m_batch = 0;
    size_t m_per_image = 0;
};

} // namespace

std::vector<std::string> split(const std::string &s, char sep)
{
    std::vector<std::string> out;
    std::stringstream in(s);
    for (std::string item; std::getline(in, item, sep);) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

std::string fmt(double v, int digits)
{
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << v;
    return s.str();
}

/**
 * @brief --mixed=1: one batch per --batches value whose file i has size --sizes[i % sizes] (synthetic or --pictures),
 *        nvJPEG's encoder at each --qualities; hjpg end to end (decoder_t) against nvJPEG's hardware decoder, which
 *        writes every image at the largest pitch. Lines as the same-size ones, with width and height 0.
 */
void mixed_bench(const HJPG::options_t &options, const std::vector<std::string> &ops,
                 std::map<std::string, std::unique_ptr<nvj::decoder_t>> &nv, nvj::encoder_t &enc, cudaStream_t stream,
                 unsigned seed)
{
    std::vector<std::pair<int, int>> sizes;
    for (const auto &t : split(options.get_string("sizes"), ',')) {
        const auto x = t.find('x');
        sizes.emplace_back(std::stoi(t.substr(0, x)), std::stoi(t.substr(x + 1)));
    }
    const auto pictures = options.get_string("pictures");
    auto max_pitch = size_t(0), max_bytes = size_t(0);
    for (const auto &[w, h] : sizes) {
        max_pitch = std::max(max_pitch, HJPG::dec_transform_t::rgb_pitch(w));
        max_bytes = std::max(max_bytes, HJPG::dec_transform_t::rgb_pitch(w) * size_t(h));
    }
    const auto rounds = options.get_int("rounds");
    for (const auto batch_l : options.get_list("batches")) {
        const auto batch = int(batch_l);
        for (const auto quality_l : options.get_list("qualities")) {
            const auto quality = int(quality_l);
            enc.set_quality(quality);
            // each file on its own: upload the picture, encode one image, read the bitstream back
            std::vector<std::vector<uint8_t>> files(batch);
            std::vector<const uint8_t *> data(batch);
            std::vector<size_t> lengths(batch);
            auto total = 0.0, pixels = 0.0;
            uint8_t *one = nullptr;
            CUDA_CHECK(cudaMalloc(&one, max_bytes));
            for (auto i = 0; i < batch; ++i) {
                const auto [w, h] = sizes[i % sizes.size()];
                const auto pitch = HJPG::dec_transform_t::rgb_pitch(w);
                const auto pic = nvj::picture(pictures, w, h, pitch, seed, i);
                CUDA_CHECK(cudaMemcpy(one, pic.data(), pitch * h, cudaMemcpyHostToDevice));
                enc.encode(one, w, h, pitch, pitch * h, 1);
                files[i] = enc.bitstream(0);
                data[i] = files[i].data();
                lengths[i] = files[i].size();
                total += double(lengths[i]);
                pixels += double(w) * h;
            }
            cudaFree(one);
            uint8_t *nv_out = nullptr;
            CUDA_CHECK(cudaMalloc(&nv_out, max_bytes * batch));
            HJPG::decoder_t e2e(stream, options.get_int("subseq-bits"), options.get_int("threads"));
            if (0 <= options.get_long("split-kib")) {
                e2e.set_split_bytes(size_t(options.get_long("split-kib")) << 10);
            }
            const auto hjpg_e2e = [&] { e2e.decode(data.data(), lengths.data(), size_t(batch)); };
            // check: every segment decoded
            hjpg_e2e();
            long long bad = 0;
            for (size_t p = 0; p < e2e.parts(); ++p) {
                std::vector<int> st(e2e.segments(p));
                CUDA_CHECK(cudaMemcpy(st.data(), e2e.status(p), st.size() * sizeof(int), cudaMemcpyDeviceToHost));
                bad += std::count_if(st.begin(), st.end(), [](int v) { return 0 != v; });
            }
            std::cout << "check_mixed,sizes," << sizes.size() << "," << batch << "," << quality << ",bad_segments,"
                      << bad << ",parts," << e2e.parts() << std::endl;
            std::map<std::string, HJPG::stat_t> best;
            for (auto round = 0; round < rounds; ++round) {
                for (const auto &op : ops) {
                    std::function<void()> call;
                    if ("hjpg_e2e" == op) {
                        call = hjpg_e2e;
                    } else if (nv.count(op)) {
                        auto *dec = nv[op].get();
                        call = [&, dec] { dec->decode(data, lengths, nv_out, max_pitch, max_bytes); };
                    } else {
                        continue;
                    }
                    const auto s = HJPG::time_calls(call, stream, options.get_int("warm-ups"),
                                                    options.get_int("warm-up-ms"), options.get_int("iterations"),
                                                    options.get_int("cool-down-ms"));
                    std::cout << "bench," << op << ",0,0," << batch << "," << quality << "," << round << ","
                              << fmt(s.median, 4) << std::endl;
                    if (!best.count(op) || s.median < best[op].median) {
                        best[op] = s;
                    }
                }
            }
            for (const auto &[op, s] : best) {
                const auto sec = s.median * 1e-3;
                const auto hw_ms = best.count("hardware") ? best["hardware"].median : 0.0;
                std::cout << "best," << op << ",0,0," << batch << "," << quality << ",ms," << fmt(s.median, 4)
                          << ",images_per_s," << fmt(batch / sec, 1) << ",jpeg_mb_per_s," << fmt(total / sec * 1e-6, 1)
                          << ",bytes_per_image," << fmt(total / batch, 0) << ",speedup_vs_hardware,"
                          << (0 < hw_ms ? fmt(hw_ms / s.median, 2) : std::string("-")) << ",gpix_per_s,"
                          << fmt(pixels / sec * 1e-9, 3) << std::endl;
            }
            cudaFree(nv_out);
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    HJPG::options_t options("hjpg decoder (D2 + D3) against nvJPEG's decode paths");
    options.add("sizes", "comma separated WIDTHxHEIGHT",
                "256x256,512x512,1024x768,1280x720,1920x1080,2560x1440,3840x2160,7680x4320")
        .add("batches", "comma separated batch sizes", "1,16,64")
        .add("qualities", "comma separated qualities", "75,95")
        .add("ops", "comma separated: hjpg_e2e, hjpg, hjpg_h2d, hjpg_planes, d2, d3, colour, hardware, batched, gpu, "
                    "hybrid, hardware_yuv, batched_yuv",
             "hjpg_e2e,hjpg,hjpg_h2d,hjpg_planes,d2,d3,colour,hardware,batched,gpu,hybrid,hardware_yuv,batched_yuv")
        .add("rounds", "alternating rounds per configuration", 3)
        .add("iterations", "timed calls per op and round", 10)
        .add("warm-ups", "untimed calls before the warm-up period", 2)
        .add("warm-up-ms", "untimed calls for at least this long", 200)
        .add("cool-down-ms", "idle pause before every op's series", 1000)
        .add("max-mib", "skip configurations whose buffers exceed this (0: half the free device memory)", 0)
        .add("seed", "picture seed", 7)
        .add("distinct", "synthetic pictures a batch cycles through", 4)
        .add("sampling", "the files' chroma sampling (nvJPEG's encoder): 420, 422, 444 or gray", "420")
        .add("restart", "the files' restart interval in MCUs (0: none)", 0)
        .add("optimized", "1: Huffman tables optimized per file (0: the standard tables)", 0)
        .add("mixed", "1: one batch of --batches files whose sizes cycle through --sizes (hjpg_e2e, hardware)", 0)
        .add("pictures", "real pictures instead of the synthetic ones: a directory with WIDTHxHEIGHT/*.ppm "
                         "(py/prepare_pictures.py)", "")
        .add("subseq-bits", "D2's subsequence length in bits (0: automatic)", 0)
        .add("threads", "hjpg_e2e's host parse threads (0: the CPUs of the process)", 0)
        .add("split-kib", "hjpg_e2e: batches of at least this many KiB in two overlapped parts (-1: the default, "
                          "decoder_t::SPLIT_BYTES)", -1);
    options.parse(app);
    const auto pictures = options.get_string("pictures");

    try {
        HJPG::print_build_config(std::cerr);
        HJPG::report_device_capabilities();
        std::string why;
        if (!HJPG::probe_transform_t::available(why)) {
            std::cout << "skip: hjpg: " << why << std::endl;
            return 0;
        }
        std::cout << "nvJPEG " << nvj::version() << std::endl;
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto ops = split(options.get_string("ops"), ',');
        const auto rounds = options.get_int("rounds");
        const auto iterations = options.get_int("iterations");
        const auto warm_ups = options.get_int("warm-ups");
        const auto warm_up_ms = options.get_int("warm-up-ms");
        const auto cool_down_ms = options.get_int("cool-down-ms");
        auto max_bytes = size_t(options.get_long("max-mib")) << 20;
        if (0 == max_bytes) {
            // the buffers counted below, about as much again inside the codecs (coefficients, planes, staging)
            size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            max_bytes = free_bytes / 2;
        }
        const auto seed = unsigned(options.get_int("seed"));
        nvj::synthetic_pictures() = options.get_int("distinct");
        nvj::encoder_t enc(stream);
        {
            const auto s = options.get_string("sampling");
            enc.set_sampling("444" == s ? NVJPEG_CSS_444 : "422" == s ? NVJPEG_CSS_422 : "gray" == s ? NVJPEG_CSS_GRAY
                                                                                                    : NVJPEG_CSS_420);
            enc.set_restart(options.get_int("restart"));
            enc.set_optimized_huffman(0 != options.get_int("optimized"));
            std::cout << "files,sampling," << s << ",restart," << options.get_int("restart") << ",optimized,"
                      << options.get_int("optimized") << ",distinct," << nvj::synthetic_pictures() << std::endl;
        }
        std::map<std::string, std::unique_ptr<nvj::decoder_t>> nv;
        for (const auto b : {nvj::backend_t::hardware, nvj::backend_t::batched, nvj::backend_t::gpu, nvj::backend_t::hybrid}) {
            const std::string name = nvj::backend_name(b);
            if (std::find(ops.begin(), ops.end(), name) == ops.end()) {
                continue;
            }
            auto d = std::make_unique<nvj::decoder_t>(b, stream);
            if (!d->available(why)) {
                std::cout << "skip: " << name << ": " << why << std::endl;
                continue;
            }
            nv[name] = std::move(d);
        }
        std::map<std::string, std::unique_ptr<nv_yuv_t>> nv_yuv;
        for (const auto &name : {std::string("hardware_yuv"), std::string("batched_yuv")}) {
            if (std::find(ops.begin(), ops.end(), name) == ops.end()) {
                continue;
            }
            auto d = std::make_unique<nv_yuv_t>("hardware_yuv" == name, stream);
            if (!d->available()) {
                std::cout << "skip: " << name << ": no such nvJPEG backend here" << std::endl;
                continue;
            }
            nv_yuv[name] = std::move(d);
        }

        std::cout << "bench,op,width,height,batch,quality,round,ms_median,images_per_s,mpix_per_s,jpeg_mb_per_s,"
                     "bytes_per_image,mhz_cool,mhz_hot"
                  << std::endl;
        if (options.get_int("mixed")) {
            mixed_bench(options, ops, nv, enc, stream, seed);
            cudaStreamDestroy(stream);
            return 0;
        }
        for (const auto &size_text : split(options.get_string("sizes"), ',')) {
            const auto x = size_text.find('x');
            const auto width = std::stoi(size_text.substr(0, x));
            const auto height = std::stoi(size_text.substr(x + 1));
            const auto pitch = HJPG::dec_transform_t::rgb_pitch(width);
            const auto image_bytes = pitch * height;
            for (const auto batch_l : options.get_list("batches")) {
                const auto batch = int(batch_l);
                // RGB outputs (hjpg + one nvJPEG), coefficients (1.5 samples / pixel at 4:2:0, 2 B each), planes
                const auto need = 2 * image_bytes * batch + size_t(width + 16) * (height + 16) * 5 * batch;
                if (need > max_bytes) {
                    std::cout << "skip," << width << "x" << height << ",batch " << batch << ": " << (need >> 20)
                              << " MiB > --max-mib" << std::endl;
                    continue;
                }
                uint8_t *rgb = nullptr;
                CUDA_CHECK(cudaMalloc(&rgb, image_bytes * batch));
                for (auto i = 0; i < batch; ++i) {
                    const auto pic = nvj::picture(pictures, width, height, pitch, seed, i);
                    CUDA_CHECK(cudaMemcpy(rgb + i * image_bytes, pic.data(), image_bytes, cudaMemcpyHostToDevice));
                }
                uint8_t *nv_out = nullptr;
                CUDA_CHECK(cudaMalloc(&nv_out, image_bytes * batch));
                for (const auto quality_l : options.get_list("qualities")) {
                    const auto quality = int(quality_l);
                    enc.set_quality(quality);
                    enc.encode(rgb, width, height, pitch, image_bytes, batch);
                    std::vector<std::vector<uint8_t>> files(batch);
                    std::vector<const uint8_t *> data(batch);
                    std::vector<size_t> lengths(batch);
                    auto total = 0.0;
                    for (auto i = 0; i < batch; ++i) {
                        files[i] = enc.bitstream(i);
                        data[i] = files[i].data();
                        lengths[i] = files[i].size();
                        total += double(files[i].size());
                    }
                    const auto bytes_per_image = total / batch;
                    // host parse, best of rounds
                    auto parse_ms = 1e30;
                    std::unique_ptr<HJPG::dec_plan_t> plan;
                    for (auto r = 0; r < std::max(1, rounds); ++r) {
                        const auto t0 = std::chrono::steady_clock::now();
                        plan = std::make_unique<HJPG::dec_plan_t>(HJPG::dec_plan_t::build(files, options.get_int("subseq-bits")));
                        const auto t1 = std::chrono::steady_clock::now();
                        parse_ms = std::min(parse_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }
                    std::cout << "parse," << width << "," << height << "," << batch << "," << quality << ",ms,"
                              << fmt(parse_ms, 4) << ",segments," << plan->segments.size() << ",subsequences,"
                              << plan->subs << ",blocks," << plan->blocks << ",host_threads,"
                              << HJPG::dec_plan_t::host_threads() << std::endl;
                    HJPG::decoder_t e2e(stream, options.get_int("subseq-bits"), options.get_int("threads"));
                    if (0 <= options.get_long("split-kib")) {
                        e2e.set_split_bytes(size_t(options.get_long("split-kib")) << 10);
                    }
                    HJPG::dec_entropy_t::device_t ent(*plan);
                    HJPG::dec_transform_t::device_t tr(*plan);
                    uint8_t *pinned = nullptr;
                    CUDA_CHECK(cudaMallocHost(&pinned, plan->data.size()));
                    std::copy(plan->data.begin(), plan->data.end(), pinned);
                    const auto d2 = [&] { HJPG::dec_entropy_t::run(*plan, ent, stream); };
                    const auto d3 = [&] { HJPG::dec_transform_t::launch(ent.coef, tr, stream); };
                    const auto colour = [&] { HJPG::dec_transform_t::launch_colour(tr, stream); };
                    const auto hjpg = [&] {
                        d2();
                        d3();
                    };
                    const auto hjpg_planes = [&] {
                        d2();
                        HJPG::dec_transform_t::launch(ent.coef, tr, stream, false);
                    };
                    const auto hjpg_h2d = [&] {
                        CUDA_CHECK(cudaMemcpyAsync(ent.files, pinned, plan->data.size(), cudaMemcpyHostToDevice, stream));
                        hjpg();
                    };
                    const auto hjpg_e2e = [&] { e2e.decode(data.data(), lengths.data(), size_t(batch)); };
                    // the upload alone, three ways (the files at the plan's offsets of the device file buffer)
                    const auto h2d_pinned = [&] {
                        for (auto i = 0; i < batch; ++i) {
                            std::memcpy(pinned + plan->files[i].offset, data[i], lengths[i]);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(ent.files, pinned, plan->data.size(), cudaMemcpyHostToDevice, stream));
                    };
                    const auto h2d_pageable = [&] {
                        for (auto i = 0; i < batch; ++i) {
                            CUDA_CHECK(cudaMemcpyAsync(ent.files + plan->files[i].offset, data[i], lengths[i],
                                                       cudaMemcpyHostToDevice, stream));
                        }
                    };
                    const auto h2d_perfile = [&] {
                        for (auto i = 0; i < batch; ++i) {
                            std::memcpy(pinned + plan->files[i].offset, data[i], lengths[i]);
                            CUDA_CHECK(cudaMemcpyAsync(ent.files + plan->files[i].offset, pinned + plan->files[i].offset,
                                                       lengths[i], cudaMemcpyHostToDevice, stream));
                        }
                    };
                    // the files pinned in place (cudaHostRegister) and copied by DMA alone, no host copy; unregistered
                    // after the copies (a file sharing a page with one already registered is copied as it is)
                    const auto h2d_register = [&] {
                        std::vector<char> registered(batch, 0);
                        for (auto i = 0; i < batch; ++i) {
                            registered[i] = cudaSuccess == cudaHostRegister(const_cast<uint8_t *>(data[i]), lengths[i],
                                                                            cudaHostRegisterReadOnly);
                            if (!registered[i]) {
                                cudaGetLastError();
                            }
                            CUDA_CHECK(cudaMemcpyAsync(ent.files + plan->files[i].offset, data[i], lengths[i],
                                                       cudaMemcpyHostToDevice, stream));
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        for (auto i = 0; i < batch; ++i) {
                            if (registered[i]) {
                                CUDA_CHECK(cudaHostUnregister(const_cast<uint8_t *>(data[i])));
                            }
                        }
                    };
                    // check: every segment decoded, RGB against nvJPEG hardware (or the first nvJPEG path there is)
                    hjpg();
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    {
                        std::vector<int> status(ent.segments_n);
                        CUDA_CHECK(cudaMemcpy(status.data(), ent.status, status.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        const auto bad = std::count_if(status.begin(), status.end(), [](int s) { return 0 != s; });
                        auto max_diff = -1;
                        auto psnr = 0.0;
                        std::string against = "-";
                        if (!nv.empty()) {
                            auto &ref = nv.count("hardware") ? *nv["hardware"] : *nv.begin()->second;
                            against = nvj::backend_name(ref.backend());
                            ref.decode(data, lengths, nv_out, pitch, image_bytes);
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            std::vector<uint8_t> a(image_bytes), b(image_bytes);
                            auto se = 0.0;
                            max_diff = 0;
                            for (auto i = 0; i < batch; ++i) {
                                CUDA_CHECK(cudaMemcpy(a.data(), tr.rgb + tr.out_offset[i], image_bytes, cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(b.data(), nv_out + i * image_bytes, image_bytes, cudaMemcpyDeviceToHost));
                                for (auto y = 0; y < height; ++y) {
                                    for (auto k = 0; k < 3 * width; ++k) {
                                        const auto e = std::abs(int(a[y * pitch + k]) - int(b[y * pitch + k]));
                                        max_diff = std::max(max_diff, e);
                                        se += double(e) * e;
                                    }
                                }
                            }
                            psnr = 0 == se ? 99.0 : 10 * std::log10(255.0 * 255.0 * 3.0 * width * height * batch / se);
                        }
                        // hjpg_e2e: the same RGB bytes as the step path, every segment decoded
                        const auto has_e2e = std::find(ops.begin(), ops.end(), "hjpg_e2e") != ops.end();
                        if (has_e2e) {
                            hjpg_e2e();
                        }
                        long long e2e_bad = 0;
                        for (size_t p = 0; has_e2e && p < e2e.parts(); ++p) {
                            std::vector<int> e2e_status(e2e.segments(p));
                            CUDA_CHECK(cudaMemcpy(e2e_status.data(), e2e.status(p), e2e_status.size() * sizeof(int),
                                                  cudaMemcpyDeviceToHost));
                            e2e_bad += std::count_if(e2e_status.begin(), e2e_status.end(), [](int v) { return 0 != v; });
                        }
                        {
                            std::vector<uint8_t> a(image_bytes), b(image_bytes);
                            for (auto i = 0; has_e2e && i < batch; ++i) {
                                CUDA_CHECK(cudaMemcpy(a.data(), tr.rgb + tr.out_offset[i], image_bytes, cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(b.data(), e2e.image(i), image_bytes, cudaMemcpyDeviceToHost));
                                for (auto y = 0; y < height; ++y) {
                                    e2e_bad += 0 != std::memcmp(a.data() + y * pitch, b.data() + y * pitch, 3 * size_t(width));
                                }
                            }
                        }
                        std::cout << "check," << width << "," << height << "," << batch << "," << quality
                                  << ",bad_segments," << bad << ",against," << against << ",max_diff," << max_diff
                                  << ",psnr_db," << fmt(psnr, 2) << ",e2e_bad," << (has_e2e ? std::to_string(e2e_bad) : "-")
                                  << std::endl;
                    }
                    std::map<std::string, HJPG::stat_t> best;
                    for (auto round = 0; round < rounds; ++round) {
                        for (const auto &op : ops) {
                            std::function<void()> call;
                            if ("hjpg_e2e" == op) {
                                call = hjpg_e2e;
                            } else if ("h2d_pinned" == op) {
                                call = h2d_pinned;
                            } else if ("h2d_pageable" == op) {
                                call = h2d_pageable;
                            } else if ("h2d_perfile" == op) {
                                call = h2d_perfile;
                            } else if ("h2d_register" == op) {
                                call = h2d_register;
                            } else if ("hjpg" == op) {
                                call = hjpg;
                            } else if ("hjpg_planes" == op) {
                                call = hjpg_planes;
                            } else if ("hjpg_h2d" == op) {
                                call = hjpg_h2d;
                            } else if ("d2" == op) {
                                call = d2;
                            } else if ("d3" == op) {
                                call = d3;
                            } else if ("colour" == op) {
                                call = colour;
                            } else if (nv_yuv.count(op)) {
                                auto *dec = nv_yuv[op].get();
                                call = [&, dec] { dec->decode(data, lengths, width, height); };
                            } else if (nv.count(op)) {
                                auto *dec = nv[op].get();
                                call = [&, dec] { dec->decode(data, lengths, nv_out, pitch, image_bytes); };
                            } else {
                                continue;
                            }
                            const auto s = HJPG::time_calls(call, stream, warm_ups, warm_up_ms, iterations, cool_down_ms);
                            const auto sec = s.median * 1e-3;
                            std::cout << "bench," << op << "," << width << "," << height << "," << batch << "," << quality
                                      << "," << round << "," << fmt(s.median, 4) << "," << fmt(batch / sec, 1) << ","
                                      << fmt(double(width) * height * batch / sec * 1e-6, 1) << ","
                                      << fmt(total / sec * 1e-6, 1) << "," << fmt(bytes_per_image, 0) << ","
                                      << fmt(s.mhz_cool, 0) << "," << fmt(s.mhz_hot, 0) << std::endl;
                            if (!best.count(op) || s.median < best[op].median) {
                                best[op] = s;
                            }
                            if ("hjpg_e2e" == op) {
                                // its host parts in the last call, and a wall-clock check of the event timing
                                const auto t = e2e.times();
                                std::vector<double> wall;
                                for (auto k = 0; k < 5; ++k) {
                                    const auto w0 = std::chrono::steady_clock::now();
                                    hjpg_e2e();
                                    wall.push_back(std::chrono::duration<double, std::milli>(
                                                       std::chrono::steady_clock::now() - w0).count());
                                }
                                std::sort(wall.begin(), wall.end());
                                std::cout << "e2e_host," << width << "," << height << "," << batch << "," << quality
                                          << "," << round << ",parse_ms," << fmt(t.parse_ms, 4) << ",upload_ms,"
                                          << fmt(t.upload_ms, 4) << ",setup_ms,"
                                          << fmt(t.setup_ms, 4) << ",wall_median_ms," << fmt(wall[2], 4)
                                          << ",threads," << (options.get_int("threads") ? options.get_int("threads")
                                                                                        : HJPG::dec_plan_t::host_threads())
                                          << ",subseq_bits," << e2e.plan().subseq_bits << ",parts," << e2e.parts()
                                          << std::endl;
                            }
                        }
                    }
                    for (const auto &[op, s] : best) {
                        const auto sec = s.median * 1e-3;
                        const auto hw_ms = best.count("hardware") ? best["hardware"].median : 0.0;
                        std::cout << "best," << op << "," << width << "," << height << "," << batch << "," << quality
                                  << ",ms," << fmt(s.median, 4) << ",images_per_s," << fmt(batch / sec, 1)
                                  << ",jpeg_mb_per_s," << fmt(total / sec * 1e-6, 1) << ",bytes_per_image,"
                                  << fmt(bytes_per_image, 0) << ",speedup_vs_hardware,"
                                  << (0 < hw_ms ? fmt(hw_ms / s.median, 2) : std::string("-")) << ",gpix_per_s,"
                                  << fmt(double(width) * height * batch / sec * 1e-9, 3) << std::endl;
                    }
                    cudaFreeHost(pinned);
                }
                cudaFree(rgb);
                cudaFree(nv_out);
            }
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
