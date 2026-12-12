/**
 * @file decoder_bench.cpp
 * @brief Decoder step D4: hjpg's decoder (D2 + D3) against nvJPEG's four decode paths, the same files, by image size
 *
 * The files: nvJPEG's CUDA encoder (4:2:0, baseline, standard Huffman tables) of nvjpeg_ref.hpp's test pictures (as
 * tst/benchmark.cpp), at each quality. Timing as benchmark.cpp: --rounds alternating rounds, each op after a
 * --cool-down-ms idle pause and a warm-up, then --iterations timed calls between events; "best," = the best round.
 *   hjpg        D2 + D3: the files already in device memory -> RGB in device memory (D2's sync passes read a counter
 *               on the host, so the call is synchronous; the round trips are in the time)
 *   hjpg_h2d    the same plus the copy of the files from pinned host memory (what nvJPEG's calls include)
 *   hjpg_planes D2 + D3's transform: up to the Y / Cb / Cr planes (no upsampling or colour; what jpeggpu outputs)
 *   d2, d3      the two steps alone (d3 on d2's coefficients)
 *   colour      D3's colour kernel alone (planes -> RGB; added to jpeggpu's time to planes for an RGB comparison)
 *   hardware, batched, gpu, hybrid   nvJPEG (nvjpeg_ref.hpp decoder_t: host bitstreams in, device RGB out)
 *   hardware_yuv, batched_yuv        nvJPEG's two batched paths with NVJPEG_OUTPUT_YUV: the Y / Cb / Cr planes at
 *               the file's sampling, no upsampling or colour (the counterpart of hjpg_planes and jpeggpu)
 * The host parse (dec_plan_t::build: markers, tables, restart segments, the batch's descriptors) is timed apart
 * ("parse," lines, best of --rounds), as nvJPEG's own parse is inside its calls.
 * Check (not a test): hjpg's RGB against nvJPEG hardware's ("check," lines: max difference, PSNR), and every segment
 * of every file decoded (status OK).
 *
 *     ./bin/test_decoder_bench
 *     ./bin/test_decoder_bench --sizes=1920x1080 --batches=64 --qualities=75 --ops=hjpg,hardware
 */

#include <common.hpp>
#include <dec_entropy.hpp>
#include <dec_transform.hpp>
#include <probe_transform.hpp>

#include "nvjpeg_ref.hpp"
#include "test_utils.hpp"

#include <QCoreApplication>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    HJPG::options_t options("hjpg decoder (D2 + D3) against nvJPEG's decode paths");
    options.add("sizes", "comma separated WIDTHxHEIGHT",
                "256x256,512x512,1024x768,1280x720,1920x1080,2560x1440,3840x2160,7680x4320")
        .add("batches", "comma separated batch sizes", "1,16,64")
        .add("qualities", "comma separated qualities", "75,95")
        .add("ops", "comma separated: hjpg, hjpg_h2d, hjpg_planes, d2, d3, hardware, batched, gpu, hybrid",
             "hjpg,hjpg_h2d,hjpg_planes,d2,d3,colour,hardware,batched,gpu,hybrid,hardware_yuv,batched_yuv")
        .add("rounds", "alternating rounds per configuration", 3)
        .add("iterations", "timed calls per op and round", 10)
        .add("warm-ups", "untimed calls before the warm-up period", 2)
        .add("warm-up-ms", "untimed calls for at least this long", 200)
        .add("cool-down-ms", "idle pause before every op's series", 1000)
        .add("max-mib", "skip configurations whose buffers exceed this (0: half the free device memory)", 0)
        .add("seed", "picture seed", 7)
        .add("subseq-bits", "D2's subsequence length in bits (0: automatic)", 0);
    options.parse(app);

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
        nvj::encoder_t enc(stream);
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
                    const auto pic = nvj::test_picture(width, height, pitch, seed + unsigned(i % 4));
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
                              << plan->subs << ",blocks," << plan->blocks << std::endl;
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
                        std::cout << "check," << width << "," << height << "," << batch << "," << quality
                                  << ",bad_segments," << bad << ",against," << against << ",max_diff," << max_diff
                                  << ",psnr_db," << fmt(psnr, 2) << std::endl;
                    }
                    std::map<std::string, HJPG::stat_t> best;
                    for (auto round = 0; round < rounds; ++round) {
                        for (const auto &op : ops) {
                            std::function<void()> call;
                            if ("hjpg" == op) {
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
