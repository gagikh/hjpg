/**
 * @file nvjpeg_baseline.cpp
 * @brief Phase 0 (context.txt, next steps): nvJPEG's throughput on this GPU, the numbers hjpg has to beat
 *
 * Encode: nvJPEG's CUDA encoder (H100 has no hardware encoder), RGB on the device in, bitstreams on the
 * device out (nvjpegEncodeRetrieveBitstreamDevice): the same end points as hjpg's encoder. Decode: the four
 * paths of nvjpeg_ref.hpp (hardware = the H100's NVJPG engines, batched, gpu, hybrid), host bitstreams in,
 * interleaved RGB on the device out.
 *
 * Timing as in hfft (docs/guide testing chapter): every configuration runs --rounds rounds; in each round
 * every op runs once in turn (alternating, so a clock drift hits all of them alike), each after a
 * --cool-down-ms idle pause and a warm-up, then --iterations timed calls between events. The GPU clock is
 * not locked on the cluster: the SM clock after the cool-down and after the timed calls goes into the
 * table (mhz_cool, mhz_hot). hjpg's encoder joins the ops as "hjpg" once it is end to end (step 5).
 *
 *     ./bin/test_nvjpeg_baseline --results=nvjpeg_baseline
 *     ./bin/test_nvjpeg_baseline --sizes=3840x2160 --batches=1,64 --ops=encode,hardware --rounds=5
 *     ./bin/test_nvjpeg_baseline --images=/path/to/jpegs     (real photos, cropped / mirror-tiled to each size)
 *
 * Writes <results>/nvjpeg_baseline.csv (results.hpp); prints one line per op and round and a summary of the
 * best round. Configurations over --max-mib of buffers are skipped with a "skip:" line.
 */

#include <common.hpp>

#include "nvjpeg_ref.hpp"
#include "results.hpp"
#include "test_utils.hpp"

#include <QCoreApplication>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

/// not "nv": CCCL (cuda_fp16.h) has a global namespace nv
namespace nvj = HJPG::nvjpeg;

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

/// "1920x1080" -> {1920, 1080}
std::pair<int, int> parse_size(const std::string &s)
{
    const auto x = s.find('x');
    if (std::string::npos == x) {
        HJPG_ERROR("size " + s + " is not WIDTHxHEIGHT");
    }
    return {std::stoi(s.substr(0, x)), std::stoi(s.substr(x + 1))};
}

/// Source photos (--images): every .jpg / .jpeg of a folder, decoded once by nvJPEG to host RGB
struct photo_t
{
    int width = 0, height = 0;
    std::vector<uint8_t> rgb; ///< rows of 3 width bytes
};

std::vector<photo_t> load_photos(const std::string &dir, cudaStream_t stream)
{
    std::vector<photo_t> photos;
    if (dir.empty()) {
        return photos;
    }
    std::vector<std::filesystem::path> paths;
    for (const auto &e : std::filesystem::directory_iterator(dir)) {
        auto ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (".jpg" == ext || ".jpeg" == ext) {
            paths.push_back(e.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    nvjpegHandle_t handle = nullptr;
    NVJPEG_CHECK(nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, 0, &handle));
    nvj::decoder_t dec(nvj::backend_t::gpu, stream);
    for (const auto &path : paths) {
        std::ifstream f(path, std::ios::binary);
        const std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        int nc = 0;
        nvjpegChromaSubsampling_t css{};
        int w[NVJPEG_MAX_COMPONENT] = {}, h[NVJPEG_MAX_COMPONENT] = {};
        if (NVJPEG_STATUS_SUCCESS != nvjpegGetImageInfo(handle, file.data(), file.size(), &nc, &css, w, h)) {
            std::cout << "skip: " << path.string() << " (not a JPEG nvJPEG reads)" << std::endl;
            continue;
        }
        photo_t p;
        p.width = w[0];
        p.height = h[0];
        p.rgb.resize(size_t(3) * p.width * p.height);
        uint8_t *d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, p.rgb.size()));
        dec.decode({file.data()}, {file.size()}, d, size_t(3) * p.width, p.rgb.size());
        CUDA_CHECK(cudaMemcpyAsync(p.rgb.data(), d, p.rgb.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d);
        photos.push_back(std::move(p));
    }
    nvjpegDestroy(handle);
    std::cout << "photos: " << photos.size() << " of " << paths.size() << " files in " << dir << std::endl;
    return photos;
}

/// Index into [0, n) mirrored at both ends (a photo tiled to a larger size has no seams)
int mirror(int i, int n)
{
    const auto period = 2 * n;
    i %= period;
    return n > i ? i : period - 1 - i;
}

/// Picture @p index of a configuration: a photo cropped from its centre / mirror-tiled, else synthetic
std::vector<uint8_t> picture(const std::vector<photo_t> &photos, int index, int width, int height, size_t pitch,
                             unsigned seed)
{
    if (photos.empty()) {
        return nvj::test_picture(width, height, pitch, seed + index);
    }
    const auto &p = photos[index % photos.size()];
    const auto x0 = std::max(0, (p.width - width) / 2);
    const auto y0 = std::max(0, (p.height - height) / 2);
    std::vector<uint8_t> img(pitch * height, 0);
    for (auto y = 0; y < height; ++y) {
        const auto sy = mirror(y0 + y, p.height);
        for (auto x = 0; x < width; ++x) {
            const auto sx = mirror(x0 + x, p.width);
            std::copy_n(p.rgb.data() + (size_t(sy) * p.width + sx) * 3, 3, img.data() + y * pitch + 3 * x);
        }
    }
    return img;
}

std::string fmt(double v, int digits = 3)
{
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << v;
    return s.str();
}

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    HJPG::options_t options("nvJPEG baseline (Phase 0): encode and the four decode paths, timed with "
                            "hfft's protocol");
    options.add("sizes", "comma separated WIDTHxHEIGHT", "256x256,512x512,1024x1024,1920x1080,2048x2048,3840x2160,4096x4096")
        .add("batches", "comma separated batch sizes", "1,16,64")
        .add("qualities", "comma separated JPEG qualities", "75,95")
        .add("ops", "comma separated: encode, hardware, batched, gpu, hybrid", "encode,hardware,batched,gpu,hybrid")
        .add("rounds", "alternating rounds per configuration", 3)
        .add("iterations", "timed calls per op and round", 10)
        .add("warm-ups", "untimed calls before the timed ones", 2)
        .add("warm-up-ms", "then untimed calls for at least this long", 200)
        .add("cool-down-ms", "idle pause before every op's series", 1000)
        .add("max-mib", "skip configurations whose buffers exceed this", 16384)
        .add("distinct", "distinct pictures per batch (the rest repeat them)", 8)
        .add("seed", "seed of the synthetic pictures", 1)
        .add("images", "folder of .jpg photos to use instead of synthetic pictures", "")
        .add("results", "folder of the result CSV", "nvjpeg_baseline");
    options.parse(app);

    try {
        HJPG::print_build_config(std::cerr);
        HJPG::device_name = HJPG::report_device_capabilities();
        HJPG::results_dir = options.get_string("results");
        std::cout << "nvJPEG " << nvj::version() << std::endl;

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        const auto ops = split(options.get_string("ops"), ',');
        const auto qualities = options.get_list("qualities");
        const auto batches = options.get_list("batches");
        const auto rounds = options.get_int("rounds");
        const auto iterations = options.get_int("iterations");
        const auto warm_ups = options.get_int("warm-ups");
        const auto warm_up_ms = options.get_int("warm-up-ms");
        const auto cool_down_ms = options.get_int("cool-down-ms");
        const auto max_bytes = size_t(options.get_long("max-mib")) << 20;
        const auto distinct = std::max(1, options.get_int("distinct"));
        const auto seed = unsigned(options.get_int("seed"));
        const auto photos = load_photos(options.get_string("images"), stream);

        nvj::encoder_t enc(stream);
        std::map<std::string, std::unique_ptr<nvj::decoder_t>> decoders;
        for (const auto &op : ops) {
            if ("encode" == op) {
                continue;
            }
            auto d = std::make_unique<nvj::decoder_t>(nvj::backend_from_name(op), stream);
            std::string why;
            if (!d->available(why)) {
                std::cout << "skip: " << op << ": " << why << std::endl;
                continue;
            }
            decoders[op] = std::move(d);
        }

        const std::vector<std::string> columns = {
            "op", "width", "height", "batch", "quality", "round", "ms_median", "ms_min", "ms_std", "mpix_per_s",
            "rgb_gb_per_s", "bytes_per_image", "bits_per_pixel", "psnr_db", "mhz_cool", "mhz_hot"};
        std::vector<std::vector<std::string>> rows;
        std::cout << "op,width,height,batch,quality,round,ms_median,mpix_per_s,bits_per_pixel,psnr_db,mhz_cool,mhz_hot"
                  << std::endl;
        std::vector<std::string> summary;

        for (const auto &size_text : split(options.get_string("sizes"), ',')) {
            // plain variables: C++17 lambdas cannot capture structured bindings
            const auto size = parse_size(size_text);
            const auto width = size.first;
            const auto height = size.second;
            const auto pitch = nvj::rgb_pitch(width);
            const auto image_bytes = pitch * height;
            const auto max_len = enc.max_length(width, height);
            for (const auto batch_l : batches) {
                const auto batch = int(batch_l);
                // input, decoded output, device bitstreams; nvJPEG's own states come on top
                const auto need = 2 * image_bytes * batch + max_len * batch;
                if (need > max_bytes) {
                    std::cout << "skip: " << size_text << " x " << batch << ": " << (need >> 20) << " MiB > --max-mib"
                              << std::endl;
                    continue;
                }
                std::vector<uint8_t> host(image_bytes * batch);
                for (auto i = 0; i < std::min(batch, distinct); ++i) {
                    const auto img = picture(photos, i, width, height, pitch, seed);
                    std::copy(img.begin(), img.end(), host.begin() + image_bytes * i);
                }
                for (auto i = distinct; i < batch; ++i) {
                    std::copy_n(host.begin() + image_bytes * (i % distinct), image_bytes, host.begin() + image_bytes * i);
                }
                uint8_t *d_in = nullptr, *d_out = nullptr, *d_streams = nullptr;
                CUDA_CHECK(cudaMalloc(&d_in, image_bytes * batch));
                CUDA_CHECK(cudaMalloc(&d_out, image_bytes * batch));
                CUDA_CHECK(cudaMalloc(&d_streams, max_len * batch));
                CUDA_CHECK(cudaMemcpy(d_in, host.data(), host.size(), cudaMemcpyHostToDevice));

                for (const auto quality_l : qualities) {
                    const auto quality = int(quality_l);
                    enc.set_quality(quality);
                    // the files the decoders read, their size and quality (first picture, gpu path)
                    enc.encode(d_in, width, height, pitch, image_bytes, batch);
                    std::vector<std::vector<uint8_t>> files(batch);
                    std::vector<const uint8_t *> data(batch);
                    std::vector<size_t> lengths(batch);
                    auto bytes = 0.0;
                    for (auto i = 0; i < batch; ++i) {
                        files[i] = enc.bitstream(i);
                        data[i] = files[i].data();
                        lengths[i] = files[i].size();
                        bytes += files[i].size();
                    }
                    const auto bytes_per_image = bytes / batch;
                    const auto bpp = 8.0 * bytes_per_image / (double(width) * height);
                    auto psnr = 0.0;
                    {
                        nvj::decoder_t check(nvj::backend_t::gpu, stream);
                        check.decode({data[0]}, {lengths[0]}, d_out, pitch, image_bytes);
                        std::vector<uint8_t> first(image_bytes);
                        CUDA_CHECK(cudaMemcpyAsync(first.data(), d_out, image_bytes, cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        psnr = nvj::psnr(host.data(), pitch, first.data(), pitch, width, height);
                    }

                    std::map<std::string, HJPG::stat_t> best;
                    std::vector<size_t> out_lengths;
                    for (auto round = 0; round < rounds; ++round) {
                        for (const auto &op : ops) {
                            std::function<void()> call;
                            if ("encode" == op) {
                                call = [&] {
                                    enc.encode(d_in, width, height, pitch, image_bytes, batch);
                                    enc.retrieve_device(d_streams, max_len, out_lengths);
                                };
                            } else if (decoders.count(op)) {
                                auto *dec = decoders[op].get();
                                call = [&, dec] { dec->decode(data, lengths, d_out, pitch, image_bytes); };
                            } else {
                                continue;
                            }
                            HJPG::stat_t s;
                            try {
                                s = HJPG::time_calls(call, stream, warm_ups, warm_up_ms, iterations, cool_down_ms);
                            } catch (const HJPG::error_t &e) {
                                std::cout << "skip: " << op << " " << size_text << " x " << batch << " q" << quality
                                          << ": " << e.what() << std::endl;
                                CUDA_CHECK(cudaStreamSynchronize(stream));
                                continue;
                            }
                            const auto pixels = double(batch) * width * height;
                            const auto mpix = pixels / (s.median * 1e3);
                            const auto gbs = 3.0 * pixels / (s.median * 1e6);
                            rows.push_back({op, std::to_string(width), std::to_string(height), std::to_string(batch),
                                            std::to_string(quality), std::to_string(round), fmt(s.median, 4),
                                            fmt(s.min, 4), fmt(s.std, 4), fmt(mpix, 1), fmt(gbs, 2),
                                            fmt(bytes_per_image, 0), fmt(bpp, 3), fmt(psnr, 2), fmt(s.mhz_cool, 0),
                                            fmt(s.mhz_hot, 0)});
                            std::cout << op << "," << width << "," << height << "," << batch << "," << quality << ","
                                      << round << "," << fmt(s.median, 4) << "," << fmt(mpix, 1) << "," << fmt(bpp, 3)
                                      << "," << fmt(psnr, 2) << "," << fmt(s.mhz_cool, 0) << "," << fmt(s.mhz_hot, 0)
                                      << std::endl;
                            if (!best.count(op) || s.median < best[op].median) {
                                best[op] = s;
                            }
                        }
                    }
                    for (const auto &[op, s] : best) {
                        const auto mpix = double(batch) * width * height / (s.median * 1e3);
                        summary.push_back(op + " " + size_text + " x " + std::to_string(batch) + " q" +
                                          std::to_string(quality) + ": " + fmt(s.median, 3) + " ms, " + fmt(mpix, 0) +
                                          " Mpixel/s, " + fmt(bpp, 2) + " bpp, " + fmt(psnr, 1) + " dB");
                    }
                    // a checkpoint after every quality: a job that runs out of time keeps what it measured
                    HJPG::write_table("nvjpeg_baseline", "nvJPEG baseline (Phase 0)", columns, rows,
                                      {{"rounds", std::to_string(rounds)},
                                       {"iterations", std::to_string(iterations)},
                                       {"cool_down_ms", std::to_string(cool_down_ms)},
                                       {"warm_up_ms", std::to_string(warm_up_ms)},
                                       {"nvjpeg", nvj::version()},
                                       {"pictures", photos.empty() ? "synthetic" : options.get_string("images")}});
                }
                cudaFree(d_in);
                cudaFree(d_out);
                cudaFree(d_streams);
            }
        }
        cudaStreamDestroy(stream);
        std::cout << "\nbest round (median of its timed calls):" << std::endl;
        for (const auto &line : summary) {
            std::cout << "  " << line << std::endl;
        }
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
