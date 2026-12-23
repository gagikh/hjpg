/**
 * @file benchmark.cpp
 * @brief Encoder timing: hjpg fused (step 5) and unfused (steps 2, 3, 4 as separate kernels) against nvJPEG's CUDA
 *        encoder, the same pictures, device RGB in, device files out
 *
 * Timing as hfft and nvjpeg_baseline.cpp (docs/guide testing chapter): every configuration runs --rounds rounds; in
 * each round every op runs once in turn (alternating, so a clock drift hits all of them alike), each after a
 * --cool-down-ms idle pause and a warm-up, then --iterations timed calls between events. The GPU clock is not locked
 * on the cluster: the SM clock after the cool-down and after the timed calls is printed (mhz_cool, mhz_hot). No
 * clock stamps inside the kernels.
 * nvJPEG: nvjpeg_ref.hpp's encoder_t (encode + nvjpegEncodeRetrieveBitstreamDevice), as nvjpeg_baseline's "encode".
 *
 *     ./bin/test_benchmark
 *     ./bin/test_benchmark --sizes=1920x1080,3840x2160 --batches=16,64 --qualities=75,95 --ops=fused,nvjpeg
 *
 * Prints "bench," CSV lines (one per op and round) and "best," lines (the best round per op).
 *
 * Per-step ops (where the time goes): step2 (enc_unit_t, persistent), step2_simple (one CTA per unit), step3 (capped
 * buffers + fallback, or full at quality >= 98), step3_full (full buffers) (enc_entropy_t), step4 (all of enc_assembly_t),
 * and step 4's kernels alone: scan_bits, count, scan_bytes, write (each after one full unfused encode, so its
 * inputs exist). "occupancy," lines give the resident CTAs per SM of every kernel.
 *
 *     ./bin/test_benchmark --ops=step2,step3,step4,scan_bits,count,scan_bytes,write,unfused,fused
 */

#include <common.hpp>
#include <enc_assembly.hpp>
#include <enc_entropy.hpp>
#include <enc_fused.hpp>
#include <enc_unit.hpp>
#include <encoder.hpp>
#include <jpeg_tables.hpp>

#include "nvjpeg_ref.hpp"
#include "test_utils.hpp"

#include <QCoreApplication>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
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

/// --dump: file @p i of a batch as DIR/PREFIX_WxH_qQ_iiii.jpg
void write_file(const std::string &dir, const char *prefix, int width, int height, int quality, int i, const uint8_t *data,
                size_t bytes)
{
    char name[96];
    std::snprintf(name, sizeof(name), "/%s_%dx%d_q%d_%04d.jpg", prefix, width, height, quality, i);
    std::ofstream f(dir + name, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data), std::streamsize(bytes));
    if (!f) {
        HJPG_ERROR("cannot write " + dir + name);
    }
}

std::string fmt(double v, int digits = 3)
{
    std::ostringstream o;
    o << std::fixed << std::setprecision(digits) << v;
    return o.str();
}

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    HJPG::options_t options("hjpg encoder (fused / unfused) against nvJPEG's CUDA encoder");
    options.add("sizes", "comma separated WIDTHxHEIGHT", "512x512,1920x1080,3840x2160")
        .add("batches", "comma separated batch sizes", "1,16,64")
        .add("qualities", "comma separated qualities", "75,95")
        .add("ops", "comma separated: fused, unfused, nvjpeg, nvjpeg_streams, nvjpeg_threads",
             "fused,unfused,nvjpeg")
        .add("nv-streams", "nvjpeg_streams: worker streams, image i on stream i % this", 8)
        .add("nv-threads", "nvjpeg_threads: host threads, one encoder and stream each (0: the CPUs of the process)", 0)
        .add("restart", "1: one restart segment per MCU row (hjpg only; nvJPEG never)", 0)
        .add("rounds", "alternating rounds per configuration", 3)
        .add("iterations", "timed calls per op and round", 20)
        .add("warm-ups", "untimed calls before the warm-up period", 2)
        .add("warm-up-ms", "untimed calls for at least this long", 200)
        .add("cool-down-ms", "idle pause before every op's series", 1000)
        .add("max-mib", "skip configurations whose buffers exceed this (0: half the free device memory)", 0)
        .add("seed", "picture seed", 7)
        .add("distinct", "synthetic pictures a batch cycles through", 4)
        .add("dump", "a directory: write every file of the first untimed encode there (ours: hjpg_WxH_qQ_i.jpg; with "
                     "nvjpeg in --ops also nvjpeg_WxH_qQ_i.jpg), for the quality and size comparison of py/compare_files.py",
             "")
        .add("pictures", "real pictures instead of the synthetic ones: a directory with WIDTHxHEIGHT/*.ppm "
                         "(py/prepare_pictures.py)", "")
        .add("phases", "1: print the cycles per phase of steps 2 and 3 (builds with -DHJPG_PHASE_STAMPS=1)", 0);
    options.parse(app);
    const auto pictures = options.get_string("pictures");

    try {
        HJPG::print_build_config(std::cerr);
        HJPG::report_device_capabilities();
        std::string why;
        if (!HJPG::enc_fused_t::available(why)) {
            std::cout << "skip: hjpg: " << why << std::endl;
            return 0;
        }
        std::cout << "nvJPEG " << nvj::version() << std::endl;
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto ops = split(options.get_string("ops"), ',');
        const auto restart = 0 != options.get_int("restart");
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
        const auto dump = options.get_string("dump");
        nvj::synthetic_pictures() = options.get_int("distinct");
        nvj::encoder_t nv(stream);
        nvj::encoder_t nvs(stream); // the same encoder over several worker streams
        nvs.set_streams(options.get_int("nv-streams"));
        nvj::threaded_encoder_t nvt(options.get_int("nv-threads"));
        std::cout << "nvjpeg_threads," << nvt.threads() << std::endl;
        {
            int a[4];
            HJPG::enc_assembly_t::ctas_per_sm(a);
            std::cout << "occupancy,fused," << HJPG::enc_fused_t::ctas_per_sm() << std::endl
                      << "occupancy,step2," << HJPG::enc_unit_t::ctas_per_sm(true) << std::endl
                      << "occupancy,step2_simple," << HJPG::enc_unit_t::ctas_per_sm(false) << std::endl
                      << "occupancy,step3," << HJPG::enc_entropy_t::ctas_per_sm() << std::endl
                      << "occupancy,step3_full," << HJPG::enc_entropy_t::ctas_per_sm(HJPG::enc_entropy_t::PATH_FULL)
                      << std::endl
                      << "occupancy,scan_bits," << a[0] << std::endl
                      << "occupancy,count," << a[1] << std::endl
                      << "occupancy,scan_bytes," << a[2] << std::endl
                      << "occupancy,write," << a[3] << std::endl;
        }

        std::cout << "bench,op,width,height,batch,quality,round,ms_median,images_per_s,mpix_per_s,rgb_gb_per_s,"
                     "bytes_per_image,mhz_cool,mhz_hot"
                  << std::endl;
        for (const auto &size_text : split(options.get_string("sizes"), ',')) {
            const auto x = size_text.find('x');
            const auto width = std::stoi(size_text.substr(0, x));
            const auto height = std::stoi(size_text.substr(x + 1));
            const auto pitch = nvj::rgb_pitch(width);
            const auto image_bytes = pitch * height;
            for (const auto batch_l : options.get_list("batches")) {
                const auto batch = int(batch_l);
                HJPG::encoder_t probe(width, height, pitch, 1, 75, restart, true);
                const auto capacity = (probe.max_bytes() + 15) & ~size_t(15);
                const auto nv_len = nv.max_length(width, height);
                const auto need = image_bytes * batch + (capacity + nv_len) * batch;
                if (need > max_bytes) {
                    std::cout << "skip: " << size_text << " x " << batch << ": " << (need >> 20) << " MiB" << std::endl;
                    continue;
                }
                std::vector<uint8_t> host(image_bytes * batch);
                for (auto i = 0; i < batch; ++i) {
                    const auto pic = nvj::picture(pictures, width, height, pitch, seed, i);
                    std::copy(pic.begin(), pic.end(), host.begin() + image_bytes * i);
                }
                uint8_t *rgb = nullptr;
                uint8_t *out = nullptr;
                uint8_t *nv_out = nullptr;
                uint64_t *sizes = nullptr;
                int *status = nullptr;
                CUDA_CHECK(cudaMalloc(&rgb, host.size()));
                CUDA_CHECK(cudaMalloc(&out, capacity * batch));
                CUDA_CHECK(cudaMalloc(&nv_out, nv_len * batch));
                CUDA_CHECK(cudaMalloc(&sizes, batch * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&status, batch * sizeof(int)));
                CUDA_CHECK(cudaMemcpy(rgb, host.data(), host.size(), cudaMemcpyHostToDevice));
                for (const auto quality_l : options.get_list("qualities")) {
                    const auto quality = int(quality_l);
                    nv.set_quality(quality);
                    std::map<std::string, std::unique_ptr<HJPG::encoder_t>> encoders;
                    encoders["fused"] = std::make_unique<HJPG::encoder_t>(width, height, pitch, batch, quality, restart, true);
                    encoders["unfused"] = std::make_unique<HJPG::encoder_t>(width, height, pitch, batch, quality, restart, false);
                    // bytes per image of each op (one untimed call)
                    std::map<std::string, double> bytes;
                    for (const auto &op : {std::string("fused"), std::string("unfused")}) {
                        encoders[op]->encode(rgb, out, capacity, sizes, status, stream);
                        std::vector<uint64_t> sz(batch);
                        std::vector<int> st(batch);
                        CUDA_CHECK(cudaMemcpyAsync(sz.data(), sizes, batch * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(st.data(), status, batch * sizeof(int), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        auto total = 0.0;
                        for (auto i = 0; i < batch; ++i) {
                            if (0 != st[i]) {
                                HJPG_ERROR(op + ": status " + std::to_string(st[i]) + " for image " + std::to_string(i));
                            }
                            total += double(sz[i]);
                        }
                        bytes[op] = total / batch;
                        if ("unfused" == op && !dump.empty()) {
                            std::vector<uint8_t> h(capacity);
                            for (auto i = 0; i < batch; ++i) {
                                CUDA_CHECK(cudaMemcpy(h.data(), out + size_t(i) * capacity, sz[i], cudaMemcpyDeviceToHost));
                                write_file(dump, "hjpg", width, height, quality, i, h.data(), sz[i]);
                            }
                        }
                    }
                    // nvJPEG only when timed: its 64 encoder states for 8K images need more memory than the rest
                    if (std::find(ops.begin(), ops.end(), "nvjpeg") != ops.end()) {
                        std::vector<size_t> lengths;
                        nv.encode(rgb, width, height, pitch, image_bytes, batch);
                        bytes["nvjpeg"] = double(nv.retrieve_device(nv_out, nv_len, lengths)) / batch;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (!dump.empty()) {
                            std::vector<uint8_t> h(nv_len);
                            for (auto i = 0; i < batch; ++i) {
                                CUDA_CHECK(cudaMemcpy(h.data(), nv_out + size_t(i) * nv_len, lengths[i], cudaMemcpyDeviceToHost));
                                write_file(dump, "nvjpeg", width, height, quality, i, h.data(), lengths[i]);
                            }
                        }
                    }
                    if (std::find(ops.begin(), ops.end(), "nvjpeg_streams") != ops.end()) {
                        std::vector<size_t> lengths;
                        nvs.set_quality(quality);
                        nvs.encode(rgb, width, height, pitch, image_bytes, batch);
                        bytes["nvjpeg_streams"] = double(nvs.retrieve_device(nv_out, nv_len, lengths)) / batch;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    if (std::find(ops.begin(), ops.end(), "nvjpeg_threads") != ops.end()) {
                        nvt.set_quality(quality);
                        bytes["nvjpeg_threads"] =
                            double(nvt.encode_device(rgb, width, height, pitch, image_bytes, batch, nv_out, nv_len, stream)) / batch;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    // the separate steps' own buffers
                    const auto units = size_t(batch) * HJPG::enc_unit_t::units_x(width) * HJPG::enc_unit_t::units_y(height);
                    static unsigned char host_b[HJPG::B_LAYOUT_BYTES];
                    unsigned host_huff[HJPG::HUFF_WORDS];
                    HJPG::transform_b_layout(quality, host_b);
                    HJPG::huffman_layout(host_huff);
                    const auto header = HJPG::enc_assembly_t::header(width, height, quality, restart);
                    void *dev_b = nullptr;
                    uint32_t *dev_huff = nullptr;
                    uint8_t *dev_header = nullptr;
                    int16_t *Q = nullptr;
                    uint32_t *streams = nullptr;
                    uint32_t *bits = nullptr;
                    uint32_t *worklist = nullptr;
                    HJPG::enc_assembly_t::scratch_t scratch;
                    CUDA_CHECK(cudaMalloc(&dev_b, HJPG::B_LAYOUT_BYTES));
                    CUDA_CHECK(cudaMalloc(&dev_huff, sizeof(host_huff)));
                    CUDA_CHECK(cudaMalloc(&dev_header, header.size()));
                    CUDA_CHECK(cudaMalloc(&Q, units * 192 * 64 * sizeof(int16_t)));
                    CUDA_CHECK(cudaMalloc(&streams, units * HJPG::enc_entropy_t::SLOT_WORDS * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&bits, units * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&worklist, HJPG::enc_entropy_t::worklist_words(units) * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&scratch.bit_off, units * sizeof(unsigned long long)));
                    CUDA_CHECK(cudaMalloc(&scratch.file_off, units * sizeof(unsigned long long)));
                    CUDA_CHECK(cudaMalloc(&scratch.nbytes, units * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMemcpy(dev_b, host_b, HJPG::B_LAYOUT_BYTES, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dev_huff, host_huff, sizeof(host_huff), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dev_header, header.data(), header.size(), cudaMemcpyHostToDevice));
                    const auto step2 = [&] {
                        HJPG::enc_unit_t::launch(rgb, width, height, pitch, batch, quality, dev_b, Q, nullptr, stream);
                    };
                    const auto step2_simple = [&] {
                        HJPG::enc_unit_t::launch(rgb, width, height, pitch, batch, quality, dev_b, Q, nullptr, stream,
                                                 false);
                    };
                    const auto step3 = [&] {
                        HJPG::enc_entropy_t::launch(Q, rgb, width, height, pitch, batch, quality, restart, dev_huff,
                                                    streams, bits, worklist, stream);
                    };
                    const auto step3_full = [&] {
                        HJPG::enc_entropy_t::launch(Q, rgb, width, height, pitch, batch, quality, restart, dev_huff,
                                                    streams, bits, worklist, stream, HJPG::enc_entropy_t::PATH_FULL);
                    };
                    const auto step4 = [&](unsigned stages) {
                        HJPG::enc_assembly_t::launch(streams, bits, width, height, batch, restart, dev_header,
                                                     int(header.size()), out, capacity, sizes, status, scratch, stream,
                                                     stages);
                    };
                    step2();
                    step3();
                    step4(0xF);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (0 != options.get_int("phases")) {
                        unsigned long long p[8];
                        HJPG::enc_unit_t::phase_cycles(p); // reset
                        HJPG::enc_entropy_t::phase_cycles(p);
                        step2();
                        step3();
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        const char *names2[6] = {"wait_full", "wait_store_read", "colour", "dcs", "gemm", "q_out"};
                        const char *names3[5] = {"issue_zero_pred", "wait_q", "code", "join", "atomics_warp0"};
                        if (HJPG::enc_unit_t::phase_cycles(p)) {
                            for (auto i = 0; i < 6; ++i) {
                                std::cout << "phase,step2," << width << "," << height << "," << batch << "," << quality
                                          << "," << names2[i] << "," << fmt(double(p[i]) / std::max(1ull, p[7]), 0)
                                          << std::endl;
                            }
                        }
                        if (HJPG::enc_entropy_t::phase_cycles(p)) {
                            for (auto i = 0; i < 5; ++i) {
                                std::cout << "phase,step3," << width << "," << height << "," << batch << "," << quality
                                          << "," << names3[i] << "," << fmt(double(p[i]) / std::max(1ull, p[7]), 0)
                                          << std::endl;
                            }
                        }
                    }
                    const std::map<std::string, unsigned> stage_bits = {
                        {"step4", 0xF}, {"scan_bits", 1}, {"count", 2}, {"scan_bytes", 4}, {"write", 8}};
                    std::map<std::string, HJPG::stat_t> best;
                    for (auto round = 0; round < rounds; ++round) {
                        for (const auto &op : ops) {
                            std::function<void()> call;
                            std::vector<size_t> lengths;
                            if ("nvjpeg" == op) {
                                call = [&] {
                                    nv.encode(rgb, width, height, pitch, image_bytes, batch);
                                    nv.retrieve_device(nv_out, nv_len, lengths);
                                };
                            } else if ("nvjpeg_threads" == op) {
                                call = [&] {
                                    nvt.encode_device(rgb, width, height, pitch, image_bytes, batch, nv_out, nv_len, stream);
                                };
                            } else if ("nvjpeg_streams" == op) {
                                call = [&] {
                                    nvs.encode(rgb, width, height, pitch, image_bytes, batch);
                                    nvs.retrieve_device(nv_out, nv_len, lengths);
                                };
                            } else if ("step2" == op) {
                                call = step2;
                            } else if ("step2_simple" == op) {
                                call = step2_simple;
                            } else if ("step3" == op) {
                                call = step3;
                            } else if ("step3_full" == op) {
                                call = step3_full;
                            } else if (stage_bits.count(op)) {
                                const auto m = stage_bits.at(op);
                                call = [&, m] { step4(m); };
                            } else if (encoders.count(op)) {
                                auto *enc = encoders[op].get();
                                call = [&, enc] { enc->encode(rgb, out, capacity, sizes, status, stream); };
                            } else {
                                continue;
                            }
                            const auto s = HJPG::time_calls(call, stream, warm_ups, warm_up_ms, iterations, cool_down_ms);
                            const auto sec = s.median * 1e-3;
                            std::cout << "bench," << op << "," << width << "," << height << "," << batch << "," << quality
                                      << "," << round << "," << fmt(s.median, 4) << "," << fmt(batch / sec, 1) << ","
                                      << fmt(double(width) * height * batch / sec * 1e-6, 1) << ","
                                      << fmt(double(image_bytes) * batch / sec * 1e-9, 2) << "," << fmt(bytes[op], 0)
                                      << "," << fmt(s.mhz_cool, 0) << "," << fmt(s.mhz_hot, 0) << std::endl;
                            if (!best.count(op) || s.median < best[op].median) {
                                best[op] = s;
                            }
                        }
                    }
                    for (const auto &[op, s] : best) {
                        const auto sec = s.median * 1e-3;
                        const auto nv_ms = best.count("nvjpeg") ? best["nvjpeg"].median : 0.0;
                        std::cout << "best," << op << "," << width << "," << height << "," << batch << "," << quality
                                  << ",ms," << fmt(s.median, 4) << ",images_per_s," << fmt(batch / sec, 1)
                                  << ",rgb_gb_per_s," << fmt(double(image_bytes) * batch / sec * 1e-9, 2)
                                  << ",bytes_per_image," << fmt(bytes.count(op) ? bytes[op] : 0.0, 0)
                                  << ",speedup_vs_nvjpeg," << (0 < nv_ms ? fmt(nv_ms / s.median, 2) : std::string("-"))
                                  << ",gpix_per_s," << fmt(double(width) * height * batch / sec * 1e-9, 3) << std::endl;
                    }
                    cudaFree(dev_b);
                    cudaFree(dev_huff);
                    cudaFree(dev_header);
                    cudaFree(Q);
                    cudaFree(streams);
                    cudaFree(bits);
                    cudaFree(worklist);
                    cudaFree(scratch.bit_off);
                    cudaFree(scratch.file_off);
                    cudaFree(scratch.nbytes);
                }
                cudaFree(rgb);
                cudaFree(out);
                cudaFree(nv_out);
                cudaFree(sizes);
                cudaFree(status);
            }
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
