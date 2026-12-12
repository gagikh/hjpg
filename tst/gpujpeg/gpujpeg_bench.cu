// GPUJPEG (CESNET, github.com/CESNET/GPUJPEG) encoder timing, the same pictures and protocol as hjpg's
// tst/benchmark.cpp: device RGB in (GPUJPEG_ENCODER_INPUT_GPU_IMAGE), 4:2:0, the library's default restart interval
// (RESTART_AUTO: gpujpeg_encoder_suggest_restart_interval) and stream layout, --rounds rounds of: cool-down,
// warm-up, --iterations timed calls between events. psnr_db: the last image, decoded by GPUJPEG, against its input,
// and the same for nvJPEG's file of that image (nvjpeg_psnr_db, nvjpeg_bytes_last).
// GPUJPEG has no batch API: a batch is one encoder encoding the images one after another; every call returns the file
// in a host buffer (the API has no device output). Prints "best,gpujpeg,..." lines like test_benchmark.
// Not part of the CMake build (it needs GPUJPEG). Measured with GPUJPEG 0.28.0, commit 74b4cc6, built outside the repo:
//     git clone https://github.com/CESNET/GPUJPEG gpujpeg   # checkout 74b4cc6
//     cmake -S gpujpeg -B build-gpujpeg -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
//           -DCMAKE_CUDA_ARCHITECTURES=90 -DBUILD_OPENGL=OFF && cmake --build build-gpujpeg -j
//     nvcc -O3 -std=c++17 -arch=sm_90 -I<hjpg>/include -I<hjpg>/tst -Igpujpeg -Ibuild-gpujpeg \
//          <hjpg>/tst/gpujpeg/gpujpeg_bench.cu build-gpujpeg/libgpujpeg.a -lnvjpeg_static -lculibos -o gpujpeg_bench
//     ./gpujpeg_bench --sizes=1920x1080,3840x2160 --batches=1,16,64 --qualities=75,95 --rounds=3
#include <nvjpeg_ref.hpp>
#include <libgpujpeg/gpujpeg.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static std::vector<std::string> split(const std::string &s)
{
    std::vector<std::string> r;
    size_t a = 0;
    while (a <= s.size()) {
        auto b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) r.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return r;
}

int main(int argc, char **argv)
{
    std::string sizes = "1920x1080", batches = "1,16,64", qualities = "75,95";
    int rounds = 3, iterations = 20, warm_ups = 2, warm_up_ms = 200, cool_down_ms = 1000, interleaved = 0, restart = -1;
    int host_input = 0, allocate = 0; // --allocate=1 (gpujpeg_encoder_allocate first) gave broken files (PSNR 16 dB)
    unsigned seed = 7;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto v = a.substr(a.find('=') + 1);
        if (!a.rfind("--sizes=", 0)) sizes = v;
        else if (!a.rfind("--batches=", 0)) batches = v;
        else if (!a.rfind("--qualities=", 0)) qualities = v;
        else if (!a.rfind("--rounds=", 0)) rounds = std::stoi(v);
        else if (!a.rfind("--iterations=", 0)) iterations = std::stoi(v);
        else if (!a.rfind("--interleaved=", 0)) interleaved = std::stoi(v);
        else if (!a.rfind("--restart=", 0)) restart = std::stoi(v);
        else if (!a.rfind("--host-input=", 0)) host_input = std::stoi(v);
        else if (!a.rfind("--allocate=", 0)) allocate = std::stoi(v);
    }
    if (gpujpeg_init_device(0, 0) != 0) return 1;
    std::printf("GPUJPEG %s\n", gpujpeg_version_to_string(gpujpeg_version()));
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const auto &st : split(sizes)) {
        const int width = std::stoi(st.substr(0, st.find('x'))), height = std::stoi(st.substr(st.find('x') + 1));
        const size_t pitch = HJPG::nvjpeg::rgb_pitch(width), image_bytes = pitch * height;
        if (pitch != size_t(3) * width) { std::printf("skip: %s: padded rows\n", st.c_str()); continue; }
        for (const auto &bs : split(batches)) {
            const int batch = std::stoi(bs);
            std::vector<uint8_t> host(image_bytes * batch);
            for (int i = 0; i < batch; ++i) {
                const auto pic = HJPG::nvjpeg::test_picture(width, height, pitch, seed + unsigned(i % 4));
                std::copy(pic.begin(), pic.end(), host.begin() + image_bytes * i);
            }
            uint8_t *rgb = nullptr;
            if (cudaMalloc(&rgb, host.size()) != cudaSuccess) { cudaGetLastError(); std::printf("skip: %s x %d: memory\n", st.c_str(), batch); continue; }
            CK(cudaMemcpy(rgb, host.data(), host.size(), cudaMemcpyHostToDevice));
            for (const auto &qs : split(qualities)) {
                const int quality = std::stoi(qs);
                gpujpeg_parameters param = gpujpeg_default_parameters();
                param.verbose = GPUJPEG_LL_QUIET;
                param.quality = quality;
                param.interleaved = interleaved;
                gpujpeg_parameters_chroma_subsampling(&param, GPUJPEG_SUBSAMPLING_420);
                gpujpeg_image_parameters pimg = gpujpeg_default_image_parameters();
                pimg.width = width;
                pimg.height = height;
                pimg.color_space = GPUJPEG_RGB;
                pimg.pixel_format = GPUJPEG_444_U8_P012;
                // RESTART_AUTO resolved here as gpujpeg_encoder_encode would (gpujpeg_encoder_allocate rejects it)
                param.restart_interval = RESTART_AUTO != restart
                                             ? restart
                                             : gpujpeg_encoder_suggest_restart_interval(&pimg, GPUJPEG_SUBSAMPLING_420,
                                                                                        interleaved, 0);
                gpujpeg_encoder *enc = gpujpeg_encoder_create(stream);
                if (!enc || (allocate && gpujpeg_encoder_allocate(enc, &param, &pimg,
                                                                  host_input ? GPUJPEG_ENCODER_INPUT_IMAGE
                                                                             : GPUJPEG_ENCODER_INPUT_GPU_IMAGE) != 0)) {
                    std::printf("skip: %s x %d q%d: encoder\n", st.c_str(), batch, quality);
                    if (enc) gpujpeg_encoder_destroy(enc);
                    continue;
                }
                double bytes = 0;
                bool ok = true;
                auto call = [&](bool count) {
                    for (int i = 0; i < batch; ++i) {
                        gpujpeg_encoder_input in = host_input ? gpujpeg_encoder_input_image(host.data() + image_bytes * i)
                                                              : gpujpeg_encoder_input_gpu_image(rgb + image_bytes * i);
                        uint8_t *out = nullptr;
                        size_t len = 0;
                        if (gpujpeg_encoder_encode(enc, &param, &pimg, &in, &out, &len) != 0) { ok = false; return; }
                        if (count) {
                            bytes += double(len);
                            if (len < 4 || out[0] != 0xFF || out[1] != 0xD8 || out[len - 2] != 0xFF || out[len - 1] != 0xD9) ok = false;
                        }
                    }
                };
                call(true);
                // the last image's file from GPUJPEG and from nvJPEG (whose files hjpg's match within 0.1%), both
                // decoded by GPUJPEG's decoder: PSNR against the RGB input, and nvJPEG's size for the same image
                const uint8_t *ref = host.data() + image_bytes * (batch - 1);
                auto psnr_of = [&](const std::vector<uint8_t> &file) {
                    double r = 0;
                    gpujpeg_decoder *dec = gpujpeg_decoder_create(stream);
                    if (!dec) return r;
                    gpujpeg_decoder_set_output_format(dec, GPUJPEG_RGB, GPUJPEG_444_U8_P012);
                    gpujpeg_decoder_output dout;
                    gpujpeg_decoder_output_set_default(&dout);
                    if (gpujpeg_decoder_decode(dec, const_cast<uint8_t *>(file.data()), file.size(), &dout) == 0 &&
                        dout.data_size == size_t(3) * width * height) {
                        double se = 0;
                        for (size_t k = 0; k < dout.data_size; ++k) {
                            const double d = double(dout.data[k]) - ref[k];
                            se += d * d;
                        }
                        r = 10 * std::log10(255.0 * 255.0 / std::max(1e-12, se / dout.data_size));
                    }
                    gpujpeg_decoder_destroy(dec);
                    return r;
                };
                double psnr = 0, nv_psnr = 0;
                size_t nv_bytes = 0;
                {
                    gpujpeg_encoder_input in =
                        host_input ? gpujpeg_encoder_input_image(host.data() + image_bytes * (batch - 1))
                                   : gpujpeg_encoder_input_gpu_image(rgb + image_bytes * (batch - 1));
                    uint8_t *out = nullptr;
                    size_t len = 0;
                    if (ok && gpujpeg_encoder_encode(enc, &param, &pimg, &in, &out, &len) == 0) {
                        psnr = psnr_of(std::vector<uint8_t>(out, out + len));
                    }
                    HJPG::nvjpeg::encoder_t nv(stream);
                    nv.set_quality(quality);
                    const size_t nv_len = nv.max_length(width, height);
                    uint8_t *nv_dev = nullptr;
                    CK(cudaMalloc(&nv_dev, nv_len));
                    nv.encode(rgb + image_bytes * (batch - 1), width, height, pitch, image_bytes, 1);
                    std::vector<size_t> lengths;
                    nv_bytes = nv.retrieve_device(nv_dev, nv_len, lengths);
                    std::vector<uint8_t> nv_file(nv_bytes);
                    CK(cudaMemcpyAsync(nv_file.data(), nv_dev, nv_bytes, cudaMemcpyDeviceToHost, stream));
                    CK(cudaStreamSynchronize(stream));
                    CK(cudaFree(nv_dev));
                    nv_psnr = psnr_of(nv_file);
                }
                if (!ok) { std::printf("error: %s x %d q%d: encode failed\n", st.c_str(), batch, quality); gpujpeg_encoder_destroy(enc); continue; }
                bytes /= batch;
                double best = 1e30;
                for (int r = 0; r < rounds; ++r) {
                    CK(cudaStreamSynchronize(stream));
                    std::this_thread::sleep_for(std::chrono::milliseconds(cool_down_ms));
                    for (int i = 0; i < warm_ups; ++i) call(false);
                    auto t0 = std::chrono::steady_clock::now();
                    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(warm_up_ms)) call(false);
                    std::vector<double> ms;
                    cudaEvent_t b, e;
                    CK(cudaEventCreate(&b));
                    CK(cudaEventCreate(&e));
                    for (int i = 0; i < iterations; ++i) {
                        CK(cudaEventRecord(b, stream));
                        call(false);
                        CK(cudaEventRecord(e, stream));
                        CK(cudaEventSynchronize(e));
                        float t = 0;
                        CK(cudaEventElapsedTime(&t, b, e));
                        ms.push_back(t);
                    }
                    cudaEventDestroy(b);
                    cudaEventDestroy(e);
                    std::sort(ms.begin(), ms.end());
                    const double med = ms.size() % 2 ? ms[ms.size() / 2] : 0.5 * (ms[ms.size() / 2 - 1] + ms[ms.size() / 2]);
                    std::printf("bench,gpujpeg,%d,%d,%d,%d,%d,%.4f\n", width, height, batch, quality, r, med);
                    best = std::min(best, med);
                }
                const double sec = best * 1e-3;
                std::printf("best,gpujpeg,%d,%d,%d,%d,ms,%.4f,images_per_s,%.1f,rgb_gb_per_s,%.2f,bytes_per_image,%.0f,"
                            "speedup_vs_nvjpeg,-,gpix_per_s,%.3f,restart_interval,%d,interleaved,%d,psnr_db,%.2f,"
                            "nvjpeg_psnr_db,%.2f,nvjpeg_bytes_last,%zu\n",
                            width, height, batch, quality, best, batch / sec, double(image_bytes) * batch / sec * 1e-9, bytes,
                            double(width) * height * batch / sec * 1e-9,
                            param.restart_interval, param.interleaved, psnr, nv_psnr, nv_bytes);
                std::fflush(stdout);
                gpujpeg_encoder_destroy(enc);
            }
            CK(cudaFree(rgb));
        }
    }
    return 0;
}
