// jpeggpu (github.com/nolmoonen/jpeggpu) decoder timing, the same files and protocol as hjpg's tst/decoder_bench.cpp:
// nvJPEG's CUDA encoder (4:2:0, baseline, standard tables) of nvjpeg_ref.hpp's test pictures, --rounds rounds of:
// cool-down, warm-up, --iterations timed calls between events; "best,jpeggpu,..." lines like test_decoder_bench.
// jpeggpu decodes one image per call and writes the component planes (Y, Cb, Cr, chroma subsampled: no upsampling,
// no colour conversion, i.e. less work than hjpg's RGB). A batch: one decoder and one temporary buffer per image, every
// image's parse_header + transfer + decode enqueued in turn without synchronizing (its best case); the files in pinned
// host memory (as the library asks). Check (the batch's first 4 images, its 4 distinct pictures): the planes against a float64 host IDCT of the files' coefficients
// (nvjpeg_ref.hpp parse; the reference hjpg's planes match to 2.6e-6, test decoderEnd): max difference, PSNR.
// Not part of the CMake build (it needs jpeggpu). Built outside the repo:
//     git clone https://github.com/nolmoonen/jpeggpu   # checkout 3ae7ac0
//     cmake -S jpeggpu -B build-jpeggpu -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90 && cmake --build build-jpeggpu -j
//     nvcc -O3 -std=c++17 -arch=sm_90 -I<hjpg>/include -I<hjpg>/tst -Ijpeggpu/include \
//          <hjpg>/tst/jpeggpu/jpeggpu_bench.cu build-jpeggpu/libjpeggpu.a -lnvjpeg_static -lculibos -o jpeggpu_bench
//     ./jpeggpu_bench --sizes=1920x1080 --batches=1,16,64 --qualities=75,95 --rounds=3
#include <nvjpeg_ref.hpp>
#include <jpeg_tables.hpp>
#include <jpeggpu/jpeggpu.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define CJ(x) do { jpeggpu_status s_ = (x); if (s_ != JPEGGPU_SUCCESS) { std::fprintf(stderr, "%s: %s\n", #x, jpeggpu_get_status_string(s_)); std::exit(1); } } while (0)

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

// float64 IDCT of component c of a parsed file: samples (8 blocks_x wide), round half up as py/jpeg_dec_model.py
static std::vector<int> host_plane(const HJPG::nvjpeg::parsed_t &r, int c)
{
    static double C[8][8];
    for (int u = 0; u < 8; ++u)
        for (int x = 0; x < 8; ++x) C[u][x] = (u ? std::sqrt(0.25) : std::sqrt(0.125)) * std::cos(M_PI * (2 * x + 1) * u / 16.0);
    const auto &k = r.comps[c];
    const int w = 8 * k.blocks_x;
    std::vector<int> p(size_t(w) * 8 * k.blocks_y);
    for (int by = 0; by < k.blocks_y; ++by)
        for (int bx = 0; bx < k.blocks_x; ++bx) {
            const auto *zz = k.coef.data() + (size_t(by) * k.blocks_x + bx) * 64;
            double F[8][8] = {}, T[8][8];
            for (int j = 0; j < 64; ++j) F[HJPG::ZIGZAG[j] >> 3][HJPG::ZIGZAG[j] & 7] = double(zz[j]) * r.dqt[k.tq][j];
            for (int u = 0; u < 8; ++u)
                for (int x = 0; x < 8; ++x) { double a = 0; for (int v = 0; v < 8; ++v) a += F[u][v] * C[v][x]; T[u][x] = a; }
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) {
                    double a = 0;
                    for (int u = 0; u < 8; ++u) a += C[u][y] * T[u][x];
                    a = std::nearbyint(a * 1048576.0) / 1048576.0;
                    p[size_t(8 * by + y) * w + 8 * bx + x] = std::min(255, std::max(0, int(std::floor(a + 128.5))));
                }
        }
    return p;
}

int main(int argc, char **argv)
{
    std::string sizes = "256x256,512x512,1024x768,1280x720,1920x1080,2560x1440,3840x2160,7680x4320", batches = "1,16,64",
                qualities = "75,95";
    int rounds = 3, iterations = 10, warm_ups = 2, warm_up_ms = 200, cool_down_ms = 1000;
    long long max_mib = 40000;
    unsigned seed = 7;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto v = a.substr(a.find('=') + 1);
        if (!a.rfind("--sizes=", 0)) sizes = v;
        else if (!a.rfind("--batches=", 0)) batches = v;
        else if (!a.rfind("--qualities=", 0)) qualities = v;
        else if (!a.rfind("--rounds=", 0)) rounds = std::stoi(v);
        else if (!a.rfind("--iterations=", 0)) iterations = std::stoi(v);
        else if (!a.rfind("--cool-down-ms=", 0)) cool_down_ms = std::stoi(v);
        else if (!a.rfind("--max-mib=", 0)) max_mib = std::stoll(v);
    }
    std::printf("jpeggpu 3ae7ac0\n");
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    HJPG::nvjpeg::encoder_t enc(stream);
    for (const auto &st : split(sizes)) {
        const int width = std::stoi(st.substr(0, st.find('x'))), height = std::stoi(st.substr(st.find('x') + 1));
        const size_t pitch = HJPG::nvjpeg::rgb_pitch(width), image_bytes = pitch * height;
        for (const auto &bs : split(batches)) {
            const int batch = std::stoi(bs);
            uint8_t *rgb = nullptr;
            CK(cudaMalloc(&rgb, image_bytes * batch));
            for (int i = 0; i < batch; ++i) {
                const auto pic = HJPG::nvjpeg::test_picture(width, height, pitch, seed + unsigned(i % 4));
                CK(cudaMemcpy(rgb + i * image_bytes, pic.data(), image_bytes, cudaMemcpyHostToDevice));
            }
            for (const auto &qs : split(qualities)) {
                const int quality = std::stoi(qs);
                enc.set_quality(quality);
                enc.encode(rgb, width, height, pitch, image_bytes, batch);
                std::vector<std::vector<uint8_t>> files(batch);
                size_t total = 0;
                for (int i = 0; i < batch; ++i) { files[i] = enc.bitstream(i); total += files[i].size(); }
                uint8_t *pinned = nullptr;
                CK(cudaMallocHost(&pinned, total));
                std::vector<const uint8_t *> data(batch);
                for (size_t i = 0, o = 0; i < size_t(batch); o += files[i].size(), ++i) {
                    std::memcpy(pinned + o, files[i].data(), files[i].size());
                    data[i] = pinned + o;
                }
                // one decoder, temporary buffer and output planes per image
                std::vector<jpeggpu_decoder_t> dec(batch);
                std::vector<void *> tmp(batch, nullptr);
                std::vector<size_t> tmp_size(batch, 0);
                std::vector<jpeggpu_img> img(batch);
                std::vector<uint8_t *> planes(batch, nullptr);
                jpeggpu_img_info info{};
                size_t need = 0, plane_bytes = 0;
                int pp[4] = {}, off[4] = {};
                for (int i = 0; i < batch; ++i) {
                    CJ(jpeggpu_decoder_startup(&dec[i]));
                    CJ(jpeggpu_decoder_parse_header(dec[i], &info, data[i], files[i].size()));
                    CJ(jpeggpu_decoder_get_buffer_size(dec[i], &tmp_size[i]));
                    need += tmp_size[i];
                }
                plane_bytes = 0;
                for (int c = 0; c < info.num_components; ++c) {
                    pp[c] = (info.sizes_x[c] + 7) / 8 * 8;
                    off[c] = int(plane_bytes);
                    plane_bytes += size_t(pp[c]) * info.sizes_y[c];
                }
                need += plane_bytes * batch;
                bool skip = need > (size_t(max_mib) << 20);
                if (skip) {
                    std::printf("skip,jpeggpu,%d,%d,%d,%d,%zu MiB > --max-mib\n", width, height, batch, quality, need >> 20);
                } else {
                    for (int i = 0; i < batch; ++i) {
                        CK(cudaMalloc(&tmp[i], tmp_size[i]));
                        CK(cudaMalloc(&planes[i], plane_bytes));
                        img[i] = jpeggpu_img{};
                        for (int c = 0; c < info.num_components; ++c) {
                            img[i].image[c] = planes[i] + off[c];
                            img[i].pitch[c] = pp[c];
                        }
                    }
                    auto call = [&] {
                        for (int i = 0; i < batch; ++i) {
                            CJ(jpeggpu_decoder_parse_header(dec[i], &info, data[i], files[i].size()));
                            CJ(jpeggpu_decoder_transfer(dec[i], tmp[i], tmp_size[i], stream));
                            CJ(jpeggpu_decoder_decode(dec[i], &img[i], tmp[i], tmp_size[i], stream));
                        }
                    };
                    // check: every image's planes against the host IDCT
                    call();
                    CK(cudaStreamSynchronize(stream));
                    int max_diff = 0;
                    double se = 0, n = 0;
                    std::vector<uint8_t> got(plane_bytes);
                    for (int i = 0; i < std::min(batch, 4); ++i) { // the 4 distinct pictures
                        const auto ref = HJPG::nvjpeg::parse(files[i]);
                        CK(cudaMemcpy(got.data(), planes[i], plane_bytes, cudaMemcpyDeviceToHost));
                        for (int c = 0; c < info.num_components; ++c) {
                            const auto p = host_plane(ref, c);
                            const int w = 8 * ref.comps[c].blocks_x;
                            for (int y = 0; y < info.sizes_y[c]; ++y)
                                for (int x = 0; x < info.sizes_x[c]; ++x) {
                                    const int e = std::abs(int(got[off[c] + size_t(y) * pp[c] + x]) - p[size_t(y) * w + x]);
                                    max_diff = std::max(max_diff, e);
                                    se += double(e) * e;
                                    n += 1;
                                }
                        }
                    }
                    const double psnr = se ? 10 * std::log10(255.0 * 255.0 * n / se) : 99.0;
                    std::printf("check,jpeggpu,%d,%d,%d,%d,max_diff,%d,psnr_db,%.2f\n", width, height, batch, quality, max_diff, psnr);
                    double best = 1e30;
                    for (int r = 0; r < rounds; ++r) {
                        CK(cudaStreamSynchronize(stream));
                        std::this_thread::sleep_for(std::chrono::milliseconds(cool_down_ms));
                        for (int i = 0; i < warm_ups; ++i) call();
                        auto t0 = std::chrono::steady_clock::now();
                        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(warm_up_ms)) {
                            call();
                            CK(cudaStreamSynchronize(stream));
                        }
                        std::vector<double> ms;
                        cudaEvent_t b, e;
                        CK(cudaEventCreate(&b));
                        CK(cudaEventCreate(&e));
                        for (int i = 0; i < iterations; ++i) {
                            CK(cudaEventRecord(b, stream));
                            call();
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
                        std::printf("bench,jpeggpu,%d,%d,%d,%d,%d,%.4f\n", width, height, batch, quality, r, med);
                        best = std::min(best, med);
                    }
                    const double sec = best * 1e-3;
                    std::printf("best,jpeggpu,%d,%d,%d,%d,ms,%.4f,images_per_s,%.1f,jpeg_mb_per_s,%.1f,bytes_per_image,%.0f,"
                                "speedup_vs_hardware,-,gpix_per_s,%.3f,max_diff,%d,psnr_db,%.2f\n",
                                width, height, batch, quality, best, batch / sec, total / sec * 1e-6, double(total) / batch,
                                double(width) * height * batch / sec * 1e-9, max_diff, psnr);
                    std::fflush(stdout);
                }
                for (int i = 0; i < batch; ++i) {
                    if (tmp[i]) cudaFree(tmp[i]);
                    if (planes[i]) cudaFree(planes[i]);
                    jpeggpu_decoder_cleanup(dec[i]);
                }
                cudaFreeHost(pinned);
            }
            CK(cudaFree(rgb));
        }
    }
    return 0;
}
