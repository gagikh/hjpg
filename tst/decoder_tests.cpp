/**
 * @file decoder_tests.cpp
 * @brief QtTest suite of the decoder (docs/decoder_plan.md)
 *
 *     ./bin/test_decoder_tests                    all tests
 *     ./bin/test_decoder_tests entropyDecode      step D2: one mixed batch of files decoded by the self-synchronizing
 *                                                 GPU Huffman decoder (dec_entropy_t), subsequences of 1024, 4096 and
 *                                                 8192 bits; every block against nvjpeg_ref.hpp's serial host decoder.
 *                                                 Files: nvJPEG's encoder at 4:4:4, 4:2:2, 4:2:0 (and gray if it
 *                                                 takes it), q50/75/95, standard and optimized Huffman tables, with
 *                                                 and without restart markers; hjpg's encoder (4:2:0, q50..100, with
 *                                                 and without a restart per MCU row) when sm_90a code is available.
 *                                                 Prints "decode," CSV lines (one per subsequence size) and
 *                                                 "decode_file," lines (one per file kind)
 *     ./bin/test_decoder_tests decoderE2E         decoder_t (host files -> device RGB, the threaded host parser, reused
 *                                                 buffers, segments found on the GPU): the device's segment table
 *                                                 equal to the host parser's (bounds, lengths, subsequences), and the
 *                                                 same RGB bytes as decoderEnd's step path, for the whole batch, a
 *                                                 smaller batch after it (buffers reused) and one host thread
 *     ./bin/test_decoder_tests decoderEnd         steps D2 + D3: the same batch to RGB (wgmma dequantization + IDCT with
 *                                                 the hi + lo split, fancy upsampling, colour) against a host decoder
 *                                                 from nvjpeg_ref.hpp's coefficients: the planes (float64 IDCT; at most
 *                                                 1 level, a share below 1e-4: ties) and the RGB (the host's upsampling
 *                                                 and colour of the GPU's planes: exact); prints "decode_end," lines
 */

#include <common.hpp>
#include <dec_entropy.hpp>
#include <dec_transform.hpp>
#include <decoder.hpp>
#include <encoder.hpp>
#include <probe_transform.hpp>

#include "nvjpeg_ref.hpp"
#include "test_utils.hpp"

#include <QtTest/QtTest>
#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <jpeg_tables.hpp>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

struct test_file_t
{
    std::string name;
    std::vector<uint8_t> bytes;
};

/// nvJPEG's encoder with the given chroma subsampling, Huffman optimization and restart interval (MCUs)
bool nvjpeg_file(const uint8_t *d_rgb, int width, int height, size_t pitch, nvjpegChromaSubsampling_t css,
                 int quality, bool optimized, int restart, std::vector<uint8_t> &out, std::string &why)
{
    nvjpegHandle_t h = nullptr;
    nvjpegEncoderParams_t p = nullptr;
    nvjpegEncoderState_t s = nullptr;
    auto ok = NVJPEG_STATUS_SUCCESS == nvjpegCreateSimple(&h);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderParamsCreate(h, &p, nullptr);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderStateCreate(h, &s, nullptr);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderParamsSetEncoding(p, NVJPEG_ENCODING_BASELINE_DCT, nullptr);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderParamsSetSamplingFactors(p, css, nullptr);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderParamsSetQuality(p, quality, nullptr);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderParamsSetOptimizedHuffman(p, optimized ? 1 : 0, nullptr);
    ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncoderParamsSetRestartInterval(p, restart, nullptr);
    if (ok) {
        nvjpegImage_t src{};
        src.channel[0] = const_cast<uint8_t *>(d_rgb);
        src.pitch[0] = pitch;
        const auto st = nvjpegEncodeImage(h, s, p, &src, NVJPEG_INPUT_RGBI, width, height, nullptr);
        ok = NVJPEG_STATUS_SUCCESS == st;
        if (!ok) {
            why = std::string("nvjpegEncodeImage: ") + HJPG::nvjpeg::status_name(st);
        }
    } else {
        why = "nvJPEG encoder setup failed";
    }
    if (ok) {
        size_t n = 0;
        ok = NVJPEG_STATUS_SUCCESS == nvjpegEncodeRetrieveBitstream(h, s, nullptr, &n, nullptr);
        out.resize(n);
        ok = ok && NVJPEG_STATUS_SUCCESS == nvjpegEncodeRetrieveBitstream(h, s, out.data(), &n, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        out.resize(n);
    }
    if (s) {
        nvjpegEncoderStateDestroy(s);
    }
    if (p) {
        nvjpegEncoderParamsDestroy(p);
    }
    if (h) {
        nvjpegDestroy(h);
    }
    return ok;
}

std::vector<test_file_t> make_files(bool hjpg_encoder, std::vector<std::string> &skipped)
{
    std::vector<test_file_t> files;
    struct size_t3
    {
        int w, h;
    };
    for (const auto sz : {size_t3{1920, 1080}, size_t3{1000, 700}, size_t3{72, 40}}) {
        const auto pitch = HJPG::nvjpeg::rgb_pitch(sz.w);
        const auto img = HJPG::nvjpeg::test_picture(sz.w, sz.h, pitch, unsigned(sz.w + sz.h));
        uint8_t *d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, img.size()));
        CUDA_CHECK(cudaMemcpy(d, img.data(), img.size(), cudaMemcpyHostToDevice));
        const auto stem = std::to_string(sz.w) + "x" + std::to_string(sz.h);
        const std::pair<nvjpegChromaSubsampling_t, const char *> csss[] = {
            {NVJPEG_CSS_444, "444"}, {NVJPEG_CSS_422, "422"}, {NVJPEG_CSS_420, "420"}, {NVJPEG_CSS_GRAY, "gray"}};
        for (const auto &css : csss) {
            for (const auto q : {50, 75, 95}) {
                for (const auto opt : {false, true}) {
                    for (const auto restart : {0, 7}) {
                        test_file_t f;
                        f.name = "nvjpeg_" + stem + "_" + css.second + "_q" + std::to_string(q) + (opt ? "_opt" : "") +
                                 (restart ? "_r" + std::to_string(restart) : "");
                        std::string why;
                        if (nvjpeg_file(d, sz.w, sz.h, pitch, css.first, q, opt, restart, f.bytes, why)) {
                            files.push_back(std::move(f));
                        } else {
                            skipped.push_back(f.name + " (" + why + ")");
                        }
                    }
                }
            }
        }
        if (hjpg_encoder && 64 <= sz.w) {
            for (const auto q : {50, 75, 95, 100}) {
                for (const auto restart : {false, true}) {
                    HJPG::encoder_t enc(sz.w, sz.h, pitch, 1, q, restart);
                    const auto cap = enc.max_bytes();
                    uint8_t *out = nullptr;
                    uint64_t *size = nullptr;
                    int *status = nullptr;
                    CUDA_CHECK(cudaMalloc(&out, cap));
                    CUDA_CHECK(cudaMalloc(&size, sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&status, sizeof(int)));
                    enc.encode(d, out, cap, size, status, nullptr);
                    uint64_t n = 0;
                    CUDA_CHECK(cudaMemcpy(&n, size, sizeof(n), cudaMemcpyDeviceToHost));
                    test_file_t f;
                    f.name = "hjpg_" + stem + "_420_q" + std::to_string(q) + (restart ? "_rrow" : "");
                    f.bytes.resize(n);
                    CUDA_CHECK(cudaMemcpy(f.bytes.data(), out, n, cudaMemcpyDeviceToHost));
                    files.push_back(std::move(f));
                    cudaFree(out);
                    cudaFree(size);
                    cudaFree(status);
                }
            }
        }
        cudaFree(d);
    }
    return files;
}

/// A component's samples (8 blocks_x wide, padded to whole blocks) and what upsampling needs
struct host_plane_t
{
    std::vector<int> s;
    int w = 0, h = 0, cw = 0, ch = 0, fh = 1, fv = 1;
    int at(int y, int x) const { return s[size_t(y) * w + x]; }
};

/// The host decoder's planes (py/jpeg_dec_model.py idct_planes: float64 IDCT, round half up). X is snapped to a
/// 2^-20 grid first: an exact tie (X = k + 1/2, flat blocks with odd q / 8) must not depend on the last bit of the
/// cosine products; the GPU computes those ties exactly (q / 8 is exact in B'_hi, B'_lo = 0)
std::vector<host_plane_t> host_planes(const HJPG::nvjpeg::parsed_t &r)
{
    double C[8][8];
    for (auto u = 0; u < 8; ++u) {
        for (auto x = 0; x < 8; ++x) {
            C[u][x] = (0 == u ? std::sqrt(1.0 / 8) : std::sqrt(2.0 / 8)) * std::cos(M_PI * (2 * x + 1) * u / 16.0);
        }
    }
    auto hmax = 1, vmax = 1;
    for (const auto &c : r.comps) {
        hmax = std::max(hmax, c.h);
        vmax = std::max(vmax, c.v);
    }
    std::vector<host_plane_t> planes;
    for (const auto &c : r.comps) {
        host_plane_t p;
        p.w = 8 * c.blocks_x;
        p.h = 8 * c.blocks_y;
        p.cw = (r.width * c.h + hmax - 1) / hmax;
        p.ch = (r.height * c.v + vmax - 1) / vmax;
        p.fh = hmax / c.h;
        p.fv = vmax / c.v;
        p.s.assign(size_t(p.w) * p.h, 0);
        for (auto by = 0; by < c.blocks_y; ++by) {
            for (auto bx = 0; bx < c.blocks_x; ++bx) {
                const auto *zz = c.coef.data() + (size_t(by) * c.blocks_x + bx) * 64;
                double F[8][8] = {}, T[8][8] = {};
                for (auto j = 0; j < 64; ++j) {
                    const auto uv = HJPG::ZIGZAG[j];
                    F[uv >> 3][uv & 7] = double(zz[j]) * r.dqt[c.tq][j];
                }
                for (auto u = 0; u < 8; ++u) {
                    for (auto x = 0; x < 8; ++x) {
                        auto a = 0.0;
                        for (auto v = 0; v < 8; ++v) {
                            a += F[u][v] * C[v][x];
                        }
                        T[u][x] = a;
                    }
                }
                for (auto y = 0; y < 8; ++y) {
                    for (auto x = 0; x < 8; ++x) {
                        auto a = 0.0;
                        for (auto u = 0; u < 8; ++u) {
                            a += C[u][y] * T[u][x];
                        }
                        a = std::nearbyint(a * 1048576.0) / 1048576.0;
                        p.s[size_t(8 * by + y) * p.w + 8 * bx + x] = std::min(255, std::max(0, int(std::floor(a + 128.5))));
                    }
                }
            }
        }
        planes.push_back(std::move(p));
    }
    return planes;
}

/// libjpeg's fancy upsampling and integer colour (py/jpeg_dec_model.py upsample, ycc_to_rgb) on the host
std::vector<uint8_t> host_colour(const std::vector<host_plane_t> &planes, int width, int height, size_t pitch)
{
    const auto up = [](const host_plane_t &p, int x, int y) {
        if (1 == p.fh && 1 == p.fv) {
            return p.at(y, x);
        }
        if (2 == p.fh && 1 == p.fv) {
            const auto cx = x >> 1;
            if (0 == (x & 1)) {
                return 0 == cx ? p.at(y, cx) : (3 * p.at(y, cx) + p.at(y, cx - 1) + 1) >> 2;
            }
            return p.cw - 1 == cx ? p.at(y, cx) : (3 * p.at(y, cx) + p.at(y, cx + 1) + 2) >> 2;
        }
        if (2 == p.fh && 2 == p.fv) {
            const auto cy = y >> 1;
            const auto ny = std::min(std::max(cy + ((y & 1) ? 1 : -1), 0), p.ch - 1);
            const auto cx = x >> 1;
            const auto sum = [&](int xx) { return 3 * p.at(cy, xx) + p.at(ny, xx); };
            const auto s = sum(cx);
            if (1 == p.cw) {
                return (4 * s + 8) >> 4;
            }
            if (0 == (x & 1)) {
                return 0 == cx ? (4 * s + 8) >> 4 : (3 * s + sum(cx - 1) + 8) >> 4;
            }
            return p.cw - 1 == cx ? (4 * s + 7) >> 4 : (3 * s + sum(cx + 1) + 7) >> 4;
        }
        return p.at(y / p.fv, x / p.fh);
    };
    std::vector<uint8_t> out(pitch * height, 0);
    for (auto y = 0; y < height; ++y) {
        for (auto x = 0; x < width; ++x) {
            auto *o = out.data() + size_t(y) * pitch + 3 * x;
            const auto Y = up(planes[0], x, y);
            if (1 == planes.size()) {
                o[0] = o[1] = o[2] = uint8_t(Y);
                continue;
            }
            const auto cb = up(planes[1], x, y) - 128;
            const auto cr = up(planes[2], x, y) - 128;
            const auto R = Y + ((91881 * cr + 32768) >> 16);
            const auto G = Y + ((-22554 * cb - 46802 * cr + 32768) >> 16);
            const auto B = Y + ((116130 * cb + 32768) >> 16);
            o[0] = uint8_t(std::min(std::max(R, 0), 255));
            o[1] = uint8_t(std::min(std::max(G, 0), 255));
            o[2] = uint8_t(std::min(std::max(B, 0), 255));
        }
    }
    return out;
}

/// Blocks of file @p fi that differ from the host decoder's (the file's single interleaved scan)
long long compare_file(const HJPG::dec_plan_t &plan, int fi, const std::vector<int16_t> &coef,
                       const HJPG::nvjpeg::parsed_t &ref)
{
    const auto &f = plan.files[fi];
    if (1 != f.scans.size() || f.comps.size() != ref.comps.size()) {
        return -1;
    }
    const auto &sc = f.scans[0];
    long long bad = 0;
    long long j = 0;
    for (auto my = 0; my < sc.mcus_y; ++my) {
        for (auto mx = 0; mx < sc.mcus_x; ++mx) {
            for (const auto ci : sc.comps) {
                const auto &c = ref.comps[ci];
                for (auto by = 0; by < c.v; ++by) {
                    for (auto bx = 0; bx < c.h; ++bx, ++j) {
                        const auto *r = c.coef.data() + (size_t(my * c.v + by) * c.blocks_x + mx * c.h + bx) * 64;
                        const auto *g = coef.data() + (sc.block_base + j) * 64;
                        bad += std::equal(r, r + 64, g) ? 0 : 1;
                    }
                }
            }
        }
    }
    return bad;
}

} // namespace

class DecoderTests : public QObject
{
    Q_OBJECT

private slots:
    void initTestCase();
    void entropyDecode();
    void decoderEnd();
    void decoderE2E();
};

void DecoderTests::initTestCase()
{
    HJPG::print_build_config(std::cerr);
    HJPG::report_device_capabilities();
}

void DecoderTests::entropyDecode()
{
    std::string why;
    const auto hjpg_encoder = HJPG::probe_transform_t::available(why);
    std::vector<std::string> skipped;
    const auto files = make_files(hjpg_encoder, skipped);
    for (const auto &s : skipped) {
        std::cout << "skipped," << s << std::endl;
    }
    if (!hjpg_encoder) {
        std::cout << "skipped,hjpg encoder files (" << why << ")" << std::endl;
    }
    std::vector<std::vector<uint8_t>> inputs;
    std::vector<HJPG::nvjpeg::parsed_t> refs;
    long long bytes = 0;
    for (const auto &f : files) {
        inputs.push_back(f.bytes);
        refs.push_back(HJPG::nvjpeg::parse(f.bytes));
        bytes += static_cast<long long>(f.bytes.size());
    }
    std::cout << "decode,subseq_bits,files,bytes,segments,subsequences,blocks,passes,changed_per_pass,redecoded,"
                 "bad_blocks,bad_status,ms"
              << std::endl;
    long long bad_total = 0;
    for (const auto S : {1024, 4096, 8192}) {
        const auto plan = HJPG::dec_plan_t::build(inputs, S);
        HJPG::dec_entropy_t::device_t dev(plan);
        HJPG::dec_entropy_t::run(plan, dev, nullptr); // warm-up
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        const auto st = HJPG::dec_entropy_t::run(plan, dev, nullptr);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        auto ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::vector<int16_t> coef(plan.blocks * 64);
        std::vector<int> status(plan.segments.size());
        CUDA_CHECK(cudaMemcpy(coef.data(), dev.coef, coef.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(status.data(), dev.status, status.size() * sizeof(int), cudaMemcpyDeviceToHost));
        long long bad = 0;
        std::map<std::string, std::pair<int, long long>> kinds; // kind -> files, bad blocks
        for (size_t fi = 0; fi < files.size(); ++fi) {
            const auto b = compare_file(plan, int(fi), coef, refs[fi]);
            const auto nb = 0 > b ? 1 : b;
            bad += nb;
            auto kind = files[fi].name;
            kind = kind.substr(0, kind.find('_')) + kind.substr(kind.find('_', kind.find('_') + 1));
            kinds[kind].first += 1;
            kinds[kind].second += nb;
            if (nb) {
                std::cout << "bad_file," << S << "," << files[fi].name << "," << b << std::endl;
            }
        }
        const auto bad_status = std::count_if(status.begin(), status.end(), [](int s) { return 0 != s; });
        std::string changed;
        for (const auto c : st.changed) {
            changed += (changed.empty() ? "" : "/") + std::to_string(c);
        }
        std::cout << "decode," << S << "," << files.size() << "," << bytes << "," << plan.segments.size() << ","
                  << plan.subs << "," << plan.blocks << "," << st.passes << "," << changed << "," << st.redecoded
                  << "," << bad << "," << bad_status << "," << ms << std::endl;
        if (8192 == S) {
            for (const auto &k : kinds) {
                std::cout << "decode_file," << k.first << "," << k.second.first << "," << k.second.second << std::endl;
            }
        }
        bad_total += bad + bad_status;
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
    }
    QCOMPARE(bad_total, 0LL);
}

void DecoderTests::decoderEnd()
{
    std::string why;
    if (!HJPG::probe_transform_t::available(why)) {
        QSKIP(why.c_str());
    }
    std::vector<std::string> skipped;
    const auto files = make_files(true, skipped);
    std::vector<std::vector<uint8_t>> inputs;
    for (const auto &f : files) {
        inputs.push_back(f.bytes);
    }
    const auto plan = HJPG::dec_plan_t::build(inputs, 8192);
    HJPG::dec_entropy_t::device_t ent(plan);
    HJPG::dec_transform_t::device_t tr(plan);
    HJPG::dec_entropy_t::run(plan, ent, nullptr);
    HJPG::dec_transform_t::launch(ent.coef, tr, nullptr); // warm-up
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaMemset(tr.rgb, 0xA5, tr.rgb_bytes));
    CUDA_CHECK(cudaEventRecord(e0));
    HJPG::dec_transform_t::launch(ent.coef, tr, nullptr);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    auto ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    std::vector<uint8_t> rgb(tr.rgb_bytes), planes(tr.plane_bytes);
    CUDA_CHECK(cudaMemcpy(rgb.data(), tr.rgb, rgb.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(planes.data(), tr.planes, planes.size(), cudaMemcpyDeviceToHost));
    // 1. the transform: the GPU planes against the host's (samples inside the image's components)
    // 2. the colour stage: the GPU RGB against the host's upsampling + colour of the GPU planes: exact
    std::cout << "decode_end,file,samples,differ,max_diff,rgb_bad" << std::endl;
    long long samples = 0, differ = 0, rgb_bad = 0;
    auto worst = 0;
    for (size_t fi = 0; fi < files.size(); ++fi) {
        const auto ref = HJPG::nvjpeg::parse(files[fi].bytes);
        const auto &im = tr.host_images[fi];
        auto host = host_planes(ref);
        long long d = 0, n = 0;
        auto mx = 0;
        for (size_t c = 0; c < host.size(); ++c) {
            auto &p = host[c];
            for (auto y = 0; y < p.ch; ++y) {
                for (auto x = 0; x < p.cw; ++x) {
                    const auto g = int(planes[im.plane[c] + size_t(y) * im.pitch[c] + x]);
                    const auto e = std::abs(g - p.at(y, x));
                    d += e ? 1 : 0;
                    mx = std::max(mx, e);
                    ++n;
                }
            }
            // the GPU's samples for the colour check (whole padded plane, as the kernel reads it)
            for (auto y = 0; y < p.h; ++y) {
                for (auto x = 0; x < p.w; ++x) {
                    p.s[size_t(y) * p.w + x] = planes[im.plane[c] + size_t(y) * im.pitch[c] + x];
                }
            }
        }
        const auto pitch = HJPG::dec_transform_t::rgb_pitch(ref.width);
        const auto want = host_colour(host, ref.width, ref.height, pitch);
        const auto *gpu = rgb.data() + tr.out_offset[fi];
        long long bad = 0;
        for (auto y = 0; y < ref.height; ++y) {
            for (auto x = 0; x < 3 * ref.width; ++x) {
                bad += gpu[size_t(y) * pitch + x] != want[size_t(y) * pitch + x] ? 1 : 0;
            }
        }
        if (d || bad || 0 == fi % 24) {
            std::cout << "decode_end," << files[fi].name << "," << n << "," << d << "," << mx << "," << bad << std::endl;
        }
        samples += n;
        differ += d;
        rgb_bad += bad;
        worst = std::max(worst, mx);
    }
    std::cout << "decode_end_total,files," << files.size() << ",samples," << samples << ",differ," << differ
              << ",max_diff," << worst << ",rgb_bad," << rgb_bad << ",d3_ms," << ms << ",tiles," << tr.tiles_n
              << std::endl;
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    QVERIFY2(1 >= worst, "a sample differs by more than one level from the host decoder");
    QVERIFY2(differ * 10000 <= samples, "more than 1e-4 of the samples differ from the host decoder");
    QCOMPARE(rgb_bad, 0LL);
}

void DecoderTests::decoderE2E()
{
    std::string why;
    if (!HJPG::probe_transform_t::available(why)) {
        QSKIP(why.c_str());
    }
    std::vector<std::string> skipped;
    const auto files = make_files(true, skipped);
    std::vector<std::vector<uint8_t>> inputs;
    for (const auto &f : files) {
        inputs.push_back(f.bytes);
    }
    // the step path (decoderEnd's) as the reference
    const auto plan = HJPG::dec_plan_t::build(inputs, 8192);
    HJPG::dec_entropy_t::device_t ent(plan);
    HJPG::dec_transform_t::device_t tr(plan);
    HJPG::dec_entropy_t::run(plan, ent, nullptr);
    HJPG::dec_transform_t::launch(ent.coef, tr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> want(tr.rgb_bytes);
    CUDA_CHECK(cudaMemcpy(want.data(), tr.rgb, want.size(), cudaMemcpyDeviceToHost));

    std::vector<const uint8_t *> data;
    std::vector<size_t> lengths;
    for (const auto &in : inputs) {
        data.push_back(in.data());
        lengths.push_back(in.size());
    }
    // decodes files [first, first + n) and compares every row of every image with the step path's
    const auto check = [&](HJPG::decoder_t &dec, size_t first, size_t n, const char *what) {
        const auto st = dec.decode(data.data() + first, lengths.data() + first, n);
        long long bad_status = 0, bad_segments = 0, segments = 0, regions = 0, bound = 0;
        uint32_t gpu_subs = 0, host_subs = 0;
        for (size_t p = 0; p < dec.parts(); ++p) {
            std::vector<int> status(dec.segments(p));
            CUDA_CHECK(cudaMemcpy(status.data(), dec.status(p), status.size() * sizeof(int), cudaMemcpyDeviceToHost));
            bad_status += std::count_if(status.begin(), status.end(), [](int v) { return 0 != v; });
            // the segment table the GPU made against the host parser's (the same files and subsequence length)
            const auto a = first + dec.first(p);
            const std::vector<std::vector<uint8_t>> part(inputs.begin() + a, inputs.begin() + a + dec.plan(p).files.size());
            const auto host = HJPG::dec_plan_t::build(part, dec.plan(p).subseq_bits);
            std::vector<HJPG::dec_segment_t> gpu(dec.segments(p));
            CUDA_CHECK(cudaMemcpy(gpu.data(), dec.entropy(p).segments, gpu.size() * sizeof(HJPG::dec_segment_t),
                                  cudaMemcpyDeviceToHost));
            uint32_t subs = 0;
            CUDA_CHECK(cudaMemcpy(&subs, dec.entropy(p).subs_count, sizeof(subs), cudaMemcpyDeviceToHost));
            bad_segments += gpu.size() == host.segments.size() ? 0 : 1;
            for (size_t k = 0; gpu.size() == host.segments.size() && k < gpu.size(); ++k) {
                const auto &x = gpu[k], &y = host.segments[k];
                bad_segments += x.begin != y.begin || x.stuffed_bytes != y.stuffed_bytes || x.sub_base != y.sub_base ||
                                x.subs != y.subs || x.block_base != y.block_base || x.blocks != y.blocks;
            }
            gpu_subs += subs;
            host_subs += host.subs;
            segments += gpu.size();
            regions += dec.plan(p).regions.size();
            bound += dec.plan(p).subs;
        }
        long long bad_rows = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto &im = tr.host_images[first + i];
            const auto pitch = size_t(im.out_pitch);
            std::vector<uint8_t> got(pitch * im.height);
            CUDA_CHECK(cudaMemcpy(got.data(), dec.image(i), got.size(), cudaMemcpyDeviceToHost));
            for (uint32_t y = 0; y < im.height; ++y) {
                bad_rows += 0 != std::memcmp(got.data() + y * pitch, want.data() + tr.out_offset[first + i] + y * pitch,
                                             3 * size_t(im.width));
            }
        }
        std::cout << "decode_e2e," << what << ",files," << n << ",parts," << dec.parts() << ",regions," << regions
                  << ",segments," << segments << ",bad_segments," << bad_segments << ",subs," << gpu_subs
                  << ",host_subs," << host_subs << ",bound," << bound << ",bad_status," << bad_status << ",bad_rows,"
                  << bad_rows << ",passes," << st.passes << ",parse_ms," << dec.times().parse_ms << ",upload_ms,"
                  << dec.times().upload_ms << ",setup_ms," << dec.times().setup_ms << std::endl;
        QCOMPARE(bad_segments, 0LL);
        QCOMPARE(gpu_subs, host_subs);
        QCOMPARE(bad_status, 0LL);
        QCOMPARE(bad_rows, 0LL);
    };
    HJPG::decoder_t dec(nullptr, 8192);
    dec.set_split_bytes(SIZE_MAX); // one part
    check(dec, 0, files.size(), "all");
    check(dec, files.size() / 3, files.size() / 2, "half_reused");
    check(dec, 0, files.size(), "all_again");
    HJPG::decoder_t one(nullptr, 8192, 1);
    one.set_split_bytes(SIZE_MAX);
    check(one, 0, files.size(), "one_thread");
    HJPG::decoder_t automatic(nullptr);
    check(automatic, 0, 1, "single_auto_S");
    // two overlapped parts on two streams, reused, then one part again with the same buffers
    HJPG::decoder_t split(nullptr, 8192);
    split.set_split_bytes(0);
    check(split, 0, files.size(), "split");
    check(split, files.size() / 3, files.size() / 2, "split_half_reused");
    check(split, 0, 1, "split_single"); // one file: one part
    split.set_split_bytes(SIZE_MAX);
    check(split, 0, files.size(), "split_off");
}

QTEST_MAIN(DecoderTests)
#include "decoder_tests.moc"
