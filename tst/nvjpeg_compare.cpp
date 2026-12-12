/**
 * @file nvjpeg_compare.cpp
 * @brief QtTest suite: hjpg against nvJPEG, the baseline it has to beat
 *
 * GPU tests are skipped (not failed) without a GPU; the hjpg slots also without an H100 / sm_90a build.
 *     ./bin/test_nvjpeg_compare                       all tests
 *     ./bin/test_nvjpeg_compare standardTables        nvJPEG at qualities 50..100 writes hjpg's tables: the IJG
 *                                                     scaled Annex K quantization tables (jpeg_tables.hpp) and
 *                                                     the Annex K Huffman tables, baseline 4:2:0, no restarts;
 *                                                     equal tables are what makes sizes and PSNR comparable
 *     ./bin/test_nvjpeg_compare roundTrip             nvJPEG encode, then every decode path (hardware, batched,
 *                                                     gpu, hybrid): PSNR against the source, paths against each
 *                                                     other; the host parser re-counts the scan bit for bit
 *                                                     (checks the parser and the Huffman reference for step 3);
 *                                                     prints "roundtrip," CSV lines
 *     ./bin/test_nvjpeg_compare coefficientsVsHjpg    encoder step 2's quantized coefficients against the ones
 *                                                     in nvJPEG's file of the same picture, and the bits they
 *                                                     cost with the standard tables against nvJPEG's scan: how
 *                                                     close hjpg is to nvJPEG before step 3 exists; prints
 *                                                     "coef," CSV lines
 *     ./bin/test_nvjpeg_compare bitstreamVsHjpg       hjpg's files decoded by every nvJPEG path (skipped until
 *                                                     the encoder writes files, step 4)
 *
 * Timing is not here: test_nvjpeg_baseline (Phase 0 of context.txt) times nvJPEG with hfft's protocol.
 */

#include <common.hpp>
#include <enc_unit.hpp>
#include <jpeg_tables.hpp>

#include "nvjpeg_ref.hpp"
#include "test_utils.hpp"

#include <QtTest/QtTest>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

/// not "nv": CCCL (cuda_fp16.h) has a global namespace nv
namespace nvj = HJPG::nvjpeg;

/// Annex K.3 (as libjpeg and Pillow write them): BITS and HUFFVAL of the four standard tables
const std::array<int, 16> DC_LUMA_BITS = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
const std::array<int, 16> DC_CHROMA_BITS = {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
const std::array<int, 16> AC_LUMA_BITS = {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
const std::array<int, 16> AC_CHROMA_BITS = {0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77};
const std::vector<int> DC_VALS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
const std::vector<int> AC_LUMA_VALS = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14,
    0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09,
    0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65,
    0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
    0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9,
    0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
    0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};
const std::vector<int> AC_CHROMA_VALS = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32,
    0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16,
    0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86,
    0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8,
    0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

bool same_table(const nvj::huffman_table_t &t, const std::array<int, 16> &bits, const std::vector<int> &vals)
{
    return t.present && bits == t.bits && vals == t.vals;
}

/// A device buffer, freed by the destructor
struct device_buffer_t
{
    uint8_t *p = nullptr;
    explicit device_buffer_t(size_t bytes) { CUDA_CHECK(cudaMalloc(&p, bytes)); }
    ~device_buffer_t() { cudaFree(p); }
    device_buffer_t(const device_buffer_t &) = delete;
    device_buffer_t &operator=(const device_buffer_t &) = delete;
};

/// Pictures of a test: uploaded once, @p batch images @p image_bytes apart
struct pictures_t
{
    int width, height;
    size_t pitch, image_bytes;
    std::vector<uint8_t> host;
    device_buffer_t dev;

    pictures_t(int w, int h, int batch, unsigned seed)
        : width(w), height(h), pitch(nvj::rgb_pitch(w)), image_bytes(nvj::rgb_pitch(w) * h),
          host(image_bytes * batch), dev(image_bytes * batch)
    {
        for (auto i = 0; i < batch; ++i) {
            const auto img = nvj::test_picture(w, h, pitch, seed + i);
            std::copy(img.begin(), img.end(), host.begin() + image_bytes * i);
        }
        CUDA_CHECK(cudaMemcpy(dev.p, host.data(), host.size(), cudaMemcpyHostToDevice));
    }
};

/// Quantized coefficients against nvJPEG's for one class of blocks (luma or chroma)
struct coef_diff_t
{
    long long blocks = 0;
    long long coefs = 0;
    long long equal = 0;
    long long off_by_one = 0;
    int max_abs = 0;
    long long dc_differs = 0;

    void add(const int16_t *ours, const int16_t *theirs)
    {
        ++blocks;
        for (auto j = 0; j < 64; ++j) {
            const auto d = std::abs(int(ours[j]) - int(theirs[j]));
            ++coefs;
            equal += 0 == d ? 1 : 0;
            off_by_one += 1 == d ? 1 : 0;
            max_abs = std::max(max_abs, d);
        }
        dc_differs += ours[0] != theirs[0] ? 1 : 0;
    }
    double equal_fraction() const { return coefs ? double(equal) / coefs : 1.0; }
};

} // namespace

class NvjpegCompare : public QObject
{
    Q_OBJECT

    bool m_gpu = false;
    std::string m_why;
    cudaStream_t m_stream = nullptr;

private slots:
    void initTestCase();
    void cleanupTestCase();
    void standardTables();
    void roundTrip();
    void coefficientsVsHjpg();
    void bitstreamVsHjpg();
};

void NvjpegCompare::initTestCase()
{
    HJPG::print_build_config(std::cerr);
    auto count = 0;
    m_gpu = cudaSuccess == cudaGetDeviceCount(&count) && 0 < count;
    if (!m_gpu) {
        m_why = "no CUDA device";
        return;
    }
    HJPG::report_device_capabilities();
    std::cerr << "nvJPEG " << nvj::version() << std::endl;
    CUDA_CHECK(cudaStreamCreateWithFlags(&m_stream, cudaStreamNonBlocking));
}

void NvjpegCompare::cleanupTestCase()
{
    if (m_stream) {
        cudaStreamDestroy(m_stream);
    }
}

void NvjpegCompare::standardTables()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    // 40 x 24: a partial MCU in both directions, so SOF carries the real size
    const pictures_t pic(40, 24, 1, 7);
    nvj::encoder_t enc(m_stream);
    auto bad = 0;
    for (const auto quality : {50, 75, 90, 95, 100}) {
        enc.set_quality(quality);
        enc.encode(pic.dev.p, pic.width, pic.height, pic.pitch, pic.image_bytes, 1);
        const auto r = nvj::parse(enc.bitstream(0));
        auto qbad = 0;
        // frame: 40 x 24, Y 2x2, Cb Cr 1x1, one interleaved scan, no DRI, baseline (parse throws otherwise)
        const auto frame_ok = 40 == r.width && 24 == r.height && size_t(3) == r.comps.size() && 2 == r.comps[0].h &&
                              2 == r.comps[0].v && 1 == r.comps[1].h && 1 == r.comps[1].v && 1 == r.comps[2].h &&
                              1 == r.comps[2].v && 0 == r.restart_interval;
        if (!frame_ok) {
            ++bad;
            std::cout << "q" << quality << ": frame " << r.width << "x" << r.height << ", " << r.comps.size()
                      << " components, DRI " << r.restart_interval << std::endl;
            continue;
        }
        // quantization: the file holds zigzag order, jpeg_tables.hpp row-major
        const auto luma = HJPG::quant_table(HJPG::LUMA_QUANT, quality);
        const auto chroma = HJPG::quant_table(HJPG::CHROMA_QUANT, quality);
        auto q_diffs = 0;
        for (size_t c = 0; c < 3; ++c) {
            const auto &want = 0 == c ? luma : chroma;
            const auto &have = r.dqt.at(r.comps[c].tq);
            for (auto j = 0; j < 64; ++j) {
                q_diffs += want[HJPG::ZIGZAG[j]] != have[j] ? 1 : 0;
            }
        }
        // Huffman: the tables the scan uses
        const auto &y = r.comps[0];
        const auto &cb = r.comps[1];
        const auto huff_ok =
            same_table(r.dc[y.td], DC_LUMA_BITS, DC_VALS) && same_table(r.ac[y.ta], AC_LUMA_BITS, AC_LUMA_VALS) &&
            same_table(r.dc[cb.td], DC_CHROMA_BITS, DC_VALS) && same_table(r.ac[cb.ta], AC_CHROMA_BITS, AC_CHROMA_VALS) &&
            r.comps[2].td == cb.td && r.comps[2].ta == cb.ta;
        std::cout << "tables,q" << quality << ",quant_entries_differing=" << q_diffs
                  << ",huffman=" << (huff_ok ? "annex_k" : "OTHER") << std::endl;
        if (q_diffs) {
            std::cout << "  nvJPEG luma table (zigzag):";
            for (const auto v : r.dqt.at(y.tq)) {
                std::cout << " " << v;
            }
            std::cout << std::endl;
        }
        qbad += q_diffs ? 1 : 0;
        qbad += huff_ok ? 0 : 1;
        bad += qbad;
    }
    QVERIFY2(0 == bad, "nvJPEG does not write hjpg's tables at the same quality: sizes and PSNR are not comparable "
                       "as they stand (see the lines above)");
}

void NvjpegCompare::roundTrip()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::vector<std::unique_ptr<nvj::decoder_t>> decoders;
    for (const auto b : {nvj::backend_t::gpu, nvj::backend_t::hybrid, nvj::backend_t::batched, nvj::backend_t::hardware}) {
        auto d = std::make_unique<nvj::decoder_t>(b, m_stream);
        std::string why;
        if (d->available(why)) {
            decoders.push_back(std::move(d));
        } else {
            std::cout << "skip: decode path " << nvj::backend_name(b) << ": " << why << std::endl;
        }
    }
    QVERIFY(!decoders.empty());
    nvj::encoder_t enc(m_stream);
    std::cout << "roundtrip,width,height,batch,quality,path,bits_per_pixel,psnr_min_db,max_diff_vs_gpu,parser_bits_ok"
              << std::endl;
    auto failures = 0;
    constexpr int batch = 3;
    // 256^2; odd sizes with partial MCUs; 1080p (half an MCU row at the bottom); a 4K frame
    for (const auto &size : {std::array<int, 2>{256, 256}, std::array<int, 2>{1000, 700}, std::array<int, 2>{333, 17},
                             std::array<int, 2>{1920, 1080}, std::array<int, 2>{3840, 2160}}) {
        const pictures_t pic(size[0], size[1], batch, 100);
        device_buffer_t out(pic.image_bytes * batch);
        std::vector<uint8_t> host(pic.image_bytes * batch);
        std::vector<uint8_t> first(pic.image_bytes * batch); // the gpu path's output, the others against it
        for (const auto quality : {75, 95}) {
            enc.set_quality(quality);
            enc.encode(pic.dev.p, pic.width, pic.height, pic.pitch, pic.image_bytes, batch);
            std::vector<std::vector<uint8_t>> files;
            std::vector<const uint8_t *> data;
            std::vector<size_t> lengths;
            auto bytes = size_t(0);
            auto parser_ok = true;
            for (auto i = 0; i < batch; ++i) {
                files.push_back(enc.bitstream(i));
                bytes += files.back().size();
                // the parser decodes the whole scan, and the Huffman reference re-counts it: same bits
                const auto r = nvj::parse(files.back());
                const auto dc_y = r.dc[r.comps[0].td].code_lengths();
                const auto ac_y = r.ac[r.comps[0].ta].code_lengths();
                const auto dc_c = r.dc[r.comps[1].td].code_lengths();
                const auto ac_c = r.ac[r.comps[1].ta].code_lengths();
                std::array<int, 3> pred{};
                auto bits = 0LL;
                for (auto my = 0; my < r.mcus_y; ++my) {
                    for (auto mx = 0; mx < r.mcus_x; ++mx) {
                        for (size_t c = 0; c < 3; ++c) {
                            const auto &comp = r.comps[c];
                            for (auto by = 0; by < comp.v; ++by) {
                                for (auto bx = 0; bx < comp.h; ++bx) {
                                    const auto *blk = comp.coef.data() +
                                                      (size_t(my * comp.v + by) * comp.blocks_x + mx * comp.h + bx) * 64;
                                    bits += nvj::entropy_bits(blk, 1, 0 == c ? dc_y : dc_c, 0 == c ? ac_y : ac_c, pred[c]);
                                }
                            }
                        }
                    }
                }
                // scan bits = what the decoder consumed; the file's scan = those bits + 1-bit padding to a byte
                const auto padded = (bits + 7) >> 3;
                parser_ok &= bits == r.scan_bits && size_t(padded) + r.stuffed_bytes == r.scan_bytes;
                data.push_back(files.back().data());
                lengths.push_back(files.back().size());
            }
            const auto bpp = 8.0 * bytes / (double(batch) * pic.width * pic.height);
            failures += parser_ok ? 0 : 1;
            const auto psnr_floor = 75 == quality ? 28.0 : 32.0;
            for (size_t d = 0; d < decoders.size(); ++d) {
                CUDA_CHECK(cudaMemsetAsync(out.p, 0, pic.image_bytes * batch, m_stream));
                decoders[d]->decode(data, lengths, out.p, pic.pitch, pic.image_bytes);
                CUDA_CHECK(cudaMemcpyAsync(host.data(), out.p, host.size(), cudaMemcpyDeviceToHost, m_stream));
                CUDA_CHECK(cudaStreamSynchronize(m_stream));
                if (0 == d) {
                    first = host;
                }
                auto psnr_min = 99.0;
                auto max_diff = 0;
                for (auto i = 0; i < batch; ++i) {
                    const auto off = pic.image_bytes * i;
                    psnr_min = std::min(psnr_min, nvj::psnr(pic.host.data() + off, pic.pitch, host.data() + off,
                                                           pic.pitch, pic.width, pic.height));
                    max_diff = std::max(max_diff, nvj::max_abs_diff(first.data() + off, pic.pitch, host.data() + off,
                                                                   pic.pitch, pic.width, pic.height));
                }
                std::cout << "roundtrip," << pic.width << "," << pic.height << "," << batch << "," << quality << ","
                          << nvj::backend_name(decoders[d]->backend()) << "," << bpp << "," << psnr_min << ","
                          << max_diff << "," << (parser_ok ? 1 : 0) << std::endl;
                // a decoder may use another IDCT / upsampling: a few levels apart, never a different picture
                failures += psnr_floor > psnr_min ? 1 : 0;
                failures += 16 < max_diff ? 1 : 0;
            }
        }
    }
    QCOMPARE(failures, 0);
}

void NvjpegCompare::coefficientsVsHjpg()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    using unit_t = HJPG::enc_unit_t;
    std::string why;
    if (!unit_t::available(why)) {
        QSKIP(why.c_str());
    }
    nvj::encoder_t enc(m_stream);
    std::cout << "coef,width,height,quality,class,blocks,equal,off_by_one,max_abs,dc_differs,"
                 "hjpg_scan_bits,nvjpeg_scan_bits,bits_ratio"
              << std::endl;
    auto failures = 0;
    for (const auto &size : {std::array<int, 2>{1920, 1080}, std::array<int, 2>{1000, 700}}) {
        const pictures_t pic(size[0], size[1], 1, 300);
        const auto ux_n = unit_t::units_x(pic.width);
        const auto uy_n = unit_t::units_y(pic.height);
        const auto units = size_t(ux_n) * uy_n;
        device_buffer_t dq(units * 192 * 64 * sizeof(int16_t));
        std::vector<int16_t> q(units * 192 * 64);
        for (const auto quality : {75, 95}) {
            unit_t::run(pic.dev.p, pic.width, pic.height, pic.pitch, 1, quality, reinterpret_cast<int16_t *>(dq.p),
                        nullptr, m_stream);
            CUDA_CHECK(cudaMemcpy(q.data(), dq.p, q.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
            enc.set_quality(quality);
            enc.encode(pic.dev.p, pic.width, pic.height, pic.pitch, pic.image_bytes, 1);
            const auto r = nvj::parse(enc.bitstream(0));
            // the same tables, or the coefficients mean different things (standardTables says which differ)
            const auto luma = HJPG::quant_table(HJPG::LUMA_QUANT, quality);
            auto same_q = true;
            for (auto j = 0; j < 64; ++j) {
                same_q &= luma[HJPG::ZIGZAG[j]] == r.dqt.at(r.comps[0].tq)[j];
            }
            if (!same_q) {
                std::cout << "skip: q" << quality << ": nvJPEG's quantization tables are not hjpg's" << std::endl;
                continue;
            }
            const auto dc_y = r.dc[r.comps[0].td].code_lengths();
            const auto ac_y = r.ac[r.comps[0].ta].code_lengths();
            const auto dc_c = r.dc[r.comps[1].td].code_lengths();
            const auto ac_c = r.ac[r.comps[1].ta].code_lengths();
            coef_diff_t dl, dc; // blocks wholly inside the picture: the edge expansion may differ, not compared
            std::array<int, 3> pred{};
            auto ours_bits = 0LL;
            for (auto my = 0; my < r.mcus_y; ++my) {
                for (auto mx = 0; mx < r.mcus_x; ++mx) {
                    // the unit of this MCU and the tile rows of its blocks (unit_tests.cpp ycc_planes_t::unit)
                    const auto ux = mx >> 5;
                    const auto m = mx & 31;
                    const auto *u = q.data() + (size_t(my) * ux_n + ux) * 192 * 64;
                    for (auto by = 0; by < 2; ++by) {
                        for (auto bx = 0; bx < 2; ++bx) {
                            const auto *ours = u + (64 * (m >> 4) + 32 * by + 2 * (m & 15) + bx) * 64;
                            const auto &y = r.comps[0];
                            const auto *theirs =
                                y.coef.data() + (size_t(2 * my + by) * y.blocks_x + 2 * mx + bx) * 64;
                            if (pic.width >= 16 * mx + 8 * bx + 8 && pic.height >= 16 * my + 8 * by + 8) {
                                dl.add(ours, theirs);
                            }
                            ours_bits += nvj::entropy_bits(ours, 1, dc_y, ac_y, pred[0]);
                        }
                    }
                    for (auto c = 1; c < 3; ++c) {
                        const auto *ours = u + (128 + 32 * (c - 1) + m) * 64;
                        const auto &comp = r.comps[c];
                        const auto *theirs = comp.coef.data() + (size_t(my) * comp.blocks_x + mx) * 64;
                        if (pic.width >= 16 * mx + 16 && pic.height >= 16 * my + 16) {
                            dc.add(ours, theirs);
                        }
                        ours_bits += nvj::entropy_bits(ours, 1, dc_c, ac_c, pred[c]);
                    }
                }
            }
            const auto ratio = double(ours_bits) / double(r.scan_bits);
            const std::array<std::pair<const char *, const coef_diff_t *>, 2> classes = {{{"luma", &dl}, {"chroma", &dc}}};
            for (const auto &[name, dp] : classes) {
                const auto &d = *dp;
                std::cout << "coef," << pic.width << "," << pic.height << "," << quality << "," << name << ","
                          << d.blocks << "," << d.equal_fraction() << "," << double(d.off_by_one) / d.coefs << ","
                          << d.max_abs << "," << d.dc_differs << "," << ours_bits << "," << r.scan_bits << ","
                          << ratio << std::endl;
            }
            // Not bit-exact by design (context.txt: libjpeg's float path, not nvJPEG's); colour conversion and
            // DCT rounding may move a coefficient by one. A larger gap is a different transform or table.
            failures += 0.98 > dl.equal_fraction() ? 1 : 0;
            failures += 0.95 > dc.equal_fraction() ? 1 : 0;
            failures += 0.02 < std::fabs(ratio - 1.0) ? 1 : 0;
        }
    }
    QCOMPARE(failures, 0);
}

void NvjpegCompare::bitstreamVsHjpg()
{
    // Step 4 (context.txt): once the encoder writes JFIF files, decode them with every decoder_t path
    // (as roundTrip does for nvJPEG's own) and compare PSNR and bytes with nvJPEG's file at the same quality
    QSKIP("hjpg's encoder writes no files yet (steps 3-4)");
}

QTEST_MAIN(NvjpegCompare)
#include "nvjpeg_compare.moc"
