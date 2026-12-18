/**
 * @file unit_tests.cpp
 * @brief QtTest suite for the GPU parts of hjpg
 *
 * GPU tests are skipped (not failed) when no H100 / sm_90a code is available.
 *     ./bin/test_unit_tests                       all tests
 *     ./bin/test_unit_tests transformTile         encoder step 1: 64 blocks x (B_hi + B_lo) on wgmma, against
 *                                                 float64 at qualities 50..100; prints "transform," CSV lines
 *     ./bin/test_unit_tests unitTransform         encoder step 2: every unit of two images (one with partial units
 *                                                 and a padded pitch) through TMA, edge expansion, colour, 4:2:0
 *                                                 and the transform; A tiles and coefficients against the host
 *                                                 reference (py/jpeg_enc_dataflow.py); prints "unit," CSV lines
 *     ./bin/test_unit_tests entropyUnit           encoder step 3: step 2 then the warp entropy coder on every unit of
 *                                                 the same two images, q 50..100, with and without a restart segment
 *                                                 per MCU row; every unit stream against the slice of a serial host
 *                                                 encoder (py/jpeg_enc_entropy.py); prints "entropy," CSV lines
 *     ./bin/test_unit_tests encoderEnd            encoder steps 2, 3, 4: whole JFIF files of the same images, against
 *                                                 a serial host encoder byte for byte (py/jpeg_enc_assembly.py), and
 *                                                 a too small buffer (status, size, nothing written); writes image 0
 *                                                 of every case to assembly_out/ (.jpg, and the source as .ppm) for a
 *                                                 decoder check; prints "assembly," CSV lines
 *     ./bin/test_unit_tests encoderFused          encoder step 5: the persistent fused kernel (steps 2 + 3) against the
 *                                                 separate kernels unit by unit (full grid and 7 CTAs: many units per
 *                                                 CTA, both pipeline slots, every parity), and encoder_t's files
 *                                                 (fused and unfused) against the serial host encoder; prints "fused,"
 *
 * The kernels come with their plans (py/): each one adds its probes and steps here, numbered as in
 * the plan, as in hfft.
 */

#include <common.hpp>
#include <enc_assembly.hpp>
#include <enc_entropy.hpp>
#include <enc_fused.hpp>
#include <enc_unit.hpp>
#include <encoder.hpp>
#include <jpeg_tables.hpp>
#include <probe_transform.hpp>

#include "test_utils.hpp"

#include <QtTest/QtTest>
#include <cuda_fp16.h>
#include <cuda_runtime.h> // the typed cudaMalloc overload

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using transform_t = HJPG::probe_transform_t;

/// Round half away from zero, as the kernel and libjpeg
int round_away(double x)
{
    return int(std::copysign(std::floor(std::fabs(x) + 0.5), x));
}

/// Device buffers of the transform tile, freed by the destructor
struct transform_buffers_t
{
    __half *X = nullptr;
    __half *B_hi = nullptr;
    __half *B_lo = nullptr;
    float *D = nullptr;
    int *Q = nullptr;

    transform_buffers_t()
    {
        CUDA_CHECK(cudaMalloc(&X, 64 * 64 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&B_hi, 64 * 64 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&B_lo, 64 * 64 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&D, 64 * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&Q, 64 * 64 * sizeof(int)));
    }
    ~transform_buffers_t()
    {
        cudaFree(X);
        cudaFree(B_hi);
        cudaFree(B_lo);
        cudaFree(D);
        cudaFree(Q);
    }
    transform_buffers_t(const transform_buffers_t &) = delete;
    transform_buffers_t &operator=(const transform_buffers_t &) = delete;
};

/// What one run of the tile gives against float64
struct transform_check_t
{
    double max_err = 0; ///< largest |D - D_ref|, in quantization steps
    int flips = 0;      ///< Q != round(D_ref) where D_ref is not within TIE_BAND of a tie
    int ties = 0;       ///< D_ref within TIE_BAND of x.5: any implementation decides those arbitrarily
};

/// A coefficient this close to x.5 (in steps) counts as a tie; the split's error is ~1e-4 steps
constexpr double TIE_BAND = 1e-3;

/**
 * @brief Runs the tile on blocks X (rows of 64 integers in [-128, 127]) with B for quantization table q;
 *        split = false runs B_hi alone (B_lo = 0), the fp16-only variant, for comparison
 */
transform_check_t run_transform(transform_buffers_t &buf, const std::vector<int> &X, const std::array<int, 64> &q,
                                bool split)
{
    const auto b = HJPG::transform_matrix(q);
    std::array<__half, 64 * 64> hi{};
    std::array<__half, 64 * 64> lo{};
    HJPG::split_halves(b, hi, lo);
    if (!split) {
        std::fill(lo.begin(), lo.end(), __float2half(0.f));
    }
    std::vector<__half> hx(X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        hx[i] = __float2half(float(X[i])); // integers in [-128, 127]: exact
    }
    CUDA_CHECK(cudaMemcpy(buf.X, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.B_hi, hi.data(), hi.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.B_lo, lo.data(), lo.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(buf.D, 0xff, 64 * 64 * sizeof(float))); // NaN: unwritten values fail
    transform_t::run(buf.X, buf.B_hi, buf.B_lo, buf.D, buf.Q, nullptr);
    std::vector<float> d(64 * 64);
    std::vector<int> qv(64 * 64);
    CUDA_CHECK(cudaMemcpy(d.data(), buf.D, d.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(qv.data(), buf.Q, qv.size() * sizeof(int), cudaMemcpyDeviceToHost));
    transform_check_t c;
    for (auto m = 0; m < 64; ++m) {
        for (auto j = 0; j < 64; ++j) {
            auto ref = 0.0;
            for (auto k = 0; k < 64; ++k) {
                ref += double(X[m * 64 + k]) * b[k * 64 + j];
            }
            const auto e = std::fabs(double(d[m * 64 + j]) - ref);
            c.max_err = std::isnan(e) ? INFINITY : std::max(c.max_err, e);
            const auto tie = TIE_BAND > std::fabs(std::fabs(ref - std::trunc(ref)) - 0.5);
            if (tie) {
                ++c.ties;
            } else if (round_away(ref) != qv[m * 64 + j]) {
                ++c.flips;
            }
        }
    }
    return c;
}

/// 64 blocks: 32 of uniform random integers (texture, the worst case) and 32 smooth gradients
std::vector<int> test_blocks(unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> pixel(0, 255);
    std::uniform_real_distribution<double> slope(-12.0, 12.0);
    std::vector<int> x(64 * 64);
    for (auto m = 0; m < 64; ++m) {
        const auto base = pixel(gen);
        const auto sy = slope(gen);
        const auto sx = slope(gen);
        for (auto k = 0; k < 64; ++k) {
            const auto p = 32 > m ? pixel(gen) : std::clamp(int(std::lround(base + sy * (k >> 3) + sx * (k & 7))), 0, 255);
            x[m * 64 + k] = p - 128;
        }
    }
    return x;
}

// ---------------------------------------------------------------- step 2: the host reference

/// A test picture: smooth waves plus noise, one per seed (as py/jpeg_enc_dataflow.py test_image)
std::vector<uint8_t> test_image(int width, int height, size_t pitch, unsigned seed)
{
    std::mt19937 gen(seed);
    std::normal_distribution<double> noise(0.0, 25.0);
    std::vector<uint8_t> img(pitch * height, 0);
    for (auto y = 0; y < height; ++y) {
        for (auto x = 0; x < width; ++x) {
            for (auto c = 0; c < 3; ++c) {
                const auto v = 128 + 90 * std::sin(x / 37.0 + c + seed) * std::cos(y / 23.0 - c) + noise(gen);
                img[y * pitch + 3 * x + c] = uint8_t(std::clamp(int(std::lround(v)), 0, 255));
            }
        }
    }
    return img;
}

/// libjpeg's colour conversion (jccolor.c), h2v2 downsampling (jcsample.c) and edge expansion of one image
struct ycc_planes_t
{
    int wp = 0; ///< width and height expanded to whole MCUs
    int hp = 0;
    std::vector<int> y, cb, cr; ///< y: hp x wp; cb, cr: hp / 2 x wp / 2

    ycc_planes_t(const uint8_t *img, int width, int height, size_t pitch)
    {
        wp = (width + 15) / 16 * 16;
        hp = (height + 15) / 16 * 16;
        y.resize(size_t(wp) * hp);
        std::vector<int> fcb(y.size()), fcr(y.size());
        for (auto yy = 0; yy < hp; ++yy) {
            for (auto xx = 0; xx < wp; ++xx) {
                const auto *p = img + std::min(yy, height - 1) * pitch + 3 * std::min(xx, width - 1);
                const int r = p[0], g = p[1], b = p[2];
                const auto i = size_t(yy) * wp + xx;
                y[i] = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
                fcb[i] = (-11059 * r - 21709 * g + 32768 * b + (128 << 16) + 32767) >> 16;
                fcr[i] = (32768 * r - 27439 * g - 5329 * b + (128 << 16) + 32767) >> 16;
            }
        }
        cb.resize(size_t(wp / 2) * (hp / 2));
        cr.resize(cb.size());
        for (auto cy = 0; cy < hp / 2; ++cy) {
            for (auto cx = 0; cx < wp / 2; ++cx) {
                const auto i0 = size_t(2 * cy) * wp + 2 * cx;
                const auto bias = 0 == (cx & 1) ? 1 : 2;
                cb[size_t(cy) * (wp / 2) + cx] = (fcb[i0] + fcb[i0 + 1] + fcb[i0 + wp] + fcb[i0 + wp + 1] + bias) >> 2;
                cr[size_t(cy) * (wp / 2) + cx] = (fcr[i0] + fcr[i0 + 1] + fcr[i0 + wp] + fcr[i0 + wp + 1] + bias) >> 2;
            }
        }
    }

    /// The blocks of unit (ux, uy) in tile order (192 x 64, value - 128); exists[row]: the MCU is in the image
    void unit(int ux, int uy, std::vector<int> &blocks, std::vector<char> &exists) const
    {
        blocks.assign(192 * 64, 0);
        exists.assign(192, 0);
        const auto mcus = std::min(32, wp / 16 - 32 * ux);
        for (auto m = 0; m < mcus; ++m) {
            for (auto by = 0; by < 2; ++by) {
                for (auto bx = 0; bx < 2; ++bx) {
                    const auto row = 64 * (m >> 4) + 32 * by + 2 * (m & 15) + bx;
                    exists[row] = 1;
                    for (auto k = 0; k < 64; ++k) {
                        const auto x = 512 * ux + 16 * m + 8 * bx + (k & 7);
                        const auto yy = 16 * uy + 8 * by + (k >> 3);
                        blocks[row * 64 + k] = y[size_t(yy) * wp + x] - 128;
                    }
                }
            }
            for (auto comp = 0; comp < 2; ++comp) {
                const auto row = 128 + 32 * comp + m;
                exists[row] = 1;
                const auto &plane = 0 == comp ? cb : cr;
                for (auto k = 0; k < 64; ++k) {
                    const auto cx = 256 * ux + 8 * m + (k & 7);
                    const auto cy = 8 * uy + (k >> 3);
                    blocks[row * 64 + k] = plane[size_t(cy) * (wp / 2) + cx] - 128;
                }
            }
        }
    }
};

/// What step 2 gives on one batch, against the reference
struct unit_check_t
{
    int units = 0;
    int bad_a_blocks = 0; ///< blocks whose A tile row differs from the reference
    int flips = 0;        ///< coefficients != round(exact), ties excluded
    int ties = 0;
    int bad_persistent = 0; ///< coefficients of the persistent kernel != the one CTA per unit kernel's
};

unit_check_t run_units(int width, int height, size_t pitch, int batch, int quality)
{
    using unit_t = HJPG::enc_unit_t;
    const auto ux_n = unit_t::units_x(width);
    const auto uy_n = unit_t::units_y(height);
    const auto units = size_t(batch) * ux_n * uy_n;
    std::vector<uint8_t> host(pitch * height * batch);
    for (auto i = 0; i < batch; ++i) {
        const auto img = test_image(width, height, pitch, 31 + i);
        std::copy(img.begin(), img.end(), host.begin() + pitch * height * i);
    }
    uint8_t *rgb = nullptr;
    int16_t *Q = nullptr;
    uint8_t *a_dump = nullptr;
    CUDA_CHECK(cudaMalloc(&rgb, host.size()));
    CUDA_CHECK(cudaMalloc(&Q, units * 192 * 64 * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&a_dump, units * unit_t::A_BYTES));
    CUDA_CHECK(cudaMemcpy(rgb, host.data(), host.size(), cudaMemcpyHostToDevice));
    unit_t::run(rgb, width, height, pitch, batch, quality, Q, a_dump, nullptr);
    std::vector<int16_t> q(units * 192 * 64);
    std::vector<uint8_t> a(units * unit_t::A_BYTES);
    CUDA_CHECK(cudaMemcpy(q.data(), Q, q.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(a.data(), a_dump, a.size(), cudaMemcpyDeviceToHost));
    // the persistent kernel: the same coefficients
    CUDA_CHECK(cudaMemset(Q, 0x5A, q.size() * sizeof(int16_t)));
    unit_t::run(rgb, width, height, pitch, batch, quality, Q, nullptr, nullptr, true);
    std::vector<int16_t> q_persistent(q.size());
    CUDA_CHECK(cudaMemcpy(q_persistent.data(), Q, q.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
    auto bad_persistent = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        bad_persistent += q[i] != q_persistent[i] ? 1 : 0;
    }
    cudaFree(rgb);
    cudaFree(Q);
    cudaFree(a_dump);

    const auto b_luma = HJPG::transform_matrix(HJPG::quant_table(HJPG::LUMA_QUANT, quality));
    const auto b_chroma = HJPG::transform_matrix(HJPG::quant_table(HJPG::CHROMA_QUANT, quality));
    unit_check_t c;
    c.bad_persistent = bad_persistent;
    std::vector<int> blocks;
    std::vector<char> exists;
    for (auto i = 0; i < batch; ++i) {
        const ycc_planes_t planes(host.data() + pitch * height * i, width, height, pitch);
        for (auto uy = 0; uy < uy_n; ++uy) {
            for (auto ux = 0; ux < ux_n; ++ux) {
                const auto unit = (size_t(i) * uy_n + uy) * ux_n + ux;
                planes.unit(ux, uy, blocks, exists);
                ++c.units;
                const auto *au = a.data() + unit * unit_t::A_BYTES;
                for (auto row = 0; row < 192; ++row) {
                    if (!exists[row]) {
                        continue;
                    }
                    auto bad = false;
                    for (auto k = 0; k < 64; ++k) {
                        const auto off = (row >> 6) * 8192 + HJPG::operand_offset(row & 63, k);
                        const auto v = __half2float(*reinterpret_cast<const __half *>(au + off));
                        bad |= float(blocks[row * 64 + k]) != v;
                    }
                    c.bad_a_blocks += bad ? 1 : 0;
                    const auto &bm = 128 > row ? b_luma : b_chroma;
                    for (auto j = 0; j < 64; ++j) {
                        auto ref = 0.0;
                        for (auto k = 0; k < 64; ++k) {
                            ref += double(blocks[row * 64 + k]) * bm[k * 64 + j];
                        }
                        if (TIE_BAND > std::fabs(std::fabs(ref - std::trunc(ref)) - 0.5)) {
                            ++c.ties;
                        } else if (round_away(ref) != q[(unit * 192 + row) * 64 + j]) {
                            ++c.flips;
                        }
                    }
                }
            }
        }
    }
    return c;
}

// ---------------------------------------------------------------- step 3: the serial host encoder

/// Row of a unit's coefficients: MCU j, block b (0..3 Y = 2 by + bx, 4 Cb, 5 Cr); step 2's tile order
int tile_row(int j, int b)
{
    return 4 > b ? 64 * (j >> 4) + 32 * (b >> 1) + 2 * (j & 15) + (b & 1) : (4 == b ? 128 : 160) + j;
}

/// One bit per byte; a writer of Huffman codes and extra bits (JPEG F.1.2, one writer: the reference)
struct bit_vector_t
{
    std::vector<uint8_t> bits;
    void put(unsigned code, int len)
    {
        for (auto i = len - 1; i >= 0; --i) {
            bits.push_back(uint8_t((code >> i) & 1));
        }
    }
    void entry(unsigned e) { put(e & 0xFFFFu, int(e >> 16)); } // (length << 16) | code
};

int size_category(int v)
{
    auto a = std::abs(v);
    auto s = 0;
    while (a) {
        ++s;
        a >>= 1;
    }
    return s;
}

/// One block in zigzag order, as py/jpeg_enc_model.py block_codes
void encode_block(bit_vector_t &out, const int16_t *zz, int pred, const unsigned *dc, const unsigned *ac)
{
    const auto diff = int(zz[0]) - pred;
    auto s = size_category(diff);
    out.entry(dc[s]);
    if (s) {
        out.put(unsigned(0 > diff ? diff + (1 << s) - 1 : diff) & ((1u << s) - 1), s);
    }
    auto last = 63;
    while (0 < last && 0 == zz[last]) {
        --last;
    }
    auto run = 0;
    for (auto k = 1; k <= last; ++k) {
        const int v = zz[k];
        if (0 == v) {
            ++run;
            continue;
        }
        for (; 15 < run; run -= 16) {
            out.entry(ac[0xF0]);
        }
        s = size_category(v);
        out.entry(ac[(run << 4) | s]);
        out.put(unsigned(0 > v ? v + (1 << s) - 1 : v) & ((1u << s) - 1), s);
        run = 0;
    }
    if (63 > last) {
        out.entry(ac[0x00]);
    }
}

/// What step 3 gives on one batch, against the serial encoder
struct entropy_check_t
{
    int units = 0;
    int bad_units = 0;    ///< unit streams that differ from their slice of the serial stream (bits or length)
    int dc_bad = 0;       ///< step 2's DCs that differ from the integer DC of the reference blocks
    long long bits = 0;   ///< bits of all units
    int max_unit_bytes = 0;
    int fallback_units = 0; ///< units the capped path sent to the full-buffer kernel
};

/// Step 2 (GPU) then step 3 (GPU) on two test images, for restart_rows 0 and 1; checks[r] for restart_rows r
void run_entropy(int width, int height, size_t pitch, int batch, int quality, entropy_check_t (&checks)[2])
{
    using unit_t = HJPG::enc_unit_t;
    using entropy_t = HJPG::enc_entropy_t;
    const auto ux_n = unit_t::units_x(width);
    const auto uy_n = unit_t::units_y(height);
    const auto units = size_t(batch) * ux_n * uy_n;
    std::vector<uint8_t> host(pitch * height * batch);
    for (auto i = 0; i < batch; ++i) {
        const auto img = test_image(width, height, pitch, 31 + i);
        std::copy(img.begin(), img.end(), host.begin() + pitch * height * i);
    }
    uint8_t *rgb = nullptr;
    int16_t *Q = nullptr;
    uint32_t *streams = nullptr;
    uint32_t *bits = nullptr;
    CUDA_CHECK(cudaMalloc(&rgb, host.size()));
    CUDA_CHECK(cudaMalloc(&Q, units * 192 * 64 * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&streams, units * entropy_t::SLOT_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&bits, units * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(rgb, host.data(), host.size(), cudaMemcpyHostToDevice));
    unit_t::run(rgb, width, height, pitch, batch, quality, Q, nullptr, nullptr);
    std::vector<int16_t> q(units * 192 * 64);
    CUDA_CHECK(cudaMemcpy(q.data(), Q, q.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));

    // step 2's DCs against the integer DC of the reference blocks
    const auto q0_luma = HJPG::quant_table(HJPG::LUMA_QUANT, quality)[0];
    const auto q0_chroma = HJPG::quant_table(HJPG::CHROMA_QUANT, quality)[0];
    auto dc_bad = 0;
    std::vector<int> blocks;
    std::vector<char> exists;
    for (auto i = 0; i < batch; ++i) {
        const ycc_planes_t planes(host.data() + pitch * height * i, width, height, pitch);
        for (auto uy = 0; uy < uy_n; ++uy) {
            for (auto ux = 0; ux < ux_n; ++ux) {
                const auto unit = (size_t(i) * uy_n + uy) * ux_n + ux;
                planes.unit(ux, uy, blocks, exists);
                for (auto row = 0; row < 192; ++row) {
                    if (!exists[row]) {
                        continue;
                    }
                    auto s = 0;
                    for (auto k = 0; k < 64; ++k) {
                        s += blocks[row * 64 + k];
                    }
                    dc_bad += HJPG::int_dc(s, 128 > row ? q0_luma : q0_chroma) != q[(unit * 192 + row) * 64] ? 1 : 0;
                }
            }
        }
    }

    unsigned huff[HJPG::HUFF_WORDS];
    HJPG::huffman_layout(huff);
    const auto mx = (width + 15) / 16;
    const auto my = (height + 15) / 16;
    std::vector<uint32_t> s(units * entropy_t::SLOT_WORDS);
    std::vector<uint32_t> nbits(units);
    for (auto restart = 0; restart < 2; ++restart) {
      auto &c = checks[restart];
      c = entropy_check_t{};
      c.dc_bad = dc_bad;
      // both paths at every quality: capped warp buffers + the fallback kernel, and full buffers
      for (const auto path : {entropy_t::PATH_CAPPED, entropy_t::PATH_FULL}) {
        CUDA_CHECK(cudaMemset(streams, 0xA5, s.size() * sizeof(uint32_t))); // garbage after every stream
        CUDA_CHECK(cudaMemset(bits, 0xFF, nbits.size() * sizeof(uint32_t)));
        uint32_t fallback = 0;
        entropy_t::run(Q, rgb, width, height, pitch, batch, quality, 1 == restart, streams, bits, nullptr, path,
                       &fallback);
        if (entropy_t::PATH_CAPPED == path) {
            c.fallback_units = int(fallback);
        }
        CUDA_CHECK(cudaMemcpy(s.data(), streams, s.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(nbits.data(), bits, nbits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (auto i = 0; i < batch; ++i) {
            bit_vector_t ref;
            std::vector<size_t> start(size_t(uy_n) * ux_n + 1, 0);
            int pred[3] = {0, 0, 0};
            for (auto r = 0; r < my; ++r) {
                if (restart) {
                    pred[0] = pred[1] = pred[2] = 0;
                }
                for (auto col = 0; col < mx; ++col) {
                    const auto ux = col >> 5;
                    const auto j = col & 31;
                    if (0 == j) {
                        start[size_t(r) * ux_n + ux] = ref.bits.size();
                    }
                    const auto unit = (size_t(i) * uy_n + r) * ux_n + ux;
                    for (auto b = 0; b < 6; ++b) {
                        const auto comp = 4 > b ? 0 : b - 3;
                        const auto *zz = q.data() + (unit * 192 + tile_row(j, b)) * 64;
                        const auto tb = 0 == comp ? 0 : 1;
                        encode_block(ref, zz, pred[comp], huff + 512 + 16 * tb, huff + 256 * tb);
                        pred[comp] = zz[0];
                    }
                }
            }
            start.back() = ref.bits.size();
            for (auto u = 0; u < uy_n * ux_n; ++u) {
                const auto unit = size_t(i) * uy_n * ux_n + u;
                const auto n = size_t(nbits[unit]);
                const auto *w = s.data() + unit * entropy_t::SLOT_WORDS;
                auto bad = n != start[u + 1] - start[u] || n > size_t(32) * entropy_t::SLOT_WORDS;
                for (size_t k = 0; !bad && k < n; ++k) {
                    bad = ((w[k >> 5] >> (31 - (k & 31))) & 1) != ref.bits[start[u] + k];
                }
                // the last word must be zero after the end (step 4 ORs the shifted words)
                if (!bad && (n & 31)) {
                    bad = 0 != (w[n >> 5] & (0xFFFFFFFFu >> (n & 31)));
                }
                c.units += entropy_t::PATH_CAPPED == path ? 1 : 0;
                c.bad_units += bad ? 1 : 0;
                c.bits += entropy_t::PATH_CAPPED == path ? static_cast<long long>(n) : 0;
                c.max_unit_bytes = std::max(c.max_unit_bytes, int((n + 7) / 8));
            }
        }
      }
    }
    cudaFree(rgb);
    cudaFree(Q);
    cudaFree(streams);
    cudaFree(bits);
}

// ---------------------------------------------------------------- step 4: whole files

/// The entropy-coded data of image i of step 2's coefficients q, as one serial writer: segments padded with 1s,
/// stuffed, RSTn between them (py/jpeg_enc_model.py serial_scan)
std::vector<uint8_t> serial_entropy(const std::vector<int16_t> &q, int i, int width, int height, bool restart)
{
    unsigned huff[HJPG::HUFF_WORDS];
    HJPG::huffman_layout(huff);
    const auto ux_n = HJPG::enc_unit_t::units_x(width);
    const auto uy_n = HJPG::enc_unit_t::units_y(height);
    const auto mx = (width + 15) / 16;
    const auto my = (height + 15) / 16;
    std::vector<uint8_t> out;
    bit_vector_t seg;
    int pred[3] = {0, 0, 0};
    const auto flush = [&](int s) {
        while (0 != (seg.bits.size() & 7)) {
            seg.bits.push_back(1);
        }
        for (size_t b = 0; b < seg.bits.size(); b += 8) {
            auto byte = 0;
            for (auto k = 0; k < 8; ++k) {
                byte = (byte << 1) | seg.bits[b + k];
            }
            out.push_back(uint8_t(byte));
            if (0xFF == byte) {
                out.push_back(0x00);
            }
        }
        seg.bits.clear();
        if (0 <= s) {
            out.push_back(0xFF);
            out.push_back(uint8_t(0xD0 + (s & 7)));
        }
    };
    for (auto r = 0; r < my; ++r) {
        if (restart && 0 < r) {
            flush(r - 1);
            pred[0] = pred[1] = pred[2] = 0;
        }
        for (auto col = 0; col < mx; ++col) {
            const auto unit = (size_t(i) * uy_n + r) * ux_n + (col >> 5);
            for (auto b = 0; b < 6; ++b) {
                const auto comp = 4 > b ? 0 : b - 3;
                const auto *zz = q.data() + (unit * 192 + tile_row(col & 31, b)) * 64;
                const auto tb = 0 == comp ? 0 : 1;
                encode_block(seg, zz, pred[comp], huff + 512 + 16 * tb, huff + 256 * tb);
                pred[comp] = zz[0];
            }
        }
    }
    flush(-1);
    return out;
}

/// What steps 2..4 give on one batch
struct assembly_check_t
{
    int files = 0;
    int bad_files = 0;     ///< files that differ from the serial reference (or status != 0)
    long long bytes = 0;   ///< bytes of all files
    bool overflow_ok = false; ///< a too small buffer: status 1, the true sizes, no byte written
};

void write_file(const std::string &name, const uint8_t *data, size_t n)
{
    std::ofstream f(name, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data), std::streamsize(n));
}

void run_assembly(int width, int height, size_t pitch, int batch, int quality, assembly_check_t (&checks)[2])
{
    using unit_t = HJPG::enc_unit_t;
    using entropy_t = HJPG::enc_entropy_t;
    using assembly_t = HJPG::enc_assembly_t;
    const auto units = size_t(batch) * unit_t::units_x(width) * unit_t::units_y(height);
    std::vector<uint8_t> host(pitch * height * batch);
    for (auto i = 0; i < batch; ++i) {
        const auto img = test_image(width, height, pitch, 31 + i);
        std::copy(img.begin(), img.end(), host.begin() + pitch * height * i);
    }
    QDir().mkpath("assembly_out");
    const auto stem = "assembly_out/" + std::to_string(width) + "x" + std::to_string(height);
    {
        std::ofstream f(stem + ".ppm", std::ios::binary); // image 0, the source of the decoder check
        f << "P6\n" << width << " " << height << "\n255\n";
        for (auto y = 0; y < height; ++y) {
            f.write(reinterpret_cast<const char *>(host.data() + y * pitch), 3 * width);
        }
    }
    uint8_t *rgb = nullptr;
    int16_t *Q = nullptr;
    uint32_t *streams = nullptr;
    uint32_t *bits = nullptr;
    uint8_t *out = nullptr;
    uint64_t *sizes = nullptr;
    int *status = nullptr;
    const auto capacity = (std::max(assembly_t::max_bytes(width, height, false), assembly_t::max_bytes(width, height, true)) + 15) & ~size_t(15);
    CUDA_CHECK(cudaMalloc(&rgb, host.size()));
    CUDA_CHECK(cudaMalloc(&Q, units * 192 * 64 * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&streams, units * entropy_t::SLOT_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&bits, units * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&out, capacity * batch));
    CUDA_CHECK(cudaMalloc(&sizes, batch * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&status, batch * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(rgb, host.data(), host.size(), cudaMemcpyHostToDevice));
    unit_t::run(rgb, width, height, pitch, batch, quality, Q, nullptr, nullptr);
    std::vector<int16_t> q(units * 192 * 64);
    CUDA_CHECK(cudaMemcpy(q.data(), Q, q.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> files(capacity * batch);
    std::vector<uint64_t> sz(batch);
    std::vector<int> st(batch);
    for (auto restart = 0; restart < 2; ++restart) {
        auto &c = checks[restart];
        c = assembly_check_t{};
        entropy_t::run(Q, rgb, width, height, pitch, batch, quality, 1 == restart, streams, bits, nullptr);
        CUDA_CHECK(cudaMemset(out, 0xA5, capacity * batch));
        assembly_t::run(streams, bits, width, height, batch, quality, 1 == restart, out, capacity, sizes, status,
                        nullptr);
        CUDA_CHECK(cudaMemcpy(files.data(), out, files.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sz.data(), sizes, batch * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st.data(), status, batch * sizeof(int), cudaMemcpyDeviceToHost));
        const auto header = assembly_t::header(width, height, quality, 1 == restart);
        auto smallest = ~uint64_t(0);
        for (auto i = 0; i < batch; ++i) {
            auto ref = header;
            const auto e = serial_entropy(q, i, width, height, 1 == restart);
            ref.insert(ref.end(), e.begin(), e.end());
            ref.push_back(0xFF);
            ref.push_back(0xD9);
            const auto *f = files.data() + capacity * i;
            const auto bad = 0 != st[i] || ref.size() != sz[i] || !std::equal(ref.begin(), ref.end(), f);
            ++c.files;
            c.bad_files += bad ? 1 : 0;
            c.bytes += static_cast<long long>(sz[i]);
            smallest = std::min(smallest, sz[i]);
            if (0 == i) {
                write_file(stem + "_q" + std::to_string(quality) + "_r" + std::to_string(restart) + ".jpg", f,
                           std::min(size_t(sz[i]), capacity));
            }
        }
        // the same with a buffer one byte smaller than the smallest file: nothing may be written
        CUDA_CHECK(cudaMemset(out, 0xA5, capacity * batch));
        const auto small = size_t(smallest - 1);
        assembly_t::run(streams, bits, width, height, batch, quality, 1 == restart, out, small, sizes, status, nullptr);
        std::vector<uint64_t> sz2(batch);
        CUDA_CHECK(cudaMemcpy(files.data(), out, files.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sz2.data(), sizes, batch * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st.data(), status, batch * sizeof(int), cudaMemcpyDeviceToHost));
        c.overflow_ok = std::all_of(files.begin(), files.end(), [](uint8_t b) { return 0xA5 == b; });
        for (auto i = 0; i < batch; ++i) {
            c.overflow_ok = c.overflow_ok && assembly_t::STATUS_CAPACITY == st[i] && sz[i] == sz2[i];
        }
    }
    cudaFree(rgb);
    cudaFree(Q);
    cudaFree(streams);
    cudaFree(bits);
    cudaFree(out);
    cudaFree(sizes);
    cudaFree(status);
}

// ---------------------------------------------------------------- step 5: the fused kernel

struct fused_check_t
{
    int units = 0;
    int bad_units[2] = {0, 0}; ///< fused unit streams != the separate kernels': full grid, 7 CTAs
    int bad_files = 0;         ///< encoder_t files (fused and unfused) != the serial host encoder
    int ctas = 0;
    int fallback_units = 0;    ///< units the fused kernel sent to step 3's full-buffer kernel (7 CTAs)
};

void run_fused(int width, int height, size_t pitch, int batch, int quality, bool restart, fused_check_t &c)
{
    using unit_t = HJPG::enc_unit_t;
    using entropy_t = HJPG::enc_entropy_t;
    const auto units = size_t(batch) * unit_t::units_x(width) * unit_t::units_y(height);
    std::vector<uint8_t> host(pitch * height * batch);
    for (auto i = 0; i < batch; ++i) {
        const auto img = test_image(width, height, pitch, 31 + i);
        std::copy(img.begin(), img.end(), host.begin() + pitch * height * i);
    }
    uint8_t *rgb = nullptr;
    int16_t *Q = nullptr;
    uint32_t *streams = nullptr;
    uint32_t *bits = nullptr;
    CUDA_CHECK(cudaMalloc(&rgb, host.size()));
    CUDA_CHECK(cudaMalloc(&Q, units * 192 * 64 * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&streams, units * entropy_t::SLOT_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&bits, units * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(rgb, host.data(), host.size(), cudaMemcpyHostToDevice));
    // the separate kernels
    unit_t::run(rgb, width, height, pitch, batch, quality, Q, nullptr, nullptr);
    entropy_t::run(Q, rgb, width, height, pitch, batch, quality, restart, streams, bits, nullptr);
    std::vector<uint32_t> ref(units * entropy_t::SLOT_WORDS), got(ref.size());
    std::vector<uint32_t> ref_bits(units), got_bits(units);
    CUDA_CHECK(cudaMemcpy(ref.data(), streams, ref.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_bits.data(), bits, units * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    c = fused_check_t{};
    c.units = int(units);
    c.ctas = HJPG::enc_fused_t::grid_size(width, height, batch);
    for (auto pass = 0; pass < 2; ++pass) {
        CUDA_CHECK(cudaMemset(streams, 0xA5, ref.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(bits, 0xFF, units * sizeof(uint32_t)));
        uint32_t fallback = 0;
        HJPG::enc_fused_t::run(rgb, width, height, pitch, batch, quality, restart, streams, bits, nullptr,
                               0 == pass ? 0 : 7, &fallback);
        c.fallback_units = int(fallback);
        CUDA_CHECK(cudaMemcpy(got.data(), streams, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_bits.data(), bits, units * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t u = 0; u < units; ++u) {
            auto bad = got_bits[u] != ref_bits[u];
            const auto words = (size_t(ref_bits[u]) + 31) / 32;
            for (size_t w = 0; !bad && w < words; ++w) {
                bad = got[u * entropy_t::SLOT_WORDS + w] != ref[u * entropy_t::SLOT_WORDS + w];
            }
            c.bad_units[pass] += bad ? 1 : 0;
        }
    }
    // encoder_t, fused and not, against the serial host encoder
    std::vector<int16_t> q(units * 192 * 64);
    CUDA_CHECK(cudaMemcpy(q.data(), Q, q.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
    const auto header = HJPG::enc_assembly_t::header(width, height, quality, restart);
    for (const auto fused : {true, false}) {
        HJPG::encoder_t enc(width, height, pitch, batch, quality, restart, fused);
        const auto capacity = (enc.max_bytes() + 15) & ~size_t(15);
        uint8_t *out = nullptr;
        uint64_t *sizes = nullptr;
        int *status = nullptr;
        CUDA_CHECK(cudaMalloc(&out, capacity * batch));
        CUDA_CHECK(cudaMalloc(&sizes, batch * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&status, batch * sizeof(int)));
        enc.encode(rgb, out, capacity, sizes, status, nullptr);
        std::vector<uint8_t> files(capacity * batch);
        std::vector<uint64_t> sz(batch);
        std::vector<int> st(batch);
        CUDA_CHECK(cudaMemcpy(files.data(), out, files.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sz.data(), sizes, batch * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st.data(), status, batch * sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(out);
        cudaFree(sizes);
        cudaFree(status);
        for (auto i = 0; i < batch; ++i) {
            auto refile = header;
            const auto e = serial_entropy(q, i, width, height, restart);
            refile.insert(refile.end(), e.begin(), e.end());
            refile.push_back(0xFF);
            refile.push_back(0xD9);
            const auto *f = files.data() + capacity * i;
            c.bad_files += (0 != st[i] || refile.size() != sz[i] || !std::equal(refile.begin(), refile.end(), f)) ? 1 : 0;
        }
    }
    cudaFree(rgb);
    cudaFree(Q);
    cudaFree(streams);
    cudaFree(bits);
}

} // namespace

class UnitTests : public QObject
{
    Q_OBJECT

    bool m_gpu = false;
    std::string m_why;

private slots:
    void initTestCase();
    void transformTile();
    void unitTransform();
    void entropyUnit();
    void encoderEnd();
    void encoderFused();
};

void UnitTests::initTestCase()
{
    HJPG::print_build_config(std::cerr);
    m_gpu = transform_t::available(m_why);
    if (m_gpu) {
        HJPG::report_device_capabilities();
    }
}

void UnitTests::transformTile()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    transform_buffers_t buf;
    const auto X = test_blocks(21);
    std::cout << "transform,quality,table,max_err_split,flips_split,max_err_fp16,flips_fp16,ties" << std::endl;
    auto worst = 0.0;
    auto flips = 0;
    for (const auto quality : {50, 75, 90, 95, 100}) {
        for (const auto luma : {true, false}) {
            const auto q = HJPG::quant_table(luma ? HJPG::LUMA_QUANT : HJPG::CHROMA_QUANT, quality);
            const auto split = run_transform(buf, X, q, true);
            const auto half_only = run_transform(buf, X, q, false);
            std::cout << "transform," << quality << "," << (luma ? "luma" : "chroma") << "," << split.max_err << ","
                      << split.flips << "," << half_only.max_err << "," << half_only.flips << "," << split.ties
                      << std::endl;
            worst = std::max(worst, split.max_err);
            flips += split.flips;
        }
    }
    QVERIFY2(TIE_BAND > worst, "the split's error reaches the tie band: layout, fragment or the B halves are wrong");
    QCOMPARE(flips, 0);
}

void UnitTests::unitTransform()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
#if HJPG_ENC_TRANSFORM_CUDA_CORES
    QSKIP("checks the wgmma tiles; the CUDA-core transform is checked by encoderEnd (byte-identical files)");
#endif
    std::cout << "unit,width,height,pitch,batch,quality,units,bad_a_blocks,flips,ties,bad_persistent" << std::endl;
    auto bad = 0;
    auto flips = 0;
    // 1920 x 1080: full width units but the last (24 of 32 MCUs), the bottom MCU row half outside;
    // 1000 x 700: partial units on both edges, a pitch padded from 3000 to 3008 B;
    // batch 2 and 16: the persistent kernel (2 SMs x CTAs) gets 1..3 and 5..6 units per CTA (both slots, both parities)
    for (const auto &size : {std::array<int, 3>{1920, 1080, 5760}, std::array<int, 3>{1000, 700, 3008}}) {
        for (const auto batch : {2, 16}) {
            for (const auto quality : {75, 95}) {
                const auto c = run_units(size[0], size[1], size_t(size[2]), batch, quality);
                std::cout << "unit," << size[0] << "," << size[1] << "," << size[2] << "," << batch << "," << quality
                          << "," << c.units << "," << c.bad_a_blocks << "," << c.flips << "," << c.ties << ","
                          << c.bad_persistent << std::endl;
                bad += c.bad_a_blocks + c.bad_persistent;
                flips += c.flips;
            }
        }
    }
    QCOMPARE(bad, 0);
    QCOMPARE(flips, 0);
}

void UnitTests::entropyUnit()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cout << "entropy,width,height,quality,restart_per_row,units,bad_units,dc_bad,bits,max_unit_bytes,"
                 "fallback_units"
              << std::endl;
    auto bad = 0;
    auto dc_bad = 0;
    for (const auto &size : {std::array<int, 3>{1920, 1080, 5760}, std::array<int, 3>{1000, 700, 3008}}) {
        for (const auto quality : {50, 75, 95, 100}) {
            entropy_check_t c[2];
            run_entropy(size[0], size[1], size_t(size[2]), 2, quality, c);
            for (auto r = 0; r < 2; ++r) {
                std::cout << "entropy," << size[0] << "," << size[1] << "," << quality << "," << r << "," << c[r].units
                          << "," << c[r].bad_units << "," << c[r].dc_bad << "," << c[r].bits << ","
                          << c[r].max_unit_bytes << "," << c[r].fallback_units << std::endl;
                bad += c[r].bad_units;
            }
            dc_bad += c[0].dc_bad;
        }
    }
    QCOMPARE(dc_bad, 0);
    QCOMPARE(bad, 0);
}

void UnitTests::encoderEnd()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cout << "assembly,width,height,quality,restart_per_row,files,bad_files,bytes,overflow_ok" << std::endl;
    auto bad = 0;
    auto overflow_ok = true;
    for (const auto &size : {std::array<int, 3>{1920, 1080, 5760}, std::array<int, 3>{1000, 700, 3008}}) {
        for (const auto quality : {50, 75, 95, 100}) {
            assembly_check_t c[2];
            run_assembly(size[0], size[1], size_t(size[2]), 2, quality, c);
            for (auto r = 0; r < 2; ++r) {
                std::cout << "assembly," << size[0] << "," << size[1] << "," << quality << "," << r << "," << c[r].files
                          << "," << c[r].bad_files << "," << c[r].bytes << "," << (c[r].overflow_ok ? 1 : 0)
                          << std::endl;
                bad += c[r].bad_files;
                overflow_ok = overflow_ok && c[r].overflow_ok;
            }
        }
    }
    QCOMPARE(bad, 0);
    QVERIFY2(overflow_ok, "a too small buffer was written to, or its status / size is wrong");
}

void UnitTests::encoderFused()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
#if HJPG_ENC_TRANSFORM_CUDA_CORES
    QSKIP("the fused encoder needs the tensor-core transform");
#endif
    std::cout << "fused,width,height,quality,restart_per_row,units,ctas,bad_units,bad_units_7_ctas,bad_files,fallback_units"
              << std::endl;
    auto bad = 0;
    // also batch 3 of 1000 x 700: 264 units, so the full grid gives some CTAs two units
    for (const auto &size : {std::array<int, 4>{1920, 1080, 5760, 2}, std::array<int, 4>{1000, 700, 3008, 3}}) {
        for (const auto quality : {50, 75, 95, 100}) {
            for (const auto restart : {false, true}) {
                fused_check_t c;
                run_fused(size[0], size[1], size_t(size[2]), size[3], quality, restart, c);
                std::cout << "fused," << size[0] << "," << size[1] << "," << quality << "," << (restart ? 1 : 0) << ","
                          << c.units << "," << c.ctas << "," << c.bad_units[0] << "," << c.bad_units[1] << ","
                          << c.bad_files << "," << c.fallback_units << std::endl;
                bad += c.bad_units[0] + c.bad_units[1] + c.bad_files;
            }
        }
    }
    QCOMPARE(bad, 0);
}

QTEST_MAIN(UnitTests)
#include "unit_tests.moc"
