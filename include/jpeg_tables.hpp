/**
 * @file jpeg_tables.hpp
 * @brief Host tables of the baseline JPEG encoder: the Annex K quantization tables, IJG quality scaling,
 *        the zigzag order, and the transform matrix of the encoder GEMM (py/jpeg_enc_model.py)
 *
 * The encoder's transform is one GEMM per batch of 8x8 blocks: a block is a row of 64 values (pixel - 128,
 * row-major r 8 + c), and
 *     Q[block][j] = round( sum_k X[block][k] B[k][j] ),   B[k][j] = C[u][r] C[v][c] / q[u 8 + v],
 * with k = r 8 + c and (u, v) = the coefficient at zigzag position j: B = (C kron C)^T diag(1/q), its
 * columns permuted into zigzag order, so the GEMM writes every block already in the order of the
 * entropy coder. On the GPU B is the sum of two halves, B = B_hi + B_lo (B_hi = half(B),
 * B_lo = half(B - B_hi)): about 22 significant bits, no rounding flips against float64 except exact
 * ties (py/jpeg_enc_model.json).
 */

#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace HJPG {

/// Annex K.1, luminance, row-major (u 8 + v); IJG quality 50
constexpr std::array<int, 64> LUMA_QUANT = {
    16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,  14, 13, 16, 24, 40,  57,
    69, 56, 14, 17, 22,  29,  51,  87,  80, 62, 18, 22, 37,  56,  68,  109, 103, 77, 24, 35, 55, 64,
    81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};

/// Annex K.1, chrominance, row-major; IJG quality 50
constexpr std::array<int, 64> CHROMA_QUANT = {
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99,
    99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};

/// ZIGZAG[j]: the row-major index (u 8 + v) of zigzag position j
constexpr std::array<int, 64> ZIGZAG = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
    41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

/// IJG quality scaling (jpeg_set_quality with force_baseline): quality 1..100, steps 1..255
inline std::array<int, 64> quant_table(const std::array<int, 64> &base, int quality)
{
    quality = std::clamp(quality, 1, 100);
    const auto scale = 50 > quality ? 5000 / quality : 200 - 2 * quality;
    std::array<int, 64> t{};
    for (auto i = 0; i < 64; ++i) {
        t[i] = std::clamp(int((long(base[i]) * scale + 50) / 100), 1, 255);
    }
    return t;
}

/// The orthonormal 8-point DCT-II matrix C[u][r]
inline std::array<double, 64> dct8()
{
    std::array<double, 64> c{};
    const auto pi = std::acos(-1.0);
    for (auto u = 0; u < 8; ++u) {
        for (auto r = 0; r < 8; ++r) {
            c[u * 8 + r] = (0 == u ? std::sqrt(1.0 / 8) : std::sqrt(2.0 / 8)) * std::cos(pi * (2 * r + 1) * u / 16);
        }
    }
    return c;
}

/// B of the encoder GEMM for one quantization table, K x N = 64 x 64 row-major (B[k 64 + j]), exact
inline std::array<double, 64 * 64> transform_matrix(const std::array<int, 64> &q)
{
    const auto c = dct8();
    std::array<double, 64 * 64> b{};
    for (auto k = 0; k < 64; ++k) {
        const auto r = k >> 3;
        const auto col = k & 7;
        for (auto j = 0; j < 64; ++j) {
            const auto uv = ZIGZAG[j];
            const auto u = uv >> 3;
            const auto v = uv & 7;
            b[k * 64 + j] = c[u * 8 + r] * c[v * 8 + col] / q[uv];
        }
    }
    return b;
}

/// The two half parts of B: hi = half(B), lo = half(B - hi), as halves (64 x 64 row-major each)
inline void split_halves(const std::array<double, 64 * 64> &b, std::array<__half, 64 * 64> &hi,
                         std::array<__half, 64 * 64> &lo)
{
    for (auto i = 0; i < 64 * 64; ++i) {
        hi[i] = __float2half_rn(float(b[i]));
        lo[i] = __float2half_rn(float(b[i] - double(__half2float(hi[i]))));
    }
}

/// Byte offset of element (row, k) in the K-major 128 B swizzled layout of the GEMM operands (rows of 64
/// halves, 8-row atoms of 1 KB, the 16 B chunk index XORed with the row): the same function as on the device
constexpr int operand_offset(int row, int k)
{
    return ((row >> 3) << 10) + ((row & 7) << 7) + ((((k << 1) >> 4) ^ (row & 7)) << 4) + ((k << 1) & 15);
}

/// Bytes of the four B operands in shared memory order: luma hi, luma lo, chroma hi, chroma lo, 8 KB each;
/// operand row n = column n of B (zigzag position), element k = row k of B, swizzled as operand_offset
constexpr int B_LAYOUT_BYTES = 4 * 8192;

/// The B operands of one quality, laid out for a plain 16 B copy into shared memory
inline void transform_b_layout(int quality, unsigned char (&out)[B_LAYOUT_BYTES])
{
    const std::array<int, 64> *bases[2] = {&LUMA_QUANT, &CHROMA_QUANT};
    for (auto t = 0; t < 2; ++t) {
        std::array<__half, 64 * 64> hi{};
        std::array<__half, 64 * 64> lo{};
        split_halves(transform_matrix(quant_table(*bases[t], quality)), hi, lo);
        for (auto part = 0; part < 2; ++part) {
            const auto &src = 0 == part ? hi : lo;
            auto *dst = out + (2 * t + part) * 8192;
            for (auto k = 0; k < 64; ++k) {
                for (auto n = 0; n < 64; ++n) {
                    *reinterpret_cast<__half *>(dst + operand_offset(n, k)) = src[k * 64 + n];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Huffman tables (Annex K.3, the standard tables)

/// BITS (codes of length 1..16) and HUFFVAL of one table; the same for every quality
struct huffman_spec_t
{
    std::array<int, 16> bits;
    const unsigned char *vals;
    int count;
};

constexpr unsigned char DC_VALS[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

constexpr unsigned char AC_LUMA_VALS[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71,
    0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
    0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37,
    0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
    0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

constexpr unsigned char AC_CHROMA_VALS[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
    0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
    0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36,
    0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
    0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
    0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

/// DC luma, DC chroma, AC luma, AC chroma (table class 0 / 1, table id 0 / 1 of the DHT segments)
constexpr huffman_spec_t DC_LUMA_HUFF = {{0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0}, DC_VALS, 12};
constexpr huffman_spec_t DC_CHROMA_HUFF = {{0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0}, DC_VALS, 12};
constexpr huffman_spec_t AC_LUMA_HUFF = {{0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d}, AC_LUMA_VALS, 162};
constexpr huffman_spec_t AC_CHROMA_HUFF = {{0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77}, AC_CHROMA_VALS, 162};

/// Canonical codes (Annex C) of one table as u32 (length << 16) | code, indexed by symbol; 0: no code
template <size_t N> inline void canonical_codes(const huffman_spec_t &spec, std::array<unsigned, N> &out)
{
    out.fill(0);
    auto code = 0u;
    auto k = 0;
    for (auto len = 1; len <= 16; ++len) {
        for (auto i = 0; i < spec.bits[len - 1]; ++i) {
            out[spec.vals[k++]] = (unsigned(len) << 16) | code++;
        }
        code <<= 1;
    }
}

/// The encoder's Huffman tables in shared memory order: AC luma (256), AC chroma (256), DC luma (16), DC chroma (16)
constexpr int HUFF_WORDS = 2 * 256 + 2 * 16;

inline void huffman_layout(unsigned (&out)[HUFF_WORDS])
{
    std::array<unsigned, 256> ac{};
    std::array<unsigned, 16> dc{};
    canonical_codes(AC_LUMA_HUFF, ac);
    std::copy(ac.begin(), ac.end(), out);
    canonical_codes(AC_CHROMA_HUFF, ac);
    std::copy(ac.begin(), ac.end(), out + 256);
    canonical_codes(DC_LUMA_HUFF, dc);
    std::copy(dc.begin(), dc.end(), out + 512);
    canonical_codes(DC_CHROMA_HUFF, dc);
    std::copy(dc.begin(), dc.end(), out + 528);
}

/// Integer DC of a block: round_half_away(s / (8 q0)), s = sum of its 64 values (sample - 128); exact, and the
/// same wherever it is computed (py/jpeg_enc_entropy.py int_dc)
constexpr int int_dc(int s, int q0)
{
    return 0 > s ? -((-2 * s + 8 * q0) / (16 * q0)) : (2 * s + 8 * q0) / (16 * q0);
}

/**
 * @brief The JFIF header of the encoder's files, SOI .. SOS (py/jpeg_enc_model.py jfif): APP0 (JFIF 1.1, no density),
 *        DQT luma and chroma (zigzag order), SOF0 (8 bit, 3 components, Y 2x2, Cb Cr 1x1), DHT DC luma, DC chroma,
 *        AC luma, AC chroma, DRI when restart_interval > 0 (MCUs), SOS (Y: tables 0/0, Cb Cr: 1/1, Ss 0, Se 63)
 */
inline std::vector<uint8_t> jfif_header(int width, int height, int quality, int restart_interval)
{
    std::vector<uint8_t> h = {0xFF, 0xD8};
    const auto segment = [&h](int marker, const std::vector<uint8_t> &payload) {
        const auto len = payload.size() + 2;
        h.insert(h.end(), {0xFF, uint8_t(marker), uint8_t(len >> 8), uint8_t(len & 0xFF)});
        h.insert(h.end(), payload.begin(), payload.end());
    };
    segment(0xE0, {'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0});
    const std::array<int, 64> *bases[2] = {&LUMA_QUANT, &CHROMA_QUANT};
    for (auto tq = 0; tq < 2; ++tq) {
        const auto q = quant_table(*bases[tq], quality);
        std::vector<uint8_t> p = {uint8_t(tq)};
        for (auto j = 0; j < 64; ++j) {
            p.push_back(uint8_t(q[ZIGZAG[j]]));
        }
        segment(0xDB, p);
    }
    segment(0xC0, {8, uint8_t(height >> 8), uint8_t(height & 0xFF), uint8_t(width >> 8), uint8_t(width & 0xFF), 3, 1,
                   0x22, 0, 2, 0x11, 1, 3, 0x11, 1});
    const huffman_spec_t *specs[4] = {&DC_LUMA_HUFF, &DC_CHROMA_HUFF, &AC_LUMA_HUFF, &AC_CHROMA_HUFF};
    for (auto i = 0; i < 4; ++i) {
        std::vector<uint8_t> p = {uint8_t(((i >> 1) << 4) | (i & 1))};
        for (const auto b : specs[i]->bits) {
            p.push_back(uint8_t(b));
        }
        p.insert(p.end(), specs[i]->vals, specs[i]->vals + specs[i]->count);
        segment(0xC4, p);
    }
    if (0 < restart_interval) {
        segment(0xDD, {uint8_t(restart_interval >> 8), uint8_t(restart_interval & 0xFF)});
    }
    segment(0xDA, {3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0});
    return h;
}

} // namespace HJPG
