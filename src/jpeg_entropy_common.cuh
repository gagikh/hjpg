/**
 * @file jpeg_entropy_common.cuh
 * @brief Device code of the warp entropy coder shared by step 3 (enc_entropy_wgmma.cu) and the fused encoder
 *        (enc_fused_wgmma.cu): py/jpeg_enc_entropy.py DESIGN. Included after jpeg_enc_common.cuh.
 *
 * The coefficients of a unit in shared memory come in two layouts: plain (step 3: row r at r 128 B, as step 2
 * writes them to global memory) and swizzled (the fused kernel: element (r, k) at r 128 + 4 ((k >> 1) ^ 4 (r & 7))
 * + 2 (k & 1), py/jpeg_enc_fused.py): q_layout_t<SWIZZLED>.
 */

#pragma once

namespace HJPG {

namespace {

constexpr int WARPS = 4;
constexpr int MCUS_PER_WARP = 8;
constexpr int WARP_WORDS = 2490;               ///< enc_entropy_t::WARP_WORDS
constexpr int HUFF_TABLE_WORDS = 2 * 256 + 2 * 16;
constexpr int Q_UNIT_BYTES = BLOCKS * 64 * 2;  ///< 24576

/// Word index (pair of coefficients 2 w, 2 w + 1) of row r in the shared layout
template <bool SWIZZLED> HJPG_FN int q_word(int r, int w)
{
    return (r << 5) + (SWIZZLED ? w ^ ((r & 7) << 2) : w);
}

#if HJPG_DEVICE_CODE

/// Row of the unit's coefficients: MCU j, block b (0..3 Y = 2 by + bx, 4 Cb, 5 Cr); step 2's tile order
__device__ __forceinline__ int tile_row(int j, int b)
{
    return 4 > b ? ((j >> 4) << 6) + ((b >> 1) << 5) + ((j & 15) << 1) + (b & 1) : (4 == b ? 128 : 160) + j;
}

/// The 32 bits of a 32-bit mask spread to the even bits of a 64-bit word
__device__ __forceinline__ uint64_t spread_even(uint32_t m)
{
    auto x = uint64_t(m);
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFull;
    x = (x | (x << 8)) & 0x00FF00FF00FF00FFull;
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0Full;
    x = (x | (x << 2)) & 0x3333333333333333ull;
    x = (x | (x << 1)) & 0x5555555555555555ull;
    return x;
}

/// Size category: bits of |v| (0 for 0)
__device__ __forceinline__ int size_cat(int v) { return 32 - __clz(abs(v)); }

/// A piece of a lane's output: up to 64 bits, right-aligned in (hi:lo); 32-bit words and funnel shifts, no 64-bit
/// variable shifts (py/jpeg_enc_bits32.py)
struct piece_t
{
    uint32_t hi = 0, lo = 0;
    int n = 0;
    __device__ __forceinline__ void append(uint32_t c, int len) // (hi:lo) << len | c, len < 32
    {
        hi = __funnelshift_l(lo, hi, len);
        lo = (lo << len) | c;
        n += len;
    }
    __device__ __forceinline__ void code(uint32_t entry) // (length << 16) | code
    {
        append(entry & 0xFFFFu, int(entry >> 16));
    }
    __device__ __forceinline__ void extra(int v, int s) // the s extra bits of v (F.1.2.1: v - 1 when negative)
    {
        append(uint32_t(0 > v ? v + (1 << s) - 1 : v) & ((1u << s) - 1), s);
    }
    /// this << q.n | q (this.n + q.n <= 64)
    __device__ __forceinline__ void merge(const piece_t &q)
    {
        if (32 > q.n) {
            hi = __funnelshift_l(lo, hi, q.n) | q.hi;
            lo = (lo << q.n) | q.lo;
        } else {
            hi = (lo << (q.n - 32)) | q.hi;
            lo = q.lo;
        }
        n += q.n;
    }
};

/// Highest set bit of x, -1 for 0
__device__ __forceinline__ int high_bit(uint32_t x) { return 31 - __clz(x); }

/// One position of a block: the DC difference (k = 0) or the AC at k with its ZRLs, then EOB if k is the last;
/// prev: the highest nonzero position below k (0 counts as nonzero); tables: the component's AC (256) and DC (16)
/// entries at ac and ac + dc_rel. Branch-free but for the rare ZRLs: the DC position selects its value and entry, the
/// Huffman code and the extra bits (<= 16 + 11 bits) are put together in 32 bits.
__device__ __forceinline__ piece_t code_position(int k, int v, int pred, int prev, int last, const uint32_t *ac,
                                                 int dc_rel)
{
    piece_t p;
    const auto is_dc = 0 == k;
    const auto val = is_dc ? v - pred : v;
    const auto s = size_cat(val);
    const auto run = k - 1 - prev;
    const auto e = ac[is_dc ? dc_rel + s : ((run & 15) << 4) | s];
    if (is_dc || 0 != v) {
        if (15 < run && !is_dc) { // ZRLs (rare)
            for (auto r = run >> 4; r; --r) {
                p.code(ac[0xF0]);
            }
        }
        const auto len = int(e >> 16) + s;
        const auto sym = ((e & 0xFFFFu) << s) | (uint32_t(val + (val >> 31)) & ((1u << s) - 1));
        p.append(sym, len); // len <= 16 + 11
    }
    if (k == last && 63 > last) {
        p.code(ac[0x00]); // EOB
    }
    return p;
}

/// ORs n bits (right-aligned in hi:lo, n <= 64) into the buffer at stream bit pos (bit 31 of word 0 first): aligned
/// from the end, t = (-(pos + n)) & 31 puts the last bit in place; all shifts < 32 (py/jpeg_enc_bits32.py)
__device__ __forceinline__ void put_bits(uint32_t *buf, int pos, uint32_t hi, uint32_t lo, int n)
{
    if (0 == n) {
        return;
    }
    const auto f = pos >> 5;
    const auto lastw = (pos + n - 1) >> 5;
    const auto t = (-(pos + n)) & 31;
    atomicOr(buf + lastw, lo << t);
    if (lastw > f) {
        atomicOr(buf + lastw - 1, __funnelshift_l(lo, hi, t));
    }
    if (lastw > f + 1) { // three words: n > 32 - t, so t > 0
        atomicOr(buf + lastw - 2, hi >> (32 - t));
    }
}

/// Bits pos .. pos + 31 of a warp stream in a buffer of CAP words (pos > -32; zeros before its start; the buffer is
/// zero after its end)
template <int CAP = WARP_WORDS> __device__ __forceinline__ uint32_t read_bits32(const uint32_t *buf, int pos)
{
    if (0 > pos) {
        return buf[0] >> (-pos);
    }
    const auto idx = pos >> 5;
    const auto sh = pos & 31;
    const auto w0 = buf[idx];
    const auto w1 = (sh && CAP > idx + 1) ? buf[idx + 1] : 0u;
    return sh ? (w0 << sh) | (w1 >> (32 - sh)) : w0;
}

__device__ __forceinline__ int warp_sum(int v)
{
    return __reduce_add_sync(0xffffffffu, v);
}

/**
 * @brief Warp 0: the DC predictors (Y11, Cb, Cr) of MCU (hy, hx) from its 16 x 16 pixels, edge expansion by clamping,
 *        libjpeg's colour and h2v2 (py/jpeg_enc_entropy.py halo_pred). Lane l: the 2 x 2 quads l and l + 32.
 */
__device__ __forceinline__ void halo_predictors(const uint8_t *img, size_t pitch, int width, int height, int hy, int hx,
                                                int q0_luma, int q0_chroma, int lane, int *pred)
{
    auto sy = 0;
    auto scb = 0;
    auto scr = 0;
#pragma unroll
    for (auto h = 0; h < 2; ++h) {
        const auto quad = lane + (h << 5);
        const auto qy = quad >> 3;
        const auto qx = quad & 7;
        auto cb = 0;
        auto cr = 0;
#pragma unroll
        for (auto d = 0; d < 4; ++d) {
            const auto py = (qy << 1) + (d >> 1);
            const auto px = (qx << 1) + (d & 1);
            const auto y = min((hy << 4) + py, height - 1);
            const auto x = min((hx << 4) + px, width - 1);
            const auto *p = img + size_t(y) * pitch + 3 * x;
            const int r = p[0];
            const int g = p[1];
            const int b = p[2];
            if (8 <= py && 8 <= px) {
                sy += rgb_y(r, g, b) - 128;
            }
            cb += rgb_cb(r, g, b);
            cr += rgb_cr(r, g, b);
        }
        const auto bias = 1 + (qx & 1);
        scb += ((cb + bias) >> 2) - 128;
        scr += ((cr + bias) >> 2) - 128;
    }
    sy = warp_sum(sy);
    scb = warp_sum(scb);
    scr = warp_sum(scr);
    if (0 == lane) {
        pred[0] = int_dc_device(sy, q0_luma);
        pred[1] = int_dc_device(scb, q0_chroma);
        pred[2] = int_dc_device(scr, q0_chroma);
    }
}

__device__ __forceinline__ void bulk_copy(void *dst, const void *src, uint32_t bytes, uint64_t *bar)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(src)), "r"(bytes), "r"(smem_u32(bar))
                 : "memory");
}

#endif // HJPG_DEVICE_CODE

#if HJPG_DEVICE_CODE

/**
 * @brief Warp w of the entropy warpgroup codes MCUs 8 w .. min(8 w + 8, valid) - 1 of the unit in qs (layout
 *        SWIZZLED) into its zeroed buffer of CAP words; pred_in: the predictors of the unit's first MCU. Returns its
 *        bits, or -1 when the stream does not fit CAP words (py/jpeg_enc_entropy_cap.py: the warp stops before the
 *        block that would not fit; nothing is written at or past word CAP)
 */
/// One block's lane output: positions 2 l and 2 l + 1 (merged into p0 when they fit one 64-bit piece) and the
/// block's DC (warp-uniform: the next block's predictor)
struct lane_out_t
{
    piece_t p0, p1;
    int count = 0;
    int dc = 0;
    bool merged = false;
};

/// Codes block B of MCU j of the unit in qs with the DC predictor pred (warp-uniform): the lane's pieces
template <bool SWIZZLED, int B>
__device__ __forceinline__ lane_out_t code_block(const uint32_t *qw, const uint32_t *tables, int j, int pred, int lane)
{
    const auto w = qw[q_word<SWIZZLED>(tile_row(j, B), lane)];
    const auto v0 = int(int16_t(w & 0xFFFFu));
    const auto v1 = int(int16_t(w >> 16));
    constexpr auto tb = 4 > B ? 0 : 1;
    const auto *ac = tables + (tb << 8);
    constexpr auto dc_rel = 512 + (tb << 4) - (tb << 8); // the DC entries relative to ac
    // nonzero masks: bit l of even = position 2 l (position 0 forced: the start of the first run), of odd
    // = position 2 l + 1; the previous nonzero position and the last nonzero AC from 32-bit masks
    const auto even = __ballot_sync(0xffffffffu, 0 != v0) | 1u;
    const auto odd = __ballot_sync(0xffffffffu, 0 != v1);
    const auto below = (1u << lane) - 1;          // m < l
    const auto upto = 0xFFFFFFFFu >> (31 - lane); // m <= l
    const auto prev0 = max(2 * high_bit(even & below), 2 * high_bit(odd & below) + 1);
    const auto prev1 = max(2 * high_bit(even & upto), 2 * high_bit(odd & below) + 1);
    const auto last = max(max(2 * high_bit(even & ~1u), 2 * high_bit(odd) + 1), 0);
    lane_out_t o;
    o.dc = __shfl_sync(0xffffffffu, v0, 0);
    o.p0 = code_position(lane << 1, v0, pred, prev0, last, ac, dc_rel);
    o.p1 = code_position((lane << 1) + 1, v1, pred, prev1, last, ac, dc_rel);
    o.count = o.p0.n + o.p1.n;
    o.merged = 64 >= o.count; // one piece, one put_bits (fewer atomics)
    if (o.merged) {
        o.p0.merge(o.p1);
    }
    return o;
}

/// Writes a pair of coded blocks at stream bit bits (warp scans for both at once); false (nothing written) when they
/// would pass CAP words
template <int CAP>
__device__ __forceinline__ bool put_pair(uint32_t *buf, int &bits, const lane_out_t (&o)[2], int lane,
                                         long long *put_cycles)
{
    int incl[2] = {o[0].count, o[1].count};
#pragma unroll
    for (auto d = 1; d < 32; d <<= 1) {
#pragma unroll
        for (auto h = 0; h < 2; ++h) {
            const auto x = __shfl_up_sync(0xffffffffu, incl[h], d);
            incl[h] += lane >= d ? x : 0;
        }
    }
    const auto bb0 = __shfl_sync(0xffffffffu, incl[0], 31);
    const auto bb1 = __shfl_sync(0xffffffffu, incl[1], 31);
    if (CAP < WARP_WORDS && bits + bb0 + bb1 > 32 * CAP) { // warp-uniform
        return false;
    }
    long long c0 = 0;
    if (HJPG_PHASE_STAMPS && nullptr != put_cycles) {
        __syncwarp();
        c0 = clock64();
    }
#pragma unroll
    for (auto h = 0; h < 2; ++h) {
        const auto off = bits + (h ? bb0 : 0) + incl[h] - o[h].count;
        put_bits(buf, off, o[h].p0.hi, o[h].p0.lo, o[h].p0.n);
        if (!o[h].merged) {
            put_bits(buf, off + o[h].p0.n, o[h].p1.hi, o[h].p1.lo, o[h].p1.n);
        }
    }
    if (HJPG_PHASE_STAMPS && nullptr != put_cycles) {
        __syncwarp();
        *put_cycles += clock64() - c0;
    }
    bits += bb0 + bb1;
    return true;
}

/**
 * @brief Warp w of the entropy warpgroup codes MCUs 8 w .. min(8 w + 8, valid) - 1 of the unit in qs (layout
 *        SWIZZLED) into its zeroed buffer of CAP words; pred_in: the predictors of the unit's first MCU. Returns its
 *        bits, or -1 when the stream does not fit CAP words (py/jpeg_enc_entropy_cap.py: the warp stops before a
 *        pair of blocks that would not fit; nothing is written at or past word CAP)
 *
 * An MCU is three pairs of blocks with compile-time block numbers (Y0 Y1, Y2 Y3, Cb Cr): the two blocks' coding,
 * scans and writes overlap; the DC predictors run in registers (the previous block's DC by a shuffle).
 */
template <bool SWIZZLED, int CAP = WARP_WORDS>
__device__ __forceinline__ int code_warp(const int16_t *qs, uint32_t *buf, const uint32_t *tables, const int *pred_in,
                                         int warp, int lane, int valid, long long *put_cycles = nullptr)
{
    const auto *qw = reinterpret_cast<const uint32_t *>(qs);
    const auto dc_of = [&](int row) { return int(qs[q_word<SWIZZLED>(row, 0) << 1]); };
    auto bits = 0;
    const auto j_begin = warp * MCUS_PER_WARP;
    const auto j_end = min(j_begin + MCUS_PER_WARP, valid);
    auto py = j_begin ? dc_of(tile_row(j_begin - 1, 3)) : pred_in[0];
    auto pcb = j_begin ? dc_of(tile_row(j_begin - 1, 4)) : pred_in[1];
    auto pcr = j_begin ? dc_of(tile_row(j_begin - 1, 5)) : pred_in[2];
#pragma unroll 1
    for (auto j = j_begin; j < j_end; ++j) {
        lane_out_t o[2];
        o[0] = code_block<SWIZZLED, 0>(qw, tables, j, py, lane);
        o[1] = code_block<SWIZZLED, 1>(qw, tables, j, o[0].dc, lane);
        if (!put_pair<CAP>(buf, bits, o, lane, put_cycles)) {
            return -1;
        }
        o[0] = code_block<SWIZZLED, 2>(qw, tables, j, o[1].dc, lane);
        o[1] = code_block<SWIZZLED, 3>(qw, tables, j, o[0].dc, lane);
        if (!put_pair<CAP>(buf, bits, o, lane, put_cycles)) {
            return -1;
        }
        py = o[1].dc;
        o[0] = code_block<SWIZZLED, 4>(qw, tables, j, pcb, lane);
        o[1] = code_block<SWIZZLED, 5>(qw, tables, j, pcr, lane);
        if (!put_pair<CAP>(buf, bits, o, lane, put_cycles)) {
            return -1;
        }
        pcb = o[0].dc;
        pcr = o[1].dc;
    }
    return bits;
}

/// The four warp streams (buffers of CAP words) joined into the unit's slot (threads t of nthreads); returns the
/// unit's bits
template <int CAP = WARP_WORDS>
__device__ __forceinline__ int join_streams(const uint32_t *bufs, const int *warp_bits, uint32_t *out, int t,
                                            int nthreads)
{
    int off[WARPS + 1];
    off[0] = 0;
#pragma unroll
    for (auto w = 0; w < WARPS; ++w) {
        off[w + 1] = off[w] + warp_bits[w];
    }
    const auto total = off[WARPS];
    for (auto i = t; i < ((total + 31) >> 5); i += nthreads) {
        auto word = 0u;
#pragma unroll
        for (auto w = 0; w < WARPS; ++w) {
            if (off[w + 1] > off[w] && off[w + 1] > (i << 5) && off[w] < (i << 5) + 32) {
                word |= read_bits32<CAP>(bufs + w * CAP, (i << 5) - off[w]);
            }
        }
        out[i] = word;
    }
    return total;
}

/// The predictors of a unit's first MCU (warp 0 of the entropy warpgroup): the previous MCU in scan order from its
/// pixels, or 0 at the start of a segment
__device__ __forceinline__ void unit_predictors(const uint8_t *rgb, size_t pitch, int width, int height, int image,
                                                int ux, int uy, int mx, int restart_rows, int q0_luma, int q0_chroma,
                                                int lane, int *pred_in)
{
    const auto left = 0 < ux;
    const auto above = !left && 0 < uy && !restart_rows;
    if (left || above) {
        const auto *img = rgb + size_t(image) * pitch * height;
        halo_predictors(img, pitch, width, height, left ? uy : uy - 1, left ? (ux << 5) - 1 : mx - 1, q0_luma,
                        q0_chroma, lane, pred_in);
    } else if (3 > lane) {
        pred_in[lane] = 0;
    }
    __syncwarp();
}

#endif // HJPG_DEVICE_CODE

} // namespace

} // namespace HJPG
