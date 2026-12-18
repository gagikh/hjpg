/**
 * @file dec_entropy.cu
 * @brief Decoder step D2: the host parser and plan, and the parallel Huffman decoder (include/dec_entropy.hpp;
 *        py/jpeg_dec_entropy.py DESIGN). Plain CUDA: any architecture.
 */

#include <cstdio>
#include <cstdlib>
#include <common.hpp>
#include <dec_entropy.hpp>
#include <jpeg_tables.hpp>

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <string>

namespace HJPG {

// The host parser and plan (dec_plan_t): src/dec_plan.cpp

// ============================================================================================ device
namespace {

constexpr int THREADS = 128;
constexpr int SCAN_THREADS = 256;
constexpr int CP = dec_entropy_t::CHECKPOINTS;

/// A decoder state at a symbol start, and what was decoded since the entry it was decoded from
struct state_t
{
    uint32_t p;      ///< bit in the segment (unstuffed)
    uint8_t b, k;    ///< block of the MCU, zigzag index (0: DC next)
    uint16_t pad;
    uint32_t blocks; ///< DC symbols since the entry
    int32_t dc[3];   ///< DC differences since the entry, per component
};

struct first_t
{
    uint32_t blocks; ///< DC symbols in the segment before this subsequence
    int32_t dc[3];   ///< DC predictors at its entry
};

__device__ __forceinline__ bool same(const state_t &a, const state_t &b)
{
    return a.p == b.p && a.b == b.b && a.k == b.k;
}

/// Bits g .. g + 31 of the buffer (MSB first)
__device__ __forceinline__ uint32_t peek32(const uint32_t *words, unsigned long long g)
{
    const auto idx = g >> 5;
    const auto sh = int(g & 31);
    const auto w0 = __byte_perm(__ldg(words + idx), 0, 0x0123);
    const auto w1 = __byte_perm(__ldg(words + idx + 1), 0, 0x0123);
    return sh ? (w0 << sh) | (w1 >> (32 - sh)) : w0;
}

/// a[c] += v for c in 0..2 without a dynamic index (keeps a in registers)
__device__ __forceinline__ void add3(int32_t *a, int c, int v)
{
    a[0] += 0 == c ? v : 0;
    a[1] += 1 == c ? v : 0;
    a[2] += 2 == c ? v : 0;
}

/// One table lookup: true and length / symbol, or false (no code starts with these bits)
__device__ __forceinline__ bool huffman(const dec_huffman_t *t, uint32_t bits, int &len, int &sym)
{
    const auto e = t->lut[bits >> (32 - dec_huffman_t::LUT_BITS)];
    if (e) {
        len = e >> 8;
        sym = e & 255;
        return true;
    }
    for (auto L = dec_huffman_t::LUT_BITS + 1; 16 >= L; ++L) {
        const auto code = int(bits >> (32 - L));
        if (code <= t->maxcode[L]) {
            len = L;
            sym = t->vals[code + t->valoff[L]];
            return true;
        }
    }
    return false;
}

/// A segment's decoder
struct decoder_t
{
    const uint32_t *words;
    unsigned long long base; ///< first bit of the segment in the unstuffed buffer
    uint32_t limit;          ///< the segment's bits
    const dec_huffman_t *tables;
    dec_segment_t seg;
    // register copies of the per-block arrays (a dynamic index into seg's arrays put them in local memory): the
    // component of block b is (comps >> 2b) & 3, its DC / AC table index (dc_tab / ac_tab >> 16 comp) & 0xFFFF (a
    // scan's tables are per component, so every block of a component has the same ones)
    uint32_t comps;
    uint64_t dc_tab, ac_tab;

    /// What one symbol gave
    struct symbol_t
    {
        bool valid;
        bool dc;   ///< a DC symbol (a block begins)
        int comp;  ///< component of the block
        int pos;   ///< zigzag position written (64: none)
        int value;
    };

    /// Decodes the symbol at s.p in state (s.b, s.k), advances s (counts included); an invalid prefix skips one bit
    __device__ __forceinline__ symbol_t step(state_t &s) const
    {
        symbol_t out{false, false, 0, 64, 0};
        const auto bits = peek32(words, base + s.p);
        const auto dcs = 0 == s.k;
        const auto comp = int(comps >> (2 * s.b)) & 3;
        const auto *t = tables + int(((dcs ? dc_tab : ac_tab) >> (16 * comp)) & 0xFFFF);
        int len = 0, sym = 0;
        if (!huffman(t, bits, len, sym)) {
            s.p += 1;
            return out;
        }
        out.valid = true;
        const auto sz = dcs ? sym : sym & 15;
        auto v = 0;
        if (sz) {
            const auto x = int((bits << len) >> (32 - sz));
            v = (x >> (sz - 1)) ? x : x - (1 << sz) + 1;
        }
        s.p += len + sz;
        out.value = v;
        out.comp = comp;
        if (dcs) {
            out.dc = true;
            out.pos = 0;
            s.blocks += 1;
            add3(s.dc, comp, v);
            s.k = 1;
        } else if (sz) {
            out.pos = s.k + (sym >> 4);
            s.k += (sym >> 4) + 1;
        } else if (0xF0 == sym) {
            s.k += 16;
        } else {
            s.k = 64;
        }
        if (64 <= s.k) {
            s.k = 0;
            s.b = (s.b + 1 == seg.nbl) ? 0 : s.b + 1;
        }
        return out;
    }

    /// Decodes until the first symbol start at or after @p bound (or the segment's end)
    __device__ __forceinline__ void run_to(state_t &s, uint32_t bound) const
    {
        while (s.p < bound && s.p < limit) {
            step(s);
        }
    }
};

__device__ __forceinline__ decoder_t make_decoder(const uint8_t *unstuffed, const dec_segment_t *segments,
                                                  const dec_huffman_t *tables, const uint32_t *seg_bits, int si)
{
    decoder_t d;
    d.words = reinterpret_cast<const uint32_t *>(unstuffed);
    d.seg = segments[si];
    d.base = d.seg.begin * 8ull;
    d.limit = seg_bits[si];
    d.tables = tables;
    d.comps = 0;
    d.dc_tab = d.ac_tab = 0;
#pragma unroll
    for (auto b = 0; b < dec_segment_t::MAX_BLOCKS; ++b) {
        if (b < d.seg.nbl) {
            const auto c = d.seg.comp[b] & 3;
            d.comps |= uint32_t(c) << (2 * b);
            d.dc_tab |= uint64_t(d.seg.dc[b]) << (16 * c);
            d.ac_tab |= uint64_t(d.seg.ac[b]) << (16 * c);
        }
    }
    return d;
}

__device__ __forceinline__ state_t fresh(uint32_t p, int b, int k)
{
    state_t s{};
    s.p = p;
    s.b = uint8_t(b);
    s.k = uint8_t(k);
    return s;
}

static_assert(0 == sizeof(dec_huffman_t) % 16, "tables are copied as uint4");
constexpr int SMEM_TABLES = 16; ///< up to this many distinct Huffman tables are staged in shared memory (22.8 KB)

/// (huffman() reads them with plain loads: __ldg is global-only)
/// Copies the batch's Huffman tables to shared memory when they fit: the serial decode does a dependent table load per
/// symbol, so its latency (L2 vs shared) sets the per-subsequence time and with it the small-batch cost
__device__ __forceinline__ const dec_huffman_t *stage_tables(const dec_huffman_t *g, int n)
{
    extern __shared__ uint4 smem_tables[];
    if (n > SMEM_TABLES) {
        return g;
    }
    const auto *src = reinterpret_cast<const uint4 *>(g);
    for (auto i = int(threadIdx.x); i < n * int(sizeof(dec_huffman_t) / 16); i += int(blockDim.x)) {
        smem_tables[i] = src[i];
    }
    __syncthreads();
    return reinterpret_cast<const dec_huffman_t *>(smem_tables);
}

// -------------------------------------------------------------------------------------------- unstuff
__global__ void __launch_bounds__(SCAN_THREADS) unstuff_kernel(const uint8_t *files, uint8_t *out,
                                                                const dec_segment_t *segments, uint32_t *seg_bits)
{
    using scan_t = cub::BlockScan<int, SCAN_THREADS>;
    __shared__ typename scan_t::TempStorage tmp;
    __shared__ int carry;
    const auto &seg = segments[blockIdx.x];
    const auto *in = files + seg.begin;
    auto *dst = out + seg.begin;
    const auto n = int(seg.stuffed_bytes);
    if (0 == threadIdx.x) {
        carry = 0;
    }
    __syncthreads();
    for (auto t0 = 0; t0 < n; t0 += SCAN_THREADS * 16) {
        const auto i0 = t0 + int(threadIdx.x) * 16;
        uint8_t v[16];
        unsigned keep = 0;
        auto cnt = 0;
        for (auto j = 0; j < 16; ++j) {
            const auto i = i0 + j;
            v[j] = i < n ? in[i] : 0;
            const auto drop = i >= n || (0 < i && 0x00 == v[j] && 0xFF == (j ? v[j - 1] : in[i - 1]));
            if (!drop) {
                keep |= 1u << j;
                ++cnt;
            }
        }
        int off = 0, total = 0;
        scan_t(tmp).ExclusiveSum(cnt, off, total);
        off += carry;
        for (auto j = 0; j < 16; ++j) {
            if (keep >> j & 1) {
                dst[off++] = v[j];
            }
        }
        __syncthreads();
        if (0 == threadIdx.x) {
            carry += total;
        }
        __syncthreads();
    }
    if (0 == threadIdx.x) {
        seg_bits[blockIdx.x] = uint32_t(carry) * 8u;
    }
}

// -------------------------------------------------------------------------------------------- GPU segments
/// One CTA per region (a file's only scan, not read on the host): finds its restart markers (FF D0..D7) and its end
/// (the first FF followed by neither 00, D0..D7 nor FF, as the host's byte scan: fill bytes FF FF stay in the
/// segment), sets the begin and stuffed length of the region's segments; a count of restart markers that does not
/// give the region's segments marks them STATUS_LAYOUT (empty). No end marker before the file's end: the file's end.
__global__ void __launch_bounds__(SCAN_THREADS) markers_kernel(const uint8_t *files, const dec_region_t *regions,
                                                               dec_segment_t *segments, unsigned long long *seg_end,
                                                               int *status)
{
    constexpr int PER = 16; // bytes per thread and step
    using scan_t = cub::BlockScan<int, SCAN_THREADS>;
    __shared__ typename scan_t::TempStorage tmp;
    __shared__ unsigned long long stop; // the end marker (the file's end until found)
    __shared__ int carry;               // restart markers so far
    const auto r = regions[blockIdx.x];
    if (0 == threadIdx.x) {
        stop = r.end;
        carry = 0;
        segments[r.first_segment].begin = r.begin;
    }
    __syncthreads();
    for (auto c0 = r.begin; c0 < stop; c0 += SCAN_THREADS * PER) {
        const auto p0 = c0 + threadIdx.x * PER;
        auto mine = ~0ull;
        unsigned rst = 0; // bit j: a restart marker at p0 + j
        for (auto j = 0; j < PER; ++j) {
            const auto p = p0 + j;
            if (p + 1 < r.end && 0xFF == files[p]) {
                const auto nx = files[p + 1];
                if (0xD0 <= nx && 0xD7 >= nx) {
                    rst |= 1u << j;
                } else if (0x00 != nx && 0xFF != nx && ~0ull == mine) {
                    mine = p;
                }
            }
        }
        if (~0ull != mine) {
            atomicMin(&stop, mine);
        }
        __syncthreads();
        const auto end = stop;
        for (auto j = 0; j < PER; ++j) { // markers at or after the end marker are not the scan's
            if (p0 + j >= end) {
                rst &= ~(1u << j);
            }
        }
        int off = 0, total = 0;
        scan_t(tmp).ExclusiveSum(__popc(rst), off, total);
        off += carry;
        for (auto m = rst; m; m &= m - 1) {
            const auto p = p0 + __ffs(m) - 1;
            if (uint32_t(off) + 1 < r.segments) { // segment off ends at p, the next begins after FF Dn
                seg_end[r.first_segment + off] = p;
                segments[r.first_segment + off + 1].begin = p + 2;
            }
            ++off;
        }
        __syncthreads();
        if (0 == threadIdx.x) {
            carry += total;
        }
        __syncthreads();
    }
    const auto found = uint32_t(carry) + 1; // segments found
    const auto bad = found != r.segments;
    if (0 == threadIdx.x && !bad) {
        seg_end[r.first_segment + r.segments - 1] = stop;
    }
    __syncthreads();
    for (auto k = threadIdx.x; k < r.segments; k += SCAN_THREADS) {
        auto &g = segments[r.first_segment + k];
        if (bad) {
            g.begin = r.begin;
            g.stuffed_bytes = 0;
            status[r.first_segment + k] = dec_entropy_t::STATUS_LAYOUT;
        } else {
            g.stuffed_bytes = uint32_t(seg_end[r.first_segment + k] - g.begin);
        }
    }
}

/// One CTA: every segment's subsequences (max(1, ceil(8 stuffed / S)), as the host's plan) and first subsequence
/// (an exclusive scan in segment order), and the batch's count
__global__ void __launch_bounds__(SCAN_THREADS) count_subs_kernel(dec_segment_t *segments, uint32_t nseg, uint32_t S,
                                                                  uint32_t *subs_count)
{
    using scan_t = cub::BlockScan<uint32_t, SCAN_THREADS>;
    __shared__ typename scan_t::TempStorage tmp;
    __shared__ uint32_t carry;
    if (0 == threadIdx.x) {
        carry = 0;
    }
    __syncthreads();
    for (uint32_t t0 = 0; t0 < nseg; t0 += SCAN_THREADS) {
        const auto k = t0 + threadIdx.x;
        auto v = 0u;
        if (k < nseg) {
            const auto bits = 8ull * segments[k].stuffed_bytes;
            v = uint32_t(max(1ull, (bits + S - 1) / S));
        }
        uint32_t off = 0, total = 0;
        scan_t(tmp).ExclusiveSum(v, off, total);
        if (k < nseg) {
            segments[k].sub_base = carry + off;
            segments[k].subs = v;
        }
        __syncthreads();
        if (0 == threadIdx.x) {
            carry += total;
        }
        __syncthreads();
    }
    if (0 == threadIdx.x) {
        *subs_count = carry;
    }
}

/// One CTA per segment: the segment of each of its subsequences
__global__ void __launch_bounds__(SCAN_THREADS) sub_seg_kernel(const dec_segment_t *segments, uint32_t *sub_seg)
{
    const auto &g = segments[blockIdx.x];
    for (auto j = threadIdx.x; j < g.subs; j += SCAN_THREADS) {
        sub_seg[g.sub_base + j] = blockIdx.x;
    }
}

// -------------------------------------------------------------------------------------------- pass 1
__global__ void __launch_bounds__(THREADS)
    pass1_kernel(const uint8_t *unstuffed, const dec_segment_t *segments, const dec_huffman_t *tables, int ntables,
                 const uint32_t *seg_bits, const uint32_t *sub_seg, const uint32_t *subs_count, uint32_t S,
                 state_t *cps, state_t *entry, state_t *exits)
{
    tables = stage_tables(tables, ntables);
    const auto subs = *subs_count;
    const auto i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= subs) {
        return;
    }
    const auto si = int(sub_seg[i]);
    const auto dec = make_decoder(unstuffed, segments, tables, seg_bits, si);
    const auto start = (i - dec.seg.sub_base) * S;
    auto s = fresh(start, 0, 0);
    entry[i] = s;
    const auto C = S / CP;
    for (auto c = 1; c <= CP; ++c) {
        dec.run_to(s, start + c * C);
        cps[size_t(i) * CP + c - 1] = s;
    }
    exits[i] = s;
}

constexpr int SYNC_GROUP = 4; ///< sync passes enqueued per host check

// -------------------------------------------------------------------------------------------- sync pass
__global__ void __launch_bounds__(THREADS)
    sync_kernel(const uint8_t *unstuffed, const dec_segment_t *segments, const dec_huffman_t *tables, int ntables,
                const uint32_t *seg_bits, const uint32_t *sub_seg, const uint32_t *subs_count, uint32_t S,
                state_t *cps, state_t *entry, const state_t *exit_in, state_t *exit_out, int *changed,
                const int *prev_changed)
{
    tables = stage_tables(tables, ntables);
    const auto subs = *subs_count;
    const auto i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= subs) {
        return;
    }
    // passes are enqueued in groups without a host check: after a pass that changed nothing, copy only
    if (prev_changed && 0 == *prev_changed) {
        exit_out[i] = exit_in[i];
        return;
    }
    const auto si = int(sub_seg[i]);
    const auto &segment = segments[si];
    if (i == segment.sub_base) {
        exit_out[i] = exit_in[i];
        return;
    }
    const auto start = (i - segment.sub_base) * S;
    const auto x = exit_in[i - 1];
    // an empty subsequence (past the unstuffed end) keeps its exit: nothing to decode, nothing to propagate
    if (start >= seg_bits[si] || same(x, entry[i])) {
        exit_out[i] = exit_in[i];
        return;
    }
    atomicAdd(changed + 1, 1); // decoded again
    const auto dec = make_decoder(unstuffed, segments, tables, seg_bits, si);
    const auto C = S / CP;
    auto s = fresh(x.p, x.b, x.k);
    entry[i] = s;
    auto *cp = cps + size_t(i) * CP;
    auto met = false;
    for (auto c = 1; c <= CP; ++c) {
        dec.run_to(s, start + c * C);
        const auto old = cp[c - 1];
        if (same(s, old)) { // the earlier decode is right from here: shift its counts
            const auto db = s.blocks - old.blocks;
            const int dd[3] = {s.dc[0] - old.dc[0], s.dc[1] - old.dc[1], s.dc[2] - old.dc[2]};
            for (auto c2 = c; c2 <= CP; ++c2) {
                auto &q = cp[c2 - 1];
                q.blocks += db;
                q.dc[0] += dd[0];
                q.dc[1] += dd[1];
                q.dc[2] += dd[2];
            }
            met = true;
            break;
        }
        cp[c - 1] = s;
    }
    const auto e = cp[CP - 1];
    exit_out[i] = e;
    if (!met && !same(e, exit_in[i])) {
        atomicAdd(changed, 1);
    }
}

// -------------------------------------------------------------------------------------------- scan
struct sums_t
{
    uint32_t blocks;
    int32_t dc[3];
};

struct add_t
{
    __device__ sums_t operator()(const sums_t &a, const sums_t &b) const
    {
        return {a.blocks + b.blocks, {a.dc[0] + b.dc[0], a.dc[1] + b.dc[1], a.dc[2] + b.dc[2]}};
    }
};

__global__ void __launch_bounds__(SCAN_THREADS) scan_kernel(const dec_segment_t *segments, const state_t *exits,
                                                             first_t *first, int *status)
{
    using scan_t = cub::BlockScan<sums_t, SCAN_THREADS>;
    __shared__ typename scan_t::TempStorage tmp;
    __shared__ sums_t carry;
    const auto &seg = segments[blockIdx.x];
    if (0 == threadIdx.x) {
        carry = {0, {0, 0, 0}};
    }
    __syncthreads();
    for (uint32_t t0 = 0; t0 < seg.subs; t0 += SCAN_THREADS) {
        const auto j = t0 + threadIdx.x;
        sums_t v{0, {0, 0, 0}};
        if (j < seg.subs) {
            const auto &e = exits[seg.sub_base + j];
            v = {e.blocks, {e.dc[0], e.dc[1], e.dc[2]}};
        }
        sums_t ex, total;
        scan_t(tmp).ExclusiveScan(v, ex, sums_t{0, {0, 0, 0}}, add_t{}, total);
        const auto c = carry;
        if (j < seg.subs) {
            first[seg.sub_base + j] = {c.blocks + ex.blocks, {c.dc[0] + ex.dc[0], c.dc[1] + ex.dc[1],
                                                              c.dc[2] + ex.dc[2]}};
        }
        __syncthreads();
        if (0 == threadIdx.x) {
            carry = add_t{}(c, total);
        }
        __syncthreads();
    }
    if (0 == threadIdx.x && carry.blocks < seg.blocks) {
        atomicMax(status + blockIdx.x, dec_entropy_t::STATUS_SHORT);
    }
}

// -------------------------------------------------------------------------------------------- output
__global__ void __launch_bounds__(THREADS)
    output_kernel(const uint8_t *unstuffed, const dec_segment_t *segments, const dec_huffman_t *tables, int ntables,
                  const uint32_t *seg_bits, const uint32_t *sub_seg, const uint32_t *subs_count,
                  const state_t *exits, const first_t *first, int16_t *coef, int *status)
{
    tables = stage_tables(tables, ntables);
    const auto subs = *subs_count;
    const auto i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= subs) {
        return;
    }
    const auto si = int(sub_seg[i]);
    const auto dec = make_decoder(unstuffed, segments, tables, seg_bits, si);
    auto s = i == dec.seg.sub_base ? fresh(0, 0, 0) : fresh(exits[i - 1].p, exits[i - 1].b, exits[i - 1].k);
    const auto end = min(exits[i].p, dec.limit);
    const auto f = first[i];
    long long bi = (long long)f.blocks - 1; // the block in progress at the entry
    int pred[3] = {f.dc[0], f.dc[1], f.dc[2]};
    const auto nblocks = (long long)dec.seg.blocks;
    auto bad = false;
    while (s.p < end) {
        if (0 == s.k && bi + 1 >= nblocks) {
            break; // every block of the segment is complete: the rest is padding
        }
        const auto y = dec.step(s);
        if (!y.valid) {
            bad = true;
            continue;
        }
        if (y.dc) {
            ++bi;
            add3(pred, y.comp, y.value);
            if (bi < nblocks) {
                coef[(dec.seg.block_base + bi) * 64] = int16_t(0 == y.comp ? pred[0] : 1 == y.comp ? pred[1] : pred[2]);
            }
        } else if (64 > y.pos && 0 <= bi && bi < nblocks) {
            coef[(dec.seg.block_base + bi) * 64 + y.pos] = int16_t(y.value);
        }
    }
    if (bad) {
        atomicMax(status + si, dec_entropy_t::STATUS_INVALID);
    }
}

} // namespace

// ============================================================================================ host: run
namespace {

/// Reallocates @p p for @p bytes if its capacity @p cap is smaller (contents not kept)
template <typename T> void grow(T *&p, size_t &cap, size_t count, size_t elem)
{
    count = std::max<size_t>(1, count);
    if (count > cap) {
        CUDA_CHECK(cudaFree(p));
        p = nullptr;
        void *q = nullptr;
        CUDA_CHECK(cudaMalloc(&q, count * elem));
        p = static_cast<T *>(q);
        cap = count;
    }
}

} // namespace

dec_entropy_t::device_t::device_t(const dec_plan_t &plan)
{
    prepare(plan, plan.data.data(), nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void dec_entropy_t::device_t::prepare(const dec_plan_t &plan, const uint8_t *host_files, cudaStream_t stream)
{
    segments_n = plan.segments.size();
    subs_n = plan.subs; // with regions an upper bound: the buffers and grids are sized by it
    regions_n = plan.regions.size();
    const auto bytes = plan.data_bytes;
    if (bytes > cap_bytes) {
        auto cap = cap_bytes;
        grow(files, cap, bytes, 1);
        cap = cap_bytes;
        grow(unstuffed, cap, bytes, 1);
        cap_bytes = cap;
    }
    if (segments_n > cap_segments || 0 == cap_segments) {
        auto cap = cap_segments;
        grow(segments, cap, segments_n, sizeof(dec_segment_t));
        cap = cap_segments;
        grow(seg_bits, cap, segments_n, sizeof(uint32_t));
        cap = cap_segments;
        grow(status, cap, segments_n, sizeof(int));
        cap = cap_segments;
        grow(seg_end, cap, segments_n, sizeof(unsigned long long));
        cap_segments = cap;
    }
    grow(tables, cap_tables, plan.tables.size(), sizeof(dec_huffman_t));
    grow(regions, cap_regions, regions_n, sizeof(dec_region_t));
    if (subs_n > cap_subs || 0 == cap_subs) {
        const auto n = std::max<size_t>(1, subs_n);
        for (void *p : {(void *)sub_seg, checkpoints, entry, exit_a, exit_b, first}) {
            CUDA_CHECK(cudaFree(p));
        }
        void *q = nullptr;
        CUDA_CHECK(cudaMalloc(&q, n * sizeof(uint32_t)));
        sub_seg = static_cast<uint32_t *>(q);
        CUDA_CHECK(cudaMalloc(&checkpoints, n * CP * sizeof(state_t)));
        CUDA_CHECK(cudaMalloc(&entry, n * sizeof(state_t)));
        CUDA_CHECK(cudaMalloc(&exit_a, n * sizeof(state_t)));
        CUDA_CHECK(cudaMalloc(&exit_b, n * sizeof(state_t)));
        CUDA_CHECK(cudaMalloc(&first, n * sizeof(first_t)));
        cap_subs = n;
    }
    if (nullptr == changed) {
        CUDA_CHECK(cudaMalloc(&changed, 2 * SYNC_GROUP * sizeof(int)));
        void *q = nullptr;
        CUDA_CHECK(cudaMalloc(&q, sizeof(uint32_t)));
        subs_count = static_cast<uint32_t *>(q);
    }
    if (plan.blocks > cap_blocks || 0 == cap_blocks) {
        CUDA_CHECK(cudaFree(coef));
        coef = nullptr;
        const auto nb = std::max<unsigned long long>(1, plan.blocks);
        CUDA_CHECK(cudaMalloc(&coef, nb * 64 * sizeof(int16_t)));
        cap_blocks = nb;
    }
    // uploads (the file buffer asynchronous from pinned memory, or the caller's; the descriptors are small)
    if (bytes) {
        if (host_files) {
            CUDA_CHECK(cudaMemcpyAsync(files, host_files, bytes, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemsetAsync(files, 0, bytes, stream)); // the padding; the caller copies the files in
        }
        CUDA_CHECK(cudaMemsetAsync(unstuffed, 0, bytes, stream));
    }
    if (segments_n) {
        CUDA_CHECK(cudaMemcpyAsync(segments, plan.segments.data(), segments_n * sizeof(dec_segment_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    if (regions_n) {
        CUDA_CHECK(cudaMemcpyAsync(regions, plan.regions.data(), regions_n * sizeof(dec_region_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    if (!plan.tables.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(tables, plan.tables.data(), plan.tables.size() * sizeof(dec_huffman_t),
                                   cudaMemcpyHostToDevice, stream));
    }
}

dec_entropy_t::device_t::~device_t()
{
    for (void *p : {(void *)files, (void *)unstuffed, (void *)segments, (void *)tables, (void *)regions,
                    (void *)seg_end, (void *)subs_count, (void *)seg_bits,
                    (void *)status, (void *)sub_seg, checkpoints, entry, exit_a, exit_b, first, (void *)changed,
                    (void *)coef}) {
        cudaFree(p);
    }
}

dec_stats_t dec_entropy_t::run(const dec_plan_t &plan, device_t &dev, cudaStream_t stream,
                               const std::function<void()> &between)
{
    dec_stats_t st;
    const auto segs = unsigned(dev.segments_n);
    const auto subs = uint32_t(dev.subs_n);
    if (0 == segs) {
        if (between) {
            between();
        }
        return st;
    }
    const auto S = uint32_t(plan.subseq_bits);
    auto *cps = static_cast<state_t *>(dev.checkpoints);
    auto *entry = static_cast<state_t *>(dev.entry);
    auto *ea = static_cast<state_t *>(dev.exit_a);
    auto *eb = static_cast<state_t *>(dev.exit_b);
    auto *first = static_cast<first_t *>(dev.first);
    // HJPG_D2_TRACE=1: event time of each stage, printed once per run (diagnostics)
    static const bool trace = nullptr != std::getenv("HJPG_D2_TRACE");
    std::vector<std::pair<const char *, cudaEvent_t>> marks;
    const auto mark = [&](const char *name) {
        if (trace) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            CUDA_CHECK(cudaEventRecord(e, stream));
            marks.emplace_back(name, e);
        }
    };
    mark("start");
    CUDA_CHECK(cudaMemsetAsync(dev.coef, 0, plan.blocks * 64 * sizeof(int16_t), stream));
    CUDA_CHECK(cudaMemsetAsync(dev.status, 0, segs * sizeof(int), stream));
    mark("memset");
    // the segments the GPU finds (regions), then every segment's subsequences and the subsequence map
    if (dev.regions_n) {
        markers_kernel<<<unsigned(dev.regions_n), SCAN_THREADS, 0, stream>>>(dev.files, dev.regions, dev.segments,
                                                                             dev.seg_end, dev.status);
        CUDA_CHECK(cudaGetLastError());
    }
    count_subs_kernel<<<1, SCAN_THREADS, 0, stream>>>(dev.segments, segs, uint32_t(plan.subseq_bits), dev.subs_count);
    CUDA_CHECK(cudaGetLastError());
    sub_seg_kernel<<<segs, SCAN_THREADS, 0, stream>>>(dev.segments, dev.sub_seg);
    CUDA_CHECK(cudaGetLastError());
    mark("plan");
    unstuff_kernel<<<segs, SCAN_THREADS, 0, stream>>>(dev.files, dev.unstuffed, dev.segments, dev.seg_bits);
    CUDA_CHECK(cudaGetLastError());
    const auto grid = (subs + THREADS - 1) / THREADS;
    const auto nt = int(plan.tables.size());
    const auto tsmem = nt <= SMEM_TABLES ? nt * sizeof(dec_huffman_t) : size_t(0);
    pass1_kernel<<<grid, THREADS, tsmem, stream>>>(dev.unstuffed, dev.segments, dev.tables, nt, dev.seg_bits, dev.sub_seg,
                                               dev.subs_count, S, cps, entry, ea);
    CUDA_CHECK(cudaGetLastError());
    mark("pass1");
    st.passes = 1;
    // sync passes in groups of SYNC_GROUP launches between host checks (one round trip per group): a pass after one that
    // changed nothing only copies the exits, so the buffers are right whichever pass converged
    for (uint32_t pass = 0; pass <= subs; pass += SYNC_GROUP) {
        CUDA_CHECK(cudaMemsetAsync(dev.changed, 0, 2 * SYNC_GROUP * sizeof(int), stream));
        for (auto g = 0; g < SYNC_GROUP; ++g) {
            sync_kernel<<<grid, THREADS, tsmem, stream>>>(dev.unstuffed, dev.segments, dev.tables, nt, dev.seg_bits, dev.sub_seg,
                                                      dev.subs_count, S, cps, entry, ea, eb, dev.changed + 2 * g,
                                                      g ? dev.changed + 2 * (g - 1) : nullptr);
            CUDA_CHECK(cudaGetLastError());
            std::swap(ea, eb);
        }
        if (0 == pass && between) {
            between(); // host work while the GPU runs pass 1 and the first sync passes
        }
        int h[2 * SYNC_GROUP] = {};
        CUDA_CHECK(cudaMemcpyAsync(h, dev.changed, sizeof(h), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto converged = false;
        for (auto g = 0; g < SYNC_GROUP && !converged; ++g) {
            ++st.passes;
            st.changed.push_back(h[2 * g]);
            st.redecoded += h[2 * g + 1];
            converged = 0 == h[2 * g];
        }
        mark("sync group");
        if (converged) {
            break;
        }
    }
    scan_kernel<<<segs, SCAN_THREADS, 0, stream>>>(dev.segments, ea, first, dev.status);
    CUDA_CHECK(cudaGetLastError());
    mark("scan");
    output_kernel<<<grid, THREADS, tsmem, stream>>>(dev.unstuffed, dev.segments, dev.tables, nt, dev.seg_bits, dev.sub_seg,
                                                dev.subs_count, ea, first, dev.coef, dev.status);
    CUDA_CHECK(cudaGetLastError());
    mark("output");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (trace) {
        std::printf("d2_trace,subs,%u", subs);
        for (size_t i = 1; i < marks.size(); ++i) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
            std::printf(",%s,%.4f", marks[i].first, ms);
        }
        std::printf("\n");
        for (auto &m : marks) {
            cudaEventDestroy(m.second);
        }
    }
    return st;
}

} // namespace HJPG
