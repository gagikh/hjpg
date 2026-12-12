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

// ============================================================================================ host: parse and plan
namespace {

int u16(const uint8_t *q)
{
    return (int(q[0]) << 8) | q[1];
}

struct table_src_t
{
    std::array<int, 16> bits{};
    std::vector<int> vals;
    bool present = false;
};

/// BITS / HUFFVAL -> the device table; throws on a table that is not a prefix code
dec_huffman_t device_table(const table_src_t &t)
{
    if (!t.present) {
        HJPG_ERROR("scan uses a Huffman table that was not defined");
    }
    dec_huffman_t d{};
    std::fill(std::begin(d.maxcode), std::end(d.maxcode), -1);
    auto code = 0, k = 0;
    for (auto L = 1; 16 >= L; ++L) {
        const auto n = t.bits[L - 1];
        if (n) {
            d.valoff[L] = k - code;
            for (auto j = 0; j < n; ++j, ++code, ++k) {
                if (code >= (1 << L)) {
                    HJPG_ERROR("Huffman table: too many codes of length " + std::to_string(L));
                }
                d.vals[k] = uint8_t(t.vals.at(k));
                if (dec_huffman_t::LUT_BITS >= L) {
                    const auto sh = dec_huffman_t::LUT_BITS - L;
                    for (auto x = code << sh; x < ((code + 1) << sh); ++x) {
                        d.lut[x] = uint16_t((L << 8) | t.vals.at(k));
                    }
                }
            }
            d.maxcode[L] = code - 1;
        }
        code <<= 1;
    }
    return d;
}

} // namespace

dec_plan_t dec_plan_t::build(const std::vector<std::vector<uint8_t>> &inputs, int subseq_bits)
{
    if (0 == subseq_bits) { // automatic (jobs 442539, 442657..9): short subsequences for little data (latency), long
                            // ones for a lot (fewer sync passes over many subsequences)
        auto bytes = size_t(0);
        for (const auto &f : inputs) {
            bytes += f.size();
        }
        subseq_bits = bytes < (size_t(1) << 20) ? 1024 : bytes < (size_t(32) << 20) ? 2048 : 8192;
    }
    if (256 > subseq_bits || 0 != subseq_bits % (8 * dec_entropy_t::CHECKPOINTS)) {
        HJPG_ERROR("subsequence bits: a multiple of " + std::to_string(8 * dec_entropy_t::CHECKPOINTS) + ", >= 256");
    }
    dec_plan_t plan;
    plan.subseq_bits = subseq_bits;
    std::map<std::string, int> unique; // table bytes -> index
    for (const auto &in : inputs) {
        plan.data.resize((plan.data.size() + 15) & ~size_t(15));
        dec_file_t f;
        f.offset = plan.data.size();
        f.bytes = in.size();
        plan.data.insert(plan.data.end(), in.begin(), in.end());
        plan.files.push_back(f);
    }
    plan.data.resize(((plan.data.size() + 15) & ~size_t(15)) + 16, 0);

    for (size_t fi = 0; fi < inputs.size(); ++fi) {
        auto &f = plan.files[fi];
        const auto *d = plan.data.data() + f.offset;
        const auto n = f.bytes;
        const auto fail = [&](const std::string &why) { HJPG_ERROR("file " + std::to_string(fi) + ": " + why); };
        if (2 > n || 0xFF != d[0] || 0xD8 != d[1]) {
            fail("no SOI");
        }
        std::array<table_src_t, 4> dc, ac;
        auto dri = 0;
        auto have_frame = false;
        size_t i = 2;
        while (n > i + 1) {
            if (0xFF != d[i]) {
                fail("marker expected at " + std::to_string(i));
            }
            const auto m = d[i + 1];
            if (0xFF == m) {
                ++i;
                continue;
            }
            if (0xD9 == m) {
                break;
            }
            if (n < i + 4) {
                fail("truncated");
            }
            const auto len = size_t(u16(d + i + 2));
            const auto *seg = d + i + 4;
            if (n < i + 2 + len || 2 > len) {
                fail("segment past the end");
            }
            if (0xC0 == m || 0xC1 == m) {
                if (8 != seg[0]) {
                    fail("not 8-bit");
                }
                f.height = u16(seg + 1);
                f.width = u16(seg + 3);
                const auto nc = int(seg[5]);
                if (1 != nc && 3 != nc) {
                    fail(std::to_string(nc) + " components");
                }
                if (0 == f.width || 0 == f.height) {
                    fail("no size (DNL not supported)");
                }
                for (auto c = 0; c < nc; ++c) {
                    dec_component_t comp;
                    comp.id = seg[6 + 3 * c];
                    comp.h = seg[7 + 3 * c] >> 4;
                    comp.v = seg[7 + 3 * c] & 15;
                    comp.tq = seg[8 + 3 * c] & 3;
                    if (1 > comp.h || 4 < comp.h || 1 > comp.v || 4 < comp.v) {
                        fail("sampling factors");
                    }
                    f.hmax = std::max(f.hmax, comp.h);
                    f.vmax = std::max(f.vmax, comp.v);
                    f.comps.push_back(comp);
                }
                const auto mx = (f.width + 8 * f.hmax - 1) / (8 * f.hmax);
                const auto my = (f.height + 8 * f.vmax - 1) / (8 * f.vmax);
                for (auto &c : f.comps) {
                    c.blocks_x = mx * c.h;
                    c.blocks_y = my * c.v;
                    c.width = (f.width * c.h + f.hmax - 1) / f.hmax;
                    c.height = (f.height * c.v + f.vmax - 1) / f.vmax;
                }
                have_frame = true;
            } else if (0xC2 <= m && 0xCF >= m && 0xC4 != m && 0xC8 != m && 0xCC != m) {
                fail("SOF" + std::to_string(m - 0xC0) + " (only baseline / extended sequential Huffman)");
            } else if (0xCC == m) {
                fail("arithmetic coding");
            } else if (0xDB == m) {
                for (size_t q = 0; len - 2 > q;) {
                    const auto pq = seg[q] >> 4;
                    const auto tq = seg[q] & 3;
                    ++q;
                    for (auto k = 0; k < 64; ++k) {
                        f.qt[tq][ZIGZAG[k]] = pq ? u16(seg + q + 2 * k) : seg[q + k];
                    }
                    q += pq ? 128 : 64;
                }
            } else if (0xC4 == m) {
                for (size_t q = 0; len - 2 > q;) {
                    const auto tc = seg[q] >> 4;
                    const auto th = seg[q] & 3;
                    auto &t = (0 == tc ? dc : ac)[th];
                    auto cnt = 0;
                    for (auto l = 0; l < 16; ++l) {
                        t.bits[l] = seg[q + 1 + l];
                        cnt += t.bits[l];
                    }
                    if (256 < cnt) {
                        fail("Huffman table with more than 256 symbols");
                    }
                    t.vals.assign(seg + q + 17, seg + q + 17 + cnt);
                    if (0 == tc && std::any_of(t.vals.begin(), t.vals.end(), [](int v) { return 11 < v; })) {
                        fail("DC Huffman table with a category above 11");
                    }
                    t.present = true;
                    q += 17 + cnt;
                }
            } else if (0xDD == m) {
                dri = u16(seg);
            } else if (0xDA == m) {
                if (!have_frame) {
                    fail("scan before the frame");
                }
                const auto ns = int(seg[0]);
                if (1 > ns || 4 < ns) {
                    fail("components in scan");
                }
                if (0 != seg[1 + 2 * ns] || 63 != seg[2 + 2 * ns] || 0 != seg[3 + 2 * ns]) {
                    fail("spectral selection / successive approximation");
                }
                dec_scan_t sc;
                std::array<int, 4> td{}, ta{};
                for (auto s = 0; s < ns; ++s) {
                    auto ci = -1;
                    for (size_t c = 0; c < f.comps.size(); ++c) {
                        if (f.comps[c].id == seg[1 + 2 * s]) {
                            ci = int(c);
                        }
                    }
                    if (0 > ci) {
                        fail("scan component not in the frame");
                    }
                    sc.comps.push_back(ci);
                    td[s] = seg[2 + 2 * s] >> 4 & 3;
                    ta[s] = seg[2 + 2 * s] & 3;
                }
                dec_segment_t proto{};
                std::map<std::pair<int, int>, int> made;
                const auto table = [&](int tc, int th) {
                    const auto key = std::make_pair(tc, th);
                    const auto it = made.find(key);
                    if (made.end() != it) {
                        return it->second;
                    }
                    // the same table in another file or scan (standard tables): one copy
                    const auto t = device_table((0 == tc ? dc : ac)[th]);
                    const std::string bytes(reinterpret_cast<const char *>(&t), sizeof(t));
                    auto u = unique.find(bytes);
                    if (unique.end() == u) {
                        if (65535 <= plan.tables.size()) {
                            HJPG_ERROR("more than 65535 distinct Huffman tables in a batch");
                        }
                        plan.tables.push_back(t);
                        u = unique.emplace(bytes, int(plan.tables.size()) - 1).first;
                    }
                    made[key] = u->second;
                    return made[key];
                };
                if (1 == ns) {
                    const auto &c = f.comps[sc.comps[0]];
                    sc.mcus_x = (c.width + 7) / 8;
                    sc.mcus_y = (c.height + 7) / 8;
                    sc.nbl = 1;
                    proto.dc[0] = uint16_t(table(0, td[0]));
                    proto.ac[0] = uint16_t(table(1, ta[0]));
                    proto.comp[0] = uint8_t(sc.comps[0]);
                } else {
                    sc.mcus_x = f.comps[0].blocks_x / f.comps[0].h;
                    sc.mcus_y = f.comps[0].blocks_y / f.comps[0].v;
                    for (auto s = 0; s < ns; ++s) {
                        const auto &c = f.comps[sc.comps[s]];
                        for (auto b = 0; b < c.h * c.v; ++b) {
                            if (dec_segment_t::MAX_BLOCKS <= sc.nbl) {
                                fail("more than 10 blocks per MCU");
                            }
                            proto.dc[sc.nbl] = uint16_t(table(0, td[s]));
                            proto.ac[sc.nbl] = uint16_t(table(1, ta[s]));
                            proto.comp[sc.nbl] = uint8_t(sc.comps[s]);
                            ++sc.nbl;
                        }
                    }
                }
                proto.nbl = uint8_t(sc.nbl);
                sc.restart_interval = dri;
                sc.block_base = plan.blocks;
                const auto mcus = (long long)sc.mcus_x * sc.mcus_y;
                plan.blocks += (unsigned long long)mcus * sc.nbl;
                sc.first_segment = int(plan.segments.size());
                // entropy data: from here to the first marker that is neither stuffing nor RSTn
                auto j = i + 2 + len;
                auto seg_begin = j;
                long long m0 = 0;
                const auto per_seg = dri ? (long long)dri : mcus;
                const auto add_segment = [&](size_t b, size_t e) {
                    if (m0 >= mcus) {
                        fail("more restart segments than MCUs");
                    }
                    auto s = proto;
                    s.begin = f.offset + b;
                    s.stuffed_bytes = uint32_t(e - b);
                    s.block_base = sc.block_base + (unsigned long long)m0 * sc.nbl;
                    s.blocks = uint32_t(std::min(per_seg, mcus - m0) * sc.nbl);
                    s.sub_base = plan.subs;
                    s.subs = uint32_t(std::max<size_t>(1, (size_t(8) * s.stuffed_bytes + subseq_bits - 1) /
                                                              size_t(subseq_bits)));
                    plan.subs += s.subs;
                    plan.segments.push_back(s);
                    m0 += per_seg;
                };
                while (true) {
                    if (n <= j + 1) {
                        fail("scan runs past the end");
                    }
                    if (0xFF != d[j]) {
                        ++j;
                        continue;
                    }
                    const auto nx = d[j + 1];
                    if (0x00 == nx) {
                        j += 2;
                        continue;
                    }
                    if (0xD0 <= nx && 0xD7 >= nx) {
                        add_segment(seg_begin, j);
                        j += 2;
                        seg_begin = j;
                        continue;
                    }
                    if (0xFF == nx) { // fill bytes before a marker
                        ++j;
                        continue;
                    }
                    break;
                }
                add_segment(seg_begin, j);
                if (m0 < mcus) {
                    fail("fewer restart segments than MCUs need");
                }
                sc.segments = int(plan.segments.size()) - sc.first_segment;
                f.scans.push_back(sc);
                i = j;
                continue;
            }
            i += 2 + len;
        }
        if (f.scans.empty()) {
            fail("no scan");
        }
    }
    return plan;
}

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

// -------------------------------------------------------------------------------------------- pass 1
__global__ void __launch_bounds__(THREADS)
    pass1_kernel(const uint8_t *unstuffed, const dec_segment_t *segments, const dec_huffman_t *tables, int ntables,
                 const uint32_t *seg_bits, const uint32_t *sub_seg, uint32_t subs, uint32_t S, state_t *cps,
                 state_t *entry, state_t *exits)
{
    tables = stage_tables(tables, ntables);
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
                const uint32_t *seg_bits, const uint32_t *sub_seg, uint32_t subs, uint32_t S, state_t *cps,
                state_t *entry, const state_t *exit_in, state_t *exit_out, int *changed, const int *prev_changed)
{
    tables = stage_tables(tables, ntables);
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
                  const uint32_t *seg_bits, const uint32_t *sub_seg, uint32_t subs, const state_t *exits,
                  const first_t *first, int16_t *coef, int *status)
{
    tables = stage_tables(tables, ntables);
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
dec_entropy_t::device_t::device_t(const dec_plan_t &plan)
{
    segments_n = plan.segments.size();
    subs_n = plan.subs;
    CUDA_CHECK(cudaMalloc(&files, plan.data.size()));
    CUDA_CHECK(cudaMalloc(&unstuffed, plan.data.size()));
    CUDA_CHECK(cudaMemcpy(files, plan.data.data(), plan.data.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(unstuffed, 0, plan.data.size()));
    CUDA_CHECK(cudaMalloc(&segments, std::max<size_t>(1, segments_n) * sizeof(dec_segment_t)));
    CUDA_CHECK(cudaMemcpy(segments, plan.segments.data(), segments_n * sizeof(dec_segment_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&tables, std::max<size_t>(1, plan.tables.size()) * sizeof(dec_huffman_t)));
    CUDA_CHECK(cudaMemcpy(tables, plan.tables.data(), plan.tables.size() * sizeof(dec_huffman_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&seg_bits, std::max<size_t>(1, segments_n) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&status, std::max<size_t>(1, segments_n) * sizeof(int)));
    std::vector<uint32_t> ss(subs_n);
    for (size_t s = 0; s < segments_n; ++s) {
        std::fill_n(ss.begin() + plan.segments[s].sub_base, plan.segments[s].subs, uint32_t(s));
    }
    const auto n = std::max<size_t>(1, subs_n);
    CUDA_CHECK(cudaMalloc(&sub_seg, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(sub_seg, ss.data(), subs_n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&checkpoints, n * CP * sizeof(state_t)));
    CUDA_CHECK(cudaMalloc(&entry, n * sizeof(state_t)));
    CUDA_CHECK(cudaMalloc(&exit_a, n * sizeof(state_t)));
    CUDA_CHECK(cudaMalloc(&exit_b, n * sizeof(state_t)));
    CUDA_CHECK(cudaMalloc(&first, n * sizeof(first_t)));
    CUDA_CHECK(cudaMalloc(&changed, 2 * SYNC_GROUP * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&coef, std::max<unsigned long long>(1, plan.blocks) * 64 * sizeof(int16_t)));
}

dec_entropy_t::device_t::~device_t()
{
    for (void *p : {(void *)files, (void *)unstuffed, (void *)segments, (void *)tables, (void *)seg_bits,
                    (void *)status, (void *)sub_seg, checkpoints, entry, exit_a, exit_b, first, (void *)changed,
                    (void *)coef}) {
        cudaFree(p);
    }
}

dec_stats_t dec_entropy_t::run(const dec_plan_t &plan, device_t &dev, cudaStream_t stream)
{
    dec_stats_t st;
    const auto segs = unsigned(dev.segments_n);
    const auto subs = uint32_t(dev.subs_n);
    if (0 == segs) {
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
    unstuff_kernel<<<segs, SCAN_THREADS, 0, stream>>>(dev.files, dev.unstuffed, dev.segments, dev.seg_bits);
    CUDA_CHECK(cudaGetLastError());
    const auto grid = (subs + THREADS - 1) / THREADS;
    const auto nt = int(plan.tables.size());
    const auto tsmem = nt <= SMEM_TABLES ? nt * sizeof(dec_huffman_t) : size_t(0);
    pass1_kernel<<<grid, THREADS, tsmem, stream>>>(dev.unstuffed, dev.segments, dev.tables, nt, dev.seg_bits, dev.sub_seg,
                                               subs, S, cps, entry, ea);
    CUDA_CHECK(cudaGetLastError());
    mark("pass1");
    st.passes = 1;
    // sync passes in groups of SYNC_GROUP launches between host checks (one round trip per group): a pass after one that
    // changed nothing only copies the exits, so the buffers are right whichever pass converged
    for (uint32_t pass = 0; pass <= subs; pass += SYNC_GROUP) {
        CUDA_CHECK(cudaMemsetAsync(dev.changed, 0, 2 * SYNC_GROUP * sizeof(int), stream));
        for (auto g = 0; g < SYNC_GROUP; ++g) {
            sync_kernel<<<grid, THREADS, tsmem, stream>>>(dev.unstuffed, dev.segments, dev.tables, nt, dev.seg_bits, dev.sub_seg,
                                                      subs, S, cps, entry, ea, eb, dev.changed + 2 * g,
                                                      g ? dev.changed + 2 * (g - 1) : nullptr);
            CUDA_CHECK(cudaGetLastError());
            std::swap(ea, eb);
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
                                                subs, ea, first, dev.coef, dev.status);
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
