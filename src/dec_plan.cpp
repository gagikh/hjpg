/**
 * @file dec_plan.cpp
 * @brief Decoder step D2, host side: the parser and plan of a batch (include/dec_entropy.hpp). Plain C++.
 *
 * Every file is parsed on its own (headers, tables, scans, restart segments), on up to `threads` host threads, one
 * file per task; the task also copies its file into the batch buffer at the plan's offset. A serial merge in file
 * order then gives every file its first block, subsequence and segment and maps its Huffman tables to the batch's
 * distinct tables, so the plan is the same whatever the number of threads.
 *
 * Entropy data: the segments end at the first marker that is neither stuffing (FF 00) nor RSTn, found by stepping
 * from one FF byte to the next with memchr (the same segments as a byte-by-byte scan). With gpu_segments a file's
 * only scan is not read at all: it becomes a region whose segments the GPU finds (dec_entropy.cu markers_kernel);
 * files with several scans are still stepped through here. Taking a lone scan without
 * restart markers to end at the file's last FF D9 would skip reading it, but it was no faster (the copy into the
 * staging buffer reads the bytes anyway) and is wrong for files with data after their EOI (Ultra HDR gain maps,
 * motion photos).
 */

#include <common.hpp>
#include <dec_entropy.hpp>
#include <jpeg_tables.hpp>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

namespace HJPG {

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

/// What one file contributes to the plan, before the merge: blocks, subsequences, segments and table indices are
/// the file's own (segments' begin is already the batch offset)
struct part_t
{
    std::vector<dec_segment_t> segments;
    std::vector<dec_huffman_t> tables; ///< the file's distinct tables, in order of first use
    std::vector<dec_region_t> regions; ///< gpu_segments: the file's only scan (first_segment: the file's own)
    unsigned long long blocks = 0;
    uint32_t subs = 0;
    std::exception_ptr error;
};

std::string table_key(const dec_huffman_t &t)
{
    return std::string(reinterpret_cast<const char *>(&t), sizeof(t));
}

/// Parses file @p fi (its bytes at @p d, @p n bytes; f.offset set) into f and part
void parse_file(size_t fi, const uint8_t *d, size_t n, int subseq_bits, bool gpu_segments, dec_file_t &f, part_t &part)
{
    const auto fail = [&](const std::string &why) { HJPG_ERROR("file " + std::to_string(fi) + ": " + why); };
    if (2 > n || 0xFF != d[0] || 0xD8 != d[1]) {
        fail("no SOI");
    }
    std::array<table_src_t, 4> dc, ac;
    std::map<std::string, int> unique; // table bytes -> index into part.tables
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
                // the same table in another scan of the file: one copy (across files: the merge)
                const auto t = device_table((0 == tc ? dc : ac)[th]);
                const auto bytes = table_key(t);
                auto u = unique.find(bytes);
                if (unique.end() == u) {
                    part.tables.push_back(t);
                    u = unique.emplace(bytes, int(part.tables.size()) - 1).first;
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
            sc.block_base = part.blocks; // the file's own (the merge adds the file's base)
            const auto mcus = (long long)sc.mcus_x * sc.mcus_y;
            part.blocks += (unsigned long long)mcus * sc.nbl;
            sc.first_segment = int(part.segments.size());
            // entropy data: from here to the first marker that is neither stuffing nor RSTn
            auto j = i + 2 + len;
            auto seg_begin = j;
            long long m0 = 0;
            const auto per_seg = dri ? (long long)dri : mcus;
            if (gpu_segments && f.scans.empty() && size_t(ns) == f.comps.size()) {
                // the file's only scan (every component; baseline allows no other): its bytes are not read here.
                // The segments' blocks follow from the restart interval; their bounds, stuffed lengths and
                // subsequences come from the GPU (markers_kernel, count_subs_kernel). Subsequences: an upper bound
                // (each segment adds at most one to the bytes' count)
                const auto k = uint32_t((mcus + per_seg - 1) / per_seg);
                part.regions.push_back({f.offset + j, f.offset + n, uint32_t(part.segments.size()), k});
                for (uint32_t m = 0; m < k; ++m) {
                    auto s = proto;
                    s.begin = f.offset + j;
                    s.stuffed_bytes = 0;
                    s.block_base = sc.block_base + (unsigned long long)m * per_seg * sc.nbl;
                    s.blocks = uint32_t(std::min(per_seg, mcus - (long long)m * per_seg) * sc.nbl);
                    s.sub_base = 0;
                    s.subs = 0;
                    part.segments.push_back(s);
                }
                part.subs += uint32_t((size_t(8) * (n - j) + subseq_bits - 1) / size_t(subseq_bits)) + k;
                sc.segments = int(k);
                f.scans.push_back(sc);
                break; // nothing after the scan is needed
            }
            const auto add_segment = [&](size_t b, size_t e) {
                if (m0 >= mcus) {
                    fail("more restart segments than MCUs");
                }
                auto s = proto;
                s.begin = f.offset + b;
                s.stuffed_bytes = uint32_t(e - b);
                s.block_base = sc.block_base + (unsigned long long)m0 * sc.nbl;
                s.blocks = uint32_t(std::min(per_seg, mcus - m0) * sc.nbl);
                s.sub_base = part.subs;
                s.subs = uint32_t(std::max<size_t>(1, (size_t(8) * s.stuffed_bytes + subseq_bits - 1) /
                                                          size_t(subseq_bits)));
                part.subs += s.subs;
                part.segments.push_back(s);
                m0 += per_seg;
            };
            while (true) {
                if (n <= j + 1) {
                    fail("scan runs past the end");
                }
                // the next FF at j .. n - 2 (an FF at n - 1 has no marker byte after it)
                const auto *q = static_cast<const uint8_t *>(std::memchr(d + j, 0xFF, n - 1 - j));
                if (nullptr == q) {
                    fail("scan runs past the end");
                }
                j = size_t(q - d);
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
            sc.segments = int(part.segments.size()) - sc.first_segment;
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

int default_threads()
{
#if defined(__linux__)
    cpu_set_t set;
    if (0 == sched_getaffinity(0, sizeof(set), &set)) { // the CPUs Slurm (or taskset) gave this process
        return std::max(1, CPU_COUNT(&set));
    }
#endif
    return std::max(1, int(std::thread::hardware_concurrency()));
}

} // namespace

size_t dec_plan_t::buffer_bytes(const size_t *lengths, size_t n)
{
    auto off = size_t(0);
    for (size_t i = 0; i < n; ++i) {
        off = ((off + 15) & ~size_t(15)) + lengths[i];
    }
    return ((off + 15) & ~size_t(15)) + 16;
}

int dec_plan_t::host_threads()
{
    static const auto n = default_threads();
    return n;
}

dec_plan_t dec_plan_t::parse(const uint8_t *const *files, const size_t *lengths, size_t n, int subseq_bits,
                             uint8_t *dst, int threads, bool gpu_segments)
{
    auto bytes = size_t(0);
    for (size_t i = 0; i < n; ++i) {
        bytes += lengths[i];
    }
    if (0 == subseq_bits) { // automatic (jobs 442539, 442657..9): short subsequences for little data (latency), long
                            // ones for a lot (fewer sync passes over many subsequences)
        subseq_bits = bytes < (size_t(1) << 20) ? 1024 : bytes < (size_t(32) << 20) ? 2048 : 8192;
    }
    if (256 > subseq_bits || 0 != subseq_bits % (8 * dec_entropy_t::CHECKPOINTS)) {
        HJPG_ERROR("subsequence bits: a multiple of " + std::to_string(8 * dec_entropy_t::CHECKPOINTS) + ", >= 256");
    }
    dec_plan_t plan;
    plan.subseq_bits = subseq_bits;
    plan.files.resize(n);
    auto off = size_t(0);
    for (size_t i = 0; i < n; ++i) {
        off = (off + 15) & ~size_t(15);
        plan.files[i].offset = off;
        plan.files[i].bytes = lengths[i];
        off += lengths[i];
    }
    plan.data_bytes = ((off + 15) & ~size_t(15)) + 16;

    std::vector<part_t> parts(n);
    const auto task = [&](size_t i) {
        auto &f = plan.files[i];
        if (dst) {
            std::memcpy(dst + f.offset, files[i], lengths[i]);
            const auto end = i + 1 < n ? plan.files[i + 1].offset : plan.data_bytes; // zeros up to the next file
            std::memset(dst + f.offset + lengths[i], 0, end - f.offset - lengths[i]);
        }
        try {
            parse_file(i, files[i], lengths[i], subseq_bits, gpu_segments, f, parts[i]);
        } catch (...) {
            parts[i].error = std::current_exception();
        }
    };
    if (0 >= threads) {
        threads = host_threads();
    }
    // threads only where they pay: a thread start costs some 10 us
    const auto workers = size_t(std::min<size_t>(size_t(threads), bytes < (size_t(256) << 10) ? 1 : n));
    if (1 >= workers) {
        for (size_t i = 0; i < n; ++i) {
            task(i);
        }
    } else {
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        pool.reserve(workers - 1);
        const auto work = [&] {
            for (auto i = next++; i < n; i = next++) {
                task(i);
            }
        };
        for (size_t w = 1; w < workers; ++w) {
            pool.emplace_back(work);
        }
        work();
        for (auto &t : pool) {
            t.join();
        }
    }
    if (0 == n && dst) {
        std::memset(dst, 0, plan.data_bytes);
    }

    // merge in file order: the same plan as a serial parse
    std::map<std::string, int> unique; // table bytes -> index into plan.tables
    for (size_t i = 0; i < n; ++i) {
        auto &p = parts[i];
        if (p.error) {
            std::rethrow_exception(p.error); // the first failing file, as a serial parse
        }
        std::vector<uint16_t> map(p.tables.size());
        for (size_t t = 0; t < p.tables.size(); ++t) {
            const auto key = table_key(p.tables[t]);
            auto u = unique.find(key);
            if (unique.end() == u) {
                if (65535 <= plan.tables.size()) {
                    HJPG_ERROR("more than 65535 distinct Huffman tables in a batch");
                }
                plan.tables.push_back(p.tables[t]);
                u = unique.emplace(key, int(plan.tables.size()) - 1).first;
            }
            map[t] = uint16_t(u->second);
        }
        const auto seg0 = int(plan.segments.size());
        for (auto r : p.regions) {
            r.first_segment += uint32_t(seg0);
            plan.regions.push_back(r);
        }
        for (auto &sc : plan.files[i].scans) {
            sc.block_base += plan.blocks;
            sc.first_segment += seg0;
        }
        for (auto s : p.segments) {
            s.block_base += plan.blocks;
            s.sub_base += plan.subs;
            for (auto b = 0; b < s.nbl; ++b) {
                s.dc[b] = map[s.dc[b]];
                s.ac[b] = map[s.ac[b]];
            }
            plan.segments.push_back(s);
        }
        plan.blocks += p.blocks;
        plan.subs += p.subs;
    }
    return plan;
}

dec_plan_t dec_plan_t::build(const std::vector<std::vector<uint8_t>> &inputs, int subseq_bits)
{
    std::vector<const uint8_t *> files(inputs.size());
    std::vector<size_t> lengths(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        files[i] = inputs[i].data();
        lengths[i] = inputs[i].size();
    }
    std::vector<uint8_t> data(buffer_bytes(lengths.data(), lengths.size()));
    auto plan = parse(files.data(), lengths.data(), inputs.size(), subseq_bits, data.data());
    plan.data = std::move(data);
    return plan;
}

} // namespace HJPG
