"""Assembly of the JFIF files from the unit streams: step 4 of the encoder plan (README). Planning model, no CUDA.

DESIGN (step 4)
  input     step 3's output (enc_entropy_t::run): per unit a slot of SLOT_WORDS 32-bit words (stream bit i = bit
            31 - (i & 31) of word i >> 5, the last word zero after the end, the words after it unwritten) and its bit
            length n; units of an image row-major. A segment is the whole image, or with restarts one MCU row
            (= one row of units; restart interval = MCUs per row).
  output    per image a JFIF file at out + image capacity: header (SOI, APP0, DQT, SOF0, DHT, [DRI], SOS, the same
            bytes for every image of the batch, built on the host), the segments with 1-bit padding, byte stuffing
            and RST0..7 between them, EOI; its size in sizes[image].
  kernels   four launches (step 5 fuses them with a decoupled look-back):
    scan_bits   one CTA per image: exclusive scan of the unit bit lengths over the image; a unit's bit offset in its
                segment = P[u] - P[first unit of its segment] (no segmented scan needed)
    count       one CTA per unit: its raw bytes and their 0xFF count
    scan_bytes  one CTA per image: exclusive scan of raw + ff bytes; unit u's file offset = header + scan + 2 x
                (segments before it) (the RST markers); file size; overflow flag; copies the header
    write       one CTA per unit: the stuffed bytes staged in shared memory, then copied to the file with 16 B stores
                for the aligned middle and byte stores at both ends; the last unit of a segment appends RSTn or EOI
  bytes     unit u owns the segment bytes b with o <= 8 b < o + n (o: its bit offset), the last unit of a segment
            also the byte holding its last bits. A byte's bits past the unit's end come from the next unit's first
            bits (a unit has >= 24 bits, so never from a third one) or are padding 1s at the segment's end. Thread t
            builds raw word k = t, t + 128, ...: bits 8 B0 - o + 32 k of the unit, ORed with the same of the next
            unit at - n (zeros outside a stream), padded with 1s after the segment's end.
  stuffing  per thread the 0xFF count of its words, a block exclusive scan: byte j of the unit goes to j + (0xFF
            bytes before it); 0xFF is followed by 0x00
  overflow  a unit cannot overflow its slot: the slot is the worst case of the standard tables (step 3's bound;
            the count kernel checks n <= 32 SLOT_WORDS and sets the status of the image). A file larger than the
            capacity is not written: scan_bytes stores its size and status 1, the write kernel skips the image; the
            caller can enlarge the buffer and rerun assembly alone (the unit streams are still there). max_bytes()
            gives a capacity that can never overflow (worst case of every unit, stuffed).

Checks: (1) files byte-identical to the serial encoder (jpeg_enc_model: one BitWriter per segment, flush with 1s,
stuff, RSTn, jfif) for every image, quality, with and without restarts, and they open in Pillow (PSNR against the
source image); (2) a too small capacity gives status 1, the true size and no bytes written; (3) shared memory
wavefronts of the staging writes and reads; (4) global stores: 32 B sectors written whole vs partly.

Run:  python jpeg_enc_assembly.py [--quick]      writes jpeg_enc_assembly.json, files to py/out/
"""
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "app"))
from jpeg_model import synthetic_image, psnr  # noqa: E402
from jpeg_enc_model import BitWriter, stuff, jfif  # noqa: E402
from jpeg_enc_dataflow import test_image  # noqa: E402
from jpeg_enc_entropy import (coefficients, tables, serial_bits, unit_array, halo_pred, code_unit,  # noqa: E402
                              MCUS_PER_UNIT)

WARP_WORDS = 2490
SLOT_WORDS = 4 * WARP_WORDS
THREADS = 128


# ------------------------------------------------------------------ step 3's output, as the GPU leaves it
def unit_slots(rgb, quality, restart_rows):
    """Per unit (row-major): the slot words (garbage after the last written word) and the bit length."""
    Qs, comp, my_mx, ht, _, qt = coefficients(rgb, quality)
    my, mx = my_mx
    dc, ac = tables(ht)
    stats = {"load_wavefronts": [], "lookup_wavefronts": [], "atomic_wavefronts": [], "warp_bits": [],
             "piece_max": 0, "lane_max": 0, "block_max": 0}
    ux_n = -(-mx // MCUS_PER_UNIT)
    rng = np.random.default_rng(5)
    slots, lens = [], []
    for uy in range(my):
        for ux in range(ux_n):
            U, valid = unit_array(Qs, my_mx, uy, ux)
            if ux:
                pred = halo_pred(rgb, qt, uy, MCUS_PER_UNIT * ux - 1)
            elif uy and not restart_rows:
                pred = halo_pred(rgb, qt, uy - 1, mx - 1)
            else:
                pred = [0, 0, 0]
            bits, _ = code_unit(U, valid, pred, dc, ac, stats, WARP_WORDS)
            n = len(bits)
            words = rng.integers(0, 1 << 32, SLOT_WORDS, dtype=np.uint64)   # unwritten: garbage
            padded = bits + "0" * (-n % 32)
            for i in range(len(padded) // 32):
                words[i] = int(padded[32 * i:32 * i + 32], 2)
            slots.append(words)
            lens.append(n)
    ref_segs = serial_bits(Qs, comp, my_mx, ht, restart_rows)
    return slots, np.array(lens, np.int64), (my, mx, ux_n), qt, ht, ref_segs


def read_bits32(words, n, pos):
    """Bits pos .. pos + 31 of a stream of n bits (zeros before 0 and from n on), as the kernel: only words
    0 .. ceil(n / 32) - 1 are read, the last one is zero after n."""
    nw = (n + 31) >> 5
    if pos <= -32 or pos >= 32 * nw:
        return 0
    if pos < 0:
        return int(words[0]) >> (-pos)
    idx, sh = pos >> 5, pos & 31
    w0 = int(words[idx])
    w1 = int(words[idx + 1]) if sh and idx + 1 < nw else 0
    return ((w0 << sh) | (w1 >> (32 - sh))) & 0xFFFFFFFF if sh else w0


# ------------------------------------------------------------------ the kernels
def scan_bits(lens, ux_n, restart_rows):
    P = np.concatenate([[0], np.cumsum(lens)])
    first = (np.arange(len(lens)) // ux_n) * ux_n if restart_rows else np.zeros(len(lens), np.int64)
    off = P[:-1] - P[first]
    last = np.zeros(len(lens), bool)
    if restart_rows:
        last[ux_n - 1::ux_n] = True
    else:
        last[-1] = True
    return off, last


def raw_words(slots, lens, off, last, u):
    """The raw (unstuffed) bytes unit u owns, built word by word as thread t builds word t, t + 128, ..."""
    o, n = int(off[u]), int(lens[u])
    b0 = (o + 7) >> 3                                            # owned: o <= 8 b < o + n
    end = (o + n + 7) >> 3
    count = max(0, end - b0)
    words = []
    for k in range((count + 3) >> 2):
        pos = 8 * b0 - o + 32 * k
        w = read_bits32(slots[u], n, pos)
        if last[u]:
            tail = pos + 32 - n                                  # bits of this word past the segment's end
            if tail > 0:
                w |= (1 << min(32, tail)) - 1
        else:
            w |= read_bits32(slots[u + 1], int(lens[u + 1]), pos - n)
        words.append(w)
    raw = bytearray()
    for w in words:
        raw += int(w).to_bytes(4, "big")
    return bytes(raw[:count])


def count_kernel(slots, lens, off, last):
    raws = [raw_words(slots, lens, off, last, u) for u in range(len(lens))]
    ff = np.array([r.count(0xFF) for r in raws], np.int64)
    return raws, ff


def scan_bytes(raws, ff, ux_n, restart_rows, header_len, capacity):
    nb = np.array([len(r) for r in raws], np.int64) + ff
    excl = np.concatenate([[0], np.cumsum(nb)[:-1]])
    seg = (np.arange(len(raws)) // ux_n) if restart_rows else np.zeros(len(raws), np.int64)
    file_off = header_len + excl + 2 * seg
    size = header_len + int(nb.sum()) + 2 * int(seg.max()) + 2
    return file_off, size, int(size > capacity)


def write_kernel(raws, file_off, last, seg_count, ux_n, restart_rows, header, size, status, capacity, stats):
    out = bytearray(np.random.default_rng(9).integers(0, 256, capacity, dtype=np.uint8).tobytes())  # garbage
    if status:
        return out
    out[:len(header)] = header
    for u, raw in enumerate(raws):
        # thread t: raw bytes 4 t .. 4 t + 3 (word t; 128 threads cover 512 B per round), local 0xFF count, block scan
        nwords = (len(raw) + 3) >> 2
        counts = [raw[4 * k:4 * k + 4].count(0xFF) for k in range(nwords)]
        excl = np.concatenate([[0], np.cumsum(counts)[:-1]]) if nwords else []
        staged = bytearray(len(raw) + sum(counts))
        for rnd in range(0, nwords, THREADS):                      # staging stores, per warp and byte j of the word
            for wbase in range(rnd, min(rnd + THREADS, nwords), 32):
                for j in range(4):
                    words_touched = {}
                    for k in range(wbase, min(wbase + 32, nwords)):
                        if 4 * k + j >= len(raw):
                            continue
                        p = 4 * k + j + int(excl[k]) + raw[4 * k:4 * k + j].count(0xFF)
                        staged[p] = raw[4 * k + j]
                        words_touched.setdefault((p >> 2) & 31, set()).add(p >> 2)
                        if raw[4 * k + j] == 0xFF:
                            staged[p + 1] = 0x00
                            words_touched.setdefault(((p + 1) >> 2) & 31, set()).add((p + 1) >> 2)
                    if words_touched:
                        stats["staging_wavefronts"].append(max(len(s) for s in words_touched.values()))
        f = int(file_off[u])
        if f + len(staged) > capacity:
            raise AssertionError("write past the capacity")
        out[f:f + len(staged)] = staged
        # global stores: byte stores up to the first 16 B boundary, 16 B stores, byte stores after the last one
        a0, a1 = f, f + len(staged)
        m0, m1 = min(a1, (a0 + 15) & ~15), max(a0, a1 & ~15)
        if m1 < m0:
            m0 = m1 = a1
        for s in range(a0 >> 5, (a1 + 31) >> 5):                   # 32 B sectors of this unit's range
            lo, hi = max(a0, 32 * s), min(a1, 32 * s + 32)
            stats["sectors_full" if hi - lo == 32 else "sectors_partial"] += 1
        stats["bytes_vector"] += m1 - m0
        stats["bytes_scalar"] += (m0 - a0) + (a1 - m1)
        e = f + len(staged)
        if last[u]:
            seg = u // ux_n if restart_rows else 0
            out[e:e + 2] = bytes([0xFF, 0xD9]) if seg == seg_count - 1 else bytes([0xFF, 0xD0 + (seg & 7)])
    return out


def assemble(slots, lens, geo, restart_rows, header, capacity, stats):
    my, mx, ux_n = geo
    off, last = scan_bits(lens, ux_n, restart_rows)
    assert lens.max() <= 32 * SLOT_WORDS
    raws, ff = count_kernel(slots, lens, off, last)
    file_off, size, status = scan_bytes(raws, ff, ux_n, restart_rows, len(header), capacity)
    segs = my if restart_rows else 1
    out = write_kernel(raws, file_off, last, segs, ux_n, restart_rows, header, size, status, capacity, stats)
    return bytes(out[:size]) if not status else None, size, status


def reference_file(ref_segs, h, w, qt, ht, restart):
    entropy = bytearray()
    for s, bits in enumerate(ref_segs):
        bw = BitWriter()
        for i in range(0, len(bits), 32):
            chunk = bits[i:i + 32]
            bw.put(int(chunk, 2), len(chunk))
        entropy += stuff(bw.flush())
        if s < len(ref_segs) - 1:
            entropy += bytes([0xFF, 0xD0 + (s % 8)])
    return jfif(bytes(entropy), h, w, qt, ht, restart)


def max_bytes(h, w, header_len, restart_rows):
    """A capacity that never overflows: every unit at its slot's worst case, every byte stuffed."""
    my, mx = -(-h // 16), -(-w // 16)
    units = my * -(-mx // MCUS_PER_UNIT)
    worst_bits = 6 * min(mx, MCUS_PER_UNIT) * 1660
    return header_len + 2 * units * ((worst_bits + 7) // 8 + 1) + 2 * my + 2


def run(name, rgb, quality, restart_rows, outdir):
    t0 = time.time()
    slots, lens, geo, qt, ht, ref_segs = unit_slots(rgb, quality, restart_rows)
    my, mx, ux_n = geo
    H, W = rgb.shape[:2]
    restart = mx if restart_rows else 0
    ref = reference_file(ref_segs, H, W, qt, ht, restart)
    header = jfif(b"", H, W, qt, ht, restart)[:-2]                       # SOI .. SOS (without EOI)
    stats = {"staging_wavefronts": [], "sectors_full": 0, "sectors_partial": 0, "bytes_vector": 0, "bytes_scalar": 0}
    cap = max_bytes(H, W, len(header), restart_rows)
    got, size, status = assemble(slots, lens, geo, restart_rows, header, cap, stats)
    equal = got == ref
    small, size2, status2 = assemble(slots, lens, geo, restart_rows, header, size - 1, {**stats, "staging_wavefronts": []})
    img = np.asarray(Image.open(io.BytesIO(got)).convert("RGB"))
    p = psnr(rgb.astype(np.float64), img.astype(np.float64))
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality, subsampling=2)
    pil = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    p_pil = psnr(rgb.astype(np.float64), pil.astype(np.float64))
    fn = os.path.join(outdir, f"asm_{name.split()[0]}_{W}x{H}_q{quality}_r{int(restart_rows)}.jpg")
    with open(fn, "wb") as f:
        f.write(got)
    wf = stats["staging_wavefronts"]
    r = {"image": name, "width": W, "height": H, "quality": quality, "restart_per_mcu_row": bool(restart_rows),
         "units": len(lens), "bytes": size, "byte_identical": bool(equal), "pillow_psnr": round(p, 3),
         "pillow_own_psnr": round(p_pil, 3), "pillow_own_bytes": len(buf.getvalue()),
         "capacity_minus_1": {"status": status2, "size": size2, "written": small is not None},
         "staging_wavefronts": {"instructions": len(wf), "max": int(max(wf)), "mean": float(np.mean(wf))},
         "sectors_full": stats["sectors_full"], "sectors_partial": stats["sectors_partial"],
         "bytes_vector_stores": stats["bytes_vector"], "bytes_byte_stores": stats["bytes_scalar"],
         "seconds": round(time.time() - t0, 1)}
    return r


def main():
    quick = "--quick" in sys.argv
    outdir = os.path.join(HERE, "out")
    os.makedirs(outdir, exist_ok=True)
    images = [("synthetic", synthetic_image()), ("noise 1000x700", test_image(1000, 700, 2))]
    runs = []
    for name, rgb in images:
        for quality in ((75,) if quick else (50, 75, 95, 100)):
            for rr in (0, 1):
                r = run(name, rgb, quality, rr, outdir)
                runs.append(r)
                print(f"  {name:16s} q{quality:3d} restart/row {rr}: identical {r['byte_identical']}, "
                      f"{r['bytes']} B (Pillow {r['pillow_own_bytes']}), PSNR {r['pillow_psnr']} (Pillow "
                      f"{r['pillow_own_psnr']}); capacity - 1: status {r['capacity_minus_1']['status']} size "
                      f"{r['capacity_minus_1']['size']}; staging wavefronts max {r['staging_wavefronts']['max']} "
                      f"mean {r['staging_wavefronts']['mean']:.2f}; sectors full {r['sectors_full']} partial "
                      f"{r['sectors_partial']}; bytes 16 B stores {r['bytes_vector_stores']} byte stores "
                      f"{r['bytes_byte_stores']}  ({r['seconds']} s)")
    ok = all(r["byte_identical"] and r["capacity_minus_1"]["status"] == 1 and not r["capacity_minus_1"]["written"]
             and r["capacity_minus_1"]["size"] == r["bytes"] for r in runs)
    print(f"\nall identical, overflow handled: {ok}")
    if not quick:
        with open(os.path.join(HERE, "jpeg_enc_assembly.json"), "w") as f:
            json.dump({"design": {"threads": THREADS, "slot_words": SLOT_WORDS}, "runs": runs, "all_ok": ok}, f,
                      indent=1)


if __name__ == "__main__":
    main()
