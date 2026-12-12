"""Warp entropy coding of a unit: step 3 of the encoder plan (README). Planning model, no CUDA.

DESIGN (step 3)
  input     the quantized coefficients of step 2 (enc_unit_t::run): per unit 192 rows of 64 int16 in tile order
            (Y of MCU j, block b = 2 by + bx: row 64 (j >> 4) + 32 by + 2 (j & 15) + bx; Cb: 128 + j; Cr: 160 + j),
            each row in zigzag order; units of an image row-major (= scan order of their MCUs)
  CTA       one warpgroup per unit, as step 2, so that the two stages can be fused later
  load      the unit's 24 KB of coefficients with one bulk TMA copy into shared memory
  warps     warp w codes MCUs 8 w .. 8 w + 7 of the unit (48 blocks, scan order Y00 Y01 Y10 Y11 Cb Cr), one block
            at a time, at a running bit offset in its own buffer. The four warp streams follow each other in the
            unit stream, so the warps need nothing from each other before coding, only their lengths after it.
  lanes     lane l owns zigzag positions 2 l, 2 l + 1 (one 4 B load per lane: the row's 128 B in one wavefront).
            nz = ballot of the nonzero ACs, bit 0 forced to 1 (the start of the first run).
            position k > 0, v != 0: run = k - 1 - (highest set bit of nz below k); emits run >> 4 ZRLs, then
              code((run & 15) << 4 | size(v)) and the size(v) extra bits
            position 0 (lane 0): the DC difference: code(size(diff)), size(diff) extra bits
            last = highest nonzero AC; if last < 63 the owner of position last appends EOB (lane 0 if last = 0)
            Each position gives at most 63 bits (one 64-bit register), a lane at most 126.
  pack      inclusive warp scan of the lanes' bit counts (5 shfl_up) plus the warp's running offset; each lane ORs
            its bits into the warp buffer (32-bit words, zeroed before; stream bit 0 = bit 31 of word 0) with
            atomicOr in shared memory: at most 5 words per lane, only the first and the last shared with a neighbour
  tables    Huffman codes in shared memory as u32 (length << 16) | code: AC 2 x 256, DC 2 x 16; ZRL and EOB codes
            in registers
  DC        every DC is the integer round_half_away(sum of the block's 64 values / (8 q0)), not the GEMM's column 0:
            exact, and the same in every CTA that computes it (the GEMM decides ties x.5 arbitrarily, and a
            neighbour that recomputed a DC differently would shift every later DC of the segment).
            predictor = DC of the previous block of the same component in scan order: inside the unit from the
            coefficients in shared memory; for the unit's first MCU from a halo: the 16 x 16 pixels of the
            previous MCU in scan order (the left unit's last MCU, or with no restarts the last MCU of the MCU row
            above, edge-expanded), loaded by TMA, colour converted and summed in this CTA, so no CTA waits on
            another (fusion-ready); 0 at the start of an image and of a restart segment
  output    per unit: its bit stream (unpadded, unstuffed) and its bit length; step 4 shifts, stuffs and joins

Checks: (0) the integer DC against the float64 transform (differences only at exact ties); (1) the unit streams joined equal the serial encoder (jpeg_enc_model.block_codes, one writer) bit for bit,
for every unit of two images at qualities 50..100, without restarts and with one restart segment per MCU row;
(2) adversarial blocks: every position nonzero at the largest size, long zero runs (3 ZRLs), lone DC; lane and
block worst cases against the bounds above; (3) wavefronts of the coefficient loads, AC table lookups and atomicOr
writes; (4) bits per warp and per unit (warp buffer and output slot sizes); (5) the shared memory budget.

Run:  python jpeg_enc_entropy.py [--quick]      writes jpeg_enc_entropy.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "app"))
from jpeg_model import ZIGZAG, synthetic_image  # noqa: E402
from dct_core import dct_matrix  # noqa: E402
from jpeg_enc_model import pillow_tables, canonical_codes, block_codes, size_cat, extra_bits  # noqa: E402
from jpeg_enc_dataflow import rgb_ycc_libjpeg, test_image, wavefronts, y_slot, UNIT_W  # noqa: E402

MCUS_PER_UNIT = UNIT_W // 16          # 32
WARPS = 4
MCUS_PER_WARP = MCUS_PER_UNIT // WARPS
K64 = np.kron(dct_matrix(8), dct_matrix(8))
Q_BYTES = 192 * 64 * 2


def tile_row(j, b):
    """Row of the unit's coefficient array: MCU j, block b (0..3 Y = 2 by + bx, 4 Cb, 5 Cr); step 2's tile order."""
    if b < 4:
        return 64 * (j >> 4) + 32 * (b >> 1) + 2 * (j & 15) + (b & 1)
    return 128 + j if b == 4 else 160 + j


# ------------------------------------------------------------------ the image as step 2 leaves it
def coefficients(rgb, quality):
    """Quantized blocks in scan order (rows of 64, zigzag), component per block, MCUs (rows, cols).
    libjpeg's integer colour, edge expansion and h2v2 as step 2; float64 transform, round half away from zero."""
    H, W = rgb.shape[:2]
    hp, wp = -(-H // 16) * 16, -(-W // 16) * 16
    pad = np.pad(rgb, ((0, hp - H), (0, wp - W), (0, 0)), mode="edge").astype(np.int64)
    Y, Cb, Cr = rgb_ycc_libjpeg(pad[..., 0], pad[..., 1], pad[..., 2])

    def down(P):
        s = P[0::2, 0::2] + P[0::2, 1::2] + P[1::2, 0::2] + P[1::2, 1::2]
        bias = np.where(np.arange(s.shape[1]) % 2 == 0, 1, 2)[None, :]
        return (s + bias) >> 2
    Cb, Cr = down(Cb), down(Cr)
    my, mx = hp // 16, wp // 16

    def blocks(P, n):              # (rows, cols, 64): the n x n blocks of plane P, row-major inside
        r, c = P.shape[0] // n, P.shape[1] // n
        return P.reshape(r, n, c, n).transpose(0, 2, 1, 3).reshape(r, c, n * n)
    YB, CbB, CrB = blocks(Y, 8), blocks(Cb, 8), blocks(Cr, 8)
    X = np.empty((my, mx, 6, 64), np.int64)
    X[:, :, 0], X[:, :, 1] = YB[0::2, 0::2], YB[0::2, 1::2]
    X[:, :, 2], X[:, :, 3] = YB[1::2, 0::2], YB[1::2, 1::2]
    X[:, :, 4], X[:, :, 5] = CbB, CrB
    X = X.reshape(-1, 64) - 128
    comp = np.tile([0, 0, 0, 0, 1, 2], my * mx)
    qt, ht = pillow_tables(quality)
    Q = np.empty(X.shape, np.int64)
    for c in (0, 1, 2):
        sel = comp == c
        Yc = X[sel].astype(np.float64) @ (K64.T / qt[0 if c == 0 else 1][None, :])
        Q[sel] = np.sign(Yc) * np.floor(np.abs(Yc) + 0.5)
    Qz = Q[:, ZIGZAG]
    q0 = np.where(comp == 0, qt[0][0], qt[1][0]).astype(np.int64)
    dci = int_dc(X.sum(axis=1), q0)
    diff = dci != Qz[:, 0]
    tie = (2 * np.abs(X.sum(axis=1))) % (16 * q0) == 8 * q0          # s / (8 q0) = x.5 exactly
    Qz[:, 0] = dci
    return Qz, comp, (my, mx), ht, {"dc_differs_from_float64": int(diff.sum()),
                                    "dc_differs_not_at_tie": int((diff & ~tie).sum()), "blocks": int(len(diff))}, qt


def int_dc(s, q0):
    """round_half_away(s / (8 q0)) in integers: s = sum of the 64 values (pixel - 128) of a block"""
    s, q0 = np.asarray(s, np.int64), np.asarray(q0, np.int64)
    return np.sign(s) * ((2 * np.abs(s) + 8 * q0) // (16 * q0))


def halo_pred(rgb, qt, mcu_y, mcu_x):
    """What a CTA computes from its halo: the DCs (Y11, Cb, Cr) of MCU (mcu_y, mcu_x) from 16 x 16 pixels, edge
    expansion by clamping, libjpeg's colour and h2v2; independent of the whole-image path above."""
    H, W = rgb.shape[:2]
    ys = np.minimum(16 * mcu_y + np.arange(16), H - 1)
    xs = np.minimum(16 * mcu_x + np.arange(16), W - 1)
    px = rgb[ys][:, xs].astype(np.int64)
    Y, Cb, Cr = rgb_ycc_libjpeg(px[..., 0], px[..., 1], px[..., 2])
    bias = np.array([1, 2] * 4)[None, :]
    out = [int(int_dc((Y[8:, 8:] - 128).sum(), qt[0][0]))]
    for P in (Cb, Cr):
        d = (P[0::2, 0::2] + P[0::2, 1::2] + P[1::2, 0::2] + P[1::2, 1::2] + bias) >> 2
        out.append(int(int_dc((d - 128).sum(), qt[1][0])))
    return out


def unit_array(Qs, my_mx, uy, ux):
    """Step 2's output for unit (uy, ux): 192 x 64 in tile order; rows of MCUs outside the image stay zero."""
    my, mx = my_mx
    U = np.zeros((192, 64), np.int64)
    valid = min(MCUS_PER_UNIT, mx - MCUS_PER_UNIT * ux)
    for j in range(valid):
        base = 6 * (uy * mx + MCUS_PER_UNIT * ux + j)
        for b in range(6):
            U[tile_row(j, b)] = Qs[base + b]
    return U, valid


# ------------------------------------------------------------------ the serial reference
def tables(ht):
    dc = [canonical_codes(*ht[(0, t)]) for t in (0, 1)]
    ac = [canonical_codes(*ht[(1, t)]) for t in (0, 1)]
    return dc, ac


def bitstr(code, L):
    return format(code & ((1 << L) - 1), f"0{L}b") if L else ""


def serial_bits(Qs, comp, my_mx, ht, restart_rows):
    """Bits of every segment (one segment, or one per MCU row): one writer, jpeg_enc_model.block_codes."""
    my, mx = my_mx
    dc, ac = tables(ht)
    segs, cur, pred = [], [], [0, 0, 0]
    for b in range(Qs.shape[0]):
        mcu = b // 6
        if b % 6 == 0 and mcu and restart_rows and mcu % mx == 0:
            segs.append("".join(cur))
            cur, pred = [], [0, 0, 0]
        c = comp[b]
        t = 0 if c == 0 else 1
        codes, pred[c] = block_codes(Qs[b], pred[c], dc[t], ac[t])
        cur.extend(bitstr(code, L) for code, L in codes)
    segs.append("".join(cur))
    return segs


# ------------------------------------------------------------------ the warp, lane by lane
def lane_bits(zz, pred, dc, ac):
    """One block: per lane the list of (code, length) of positions 2 l and 2 l + 1, and the AC symbols looked up
    per position (for the bank count). As the kernel: ballot, runs from the mask, EOB by the owner of last."""
    nz = 1
    for k in range(1, 64):
        if zz[k]:
            nz |= 1 << k
    acm = nz & ~1
    last = acm.bit_length() - 1 if acm else 0
    zrl, eob = ac[0xF0], ac[0x00]
    lanes, syms, piece_max = [], [[None] * 32, [None] * 32], 0
    for l in range(32):
        out = []
        for j in (0, 1):
            k = 2 * l + j
            piece = []
            if k == 0:
                diff = int(zz[0]) - pred
                s = size_cat(diff)
                piece.append(dc[s])
                if s:
                    piece.append((extra_bits(diff, s), s))
            elif zz[k]:
                prev = (nz & ((1 << k) - 1)).bit_length() - 1
                run = k - 1 - prev
                piece += [zrl] * (run >> 4)
                v = int(zz[k])
                s = size_cat(v)
                sym = ((run & 15) << 4) | s
                syms[j][l] = sym
                piece.append(ac[sym])
                piece.append((extra_bits(v, s), s))
            if k == last and last < 63:
                piece.append(eob)
            piece_max = max(piece_max, sum(L for _, L in piece))
            out += piece
        lanes.append(out)
    return lanes, syms, piece_max


class WarpBuffer:
    """32-bit words; stream bit i = bit 31 - (i & 31) of word i >> 5. atomicOr per lane, at most 5 words."""

    def __init__(self, words):
        self.w = np.zeros(words, np.uint64)
        self.bits = 0
        self.atomic_wavefronts = []
        self.base = 0                                  # byte address of the buffer in shared memory

    def block(self, lanes):
        counts = [sum(L for _, L in out) for out in lanes]
        incl = np.cumsum(counts)                       # the warp scan
        offs = self.bits + incl - np.array(counts)
        per_instr = [[] for _ in range(5)]
        for l, out in enumerate(lanes):
            if not counts[l]:
                continue
            v = 0
            for code, L in out:
                v = (v << L) | (code & ((1 << L) - 1))
            o, n = int(offs[l]), counts[l]
            first, lastw = o >> 5, (o + n - 1) >> 5
            assert lastw - first < 5
            span = (lastw - first + 1) * 32               # v placed at bit o - 32 first of the span, MSB first
            V = v << (span - (o - 32 * first) - n)
            for i in range(lastw - first + 1):
                word = (V >> (span - 32 * (i + 1))) & 0xFFFFFFFF
                assert int(self.w[first + i]) & word == 0, "two lanes wrote the same bit"
                self.w[first + i] |= np.uint64(word)
                per_instr[i].append(self.base + 4 * (first + i))
        for addrs in per_instr:                        # atomics: same word serializes, so count lanes per bank
            if addrs:
                banks = {}
                for a in addrs:
                    banks[(a >> 2) & 31] = banks.get((a >> 2) & 31, 0) + 1
                self.atomic_wavefronts.append(max(banks.values()))
        self.bits += int(incl[-1])
        return counts

    def bitstring(self):
        s = "".join(format(int(x), "032b") for x in self.w[:(self.bits + 31) >> 5])
        return s[:self.bits]


def code_unit(U, valid, pred_in, dc, ac, stats, buf_words):
    """Step 3 on one unit: four warps, their streams joined in order. pred_in: DC of the previous unit's last
    MCU (Y, Cb, Cr) or zeros. Returns the unit's bits and the predictor for the next unit."""
    streams = []
    for w in range(WARPS):
        wb = WarpBuffer(buf_words)
        for j in range(MCUS_PER_WARP * w, min(MCUS_PER_WARP * (w + 1), valid)):
            for b in range(6):
                row = tile_row(j, b)
                # the coefficient load: lane l reads word l of the row
                stats["load_wavefronts"].append(wavefronts([row * 128 + 4 * l for l in range(32)], 4)[0])
                if b < 4:
                    if b:
                        p = U[tile_row(j, b - 1), 0]
                    else:
                        p = U[tile_row(j - 1, 3), 0] if j else pred_in[0]
                    t = 0
                else:
                    p = U[tile_row(j - 1, b), 0] if j else pred_in[b - 3]
                    t = 1
                lanes, syms, pmax = lane_bits(U[row], int(p), dc[t], ac[t])
                stats["piece_max"] = max(stats["piece_max"], pmax)
                for jj in (0, 1):                          # AC table lookups, table t at 1024 t
                    addrs = [1024 * t + 4 * s for s in syms[jj] if s is not None]
                    if addrs:
                        stats["lookup_wavefronts"].append(wavefronts(addrs, 4)[0])
                counts = wb.block(lanes)
                stats["lane_max"] = max(stats["lane_max"], max(counts))
                stats["block_max"] = max(stats["block_max"], sum(counts))
        stats["atomic_wavefronts"] += wb.atomic_wavefronts
        stats["warp_bits"].append(wb.bits)
        streams.append(wb.bitstring())
    last = valid - 1
    pred_out = [int(U[tile_row(last, 3), 0]), int(U[tile_row(last, 4), 0]), int(U[tile_row(last, 5), 0])]
    return "".join(streams), pred_out


def worst_block_bits(dc, ac):
    """Upper bound of one block: largest DC + 63 x largest AC (every position nonzero: no ZRL, no EOB)."""
    return max(L + s for s, (_, L) in dc.items()) + 63 * max(L + (sym & 15) for sym, (_, L) in ac.items())


def run_image(name, rgb, quality, restart_rows, buf_words):
    Qs, comp, my_mx, ht, dcinfo, qt = coefficients(rgb, quality)
    my, mx = my_mx
    dc, ac = tables(ht)
    ref = serial_bits(Qs, comp, my_mx, ht, restart_rows)
    stats = {"load_wavefronts": [], "lookup_wavefronts": [], "atomic_wavefronts": [], "warp_bits": [],
             "piece_max": 0, "lane_max": 0, "block_max": 0}
    ux_n = -(-mx // MCUS_PER_UNIT)
    segs, cur, unit_bits, halo_ok = [], [], [], True
    for uy in range(my):
        if restart_rows and uy:
            segs.append("".join(cur))
            cur = []
        for ux in range(ux_n):
            U, valid = unit_array(Qs, my_mx, uy, ux)
            if ux:                                               # halo: the left unit's last MCU
                pred = halo_pred(rgb, qt, uy, MCUS_PER_UNIT * ux - 1)
            elif uy and not restart_rows:                        # the last MCU of the row above
                pred = halo_pred(rgb, qt, uy - 1, mx - 1)
            else:
                pred = [0, 0, 0]
            if ux or (uy and not restart_rows):                  # the halo equals the neighbour's own DCs
                m = (uy * mx + MCUS_PER_UNIT * ux - 1) if ux else (uy * mx - 1)
                halo_ok &= pred == [int(Qs[6 * m + 3, 0]), int(Qs[6 * m + 4, 0]), int(Qs[6 * m + 5, 0])]
            bits, _ = code_unit(U, valid, pred, dc, ac, stats, buf_words)
            unit_bits.append(len(bits))
            cur.append(bits)
    segs.append("".join(cur))
    equal = segs == ref
    ub = np.array(unit_bits)
    wbits = np.array(stats["warp_bits"])
    r = {"image": name, "width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "quality": quality,
         "restart_per_mcu_row": bool(restart_rows), "units": len(unit_bits), "blocks": int(Qs.shape[0]),
         "parallel_equals_serial": bool(equal), "halo_dc_equal": bool(halo_ok), **dcinfo,
         "bits_per_position_max": stats["piece_max"], "bits_per_lane_max": stats["lane_max"],
         "bits_per_block_max": stats["block_max"],
         "bytes_per_warp_max": int((wbits.max() + 7) // 8),
         "bytes_per_unit_mean": float(ub.mean() / 8), "bytes_per_unit_max": int((ub.max() + 7) // 8),
         "wavefronts": {k: {"instructions": len(stats[k]), "max": int(max(stats[k])),
                            "mean": float(np.mean(stats[k]))}
                        for k in ("load_wavefronts", "lookup_wavefronts", "atomic_wavefronts")}}
    return r


# ------------------------------------------------------------------ adversarial blocks
def adversarial(buf_words):
    """Blocks no photo gives: the worst cases of the bounds in DESIGN."""
    out = []
    for quality in (50, 100):
        _, ht = pillow_tables(quality)
        dc, ac = tables(ht)
        rng = np.random.default_rng(7)
        cases = {
            "all ACs size 10": np.concatenate([[1000], rng.choice([-1, 1], 63) * rng.integers(512, 1024, 63)]),
            "3 ZRLs then a size-10 AC at 63": np.array([0] * 63 + [-1023]),
            "15 zeros, size-10 AC, repeated": np.array([5] + ([0] * 15 + [700]) * 3 + [0] * 15),
            "lone DC (EOB from lane 0)": np.array([-2047] + [0] * 63),
            "random sparse": np.where(rng.random(64) < 0.2, rng.integers(-1023, 1024, 64), 0),
        }
        for t in (0, 1):
            for nm, zz in cases.items():
                zz = np.asarray(zz, np.int64)
                ref, _ = block_codes(zz, 0, dc[t], ac[t])
                lanes, _, pmax = lane_bits(zz, 0, dc[t], ac[t])
                wb = WarpBuffer(buf_words)
                counts = wb.block(lanes)
                ok = wb.bitstring() == "".join(bitstr(c, L) for c, L in ref)
                out.append({"quality": quality, "table": "luma" if t == 0 else "chroma", "case": nm,
                            "equal": bool(ok), "bits_per_position_max": pmax, "bits_per_lane_max": max(counts),
                            "bits": int(sum(counts)), "bound": worst_block_bits(dc[t], ac[t])})
    return out


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    _, ht = pillow_tables(100)
    dc, ac = tables(ht)
    worst = max(worst_block_bits(dc[t], ac[t]) for t in (0, 1))
    warp_words = -(-(6 * MCUS_PER_WARP * worst) // 32)
    print(f"bounds: block <= {worst} bits; warp buffer {6 * MCUS_PER_WARP} blocks = {warp_words} words "
          f"({4 * warp_words / 1024:.1f} KB), {WARPS} warps {WARPS * 4 * warp_words / 1024:.1f} KB")
    assert all(y_slot(16 * j + 8 * (b & 1), 8 * (b >> 1))[1] + 64 * y_slot(16 * j, 0)[0] == tile_row(j, b)
               for j in range(32) for b in range(4)), "tile_row differs from step 2's layout"

    print("\n(2) adversarial blocks")
    adv = adversarial(warp_words)
    for a in adv:
        print(f"    q{a['quality']:3d} {a['table']:6s} {a['case']:32s} equal {a['equal']}  position max "
              f"{a['bits_per_position_max']:2d}  lane max {a['bits_per_lane_max']:3d}  block {a['bits']:4d} "
              f"(bound {a['bound']})")

    print("\n(1, 3, 4) images: unit streams joined against the serial encoder")
    images = [("synthetic", synthetic_image()), ("noise 1000x700", test_image(1000, 700, 2))]
    if not quick:
        images.append(("noise 1920x1080", test_image(1920, 1080, 3)))
    runs = []
    for name, rgb in images:
        for quality in ((75,) if quick else (50, 75, 90, 100)):
            for rr in ((0, 1) if quality == 75 else (0,)):
                r = run_image(name, rgb, quality, rr, warp_words)
                runs.append(r)
                wf = r["wavefronts"]
                print(f"    {name:16s} q{quality:3d} restart/row {rr}: equal {r['parallel_equals_serial']}, halo "
                      f"{r['halo_dc_equal']}, int DC != float64 {r['dc_differs_from_float64']}/{r['blocks']} ({r['dc_differs_not_at_tie']} not ties), "
                      f"{r['units']} units, unit bytes mean {r['bytes_per_unit_mean']:.0f} max {r['bytes_per_unit_max']}"
                      f", warp bytes max {r['bytes_per_warp_max']}, lane bits max {r['bits_per_lane_max']}; wavefronts "
                      f"load {wf['load_wavefronts']['max']}, lookup mean {wf['lookup_wavefronts']['mean']:.2f} "
                      f"max {wf['lookup_wavefronts']['max']}, atomicOr mean {wf['atomic_wavefronts']['mean']:.2f} "
                      f"max {wf['atomic_wavefronts']['max']}")

    budget = {"coefficients (one unit)": Q_BYTES, "Huffman tables": 2 * 256 * 4 + 2 * 16 * 4,
              "warp buffers (worst case)": WARPS * 4 * warp_words, "barriers etc": 1024}
    budget["total"] = sum(budget.values())
    print("\n(5) shared memory:", ", ".join(f"{k} {v / 1024:.1f} KB" for k, v in budget.items()))
    ok = all(a["equal"] for a in adv) and all(r["parallel_equals_serial"] and r["halo_dc_equal"] and not r["dc_differs_not_at_tie"] for r in runs)
    print(f"\nall equal: {ok}   ({time.time() - t0:.0f} s)")
    result = {"design": {"warps": WARPS, "mcus_per_warp": MCUS_PER_WARP, "block_bound_bits": worst,
                         "warp_buffer_words": warp_words},
              "adversarial": adv, "images": runs, "smem_budget": budget, "all_equal": ok}
    if not quick:
        with open(os.path.join(HERE, "jpeg_enc_entropy.json"), "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
