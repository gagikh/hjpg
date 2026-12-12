"""Decoder step D0: a serial baseline JPEG decoder, the reference for every later decoder step.

Scope (Gagik, 11 December: "any baseline JPEG"): SOF0/SOF1 8-bit Huffman, any table set (DHT/DQT anywhere before
the scan that uses them), 1 or 3 components, any sampling factors (4:4:4, 4:2:2, 4:2:0, 4:4:0, gray), restart
markers or none, interleaved or non-interleaved scans (one scan per component, as GPUJPEG writes). Progressive and
arithmetic coding are refused.

Stages, each as the GPU decoder will have them:
  parse()          host: markers, tables, geometry, the scans' byte ranges
  segments()       split a scan at RSTn, remove the stuffing (0xFF 0x00 -> 0xFF): bit streams
  decode_symbols() Huffman: one record per symbol (bit position, state (block in MCU, zigzag index), symbol, value);
                   the state machine py/jpeg_dec_entropy.py runs from arbitrary bit positions
  coefficients()   records -> blocks: DC = prefix sum of the differences per component and segment
  pixels()         dequantization, float IDCT, libjpeg's fancy upsampling (h2v1, h2v2; replication otherwise),
                   libjpeg's integer YCbCr -> RGB

Checks (main):
  1. round trip: the coefficients encoded again with the file's own tables give the file's scan bytes exactly
     (padding, stuffing, RSTn included): proves every coefficient and DC exact for any file, no other decoder needed
  2. pixels against Pillow (libjpeg-turbo, ISLOW IDCT): max difference and PSNR (float vs integer IDCT: not
     bit-exact, decoders are not expected to be)
  3. a non-interleaved rewrite (one scan per component) of a Pillow file: Pillow decodes it to the same pixels as
     the original, and this decoder gives the same coefficients from both
Files: Pillow's 4:4:4 / 4:2:2 / 4:2:0 / gray at q50/75/95, standard and optimized (per-image) Huffman tables, with
and without restart markers; our CUDA encoder's files (data/h100/assembly_out/, job 442133).

Run:  python jpeg_dec_model.py [--quick]      writes jpeg_dec_model.json
"""
import glob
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
from jpeg_model import ZIGZAG, synthetic_image  # noqa: E402
from dct_core import dct_matrix  # noqa: E402
from jpeg_enc_model import canonical_codes, block_codes, BitWriter, stuff  # noqa: E402
from jpeg_enc_dataflow import test_image  # noqa: E402

K64 = np.kron(dct_matrix(8), dct_matrix(8))       # y = x K64^T (forward, rows of 64); x = y K64 (inverse)


class Unsupported(Exception):
    pass


# ------------------------------------------------------------------ parse (host)
def parse(d):
    """JFIF/JPEG bytes -> header dict and its scans (tables as they stand at each scan)."""
    if d[:2] != b"\xFF\xD8":
        raise Unsupported("no SOI")
    i, qt, ht, dri, frame, scans = 2, {}, {}, 0, None, []
    while i < len(d):
        if d[i] != 0xFF:
            raise Unsupported(f"marker expected at {i}")
        m = d[i + 1]
        if m == 0xFF:                                        # fill byte
            i += 1
            continue
        if m == 0xD9:
            break
        ln = (d[i + 2] << 8) | d[i + 3]
        seg = d[i + 4:i + 2 + ln]
        if m in (0xC0, 0xC1):
            if seg[0] != 8:
                raise Unsupported("12-bit")
            h, w, nc = (seg[1] << 8) | seg[2], (seg[3] << 8) | seg[4], seg[5]
            comps = [dict(id=seg[6 + 3 * c], h=seg[7 + 3 * c] >> 4, v=seg[7 + 3 * c] & 15, tq=seg[8 + 3 * c])
                     for c in range(nc)]
            frame = dict(height=h, width=w, comps=comps)
        elif m in (0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            raise Unsupported(f"SOF{m - 0xC0} (only baseline / extended Huffman)")
        elif m == 0xDB:
            p = 0
            while p < len(seg):
                pq, tq = seg[p] >> 4, seg[p] & 15
                n = 128 if pq else 64
                raw = np.frombuffer(seg[p + 1:p + 1 + n], ">u2" if pq else np.uint8).astype(np.int64)
                t = np.empty(64, np.int64)
                t[ZIGZAG] = raw                              # stored in zigzag order; t: natural (row-major)
                qt[tq] = t
                p += 1 + n
        elif m == 0xC4:
            p = 0
            while p < len(seg):
                tc, th = seg[p] >> 4, seg[p] & 15
                bits = list(seg[p + 1:p + 17])
                n = sum(bits)
                ht[(tc, th)] = (bits, list(seg[p + 17:p + 17 + n]))
                p += 17 + n
        elif m == 0xDD:
            dri = (seg[0] << 8) | seg[1]
        elif m == 0xDA:
            ns = seg[0]
            sc = [dict(id=seg[1 + 2 * k], td=seg[2 + 2 * k] >> 4, ta=seg[2 + 2 * k] & 15) for k in range(ns)]
            ss, se, ahal = seg[1 + 2 * ns], seg[2 + 2 * ns], seg[3 + 2 * ns]
            if (ss, se, ahal) != (0, 63, 0):
                raise Unsupported("spectral selection / successive approximation")
            j = i + 2 + ln                                   # entropy data: up to the next marker other than RSTn
            k = j
            while True:
                k = d.index(0xFF, k)
                nxt = d[k + 1]
                if nxt == 0x00 or 0xD0 <= nxt <= 0xD7:
                    k += 2
                    continue
                if nxt == 0xFF:
                    k += 1
                    continue
                break
            scans.append(dict(comps=sc, data=bytes(d[j:k]), dri=dri, start=j,
                              qt={t: v.copy() for t, v in qt.items()}, ht=dict(ht)))
            i = k
            continue
        elif m == 0xCC:
            raise Unsupported("arithmetic coding")
        i += 2 + ln
    if frame is None or not scans:
        raise Unsupported("no frame or no scan")
    if len(frame["comps"]) not in (1, 3):
        raise Unsupported(f"{len(frame['comps'])} components")
    hmax = max(c["h"] for c in frame["comps"])
    vmax = max(c["v"] for c in frame["comps"])
    frame.update(hmax=hmax, vmax=vmax, mx=-(-frame["width"] // (8 * hmax)), my=-(-frame["height"] // (8 * vmax)))
    for c in frame["comps"]:                                 # the padded block grid (interleaved MCU grid)
        c["bw"], c["bh"] = frame["mx"] * c["h"], frame["my"] * c["v"]
        c["cw"] = -(-frame["width"] * c["h"] // hmax)          # the component's own size (non-interleaved scans)
        c["ch"] = -(-frame["height"] * c["v"] // vmax)
    return frame, scans


def scan_layout(frame, scan):
    """Blocks of one MCU as (component index, block row, block col offsets), the MCU grid, blocks per MCU."""
    ids = [c["id"] for c in frame["comps"]]
    cis = [ids.index(s["id"]) for s in scan["comps"]]
    if len(cis) == 1:                                        # non-interleaved: one block per MCU, own size
        c = frame["comps"][cis[0]]
        return [(cis[0], 0, 0, 0)], (-(-c["ch"] // 8), -(-c["cw"] // 8)), True
    blocks = []
    for k, ci in enumerate(cis):
        c = frame["comps"][ci]
        for yy in range(c["v"]):
            for xx in range(c["h"]):
                blocks.append((ci, yy, xx, k))
    return blocks, (frame["my"], frame["mx"]), False


# ------------------------------------------------------------------ entropy data -> bit streams
def segments(data):
    """Scan bytes -> unstuffed segments (split at RSTn), as bytes."""
    out, cur, i = [], bytearray(), 0
    while i < len(data):
        x = data[i]
        if x == 0xFF and i + 1 < len(data):
            n = data[i + 1]
            if n == 0x00:
                cur.append(0xFF)
                i += 2
                continue
            if 0xD0 <= n <= 0xD7:
                out.append(bytes(cur))
                cur = bytearray()
                i += 2
                continue
        cur.append(x)
        i += 1
    out.append(bytes(cur))
    return out


def windows(seg):
    """win[i] = bytes i..i+4 as one 40-bit integer (1-padded past the end): peek(p, n) for n <= 32 at any bit p."""
    a = np.frombuffer(seg + b"\xFF" * 8, np.uint8).astype(np.uint64)
    n = len(seg) + 1
    w = (a[:n] << 32) | (a[1:n + 1] << 24) | (a[2:n + 2] << 16) | (a[3:n + 3] << 8) | a[4:n + 4]
    return w.tolist()


def lut16(bits, vals):
    """16-bit lookup: entry = length << 8 | symbol, 0 = no code with this prefix."""
    t = np.zeros(1 << 16, np.int64)
    for sym, (code, L) in canonical_codes(bits, vals).items():
        t[code << (16 - L):(code + 1) << (16 - L)] = (L << 8) | sym
    return t.tolist()


def block_tables(frame, scan):
    """Per block of the MCU: (DC lookup, AC lookup)."""
    blocks, grid, _ = scan_layout(frame, scan)
    cache = {}

    def get(tc, th):
        if (tc, th) not in cache:
            if (tc, th) not in scan["ht"]:
                raise Unsupported(f"missing Huffman table {tc},{th}")
            cache[(tc, th)] = lut16(*scan["ht"][(tc, th)])
        return cache[(tc, th)]
    return [(get(0, scan["comps"][k]["td"]), get(1, scan["comps"][k]["ta"])) for (_, _, _, k) in blocks]


def decode_symbols(win, nbits, p, b, k, tabs, limit=None, max_blocks=None, stats=None, stop=None):
    """The Huffman state machine from bit p in state (b = block of the MCU, k = zigzag index, 0: DC expected).
    Returns the records (p, b, k, symbol, value) and the end state (p, b, k, blocks finished).
    Stops at bit `limit`, after `max_blocks` blocks, past nbits, or when stop(p, b, k) is true (checked at every
    symbol start, before decoding). Invalid prefixes (speculative decoding only) skip one bit; runs past 63 end the
    block; both are counted in stats."""
    nbl = len(tabs)
    limit = nbits if limit is None else min(limit, nbits)
    rec, done = [], 0
    while p < limit:
        if stop is not None and stop(p, b, k):
            break
        dct, act = tabs[b]
        e = (dct if k == 0 else act)[(win[p >> 3] >> (24 - (p & 7))) & 0xFFFF]
        if not e:
            if stats is not None:
                stats["invalid"] += 1
            p += 1
            continue
        sym = e & 255
        q = p + (e >> 8)
        s = sym if k == 0 else sym & 15
        v = 0
        if s:
            x = (win[q >> 3] >> (40 - (q & 7) - s)) & ((1 << s) - 1)
            v = x if x >> (s - 1) else x - (1 << s) + 1
            q += s
        rec.append((p, b, k, sym, v))
        if k == 0:
            k = 1
        elif s:
            k += (sym >> 4) + 1
        elif sym == 0xF0:
            k += 16
        else:
            k = 64
        if k >= 64:
            if k > 64 and stats is not None:
                stats["overrun"] += 1
            k = 0
            b += 1
            if b == nbl:
                b = 0
            done += 1
            if max_blocks is not None and done == max_blocks:
                p = q
                break
        p = q
    return rec, (p, b, k, done)


def blocks_from_records(rec, nbl):
    """Records -> list of (block of MCU, zigzag coefficients with the DC difference at 0), decode order."""
    out, cur, curb = [], None, None
    for (p, b, k, sym, v) in rec:
        if k == 0:
            if cur is not None:
                out.append((curb, cur))
            cur, curb = np.zeros(64, np.int64), b
            cur[0] = v
            pos = 1
        elif sym & 15:
            pos = k + (sym >> 4)
            if pos < 64:
                cur[pos] = v
        # ZRL and EOB write nothing
    if cur is not None:
        out.append((curb, cur))
    return out


def coefficients(frame, scans, collect=None):
    """Serial decode of every scan: per component an array (bh, bw, 64) of zigzag coefficients (DC absolute)."""
    coef = [np.zeros((c["bh"], c["bw"], 64), np.int64) for c in frame["comps"]]
    for scan in scans:
        blocks, (gy, gx), nonint = scan_layout(frame, scan)
        tabs = block_tables(frame, scan)
        nbl = len(blocks)
        mcus = gy * gx
        dri = scan["dri"]
        segs = segments(scan["data"])
        per_seg = dri if dri else mcus
        if len(segs) != -(-mcus // per_seg):
            raise Unsupported(f"{len(segs)} segments, expected {-(-mcus // per_seg)}")
        m0 = 0
        for si, seg in enumerate(segs):
            nm = min(per_seg, mcus - m0)
            win = windows(seg)
            rec, end = decode_symbols(win, 8 * len(seg), 0, 0, 0, tabs, max_blocks=nm * nbl)
            if end[3] != nm * nbl:
                raise Unsupported(f"segment {si}: {end[3]} of {nm * nbl} blocks")
            if collect is not None:
                collect.append(dict(scan=scan, seg=si, win=win, nbits=8 * len(seg), tabs=tabs, rec=rec,
                                    blocks=nm * nbl, end=end[0]))
            pred = {}
            for j, (bb, zz) in enumerate(blocks_from_records(rec, nbl)):
                ci, yy, xx, _ = blocks[bb]
                pred[ci] = pred.get(ci, 0) + int(zz[0])
                zz[0] = pred[ci]
                m = m0 + j // nbl
                my_, mx_ = divmod(m, gx)
                c = frame["comps"][ci]
                if nonint:
                    coef[ci][my_, mx_] = zz
                else:
                    coef[ci][my_ * c["v"] + yy, mx_ * c["h"] + xx] = zz
            m0 += nm
    return coef


# ------------------------------------------------------------------ round trip: encode the coefficients again
def reencode(frame, scan, coef):
    """The scan's entropy bytes from the coefficients with the scan's own tables (padding, stuffing, RSTn)."""
    blocks, (gy, gx), nonint = scan_layout(frame, scan)
    codes = {(tc, th): canonical_codes(*v) for (tc, th), v in scan["ht"].items()}
    mcus = gy * gx
    per_seg = scan["dri"] if scan["dri"] else mcus
    out = bytearray()
    for s0 in range(0, mcus, per_seg):
        w, pred = BitWriter(), {}
        for m in range(s0, min(s0 + per_seg, mcus)):
            my_, mx_ = divmod(m, gx)
            for (ci, yy, xx, k) in blocks:
                c = frame["comps"][ci]
                zz = coef[ci][my_, mx_] if nonint else coef[ci][my_ * c["v"] + yy, mx_ * c["h"] + xx]
                sc = scan["comps"][k]
                cl, pred[ci] = block_codes(zz, pred.get(ci, 0), codes[(0, sc["td"])], codes[(1, sc["ta"])])
                for code, L in cl:
                    w.put(code, L)
        out += stuff(w.flush())
        if s0 + per_seg < mcus:
            out += bytes([0xFF, 0xD0 + ((s0 // per_seg) % 8)])
    return bytes(out)


def noninterleaved(d, frame, scans, coef):
    """The same image as one scan per component (no restarts): header segments of the file up to its SOS, then
    per component SOS + entropy data. Only for single-scan interleaved inputs."""
    sos = scans[0]["start"]
    i = d.rindex(b"\xFF\xDA", 0, sos)
    head = bytearray(d[:i])
    j = head.find(b"\xFF\xDD")                               # drop DRI
    if j >= 0:
        head = head[:j] + head[j + 6:]
    out = bytearray(head)
    for k, c in enumerate(frame["comps"]):
        sc = scans[0]["comps"][k]
        nb, nw = -(-c["ch"] // 8), -(-c["cw"] // 8)
        payload = bytes([1, c["id"], (sc["td"] << 4) | sc["ta"], 0, 63, 0])
        out += b"\xFF\xDA" + (len(payload) + 2).to_bytes(2, "big") + payload
        one = dict(comps=[sc], ht=scans[0]["ht"], dri=0)
        sub = [np.zeros((nb, nw, 64), np.int64) if q != k else coef[k][:nb, :nw] for q in range(len(frame["comps"]))]
        out += reencode(frame, one, sub)
    return bytes(out + b"\xFF\xD9")


# ------------------------------------------------------------------ pixels
def idct_planes(frame, scans, coef):
    qt = scans[0]["qt"]
    planes = []
    for ci, c in enumerate(frame["comps"]):
        zz = coef[ci].reshape(-1, 64)
        nat = np.empty_like(zz)
        nat[:, ZIGZAG] = zz
        x = (nat * qt[c["tq"]][None, :]).astype(np.float64) @ K64
        x = np.clip(np.floor(x + 128.5), 0, 255).astype(np.int64)            # round, as libjpeg's float IDCT
        P = x.reshape(c["bh"], c["bw"], 8, 8).transpose(0, 2, 1, 3).reshape(8 * c["bh"], 8 * c["bw"])
        planes.append(P[:c["ch"], :c["cw"]])
    return planes


def fancy_h2v1(P):
    """libjpeg jdsample.c h2v1_fancy_upsample: triangle filter, ends replicated."""
    h, w = P.shape
    out = np.empty((h, 2 * w), np.int64)
    if w == 1:
        out[:, 0] = out[:, 1] = P[:, 0]
        return out
    L = np.concatenate([P[:, :1], P[:, :-1]], 1)
    R = np.concatenate([P[:, 1:], P[:, -1:]], 1)
    out[:, 0::2] = (3 * P + L + 1) >> 2
    out[:, 1::2] = (3 * P + R + 2) >> 2
    out[:, 0] = P[:, 0]
    out[:, -1] = P[:, -1]
    return out


def fancy_h2v2(P):
    """libjpeg jdsample.c h2v2_fancy_upsample: column sums 3 * near + far row (edge rows replicated), then
    horizontal 3:1 with biases 8 / 7."""
    h, w = P.shape
    up = np.concatenate([P[:1], P[:-1]], 0)
    dn = np.concatenate([P[1:], P[-1:]], 0)
    out = np.empty((2 * h, 2 * w), np.int64)
    for r0, S in ((0, 3 * P + up), (1, 3 * P + dn)):
        if w == 1:
            out[r0::2, 0] = out[r0::2, 1] = (4 * S[:, 0] + 8) >> 4
            continue
        L = np.concatenate([S[:, :1], S[:, :-1]], 1)
        R = np.concatenate([S[:, 1:], S[:, -1:]], 1)
        o = np.empty((h, 2 * w), np.int64)
        o[:, 0::2] = (3 * S + L + 8) >> 4
        o[:, 1::2] = (3 * S + R + 7) >> 4
        o[:, 0] = (4 * S[:, 0] + 8) >> 4
        o[:, -1] = (4 * S[:, -1] + 7) >> 4
        out[r0::2] = o
    return out


def upsample(P, fh, fv, H, W):
    if (fh, fv) == (2, 1):
        P = fancy_h2v1(P)
    elif (fh, fv) == (2, 2):
        P = fancy_h2v2(P)
    elif (fh, fv) != (1, 1):
        P = np.repeat(np.repeat(P, fv, 0), fh, 1)           # libjpeg: int_upsample (replication)
    return P[:H, :W]


def ycc_to_rgb(Y, Cb, Cr):
    """libjpeg jdcolor.c ycc_rgb_convert (integer tables)."""
    def FIX(x):
        return int(x * 65536 + 0.5)
    cb, cr = Cb - 128, Cr - 128
    r = Y + ((FIX(1.40200) * cr + 32768) >> 16)
    g = Y + ((-FIX(0.34414) * cb - FIX(0.71414) * cr + 32768) >> 16)
    b = Y + ((FIX(1.77200) * cb + 32768) >> 16)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def pixels(frame, scans, coef):
    planes = idct_planes(frame, scans, coef)
    H, W = frame["height"], frame["width"]
    if len(planes) == 1:
        return planes[0][:H, :W].astype(np.uint8)
    full = [upsample(P, frame["hmax"] // c["h"], frame["vmax"] // c["v"], H, W)
            for P, c in zip(planes, frame["comps"])]
    return ycc_to_rgb(*full)


def decode(d, collect=None):
    frame, scans = parse(d)
    coef = coefficients(frame, scans, collect)
    return frame, scans, coef, pixels(frame, scans, coef)


# ------------------------------------------------------------------ test files
SUBSAMPLING = {"444": 0, "422": 1, "420": 2}


def pillow_file(rgb, quality, sub, optimize=False, restart_rows=0):
    buf = io.BytesIO()
    if sub == "gray":
        Image.fromarray(rgb).convert("L").save(buf, "JPEG", quality=quality, optimize=optimize,
                                               restart_marker_rows=restart_rows)
    else:
        Image.fromarray(rgb).save(buf, "JPEG", quality=quality, subsampling=SUBSAMPLING[sub], optimize=optimize,
                                  restart_marker_rows=restart_rows)
    return buf.getvalue()


def test_files(quick=False):
    """(name, bytes): Pillow files over subsampling x quality x tables x restarts, and our GPU encoder's files."""
    imgs = [("synthetic", synthetic_image().astype(np.uint8)), ("noise", test_image(1000, 700, 3))]
    if not quick:
        imgs.append(("noise1080", test_image(1920, 1080, 7)))
    files = []
    for iname, rgb in imgs:
        for sub in ("444", "422", "420", "gray"):
            for q in (50, 75, 95):
                for opt in (False, True):
                    for rr in (0, 1):
                        if quick and (opt and rr):
                            continue
                        name = f"pil_{iname}_{sub}_q{q}{'_opt' if opt else ''}{'_r1' if rr else ''}"
                        files.append((name, pillow_file(rgb, q, sub, opt, rr)))
    gpu = sorted(glob.glob(os.path.join(HERE, "..", "data", "h100", "assembly_out", "*.jpg")))
    for f in gpu:
        files.append(("gpu_" + os.path.basename(f)[:-4], open(f, "rb").read()))
    return files


def psnr8(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    rows, fails = [], []
    for name, d in test_files(quick):
        frame, scans, coef, px = decode(d)
        rt = all(reencode(frame, s, coef) == s["data"] for s in scans)
        ref = np.asarray(Image.open(io.BytesIO(d)))
        diff = np.abs(px.astype(np.int64) - ref.astype(np.int64))
        row = dict(file=name, w=frame["width"], h=frame["height"], bytes=len(d),
                   sampling=[(c["h"], c["v"]) for c in frame["comps"]], restart=scans[0]["dri"],
                   roundtrip_exact=rt, max_diff_vs_pillow=int(diff.max()),
                   share_diff_gt1=float((diff > 1).mean()), psnr_vs_pillow=round(psnr8(px, ref), 2))
        if name.startswith("pil_") and "_r1" not in name and "gray" not in name:     # non-interleaved rewrite
            d2 = noninterleaved(d, frame, scans, coef)
            f2, s2, c2, _ = decode(d2)
            row["noninterleaved_scans"] = len(s2)
            own = [(-(-c["ch"] // 8), -(-c["cw"] // 8)) for c in frame["comps"]]
            row["noninterleaved_coef_equal"] = all(np.array_equal(c2[k][:nb, :nw], coef[k][:nb, :nw])
                                                   for k, (nb, nw) in enumerate(own))
            row["noninterleaved_roundtrip_exact"] = all(reencode(f2, s, c2) == s["data"] for s in s2)
            row["noninterleaved_pillow_same_pixels"] = bool(np.array_equal(np.asarray(Image.open(io.BytesIO(d2))), ref))
        ok = rt and row["psnr_vs_pillow"] > 40 and row.get("noninterleaved_coef_equal", True) \
            and row.get("noninterleaved_roundtrip_exact", True) and row.get("noninterleaved_pillow_same_pixels", True)
        if not ok:
            fails.append(name)
        rows.append(row)
        print(f"{name:42s} {frame['width']}x{frame['height']} rt={int(rt)} maxdiff={row['max_diff_vs_pillow']} "
              f"psnr={row['psnr_vs_pillow']}" + (f" nonint={int(row['noninterleaved_coef_equal'])}"
                                                 f"{int(row['noninterleaved_roundtrip_exact'])}"
                                                 f"{int(row['noninterleaved_pillow_same_pixels'])}"
                                                 if "noninterleaved_scans" in row else ""))
    refused = {}
    for name, opts in (("progressive", dict(progressive=True)),):
        buf = io.BytesIO()
        Image.fromarray(synthetic_image().astype(np.uint8)).save(buf, "JPEG", quality=75, **opts)
        try:
            parse(buf.getvalue())
            refused[name] = "accepted (wrong)"
            fails.append(name)
        except Unsupported as e:
            refused[name] = f"refused: {e}"
    out = dict(files=len(rows), fails=fails, refused=refused,
               roundtrip_exact=sum(r["roundtrip_exact"] for r in rows),
               min_psnr_vs_pillow=min(r["psnr_vs_pillow"] for r in rows),
               max_diff_vs_pillow=max(r["max_diff_vs_pillow"] for r in rows), rows=rows,
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(HERE, "jpeg_dec_model.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(rows)} files, round trip exact {out['roundtrip_exact']}, min PSNR vs Pillow "
          f"{out['min_psnr_vs_pillow']} dB, max diff {out['max_diff_vs_pillow']}, refused {refused}, "
          f"fails {fails}, {out['seconds']} s")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
