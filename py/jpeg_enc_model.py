"""Baseline JPEG encoder as the GPU kernel would do it: planning model in numpy, no CUDA.

Three checks:
  1. transform as one GEMM per batch of 8x8 blocks:  Q = round( X . B ),  X = blocks as rows of 64 (pixels - 128),
     B = (C kron C)^T . diag(1/q) in fp16 (fp32 accumulate). How often fp16 B flips a rounding against float64,
     at qualities 50..100, and whether the hi + lo split (B = B_hi + B_lo, two fp16 GEMMs) removes it.
  2. a reference Huffman encoder writing real JFIF files (4:2:0, standard tables, optional restart markers):
     Pillow must open them; PSNR and size against Pillow's own encoder at the same quality.
  3. the parallel bitstream: per-block bit lengths -> exclusive scan -> offsets -> every block packs its bits
     independently; then byte stuffing (0xFF -> 0xFF 0x00) as a second scan over bytes. Must equal the serial stream.

Standard Huffman tables and the quality-scaled quantization tables are read out of a JPEG that Pillow writes,
so the quantization here is exactly Pillow's (libjpeg's) and no table is typed by hand.

Run:  python jpeg_enc_model.py [image]        (default: the synthetic test picture of app/jpeg_model.py)
      writes jpeg_enc_model.json (the numbers below) and the test files to py/out/
"""
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from jpeg_model import ZIGZAG, synthetic_image, psnr  # noqa: E402
from dct_core import dct_matrix  # noqa: E402

C8 = dct_matrix(8)
K64 = np.kron(C8, C8)              # vec_r(C X C^T) = K64 vec_r(X); as row vectors: y = x K64^T


# ------------------------------------------------------------------ tables from a Pillow-written JPEG
def pillow_tables(quality):
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "JPEG", quality=quality, subsampling=2)
    d = buf.getvalue()
    i, qt, ht = 2, {}, {}
    while i < len(d):
        assert d[i] == 0xFF
        m = d[i + 1]
        ln = (d[i + 2] << 8) | d[i + 3]
        seg = d[i + 4:i + 2 + ln]
        if m == 0xDB:                                  # DQT
            p = 0
            while p < len(seg):
                pq, tq = seg[p] >> 4, seg[p] & 15
                assert pq == 0
                zz = np.frombuffer(seg[p + 1:p + 65], np.uint8).astype(float)
                t = np.empty(64)
                t[ZIGZAG] = zz                         # file order is zigzag
                qt[tq] = t
                p += 65
        elif m == 0xC4:                                # DHT
            p = 0
            while p < len(seg):
                tc, th = seg[p] >> 4, seg[p] & 15
                bits = list(seg[p + 1:p + 17])
                n = sum(bits)
                vals = list(seg[p + 17:p + 17 + n])
                ht[(tc, th)] = (bits, vals)
                p += 17 + n
        elif m == 0xDA:
            break
        i += 2 + ln
    return qt, ht


def canonical_codes(bits, vals):
    """BITS/HUFFVAL -> {symbol: (code, length)} by counting (Annex C)."""
    codes, code, k = {}, 0, 0
    for L in range(1, 17):
        for _ in range(bits[L - 1]):
            codes[vals[k]] = (code, L)
            code += 1
            k += 1
        code <<= 1
    return codes


# ------------------------------------------------------------------ colour, subsampling, blocks (as libjpeg)
def rgb_to_ycc_u8(rgb):
    r, g, b = [rgb[..., i].astype(float) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    return np.clip(np.round(np.stack([y, cb, cr], -1)), 0, 255).astype(np.int32)


def pad_edge(a, m):
    h, w = a.shape[:2]
    return np.pad(a, ((0, -h % m), (0, -w % m)) + ((0, 0),) * (a.ndim - 2), mode="edge")


def h2v2_down(p):
    """libjpeg h2v2_downsample: (sum of 2x2 + bias) >> 2, bias alternating 1, 2 along the row."""
    s = p[0::2, 0::2] + p[0::2, 1::2] + p[1::2, 0::2] + p[1::2, 1::2]
    bias = np.where(np.arange(s.shape[1]) % 2 == 0, 1, 2)[None, :]
    return (s + bias) >> 2


def mcu_blocks(rgb):
    """Blocks in scan order (per MCU: Y00 Y01 Y10 Y11 Cb Cr) as rows of 64 integers (pixel - 128), plus component ids."""
    ycc = pad_edge(rgb_to_ycc_u8(rgb), 16)
    H, W = ycc.shape[:2]
    Y = ycc[..., 0]
    Cb, Cr = h2v2_down(ycc[..., 1]), h2v2_down(ycc[..., 2])
    rows, comp = [], []
    for my in range(H // 16):
        for mx in range(W // 16):
            for by, bx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                y0, x0 = my * 16 + by * 8, mx * 16 + bx * 8
                rows.append(Y[y0:y0 + 8, x0:x0 + 8].ravel())
                comp.append(0)
            for c, P in ((1, Cb), (2, Cr)):
                rows.append(P[my * 8:my * 8 + 8, mx * 8:mx * 8 + 8].ravel())
                comp.append(c)
    X = np.array(rows, np.int32) - 128
    return X, np.array(comp), (H // 16, W // 16)


# ------------------------------------------------------------------ 1. the transform GEMM and its precision
def quantize(X, comp, qt, mode):
    """Quantized coefficients, rows of 64 (row-major u, v). mode: exact | fp16 | split | fp16_q_after."""
    out = np.empty(X.shape, np.int64)
    for c, tid in ((0, 0), (1, 1), (2, 1)):
        sel = comp == c
        q = qt[tid]
        Bex = K64.T / q[None, :]                                   # (C kron C)^T diag(1/q)
        Xs = X[sel].astype(np.float32)                             # integers -128..127: exact in fp16
        if mode == "exact":
            Y = X[sel].astype(np.float64) @ Bex
        elif mode == "fp16":
            Y = Xs @ Bex.astype(np.float16).astype(np.float32)
        elif mode == "split":
            hi = Bex.astype(np.float16)
            lo = (Bex - hi.astype(np.float64)).astype(np.float16)
            Y = Xs @ hi.astype(np.float32) + Xs @ lo.astype(np.float32)
        elif mode == "fp16_q_after":
            Y = (Xs @ K64.T.astype(np.float16).astype(np.float32)) / q[None, :].astype(np.float32)
        out[sel] = np.sign(Y) * np.floor(np.abs(Y) + 0.5)          # half away from zero, as libjpeg
    return out


# ------------------------------------------------------------------ 2. Huffman symbols per block, serial writer
def size_cat(v):
    a = abs(int(v))
    return a.bit_length()


def extra_bits(v, s):
    return v if v >= 0 else v + (1 << s) - 1


def block_codes(zz, pred_dc, dc_codes, ac_codes):
    """(code, length) list for one block in zigzag order; JPEG F.1.2. Returns codes and its DC."""
    out = []
    diff = int(zz[0]) - pred_dc
    s = size_cat(diff)
    c, L = dc_codes[s]
    out.append((c, L))
    if s:
        out.append((extra_bits(diff, s), s))
    run = 0
    last = 63
    while last > 0 and zz[last] == 0:
        last -= 1
    for k in range(1, last + 1):
        v = int(zz[k])
        if v == 0:
            run += 1
            continue
        while run > 15:
            c, L = ac_codes[0xF0]                         # ZRL: 16 zeros
            out.append((c, L))
            run -= 16
        s = size_cat(v)
        c, L = ac_codes[(run << 4) | s]
        out.append((c, L))
        out.append((extra_bits(v, s), s))
        run = 0
    if last < 63:
        c, L = ac_codes[0x00]                              # EOB
        out.append((c, L))
    return out, int(zz[0])


def symbols(Q, comp, ht, mcu_shape, restart=0):
    """Per block: list of (code, length). DC prediction per component, reset at restart boundaries."""
    dc = {0: canonical_codes(*ht[(0, 0)]), 1: canonical_codes(*ht[(0, 1)])}
    ac = {0: canonical_codes(*ht[(1, 0)]), 1: canonical_codes(*ht[(1, 1)])}
    ZZ = Q[:, ZIGZAG]
    pred = [0, 0, 0]
    per_block, seg_of_block = [], []
    blocks_per_mcu = 6
    for b in range(Q.shape[0]):
        mcu = b // blocks_per_mcu
        if restart and mcu % restart == 0 and b % blocks_per_mcu == 0:
            pred = [0, 0, 0]
        c = comp[b]
        t = 0 if c == 0 else 1
        codes, pred[c] = block_codes(ZZ[b], pred[c], dc[t], ac[t])
        per_block.append(codes)
        seg_of_block.append(mcu // restart if restart else 0)
    return per_block, np.array(seg_of_block)


class BitWriter:
    def __init__(self):
        self.acc, self.n, self.out = 0, 0, bytearray()

    def put(self, code, L):
        self.acc = (self.acc << L) | (code & ((1 << L) - 1))
        self.n += L
        while self.n >= 8:
            self.n -= 8
            self.out.append((self.acc >> self.n) & 0xFF)
        self.acc &= (1 << self.n) - 1

    def flush(self):                                       # pad with 1-bits to a byte boundary
        if self.n:
            self.put((1 << (8 - self.n)) - 1, 8 - self.n)
        return bytes(self.out)


def stuff(b):
    out = bytearray()
    for x in b:
        out.append(x)
        if x == 0xFF:
            out.append(0x00)
    return bytes(out)


def serial_scan(per_block, segs):
    """The reference: one writer, segment by segment, padding + stuffing + RSTn between segments."""
    out = bytearray()
    for s in range(segs.max() + 1):
        w = BitWriter()
        for b in np.nonzero(segs == s)[0]:
            for c, L in per_block[b]:
                w.put(c, L)
        out += stuff(w.flush())
        if s < segs.max():
            out += bytes([0xFF, 0xD0 + (s % 8)])
    return bytes(out)


# ------------------------------------------------------------------ 3. the parallel bitstream
def parallel_scan(per_block, segs):
    """What the kernel does: lengths -> exclusive scan -> independent packing -> stuffing scan -> marker placement."""
    nb = len(per_block)
    lens = np.array([sum(L for _, L in codes) for codes in per_block], np.int64)       # step 1: per-block bit length
    out = bytearray()
    for s in range(segs.max() + 1):
        idx = np.nonzero(segs == s)[0]
        off = np.concatenate([[0], np.cumsum(lens[idx])[:-1]])                       # step 2: exclusive scan
        total = int(lens[idx].sum())
        nbytes = (total + 7) // 8
        bits = np.ones(nbytes * 8, np.uint8)                                         # padding bits are 1
        for b, o in zip(idx, off):                                                   # step 3: every block alone
            p = int(o)
            for c, L in per_block[b]:
                for i in range(L):
                    bits[p + i] = (c >> (L - 1 - i)) & 1
                p += L
        raw = np.packbits(bits)                                                      # MSB first
        ff = (raw == 0xFF).astype(np.int64)                                          # step 4: stuffing as a scan
        pos = np.arange(nbytes) + np.concatenate([[0], np.cumsum(ff)[:-1]])
        seg = np.zeros(nbytes + int(ff.sum()), np.uint8)
        seg[pos] = raw
        seg[pos[ff == 1] + 1] = 0x00
        out += seg.tobytes()
        if s < segs.max():
            out += bytes([0xFF, 0xD0 + (s % 8)])
    return bytes(out), lens


# ------------------------------------------------------------------ file
def jfif(entropy, h, w, qt, ht, restart=0):
    def seg(m, payload):
        return bytes([0xFF, m]) + (len(payload) + 2).to_bytes(2, "big") + payload
    d = bytearray(b"\xFF\xD8")
    d += seg(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    for tq in (0, 1):
        d += seg(0xDB, bytes([tq]) + bytes(int(v) for v in qt[tq][ZIGZAG]))
    d += seg(0xC0, bytes([8]) + h.to_bytes(2, "big") + w.to_bytes(2, "big") + bytes([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]))
    for (tc, th), (bits, vals) in sorted(ht.items()):
        d += seg(0xC4, bytes([(tc << 4) | th]) + bytes(bits) + bytes(vals))
    if restart:
        d += seg(0xDD, restart.to_bytes(2, "big"))
    d += seg(0xDA, bytes([3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]))
    d += entropy + b"\xFF\xD9"
    return bytes(d)


def main():
    if len(sys.argv) > 1:
        rgb = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
        name = os.path.basename(sys.argv[1])
    else:
        rgb = synthetic_image()
        name = "synthetic"
    h, w = rgb.shape[:2]
    X, comp, mcus = mcu_blocks(rgb)
    print(f"{name}: {w}x{h}, {mcus[0]}x{mcus[1]} MCUs, {X.shape[0]} blocks")
    result = {"image": name, "width": w, "height": h, "blocks": int(X.shape[0]), "precision": [], "files": []}

    print("\n1. transform GEMM: coefficients whose rounding differs from float64 (exact ties x.5 counted apart:")
    print("   any implementation decides those arbitrarily, libjpeg included)")
    print("   quality   ties      fp16 B    fp16, 1/q after   hi+lo split   max err in steps: fp16   hi+lo")
    for qual in (50, 75, 90, 95, 100):
        qt, _ = pillow_tables(qual)
        ex = quantize(X, comp, qt, "exact")
        exr = np.concatenate([X[comp == c].astype(np.float64) @ (K64.T / qt[0 if c == 0 else 1][None, :])
                              for c in (0, 1, 2)])
        tie_rows = np.concatenate([np.nonzero(comp == c)[0] for c in (0, 1, 2)])
        tie = np.zeros(X.shape, bool)
        tie[tie_rows] = np.abs(np.abs(exr - np.trunc(exr)) - 0.5) < 1e-9
        r = [np.mean((quantize(X, comp, qt, m) != ex) & ~tie) for m in ("fp16", "fp16_q_after", "split")]
        err = {}
        for m in ("fp16", "split"):
            Bs = []
            for c in (0, 1, 2):
                B = K64.T / qt[0 if c == 0 else 1][None, :]
                Xs = X[comp == c].astype(np.float32)
                hi = B.astype(np.float16)
                if m == "fp16":
                    Bs.append(Xs @ hi.astype(np.float32))
                else:
                    lo = (B - hi.astype(np.float64)).astype(np.float16)
                    Bs.append(Xs @ hi.astype(np.float32) + Xs @ lo.astype(np.float32))
            err[m] = np.abs(np.concatenate(Bs) - exr).max()
        print(f"   {qual:5d}   {tie.mean():8.2e}  {r[0]:8.2e}   {r[1]:12.2e}   {r[2]:10.2e}"
              f"      {err['fp16']:9.2e}   {err['split']:8.2e}")
        result["precision"].append({"quality": qual, "ties": float(tie.mean()), "flips_fp16": float(r[0]),
                                    "flips_fp16_q_after": float(r[1]), "flips_split": float(r[2]),
                                    "max_err_steps_fp16": float(err["fp16"]),
                                    "max_err_steps_split": float(err["split"])})

    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)
    print("\n2./3. encoder against Pillow (same quality, 4:2:0, standard tables)")
    print("   quality restart   ours KB  Pillow KB   PSNR ours  PSNR Pillow  max|ours-Pillow|  parallel==serial")
    for qual in (50, 75, 90, 95):
        for restart in (0, 4):
            qt, ht = pillow_tables(qual)
            Q = quantize(X, comp, qt, "fp16")
            per_block, segs = symbols(Q, comp, ht, mcus, restart)
            ser = serial_scan(per_block, segs)
            par, lens = parallel_scan(per_block, segs)
            data = jfif(par, h, w, qt, ht, restart)
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"{name}_q{qual}_r{restart}.jpg")
            with open(out, "wb") as f:
                f.write(data)
            ours = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, "JPEG", quality=qual, subsampling=2)
            pil = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
            print(f"   {qual:5d}  {restart:5d}   {len(data) / 1024:7.1f}  {len(buf.getvalue()) / 1024:8.1f}"
                  f"   {psnr(ours, rgb):8.2f}   {psnr(pil, rgb):9.2f}   {np.abs(ours.astype(int) - pil).max():10d}"
                  f"        {par == ser}")
            result["files"].append({"quality": qual, "restart": restart, "bytes_ours": len(data),
                                    "bytes_pillow": len(buf.getvalue()), "psnr_ours": psnr(ours, rgb),
                                    "psnr_pillow": psnr(pil, rgb),
                                    "max_diff_to_pillow": int(np.abs(ours.astype(int) - pil).max()),
                                    "parallel_equals_serial": par == ser})
    print(f"\n   bits per block: mean {lens.mean():.1f}, max {lens.max()} (sets the per-block buffer size in the kernel)")
    print("   files written to py/out/")
    result["bits_per_block"] = {"mean": float(lens.mean()), "max": int(lens.max())}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jpeg_enc_model.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
