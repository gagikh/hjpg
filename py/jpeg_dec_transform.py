"""Decoder step D3: dequantization + IDCT as one tensor-core GEMM per tile of 64 blocks, then libjpeg's fancy
upsampling and colour conversion (the model before the kernel; docs/decoder_plan.md).

The GEMM:  X = Q . B',  Q = the blocks' coefficients as rows of 64 in zigzag order (as D2 writes them; integers
|Q| <= 2047 for 8-bit files: exact in fp16), B'[j, n] = q[zz_j] K64[zz_j, n] (the quantization step folded into the
IDCT matrix, rows in zigzag order, so neither dequantization nor reordering is a pass of its own), X = the 64
samples - 128 of every block, row-major. One wgmma m64n64k16 chain of 4 k-steps per 64 blocks; fp32 accumulate.
Variants of B' (the operand the kernel loads once per quantization table):
  float64  the reference (D0's IDCT)
  fp16     B' rounded to fp16 (one GEMM)
  split    B' = B_hi + B_lo, both fp16 (two GEMMs, as the encoder)
Samples: round(X + 128) clamped to 0..255 (round half up, as D0).

Checks:
  1. per variant: samples that differ from float64 (count, share, largest difference), and the largest |X - X64|
     (how close to a rounding boundary), over every block of the test files
  2. the full decoder: planes -> libjpeg fancy upsampling (h2v1, h2v2) -> libjpeg integer YCbCr -> RGB, against
     D0 (float64) and Pillow (libjpeg-turbo, ISLOW): max difference and PSNR per variant
  3. the extremes: random blocks with the largest coefficients a file can hold (|Q| = 2047 DC, 1023 AC) and q = 1,
     and q = 255 (8-bit tables), fp16 vs split
Files: py/jpeg_dec_model.py's test files (Pillow 4:4:4 / 4:2:2 / 4:2:0 / gray at q50/75/95, standard and optimized
tables) and, with --photo, a real photograph at the same settings and at q100.

Run:  python jpeg_dec_transform.py [--quick] [--photo image.png]     writes jpeg_dec_transform.json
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
from jpeg_dec_model import (K64, ZIGZAG, parse, coefficients, upsample, ycc_to_rgb, pillow_file,  # noqa: E402
                            psnr8, test_files)

VARIANTS = ("float64", "fp16", "split")


def b_prime(qt):
    """B' (64 x 64): row j = zigzag position j, column n = sample (row-major), q folded in."""
    return qt[ZIGZAG][:, None].astype(np.float64) * K64[ZIGZAG, :]


def operand(B, variant):
    if variant == "float64":
        return [B]
    hi = B.astype(np.float16)
    if variant == "fp16":
        return [hi]
    lo = (B - hi.astype(np.float64)).astype(np.float16)
    return [hi, lo]


def gemm(Qz, B, variant):
    """X = Q . B' as the kernel: fp16 A (exact integers), fp16 B halves, fp32 products and sums."""
    if variant == "float64":
        return Qz.astype(np.float64) @ B
    A = Qz.astype(np.float16).astype(np.float32)
    assert np.array_equal(A, Qz.astype(np.float32)), "coefficients not exact in fp16"
    X = np.zeros((Qz.shape[0], 64), np.float32)
    for part in operand(B, variant):
        X += A @ part.astype(np.float32)
    return X.astype(np.float64)


def samples(X):
    return np.clip(np.floor(X + 128.5), 0, 255).astype(np.int64)


def planes_from(frame, scans, coef, variant, stats=None):
    qt = scans[0]["qt"]
    out = []
    for ci, c in enumerate(frame["comps"]):
        Qz = coef[ci].reshape(-1, 64)
        B = b_prime(qt[c["tq"]])
        X = gemm(Qz, B, variant)
        S = samples(X)
        if stats is not None:
            X64 = Qz.astype(np.float64) @ B
            S64 = samples(X64)
            d = np.abs(S - S64)
            stats["samples"] += S.size
            stats["differ"] += int((d > 0).sum())
            stats["max_diff"] = max(stats["max_diff"], int(d.max()))
            stats["max_abs_err"] = max(stats["max_abs_err"], float(np.abs(X - X64).max()))
        P = S.reshape(c["bh"], c["bw"], 8, 8).transpose(0, 2, 1, 3).reshape(8 * c["bh"], 8 * c["bw"])
        out.append(P[:c["ch"], :c["cw"]])
    return out


def image_from(frame, planes):
    H, W = frame["height"], frame["width"]
    if len(planes) == 1:
        return planes[0][:H, :W].astype(np.uint8)
    full = [upsample(P, frame["hmax"] // c["h"], frame["vmax"] // c["v"], H, W)
            for P, c in zip(planes, frame["comps"])]
    return ycc_to_rgb(*full)


def extremes(rng):
    """Worst-case magnitudes: |Q| up to 2047 (DC) / 1023 (AC), q = 1 and q = 255."""
    out = {}
    for q in (1, 16, 255):
        qt = np.full(64, q, np.int64)
        B = b_prime(qt)
        Qz = np.zeros((4096, 64), np.int64)
        Qz[:, 0] = rng.integers(-2047, 2048, 4096)
        Qz[:, 1:] = rng.integers(-1023, 1024, (4096, 63)) * (rng.random((4096, 63)) < 0.3)
        X64 = Qz @ B
        row = {}
        for v in ("fp16", "split"):
            X = gemm(Qz, B, v)
            row[v] = dict(max_abs_err=round(float(np.abs(X - X64).max()), 5),
                          samples_differ=int((samples(X) != samples(X64)).sum()))
        out[f"q{q}"] = row
    # the operand's range: largest |B'| entry for q = 255 (fp16 holds up to 65504)
    out["max_b_entry_q255"] = float(np.abs(b_prime(np.full(64, 255))).max())
    return out


def main():
    quick = "--quick" in sys.argv
    photo = sys.argv[sys.argv.index("--photo") + 1] if "--photo" in sys.argv else None
    t0 = time.time()
    files = [(n, d) for n, d in test_files(True) if n.startswith("pil_") and "_r1" not in n]
    if quick:
        files = [f for f in files if "noise" in f[0] and "_opt" not in f[0]]
    if photo:
        rgb = np.asarray(Image.open(photo).convert("RGB"))
        for sub in ("444", "422", "420", "gray"):
            for q in (50, 75, 95, 100):
                files.append((f"pil_photo_{sub}_q{q}", pillow_file(rgb, q, sub)))
    rows = []
    totals = {v: dict(samples=0, differ=0, max_diff=0, max_abs_err=0.0) for v in VARIANTS[1:]}
    for name, d in files:
        frame, scans = parse(d)
        coef = coefficients(frame, scans)
        ref_pillow = np.asarray(Image.open(io.BytesIO(d)))
        img64 = image_from(frame, planes_from(frame, scans, coef, "float64"))
        row = dict(file=name, psnr_float64_vs_pillow=round(psnr8(img64, ref_pillow), 2),
                   max_diff_float64_vs_pillow=int(np.abs(img64.astype(int) - ref_pillow.astype(int)).max()))
        for v in VARIANTS[1:]:
            st = dict(samples=0, differ=0, max_diff=0, max_abs_err=0.0)
            img = image_from(frame, planes_from(frame, scans, coef, v, st))
            dd = np.abs(img.astype(int) - img64.astype(int))
            dp = np.abs(img.astype(int) - ref_pillow.astype(int))
            row[v] = dict(samples_differ=st["differ"], sample_share=round(st["differ"] / st["samples"], 7),
                          max_sample_diff=st["max_diff"], max_abs_err=round(st["max_abs_err"], 5),
                          rgb_vs_float64_max=int(dd.max()), rgb_vs_float64_share=round(float((dd > 0).mean()), 7),
                          rgb_vs_pillow_max=int(dp.max()), psnr_vs_pillow=round(psnr8(img, ref_pillow), 2))
            for k in ("samples", "differ"):
                totals[v][k] += st[k]
            totals[v]["max_diff"] = max(totals[v]["max_diff"], st["max_diff"])
            totals[v]["max_abs_err"] = max(totals[v]["max_abs_err"], st["max_abs_err"])
        rows.append(row)
        print(f"{name:30s} f64-vs-Pillow {row['psnr_float64_vs_pillow']} dB (max {row['max_diff_float64_vs_pillow']}) | "
              + " | ".join(f"{v}: differ {row[v]['samples_differ']} max {row[v]['max_sample_diff']} "
                           f"err {row[v]['max_abs_err']} psnr {row[v]['psnr_vs_pillow']}" for v in VARIANTS[1:]),
              flush=True)
    for v in totals:
        totals[v]["share"] = totals[v]["differ"] / max(1, totals[v]["samples"])
        totals[v]["max_abs_err"] = round(totals[v]["max_abs_err"], 5)
    ext = extremes(np.random.default_rng(5))
    out = dict(photo=os.path.basename(photo) if photo else None, files=len(rows), totals=totals, extremes=ext,
               rows=rows, seconds=round(time.time() - t0, 1))
    with open(os.path.join(HERE, "jpeg_dec_transform.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(dict(totals=totals, extremes=ext), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
