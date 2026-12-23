"""compare_files.py - file size and quality of hjpg's encoder against libjpeg (Pillow) and nvJPEG on photographs

    python py/compare_files.py DUMP_DIR PICTURE_DIR [--csv out.csv]

DUMP_DIR     files written by test_benchmark --dump=DUMP_DIR --pictures=PICTURE_DIR: hjpg_WxH_qQ_iiii.jpg and,
             when nvjpeg was among the ops, nvjpeg_WxH_qQ_iiii.jpg
PICTURE_DIR  the pictures they were made from: PICTURE_DIR/WxH/*.ppm; file i is picture i mod count in sorted
             order (tst/nvjpeg_ref.hpp real_picture), so only i < count are compared (no picture twice)
For every picture, size and quality: libjpeg through Pillow at the same quality, 4:2:0, standard tables, no
optimization (the settings of hjpg and of the benchmark's nvJPEG), and for each file its size and the PSNR of the
RGB that Pillow decodes from it against the picture. Prints one line per set, size, quality and encoder (pictures,
mean bytes, mean PSNR, the mean of the differences to libjpeg) and writes one row per file to --csv.
"""

import argparse
import csv
import glob
import io
import math
import os
import re
import sys

import numpy as np
from PIL import Image


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def decode(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("pictures")
    ap.add_argument("--csv", default="")
    ap.add_argument("--set", default=os.path.basename(os.path.normpath(sys.argv[2])) if len(sys.argv) > 2 else "")
    args = ap.parse_args()
    pat = re.compile(r"(hjpg|nvjpeg)_(\d+)x(\d+)_q(\d+)_(\d+)\.jpg$")
    files = {}
    for path in glob.glob(os.path.join(args.dump, "*.jpg")):
        m = pat.search(os.path.basename(path))
        if m:
            enc, w, h, q, i = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            files[(enc, w, h, q, i)] = path
    rows = []
    for (w, h, q) in sorted({(k[1], k[2], k[3]) for k in files}):
        sources = sorted(glob.glob(os.path.join(args.pictures, f"{w}x{h}", "*.ppm")))
        for i, src in enumerate(sources):
            if ("hjpg", w, h, q, i) not in files:
                continue
            ref = np.asarray(Image.open(src).convert("RGB"))
            buf = io.BytesIO()
            Image.fromarray(ref).save(buf, "JPEG", quality=q, subsampling=2, optimize=False)
            row = {"set": args.set, "width": w, "height": h, "quality": q, "picture": os.path.basename(src),
                   "libjpeg_bytes": buf.tell(), "libjpeg_psnr": psnr(decode(buf.getvalue()), ref)}
            for enc in ("hjpg", "nvjpeg"):
                path = files.get((enc, w, h, q, i))
                if path:
                    data = open(path, "rb").read()
                    row[f"{enc}_bytes"] = len(data)
                    row[f"{enc}_psnr"] = psnr(decode(data), ref)
            rows.append(row)
    for (w, h, q) in sorted({(r["width"], r["height"], r["quality"]) for r in rows}):
        sel = [r for r in rows if (r["width"], r["height"], r["quality"]) == (w, h, q)]
        for enc in ("libjpeg", "hjpg", "nvjpeg"):
            have = [r for r in sel if f"{enc}_bytes" in r]
            if not have:
                continue
            b = np.mean([r[f"{enc}_bytes"] for r in have])
            p = np.mean([r[f"{enc}_psnr"] for r in have])
            db = np.mean([r[f"{enc}_bytes"] / r["libjpeg_bytes"] - 1 for r in have]) * 100
            dp = np.mean([r[f"{enc}_psnr"] - r["libjpeg_psnr"] for r in have])
            print(f"compare,{args.set},{w}x{h},q{q},{enc},pictures,{len(have)},bytes,{b:.0f},psnr_db,{p:.3f},"
                  f"bytes_vs_libjpeg_pct,{db:+.2f},psnr_vs_libjpeg_db,{dp:+.3f}")
    if args.csv:
        keys = ["set", "width", "height", "quality", "picture", "libjpeg_bytes", "libjpeg_psnr", "hjpg_bytes",
                "hjpg_psnr", "nvjpeg_bytes", "nvjpeg_psnr"]
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            for r in rows:
                wr.writerow(r)


if __name__ == "__main__":
    main()
