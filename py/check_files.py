"""Decoder check of the files the GPU encoder wrote (test_unit_tests encoderEnd -> assembly_out/, fetched into
data/h100/assembly_out/): every <W>x<H>_q<Q>_r<R>.jpg must open in Pillow, have the same header as
jpeg_enc_model.jfif (tables read from a Pillow-written JPEG), and decode to a PSNR against its source <W>x<H>.ppm
within 0.1 dB of Pillow's own file at the same quality.

Run:  python check_files.py [folder]        (default ../data/h100/assembly_out)
"""
import glob
import io
import os
import re
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "app"))
from jpeg_model import psnr  # noqa: E402
from jpeg_enc_model import jfif, pillow_tables  # noqa: E402


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "h100", "assembly_out")
    ok = True
    for fn in sorted(glob.glob(os.path.join(folder, "*.jpg"))):
        m = re.match(r"(\d+)x(\d+)_q(\d+)_r(\d)\.jpg", os.path.basename(fn))
        w, h, q, r = map(int, m.groups())
        src = np.asarray(Image.open(os.path.join(folder, f"{w}x{h}.ppm")).convert("RGB"))
        data = open(fn, "rb").read()
        qt, ht = pillow_tables(q)
        head = jfif(b"", h, w, qt, ht, -(-w // 16) if r else 0)[:-2]
        same_header = data[:len(head)] == head and data[-2:] == b"\xFF\xD9"
        try:
            img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            p = psnr(src.astype(np.float64), img.astype(np.float64))
        except Exception as e:  # noqa: BLE001
            print(f"{os.path.basename(fn)}: Pillow cannot open it: {e}")
            ok = False
            continue
        buf = io.BytesIO()
        Image.fromarray(src).save(buf, "JPEG", quality=q, subsampling=2)
        pil = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        p_pil = psnr(src.astype(np.float64), pil.astype(np.float64))
        good = same_header and img.shape == src.shape and abs(p - p_pil) < 0.1
        ok &= good
        print(f"{os.path.basename(fn):26s} header {same_header}, {len(data)} B (Pillow {len(buf.getvalue())}), "
              f"PSNR {p:.3f} dB (Pillow {p_pil:.3f}) {'ok' if good else 'BAD'}")
    print(f"all ok: {ok}")


if __name__ == "__main__":
    main()
