"""fetch_unsplash.py - natural 4K and 8K photographs for the benchmarks (no mosaics): Unsplash Lite photos at their
full resolution, centre-cropped to 3840x2160 and 7680x4320

    python py/fetch_unsplash.py PHOTOS_TSV DST [--count 64]

PHOTOS_TSV  photos.tsv000 of the Unsplash Lite dataset (https://unsplash.com/data/lite/latest; the Unsplash
            License: free for commercial and non-commercial use)
DST         writes DST/unsplash/3840x2160/NNNN.ppm and DST/unsplash/7680x4320/NNNN.ppm (binary P6), the pictures
            of tst/benchmark.cpp and tst/decoder_bench.cpp --pictures=DST/unsplash, and DST/unsplash/sources.csv
            (photo id, size of the original, which crops it gave)
A photo qualifies for a size when its longer side and shorter side are at least the crop's (portrait photos are
turned); the photos are taken in the order of their ids (deterministic), --count per size, the 8K ones first and
the 4K ones from the rest, so the two sets do not share a photo. The originals are fetched once into DST/unsplash/raw.
"""

import argparse
import csv
import os
import sys
import time
import urllib.request

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SIZES = [(7680, 4320), (3840, 2160)]


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hjpg-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"fetch {url}: {e}", file=sys.stderr)
            time.sleep(2 + 4 * attempt)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("dst")
    ap.add_argument("--count", type=int, default=64)
    args = ap.parse_args()
    csv.field_size_limit(1 << 30)
    photos = []
    with open(args.tsv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            try:
                w, h = int(r["photo_width"]), int(r["photo_height"])
            except (KeyError, ValueError):
                continue
            photos.append((r["photo_id"], r["photo_image_url"], max(w, h), min(w, h)))
    photos.sort()
    root = os.path.join(args.dst, "unsplash")
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    used, log = set(), []
    for cw, ch in SIZES:
        out = os.path.join(root, f"{cw}x{ch}")
        os.makedirs(out, exist_ok=True)
        k = 0
        for pid, url, big, small in photos:
            if k >= args.count:
                break
            if pid in used or big < cw or small < ch:
                continue
            path = os.path.join(raw, pid + ".jpg")
            if not fetch(url, path):
                continue
            try:
                im = Image.open(path).convert("RGB")
            except Exception as e:  # noqa: BLE001
                print(f"open {pid}: {e}", file=sys.stderr)
                continue
            if im.height > im.width:
                im = im.transpose(Image.Transpose.ROTATE_90)
            if im.width < cw or im.height < ch:
                continue  # the TSV's size and the file's differ
            x, y = (im.width - cw) // 2, (im.height - ch) // 2
            im.crop((x, y, x + cw, y + ch)).save(os.path.join(out, f"{k:04d}.ppm"))
            used.add(pid)
            log.append((pid, im.width, im.height, f"{cw}x{ch}", f"{k:04d}"))
            k += 1
            print(f"{cw}x{ch} {k}/{args.count} {pid} {im.width}x{im.height}", flush=True)
        print(f"{cw}x{ch}: {k} photographs")
    with open(os.path.join(root, "sources.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["photo_id", "width", "height", "crop", "file"])
        wr.writerows(log)


if __name__ == "__main__":
    main()
