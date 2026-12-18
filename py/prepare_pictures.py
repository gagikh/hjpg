"""prepare_pictures.py - real pictures for the benchmarks (tst/benchmark.cpp, tst/decoder_bench.cpp --pictures=DIR)

    python py/prepare_pictures.py ~/datasets ~/datasets/prepared

Reads   SRC/kodak/*.png                (Kodak PhotoCD set, 24 pictures, 768 x 512)
        SRC/DIV2K_valid_HR/*.png       (DIV2K validation, 100 pictures, about 2040 x 1350)
        SRC/clic_pro_valid/**/*.png    (CLIC 2020 professional validation, 41 pictures)
Writes  DST/<set>/<W>x<H>/NNNN.ppm     binary P6, exactly W x H, in the order of the sorted source names:
        kodak   768x512 (portrait pictures turned), 512x512 (centre crop)
        div2k, clic   512x512, 1280x720, 1920x1080 (centre crops of the pictures large enough, portrait turned), and
                3840x2160 / 7680x4320 as mosaics of 2 x 2 / 4 x 4 consecutive 1920x1080 crops: real photographs at
                those sizes without upscaling (a mosaic has seams; its blocks are a photograph's)
"""
import glob
import os
import sys

from PIL import Image


def landscape(im):
    im = im.convert("RGB")
    return im.transpose(Image.Transpose.ROTATE_90) if im.height > im.width else im


def crop(im, w, h):
    if im.width < w or im.height < h:
        return None
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def save(im, dst, name, w, h, k):
    d = os.path.join(dst, name, f"{w}x{h}")
    os.makedirs(d, exist_ok=True)
    im.save(os.path.join(d, f"{k:04d}.ppm"))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    sets = {"kodak": sorted(glob.glob(os.path.join(src, "kodak", "*.png"))),
            "div2k": sorted(glob.glob(os.path.join(src, "DIV2K_valid_HR", "*.png"))),
            "clic": sorted(glob.glob(os.path.join(src, "clic_pro_valid", "**", "*.png"), recursive=True))}
    for name, files in sets.items():
        counts = {}
        hd = []
        for path in files:
            im = landscape(Image.open(path))
            sizes = [(768, 512), (512, 512)] if "kodak" == name else [(512, 512), (1280, 720), (1920, 1080)]
            for w, h in sizes:
                c = im if (w, h) == im.size else crop(im, w, h)
                if c is None:
                    continue
                k = counts.get((w, h), 0)
                save(c, dst, name, w, h, k)
                counts[(w, h)] = k + 1
                if (1920, 1080) == (w, h):
                    hd.append(c)
        for (w, h), n in (((3840, 2160), 2), ((7680, 4320), 4)):
            for k in range(len(hd) // (n * n)):
                m = Image.new("RGB", (w, h))
                for j in range(n * n):
                    m.paste(hd[k * n * n + j], ((j % n) * 1920, (j // n) * 1080))
                save(m, dst, name, w, h, k)
                counts[(w, h)] = k + 1
        print(name, len(files), "pictures:", ", ".join(f"{w}x{h} {n}" for (w, h), n in sorted(counts.items())))


if __name__ == "__main__":
    main()
