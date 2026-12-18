"""Graphs of the decoder benchmark (tst/decoder_bench.cpp, step D4) by image size, as py/plots.py for the encoder.

    python py/plots_decoder.py data/h100/hjpg_<job>.log [more logs] [--csv data/h100/decoder_sweep.csv] [--out data/h100]

Reads the 'best,<op>,<width>,<height>,<batch>,<quality>,ms,...' and 'parse,...' lines, writes one CSV (one row per
op, size, batch and quality, with nvJPEG hardware's time beside each, jpeggpu's beside hjpg_planes (both stop at
the Y / Cb / Cr planes) and the host parse time of the batch) and
draws, one panel per batch, as PNG and SVG:
    decoder_sweep_throughput   Gpixel/s by image size: hjpg end to end (decoder_t: host files -> device RGB, the
                               host parse included, as nvJPEG's calls), hjpg (D2 + D3, files in device memory), hjpg + the files'
                               copy from host memory, nvJPEG hardware (NVJPG engines), nvJPEG on CUDA (the best of
                               its batched, gpu and hybrid paths), jpeggpu (tst/jpeggpu: Y / Cb / Cr planes, no
                               upsampling or colour); q75 solid, q95 dashed
    decoder_sweep_speedup      nvJPEG hardware's time / the decoder's (> 1: faster than the hardware decoder)
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# validated categorical slots (blue, aqua, orange, violet, magenta), each with its own marker; one line style per quality
OPS = [("hjpg_e2e", "hjpg end to end (host files -> RGB, one CPU thread)", "#1b3a8a", "P"),
       ("hjpg", "hjpg (D2 + D3)", "#257de0", "o"),
       ("hjpg_h2d", "hjpg + copy of the files to the GPU", "#00b894", "s"),
       ("hardware", "nvJPEG hardware (NVJPG)", "#f47230", "^"),
       ("nvjpeg_cuda", "nvJPEG CUDA (best of batched, gpu, hybrid)", "#6a4ce2", "D"),
       ("jpeggpu", "jpeggpu (planes only, one image per call)", "#d6336c", "v")]
CUDA_PATHS = ("batched", "gpu", "hybrid")
QUALITY_STYLE = {75: "-", 95: "--"}
FIELDS = ["width", "height", "megapixels", "batch", "quality", "decoder", "ms", "images_per_s", "gpix_per_s",
          "jpeg_mb_per_s", "bytes_per_image", "hardware_ms", "speedup_vs_hardware", "jpeggpu_ms", "speedup_vs_jpeggpu",
          "parse_ms"]


def read_logs(paths):
    """(op, w, h, batch, quality) -> the best line's fields; (w, h, batch, quality) -> parse ms (the last log wins)"""
    best, parse = {}, {}
    for path in paths:
        with open(path, newline="") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 8 and "best" == p[0]:
                    kv = dict(zip(p[6::2], p[7::2]))
                    best[(p[1], int(p[2]), int(p[3]), int(p[4]), int(p[5]))] = {
                        k: float(v) for k, v in kv.items() if v.replace(".", "", 1).isdigit()}
                elif len(p) >= 7 and "parse" == p[0]:
                    parse[(int(p[1]), int(p[2]), int(p[3]), int(p[4]))] = float(p[6])
    # nvJPEG on CUDA: the fastest of its three paths per configuration
    for key in {k[1:] for k in best}:
        paths = [best[(o,) + key] for o in CUDA_PATHS if (o,) + key in best]
        if paths:
            best[("nvjpeg_cuda",) + key] = min(paths, key=lambda v: v["ms"])
        # jpeggpu to RGB: its time to the planes plus hjpg's colour kernel alone on the same pictures' planes
        jg, col = best.get(("jpeggpu",) + key), best.get(("colour",) + key)
        if jg and col:
            w, h, b, _ = key
            ms = jg["ms"] + col["ms"]
            best[("jpeggpu_colour",) + key] = {"ms": ms, "images_per_s": b / ms * 1e3, "gpix_per_s": w * h * b / ms * 1e-6,
                                               "jpeg_mb_per_s": jg["jpeg_mb_per_s"] * jg["ms"] / ms,
                                               "bytes_per_image": jg["bytes_per_image"]}
    return best, parse


def to_rows(best, parse):
    rows = []
    for (op, w, h, b, q), v in sorted(best.items(), key=lambda kv: (kv[0][1] * kv[0][2], kv[0][3], kv[0][4], kv[0][0])):
        ref = best.get(("hardware", w, h, b, q))
        jg = best.get(("jpeggpu", w, h, b, q))
        rows.append({"width": w, "height": h, "megapixels": round(w * h / 1e6, 4), "batch": b, "quality": q,
                     "decoder": op, "ms": v["ms"], "images_per_s": v["images_per_s"], "gpix_per_s": v["gpix_per_s"],
                     "jpeg_mb_per_s": v["jpeg_mb_per_s"], "bytes_per_image": int(v["bytes_per_image"]),
                     "hardware_ms": ref["ms"] if ref else "",
                     "speedup_vs_hardware": round(ref["ms"] / v["ms"], 3) if ref else "",
                     "jpeggpu_ms": jg["ms"] if jg else "",
                     # jpeggpu writes planes: compared with the other decoders to planes only
                     "speedup_vs_jpeggpu": round(jg["ms"] / v["ms"], 3)
                     if jg and op in ("hjpg_planes", "hardware_yuv", "batched_yuv") else "",
                     "parse_ms": parse.get((w, h, b, q), "")})
    return rows


def size_label(w, h):
    return {(3840, 2160): "4K", (7680, 4320): "8K", (1920, 1080): "1080p", (1280, 720): "720p",
            (2560, 1440): "1440p"}.get((w, h), f"{w}x{h}")


def draw(rows, out, kind):
    batches = sorted({r["batch"] for r in rows})
    sizes = sorted({(r["width"], r["height"]) for r in rows}, key=lambda s: s[0] * s[1])
    x_of = {s: s[0] * s[1] / 1e6 for s in sizes}
    fig, axes = plt.subplots(1, len(batches), figsize=(19.2, 7.2), dpi=100, sharey=("throughput" == kind))
    axes = [axes] if 1 == len(batches) else list(axes)
    data = defaultdict(dict)
    for r in rows:
        y = r["gpix_per_s"] if "throughput" == kind else r["speedup_vs_hardware"]
        if "" != y:
            data[(r["decoder"], r["batch"], r["quality"])][(r["width"], r["height"])] = y
    shown = [o for o in OPS if not ("speedup" == kind and "hardware" == o[0])]
    for ax, b in zip(axes, batches):
        for op, _, c, marker in shown:
            for q, style in QUALITY_STYLE.items():
                pts = data.get((op, b, q))
                if not pts:
                    continue
                xs = [s for s in sizes if s in pts]
                ax.plot([x_of[s] for s in xs], [pts[s] for s in xs], color=c, linestyle=style, linewidth=2,
                        marker=marker, markersize=7)
        ax.set_yscale("log", base=2)
        if "speedup" == kind:
            ax.axhline(1.0, color="gray", linestyle=":", linewidth=2.5)
            ticks = [1 / 64, 1 / 16, 1 / 4, 1 / 2, 1, 2, 4, 8]
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{t:g}x" if t >= 1 else f"1/{round(1 / t)}x" for t in ticks])
        ax.set_xscale("log", base=2)
        ax.set_xticks([x_of[s] for s in sizes])
        ax.set_xticklabels([size_label(*s) for s in sizes], rotation=90)
        ax.minorticks_off()
        ax.grid(True, which="major", alpha=0.3)
        ax.set_title(f"batch {b}")
        ax.set_xlabel("image size (x: megapixels, log scale)")
    axes[0].set_ylabel("Gpixel / s (higher is better, log scale)" if "throughput" == kind else
                       "speedup: nvJPEG hardware time / decoder time (> 1: faster)")
    handles = [Line2D([0], [0], color=c, linewidth=2, marker=m) for _, _, c, m in shown]
    labels = [name for _, name, _, _ in shown]
    handles += [Line2D([0], [0], color="black", linestyle=s, linewidth=2) for s in QUALITY_STYLE.values()]
    labels += [f"quality {q}" for q in QUALITY_STYLE]
    if "speedup" == kind:
        handles.append(Line2D([0], [0], color="gray", linestyle=":", linewidth=2.5))
        labels.append("nvJPEG hardware = 1")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(labels), frameon=False)
    title = ("JPEG decoding throughput on the H100 by image size (4:2:0 files from nvJPEG's encoder)"
             if "throughput" == kind else "Decoder speedup over nvJPEG's hardware decoder on the H100 by image size")
    fig.suptitle(title, y=0.985, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"decoder_sweep_{kind}.{ext}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--csv", default=os.path.join(REPO, "data", "h100", "decoder_sweep.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "h100"))
    a = ap.parse_args()
    rows = to_rows(*read_logs(a.logs))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for kind in ("throughput", "speedup"):
        draw(rows, a.out, kind)
    print(f"{len(rows)} rows -> {a.csv}; graphs in {a.out}")


if __name__ == "__main__":
    main()
