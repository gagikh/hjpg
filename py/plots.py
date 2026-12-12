"""Graphs of the encoder benchmark (tst/benchmark.cpp) by image size, in the style of gemm's py/plots.py.

    python py/plots.py data/h100/hjpg_<job>.log [more logs] [--csv data/h100/size_sweep.csv] [--out data/h100]

Reads the 'best,<op>,<width>,<height>,<batch>,<quality>,ms,...' lines of test_benchmark's output (best of its
rounds, after its cool-down protocol) and of gpujpeg_bench (GPUJPEG, timed the same way on the same pictures),
writes them as one CSV (one row per op, size, batch and quality, with nvJPEG's time and bytes beside each)
and draws, one panel per batch, as PNG and SVG:
    size_sweep_throughput   Gpixel/s by image size: hjpg (unfused, the default), hjpg fused, nvJPEG,
                            GPUJPEG; q75 solid, q95 dashed
    size_sweep_speedup      nvJPEG's time / the encoder's by image size (> 1: faster than nvJPEG); the nvJPEG = 1 line dotted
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
# one colour per encoder (validated categorical slots: blue, aqua, orange, violet; each also has its own marker),
# one line style per quality
OPS = [("unfused", "hjpg (default: steps 2, 3, 4)", "#257de0", "o"),
       ("fused", "hjpg fused (step 5)", "#00b894", "s"),
       ("nvjpeg", "nvJPEG", "#f47230", "^"),
       ("gpujpeg", "GPUJPEG 0.28 (one image per call)", "#6a4ce2", "D")]
QUALITY_STYLE = {75: "-", 95: "--"}
FIELDS = ["width", "height", "megapixels", "batch", "quality", "encoder", "ms", "images_per_s", "gpix_per_s",
          "rgb_gb_per_s", "bytes_per_image", "nvjpeg_ms", "nvjpeg_bytes_per_image", "speedup_vs_nvjpeg"]


def read_logs(paths):
    """(op, width, height, batch, quality) -> the best line's fields (the last log wins)"""
    out = {}
    for path in paths:
        with open(path, newline="") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) < 8 or "best" != p[0]:
                    continue
                kv = dict(zip(p[6::2], p[7::2]))
                out[(p[1], int(p[2]), int(p[3]), int(p[4]), int(p[5]))] = {k: float(v) for k, v in kv.items()
                                                                           if v.replace(".", "", 1).isdigit()}
    return out


def to_rows(best):
    rows = []
    for (op, w, h, b, q), v in sorted(best.items(), key=lambda kv: (kv[0][1] * kv[0][2], kv[0][3], kv[0][4], kv[0][0])):
        ref = best.get(("nvjpeg", w, h, b, q))
        rows.append({"width": w, "height": h, "megapixels": round(w * h / 1e6, 4), "batch": b, "quality": q,
                     "encoder": op, "ms": v["ms"], "images_per_s": v["images_per_s"], "gpix_per_s": v["gpix_per_s"],
                     "rgb_gb_per_s": v["rgb_gb_per_s"], "bytes_per_image": int(v["bytes_per_image"]),
                     "nvjpeg_ms": ref["ms"] if ref else "", "nvjpeg_bytes_per_image": int(ref["bytes_per_image"]) if ref else "",
                     "speedup_vs_nvjpeg": round(ref["ms"] / v["ms"], 3) if ref else ""})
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
        y = r["gpix_per_s"] if "throughput" == kind else r["speedup_vs_nvjpeg"]
        if "" != y:
            data[(r["encoder"], r["batch"], r["quality"])][(r["width"], r["height"])] = y
    for ax, b in zip(axes, batches):
        for op, _, c, marker in OPS:
            if "speedup" == kind and "nvjpeg" == op:
                continue
            for q, style in QUALITY_STYLE.items():
                pts = data.get((op, b, q))
                if not pts:
                    continue
                xs = [s for s in sizes if s in pts]
                ax.plot([x_of[s] for s in xs], [pts[s] for s in xs], color=c, linestyle=style, linewidth=2,
                        marker=marker, markersize=7)
        if "speedup" == kind:
            ax.axhline(1.0, color="gray", linestyle=":", linewidth=2.5)
            ax.set_yscale("log", base=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([x_of[s] for s in sizes])
        ax.set_xticklabels([size_label(*s) for s in sizes], rotation=90)
        ax.minorticks_off()
        missing = [s for s in sizes if not any(s in data.get(("unfused", b, q), {}) for q in QUALITY_STYLE)]
        if missing:
            ax.text(0.98, 0.02, "hjpg, nvJPEG not run: " + ", ".join(size_label(*s) for s in missing) + " (memory)",
                    transform=ax.transAxes, ha="right", va="bottom", color="dimgray")
        ax.grid(True, which="major", alpha=0.3)
        ax.set_title(f"batch {b}")
        ax.set_xlabel("image size (x: megapixels, log scale)")
        if "speedup" == kind:
            ticks = [0.5, 1, 2, 4, 8, 16, 32, 64]
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{t:g}x" for t in ticks])
    axes[0].set_ylabel("Gpixel / s (higher is better)" if "throughput" == kind else
                       "speedup: nvJPEG time / encoder time (> 1: faster than nvJPEG)")
    handles = [Line2D([0], [0], color=c, linewidth=2, marker=m) for op, _, c, m in OPS
               if not ("speedup" == kind and "nvjpeg" == op)]
    labels = [name for op, name, _, _ in OPS if not ("speedup" == kind and "nvjpeg" == op)]
    handles += [Line2D([0], [0], color="black", linestyle=s, linewidth=2) for s in QUALITY_STYLE.values()]
    labels += [f"quality {q}" for q in QUALITY_STYLE]
    if "speedup" == kind:
        handles.append(Line2D([0], [0], color="gray", linestyle=":", linewidth=2.5))
        labels.append("nvJPEG = 1")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(labels), frameon=False)
    title = ("JPEG encoding throughput on the H100 by image size" if "throughput" == kind else
             "Speedup over nvJPEG on the H100 by image size")
    fig.suptitle(title, y=0.985, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"size_sweep_{kind}.{ext}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--csv", default=os.path.join(REPO, "data", "h100", "size_sweep.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "h100"))
    a = ap.parse_args()
    rows = to_rows(read_logs(a.logs))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for kind in ("throughput", "speedup"):
        draw(rows, a.out, kind)
    print(f"{len(rows)} rows -> {a.csv}; graphs in {a.out}")


if __name__ == "__main__":
    main()
