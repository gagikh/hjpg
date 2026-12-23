#!/usr/bin/env python3
"""Figures of the paper: throughput against image size, from the measured CSVs.
    python paper/tools/make_figures.py   ->  paper/figures/sweep_{encoder,decoder_rgb,decoder_planes}.pdf
(a) encoder.pdf          ours (steps 2-4), ours fused, nvJPEG (CUDA encoder), GPUJPEG (data/h100/size_sweep.csv)
(b) decoder_rgb.pdf      to interleaved RGB: ours end to end (host files in, one CPU thread: parse, upload, D2, D3),
                         ours' GPU part (files already in device memory), nvJPEG hardware (NVJPG engines), nvJPEG on CUDA (best of batched /
                         gpu / hybrid), jpeggpu followed by our colour kernel (data/h100/decoder_sweep.csv)
(c) decoder_planes.pdf   to the Y/Cb/Cr planes (no upsampling or colour): ours (GPU part, files in device memory), nvJPEG hardware and batched CUDA with
                         NVJPEG_OUTPUT_YUV, jpeggpu
Gpixel/s against the image size (ticks at the named sizes; 1024x768 and 2560x1440 are points between them), 2 x 2 panels (batch 1 / 64, quality 75 / 95); one full-width figure each.
Colours: the categorical slots of py/plots.py and py/plots_decoder.py, each series with its own marker.
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "paper", "figures")
# ours strong blue (drawn on top), nvJPEG orange / dark red, GPUJPEG and jpeggpu violet; the fused encoder (slower)
# is left out here and given in the paper's negative results
ENC = [("unfused", "ours", "#1f6fd1", "o"), ("nvjpeg", "nvJPEG (CUDA)", "#f47230", "^"),
       ("nvjpeg_threads", "nvJPEG, 4 host threads", "#8c1c13", "s"), ("gpujpeg", "GPUJPEG", "#6a4ce2", "D")]
RGB = [("hjpg_e2e", "ours, end to end", "#1f6fd1", "o"), ("hjpg", "ours, GPU part", "#7fb2ee", "P"),
       ("hardware", "nvJPEG hardware", "#f47230", "^"),
       ("nvjpeg_cuda", "nvJPEG CUDA", "#8c1c13", "s"), ("jpeggpu_colour", "jpeggpu + our colour", "#6a4ce2", "D")]
PLANES = [("hjpg_planes", "ours", "#1f6fd1", "o"), ("hardware_yuv", "nvJPEG hardware", "#f47230", "^"),
          ("batched_yuv", "nvJPEG CUDA (batched)", "#8c1c13", "s"), ("jpeggpu", "jpeggpu", "#6a4ce2", "D")]
# the measured sizes, by pixels per image (megapixels) and name
SIZE_TICKS = [(256 * 256 / 1e6, "256$^2$"), (512 * 512 / 1e6, "512$^2$"),
              (1920 * 1080 / 1e6, "1080p"), (3840 * 2160 / 1e6, "4K"), (7680 * 4320 / 1e6, "8K")]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9})


def load(name, key):
    """Gpixel/s by (op, batch, quality): the medians of make_tables.median_tables() where there are any (the tables'
    values), else the CSV's best rounds"""
    import make_tables  # noqa: E402 (same folder)
    enc, dec = make_tables.median_tables()
    med = (enc if "encoder" == key else dec) or {}
    pts = {}
    with open(os.path.join(ROOT, "data", "h100", name)) as f:
        for r in csv.DictReader(f):
            k = (r[key], int(r["width"]), int(r["height"]), int(r["batch"]), int(r["quality"]))
            pts[k] = float(r["gpix_per_s"])
    for k, ms in med.items():
        pts[k] = k[1] * k[2] * k[3] / ms * 1e-6
    data = defaultdict(list)
    for (op, w, h, b, q), g in pts.items():
        data[(op, b, q)].append((w * h / 1e6, g))
    return data


def figure(name, key, series, path):
    """2 x 2 panels: rows batch 1 / 64, columns quality 75 / 95; four series per panel, one colour and marker each"""
    data = load(name, key)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.9), sharex=True)
    # rows batch 1 / 64, columns quality 75 / 95
    handles = []
    for row, batch in enumerate((1, 64)):
        for col, q in enumerate((75, 95)):
            ax = axes[row][col]
            for op, label, colour, marker in series:
                pts = sorted(data.get((op, batch, q), []))
                if not pts:
                    continue
                ours = series[0][0] == op
                line, = ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=colour, marker=marker,
                                markersize=6 if ours else 5, linewidth=2.2 if ours else 1.5, zorder=3 if ours else 2,
                                label=label, markeredgecolor="white", markeredgewidth=0.6)
                if 0 == row and 0 == col:
                    handles.append(line)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"batch {batch}, quality {q}")
            # the x axis is the image size: ticks at the measured sizes, named, on every panel
            ax.set_xticks([mp for mp, _ in SIZE_TICKS])
            ax.set_xticklabels([name for _, name in SIZE_TICKS])
            ax.minorticks_off()
            ax.tick_params(axis="x", labelbottom=True)
            ax.grid(True, which="major", color="#dddddd", linewidth=0.5)
            ax.set_xlabel("image size (log scale)")
            if 0 == col:
                ax.set_ylabel("Gpixel/s (higher is better)")
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 3 if len(handles) > 4 else 4), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0.01, 0, 1, 0.93 if len(handles) > 4 else 0.95))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    print("wrote", path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figure("size_sweep.csv", "encoder", ENC, os.path.join(OUT, "sweep_encoder.pdf"))
    figure("decoder_sweep.csv", "decoder", RGB, os.path.join(OUT, "sweep_decoder_rgb.pdf"))
    figure("decoder_sweep.csv", "decoder", PLANES, os.path.join(OUT, "sweep_decoder_planes.pdf"))
