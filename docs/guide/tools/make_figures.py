#!/usr/bin/env python3
"""Figures of the hjpg developer guide (docs/guide/figures/*.pdf), as hfft's docs/guide/tools/make_arch.py.

    python3 docs/guide/tools/make_figures.py            (from the repository root; about 30 s)

Every number drawn is computed here or read from the repository: the Huffman and quantization tables from a
JPEG that Pillow writes (py/jpeg_enc_model.pillow_tables, as the models do), the test picture of app/jpeg_model.py,
the H100 results from data/h100/*.log and the model outputs from py/*.json. Nothing in py/ or app/ is changed;
the script only imports from them (no .pyc is written).
"""
import glob
import io
import json
import os
import re
import sys

sys.dont_write_bytecode = True

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

GUIDE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(GUIDE))
OUT = os.path.join(GUIDE, "figures")
sys.path.insert(0, os.path.join(ROOT, "py"))
sys.path.insert(0, os.path.join(ROOT, "app"))
from jpeg_model import ZIGZAG, synthetic_image  # noqa: E402
from dct_core import dct_matrix  # noqa: E402
from jpeg_enc_model import (pillow_tables, canonical_codes, block_codes, mcu_blocks, quantize,  # noqa: E402
                            symbols, size_cat, extra_bits)

plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
# hfft's palette
C_SM, C_GPC, C_L2, C_DRAM, C_NET = "#4e79a7", "#a0cbe8", "#f28e2b", "#e15759", "#b07aa1"
C_REG, C_SMEM, C_TC, C_TMA = "#59a14f", "#edc948", "#4e79a7", "#9c755f"
C_Y, C_CB, C_CR = "#7f7f7f", "#4e79a7", "#e15759"
TAB = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f",
       "#bab0ac"]
C = dct_matrix(8)
QUALITY = 75


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def box(ax, x, y, w, h, text="", color="#ffffff", alpha=1.0, fs=6.5, lw=0.5, tc="black", ls="-", **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="black", linewidth=lw, alpha=alpha,
                           linestyle=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, **kw)


def arrow(ax, p0, p1, color="black", lw=0.8, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=6, color=color, lw=lw, **kw))


def blank(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")


def grid8(ax, m, cmap="gray", vmin=None, vmax=None, fmt=None, fs=4.2, title=None, tcolor=None):
    ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if fmt:
        lim = max(abs(vmin if vmin is not None else m.min()), abs(vmax if vmax is not None else m.max()), 1e-9)
        for r in range(m.shape[0]):
            for c in range(m.shape[1]):
                v = m[r, c]
                col = tcolor or ("white" if abs(v) > 0.6 * lim and cmap != "Greys" else "black")
                ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=fs, color=col)
    if title:
        ax.set_title(title, fontsize=7)


# ------------------------------------------------------------------ shared data
TABLES = {}


def tables(q):
    if q not in TABLES:
        qt, ht = pillow_tables(q)
        TABLES[q] = (qt, ht)
    return TABLES[q]


IMG = synthetic_image()
QT, HT = tables(QUALITY)
DC_CODES = [canonical_codes(*HT[(0, 0)]), canonical_codes(*HT[(0, 1)])]
AC_CODES = [canonical_codes(*HT[(1, 0)]), canonical_codes(*HT[(1, 1)])]


def ycc(rgb):
    r, g, b = [rgb[..., i].astype(float) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def dct2(x):
    return C @ x @ C.T


def round_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def pick_block():
    """A luma block of the test picture with a dozen nonzero coefficients and a zero run, at QUALITY."""
    y = ycc(IMG)[0]
    q = QT[0].reshape(8, 8)
    best = None
    for by in range(0, y.shape[0] // 8):
        for bx in range(0, y.shape[1] // 8):
            x = np.round(y[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8]) - 128
            qq = round_away(dct2(x) / q)
            zz = qq.ravel()[ZIGZAG]
            nz = np.flatnonzero(zz[1:]) + 1
            if len(nz) < 2:
                continue
            gaps = np.diff(np.concatenate([[0], nz])) - 1
            score = abs(len(nz) - 11) + (0 if gaps.max() >= 3 else 5) + (0 if nz[-1] < 40 else 3)
            if best is None or score < best[0]:
                best = (score, by, bx, x, qq)
    return best[1:]


BY, BX, XB, QB = pick_block()


def codes_of(zz, pred, t=0):
    """(kind, position, value, code, length, extra, extra length) per symbol of a block, as block_codes."""
    out = []
    diff = int(zz[0]) - pred
    s = size_cat(diff)
    c, L = DC_CODES[t][s]
    out.append(("DC", 0, diff, c, L, extra_bits(diff, s) if s else 0, s, s))
    last = 63
    while last > 0 and zz[last] == 0:
        last -= 1
    run = 0
    for k in range(1, last + 1):
        v = int(zz[k])
        if 0 == v:
            run += 1
            continue
        while run > 15:
            c, L = AC_CODES[t][0xF0]
            out.append(("ZRL", k, 0, c, L, 0, 0, 0xF0))
            run -= 16
        s = size_cat(v)
        rs = (run << 4) | s
        c, L = AC_CODES[t][rs]
        out.append(("AC", k, v, c, L, extra_bits(v, s), s, rs))
        run = 0
    if last < 63:
        c, L = AC_CODES[t][0x00]
        out.append(("EOB", last, 0, c, L, 0, 0, 0))
    return out


def bits(c, L):
    return format(c, "0{}b".format(L)) if L else ""


# ================================================================== JPEG chapter
def fig_pipeline_enc():
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    blank(ax, 0, 33, 0, 10.5)
    steps = [("RGB\n8 bit", "#dddddd"), ("YCbCr\n(libjpeg\nintegers)", C_SMEM), ("4:2:0\nCb, Cr\n2x2 mean", C_SMEM),
             ("8x8\nblocks\n-128", C_SMEM), ("DCT\n$C X C^T$", C_TC), ("quantize\nround($Y/q$)", C_TC),
             ("zigzag", C_TC), ("Huffman\n(run, size)\nDC diff", C_REG), ("stuffing,\nRST, headers", C_L2),
             ("JFIF\nfile", "#dddddd")]
    w, gap = 2.75, 0.55
    for i, (t, col) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        box(ax, x, 5.6, w, 3.4, t, color=col, alpha=0.55, fs=5.8)
        if i:
            arrow(ax, (x - gap, 7.3), (x, 7.3), lw=0.6)
    ax.text(16.5, 10.1, "one 16x16 MCU: 768 B of RGB -> 6 blocks -> 384 coefficients -> ~80 B of bits",
            ha="center", fontsize=6.3)

    def bracket(i0, i1, y, text, col):
        x0 = 0.2 + i0 * (w + gap)
        x1 = 0.2 + i1 * (w + gap) + w
        box(ax, x0, y, x1 - x0, 1.25, text, color=col, alpha=0.3, fs=5.6)
    bracket(0, 3, 3.7, "step 2: TMA, edges, colour, 4:2:0", C_SMEM)
    bracket(4, 6, 3.7, "steps 1-2: one GEMM", C_TC)
    bracket(7, 7, 3.7, "step 3", C_REG)
    bracket(8, 9, 3.7, "step 4: assembly", C_L2)
    bracket(0, 9, 2.0, "step 5: one fused persistent kernel (planned);  step 6: timing against nvJPEG (planned)",
            "#eeeeee")
    ax.text(0.2, 0.9, "lossy: 4:2:0 (chroma resolution) and quantization (rounding).  "
            "Everything else is exactly invertible.", fontsize=6, style="italic")
    save(fig, "pipeline_enc.pdf")


def fig_colour420():
    Y, Cb, Cr = ycc(IMG)
    fig, axs = plt.subplots(1, 7, figsize=(6.7, 1.45), gridspec_kw={"width_ratios": [1.33, 1.33, 1.33, 1.33, 1, 1, 1.1]})
    axs[0].imshow(IMG, interpolation="nearest")
    axs[0].set_title("RGB test picture", fontsize=6.2)
    for a, (m, t) in zip(axs[1:4], ((Y, "Y: luma"), (Cb, "Cb: blue $-$ luma"), (Cr, "Cr: red $-$ luma"))):
        a.imshow(m, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        a.set_title(t, fontsize=6.2)
    y0, x0, n = 400 * 384 // 512 - 24, 312, 24          # zoom on an edge of the dark rectangle
    y0 = 196
    z = Cr[y0:y0 + n, x0:x0 + n]
    z2 = np.kron(z.reshape(n // 2, 2, n // 2, 2).mean((1, 3)), np.ones((2, 2)))
    lo, hi = z.min(), z.max()
    axs[4].imshow(z, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    axs[4].set_title("Cr, 24x24 zoom", fontsize=6.2)
    axs[5].imshow(z2, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    axs[5].set_title("after 4:2:0", fontsize=6.2)
    axs[1].add_patch(Rectangle((x0, y0), n, n, fill=False, edgecolor="red", lw=0.6))
    axs[3].add_patch(Rectangle((x0, y0), n, n, fill=False, edgecolor="red", lw=0.6))
    a = axs[6]
    blank(a, 0, 10, 0, 10)
    for i in range(4):
        box(a, (i & 1) * 2.4 + 0.2, 7.4 - (i >> 1) * 2.4, 2.4, 2.4, "Y%d%d" % (i >> 1, i & 1), color=C_Y,
            alpha=0.35, fs=6)
    box(a, 5.6, 7.4, 2.0, 2.0, "Cb", color=C_CB, alpha=0.45, fs=6)
    box(a, 5.6, 4.9, 2.0, 2.0, "Cr", color=C_CR, alpha=0.45, fs=6)
    a.text(5.0, 3.2, "16x16 px =\n4 Y + Cb + Cr\n= 384 values", ha="center", va="top", fontsize=5.2)
    a.set_title("MCU (4:2:0)", fontsize=6.2)
    for a in axs[:6]:
        a.set_xticks([])
        a.set_yticks([])
    save(fig, "colour420.pdf")


def fig_dct_basis():
    fig = plt.figure(figsize=(6.4, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.12)
    a = fig.add_subplot(gs[0])
    m = np.ones((8 * 9 - 1, 8 * 9 - 1)) * np.nan
    for u in range(8):
        for v in range(8):
            m[u * 9:u * 9 + 8, v * 9:v * 9 + 8] = np.outer(C[u], C[v])
    a.imshow(m, cmap="gray", interpolation="nearest")
    a.set_xticks([4 + 9 * v for v in range(8)])
    a.set_xticklabels([str(v) for v in range(8)], fontsize=5.5)
    a.set_yticks([4 + 9 * u for u in range(8)])
    a.set_yticklabels([str(u) for u in range(8)], fontsize=5.5)
    a.set_xlabel("$v$ (horizontal frequency)", fontsize=6.5)
    a.set_ylabel("$u$ (vertical frequency)", fontsize=6.5)
    a.set_title("the 64 basis images (outer products of rows $u$, $v$ of $C$)", fontsize=6.3)
    a = fig.add_subplot(gs[1])
    x = np.arange(8)
    xf = np.linspace(-0.5, 7.5, 200)
    for u in range(8):
        off = -u * 0.95
        a.plot(xf, off + 0.42 * np.cos(np.pi * (2 * xf + 1) * u / 16) * (1 if u else 0.7), color=TAB[u % 10],
               lw=0.6)
        a.plot(x, off + C[u] * (0.42 / np.sqrt(2 / 8)), "o", ms=2.2, color=TAB[u % 10])
        a.text(-0.9, off, "$u=%d$" % u, fontsize=5.8, ha="right", va="center")
    a.set_xlim(-1.6, 7.7)
    a.set_yticks([])
    a.set_xticks(range(8))
    a.tick_params(labelsize=5.5)
    a.set_xlabel("sample $r$ (cell centres at $r + 1/2$)", fontsize=6.5)
    a.set_title("rows of $C$: $c_u\\cos(\\pi(2r+1)u/16)$, flat at both ends", fontsize=6.3)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    save(fig, "dct_basis.pdf")


def fig_block_example():
    q = QT[0].reshape(8, 8)
    Y = dct2(XB)
    rec = np.clip(np.round(C.T @ (QB * q) @ C) + 128, 0, 255)
    fig, axs = plt.subplots(1, 5, figsize=(6.7, 1.75))
    grid8(axs[0], XB, vmin=-128, vmax=127, fmt="{:.0f}", fs=3.6, title="pixels $-$ 128", tcolor="red")
    lim = np.abs(Y).max()
    grid8(axs[1], Y, cmap="RdBu_r", vmin=-lim, vmax=lim, fmt="{:.0f}", fs=3.6, title="DCT $Y = C X C^T$")
    grid8(axs[2], q, cmap="Greys", vmin=0, vmax=2 * q.max(), fmt="{:.0f}", fs=3.6,
          title="luma table, q%d" % QUALITY)
    l2 = max(np.abs(QB).max(), 1)
    grid8(axs[3], QB, cmap="RdBu_r", vmin=-l2, vmax=l2, fmt="{:.0f}", fs=3.8, title="round($Y/q$)")
    zz = np.argsort(ZIGZAG)                          # zigzag position of row-major index
    path = [divmod(int(ZIGZAG[j]), 8) for j in range(64)]
    axs[3].plot([p[1] for p in path], [p[0] for p in path], color="#59a14f", lw=0.45, alpha=0.8)
    err = rec - (XB + 128)
    grid8(axs[4], err, cmap="RdBu_r", vmin=-12, vmax=12, fmt="{:.0f}", fs=3.6, title="decoded $-$ original")
    fig.text(0.5, 0.0, "luma block (%d, %d) of the test picture: %d of 64 coefficients survive; "
             "green: the zigzag path" % (BY, BX, int(np.count_nonzero(QB))), ha="center", fontsize=6.3)
    del zz
    save(fig, "block_example.pdf")


def fig_energy():
    y = ycc(IMG)[0]
    H, W = y.shape
    blocks = (np.round(y) - 128).reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    coef = np.einsum("ur,brc,vc->buv", C, blocks, C).reshape(-1, 64)[:, ZIGZAG]
    e = coef[:, 1:] ** 2                              # AC energy only: the DC is coded anyway
    sel = e.sum(1) > 100.0                            # blocks with some detail
    cum = np.cumsum(e[sel], 1) / e[sel].sum(1, keepdims=True)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.0))
    a = axs[0]
    k = np.arange(1, 64)
    a.plot(k, cum.mean(0), color=C_SM, lw=1, label="mean")
    a.fill_between(k, np.percentile(cum, 25, 0), np.percentile(cum, 75, 0), color=C_SM, alpha=0.2,
                   label="25-75 %")
    a.set_xlabel("AC coefficients kept (zigzag order)")
    a.set_ylabel("fraction of AC energy")
    a.set_xlim(1, 63)
    a.set_ylim(0, 1.01)
    a.legend(fontsize=6, frameon=False, loc="lower right")
    a.set_title("energy compaction: %d luma blocks with detail" % int(sel.sum()), fontsize=6.5)
    a = axs[1]
    for i, qq in enumerate((50, 75, 95)):
        qt = tables(qq)[0][0]
        nz = np.count_nonzero(round_away(coef / qt[ZIGZAG][None, :]), 1)
        a.hist(nz, bins=np.arange(0, 66, 2), histtype="step", lw=0.9, color=TAB[i], label="q%d" % qq,
               density=True)
    a.set_xlabel("nonzero coefficients per luma block")
    a.set_ylabel("fraction of blocks")
    a.set_yscale("log")
    a.legend(fontsize=6, frameon=False)
    a.set_title("what quantization leaves for the entropy coder", fontsize=6.5)
    save(fig, "energy.pdf")


def fig_symbols():
    zz = QB.ravel()[ZIGZAG].astype(int)
    pred = int(zz[0]) - 3                            # an example predictor: DC difference 3
    syms = codes_of(zz, pred)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    blank(ax, -0.5, 64.5, -12.5, 3.2)
    for k in range(64):
        v = zz[k]
        box(ax, k, 0.6, 1, 1.4, "" if 0 == v else str(v), color=("#cccccc" if 0 == v else TAB[0]),
            alpha=(0.25 if 0 == v else 0.55), fs=4.3, lw=0.3)
        if 0 == k % 8:
            ax.text(k + 0.5, 2.35, str(k), fontsize=4.8, ha="center")
    ax.text(-0.5, 2.95, "zigzag position", fontsize=5.5)
    # symbols as a table and as a bit string
    y = -0.6
    cols = [0, 5.5, 13, 22, 32, 43, 52]
    heads = ["symbol", "position(s)", "value", "(run, size) byte", "Huffman code", "extra bits", "bits"]
    for c, h in zip(cols, heads):
        ax.text(c, y, h, fontsize=5.6, weight="bold", va="center")
    total = 0
    stream = []
    prev = 0
    for i, (kind, k, v, c, L, e, s, rs) in enumerate(syms):
        y = -1.5 - i * 0.78
        if kind == "AC":
            span = "%d..%d" % (prev + 1, k) if k > prev + 1 else str(k)
            prev = k
        elif kind == "DC":
            span = "0"
        elif kind == "ZRL":
            span = "%d..%d" % (prev + 1, prev + 16)
            prev += 16
        else:
            span = "%d..63" % (k + 1)
        valtxt = ("diff %+d" % v) if kind == "DC" else ("" if kind in ("EOB", "ZRL") else "%+d" % v)
        rstxt = ("size %d" % s) if kind == "DC" else "0x%02X = (%d, %d)" % (rs, rs >> 4, rs & 15)
        row = [kind, span, valtxt, rstxt, bits(c, L), bits(e, s), str(L + s)]
        for cc, t in zip(cols, row):
            ax.text(cc, y, t, fontsize=5.4, va="center", family="monospace" if cc in (32, 43) else "serif",
                    color=TAB[i % 10] if cc in (0, 32, 43) else "black")
        for ch in bits(c, L) + bits(e, s):
            stream.append((ch, i))
        total += L + s
    if y > -12:
        pass
    ax.text(58, -1.5, "%d bits\nfor %d nonzero\ncoefficients" % (total, int(np.count_nonzero(zz))), fontsize=5.6,
            va="top")
    save(fig, "symbols.pdf")
    return syms, stream


def fig_bitstream(syms):
    stream = []
    for i, (kind, k, v, c, L, e, s, rs) in enumerate(syms):
        for j, ch in enumerate(bits(c, L) + bits(e, s)):
            stream.append((ch, i, j < L))
    n = len(stream)
    per = 48
    rows = -(-n // per)
    fig, ax = plt.subplots(figsize=(6.5, 0.55 + 0.42 * rows + 0.5))
    blank(ax, -0.5, per + 0.5, -rows - 1.4, 1.2)
    for p, (ch, i, is_code) in enumerate(stream):
        r, c = divmod(p, per)
        box(ax, c, -r, 1, 0.82, ch, color=TAB[i % 10], alpha=(0.6 if is_code else 0.22), fs=5, lw=0.25,
            family="monospace")
    for b in range(0, rows * per, 8):
        r, c = divmod(b, per)
        ax.plot([c, c], [-r - 0.05, -r + 0.92], color="black", lw=0.9)
    ax.text(-0.5, 1.0, "the block's bits, MSB first; dark: Huffman code, light: extra bits; colour: symbol "
            "(previous figure); black ticks: byte boundaries", fontsize=5.6)
    ax.text(-0.5, -rows - 0.8, "Nothing separates symbols: the end of a code is found only by decoding it. "
            "Decoding is serial; encoding (lengths known first) is not.", fontsize=5.6, style="italic")
    save(fig, "bitstream.pdf")


def huffman_tree_xy(codes):
    """Leaves at in-order positions, internal nodes above the mean of their children."""
    leaves = sorted(codes.items(), key=lambda kv: (kv[1][0] << (16 - kv[1][1])))
    pos = {}
    for i, (sym, (c, L)) in enumerate(leaves):
        pos[bits(c, L)] = (i, -L, sym)
    nodes = {}

    def walk(prefix):
        if prefix in pos:
            nodes[prefix] = (pos[prefix][0], pos[prefix][1])
            return nodes[prefix][0]
        xs = []
        for b in "01":
            if any(k.startswith(prefix + b) for k in pos):
                xs.append(walk(prefix + b))
        x = float(np.mean(xs))
        nodes[prefix] = (x, -len(prefix))
        return x
    walk("")
    return pos, nodes


def fig_huffman():
    bitsl, vals = HT[(0, 0)]
    codes = DC_CODES[0]
    pos, nodes = huffman_tree_xy(codes)
    fig = plt.figure(figsize=(6.5, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.05)
    a = fig.add_subplot(gs[0])
    for pre, (x, y) in nodes.items():
        if pre:
            px, py = nodes[pre[:-1]]
            a.plot([px, x], [py, y], color="black", lw=0.5)
            a.text((px + x) / 2 + (0.15 if pre[-1] == "1" else -0.15), (py + y) / 2, pre[-1], fontsize=5,
                   color="#555555", ha="center", va="center")
    for pre, (x, y, sym) in pos.items():
        a.plot([x], [y], "s", ms=8, color=C_REG, alpha=0.6)
        a.text(x, y, str(sym), ha="center", va="center", fontsize=5.5)
        a.text(x, y - 0.55, pre, ha="center", va="top", fontsize=4.4, family="monospace", rotation=90)
    for pre, (x, y) in nodes.items():
        if pre not in pos:
            a.plot([x], [y], "o", ms=2.5, color="black")
    a.set_ylim(-11.2, 0.5)
    a.axis("off")
    a.set_title("standard luma DC table (Annex K.3) as a tree: leaf = size category of the DC difference", fontsize=6.3)
    a = fig.add_subplot(gs[1])
    blank(a, 0, 10, 0, 10)
    a.text(0, 9.6, "what the file stores (DHT segment):", fontsize=6.3, weight="bold")
    a.text(0, 8.8, "BITS (codes of length 1..16):", fontsize=5.8)
    a.text(0, 8.15, " ".join(str(b) for b in bitsl), fontsize=5.8, family="monospace")
    a.text(0, 7.4, "HUFFVAL (symbols, shortest first):", fontsize=5.8)
    a.text(0, 6.75, " ".join(str(v) for v in vals), fontsize=5.8, family="monospace")
    a.text(0, 5.9, "canonical rebuild (Annex C):", fontsize=5.8, weight="bold")
    a.text(0, 5.3, "code = 0; for L = 1..16:\n  BITS[L] symbols get code, code+1, ...\n  then code <<= 1",
           fontsize=5.6, family="monospace", va="top")
    a.text(0, 2.9, "Shorter codes for frequent symbols; no code is the\nprefix of another, so the bits need no "
           "separators.\nAC tables: 162 symbols (run, size), up to 16 bits.\n4 standard tables ~ 400 B in the "
           "file.", fontsize=5.6, va="top")
    save(fig, "huffman.pdf")


def fig_stuffing():
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    blank(ax, 0, 33, 0, 8.4)
    seq = [("..", "#ffffff", 0), ("3A", TAB[0], 0), ("FF", TAB[2], 0), ("00", TAB[2], 1), ("7C", TAB[0], 0),
           ("..", "#ffffff", 0), ("9B", TAB[0], 0), ("E7", TAB[0], 2), ("FF", C_L2, 3), ("D0", C_L2, 3),
           ("41", TAB[4], 0), ("..", "#ffffff", 0), ("FF", C_L2, 3), ("D9", C_L2, 3)]
    x = 0.4
    for t, col, kind in seq:
        box(ax, x, 4.4, 2.0, 1.6, t, color=col, alpha=(0.45 if kind else 0.3), fs=7, family="monospace",
            ls="--" if kind == 1 else "-")
        x += 2.25
    ax.text(0.4, 7.7, "entropy-coded bytes after stuffing and markers (restart interval R MCUs)", fontsize=6.5,
            weight="bold")
    ax.annotate("data byte FF: the encoder\nadds 00 (stuffing), so FF\nfollowed by non-zero is\nalways a marker",
                xy=(0.4 + 3 * 2.25 + 1.0, 4.35), xytext=(4.5, 0.2), fontsize=5.6,
                arrowprops=dict(arrowstyle="-", lw=0.4))
    ax.annotate("segment end: pad with\n1-bits to a byte (here the\nlow 3 bits of E7 = 111)",
                xy=(0.4 + 7 * 2.25 + 1.0, 4.35), xytext=(12.5, 0.2), fontsize=5.6,
                arrowprops=dict(arrowstyle="-", lw=0.4))
    ax.annotate("RST0 marker: DC predictors\nreset to 0, a decoder can\nstart here", xy=(0.4 + 8.5 * 2.25 + 1.0, 4.35),
                xytext=(20.0, 0.2), fontsize=5.6, arrowprops=dict(arrowstyle="-", lw=0.4))
    ax.annotate("EOI", xy=(0.4 + 12.5 * 2.25 + 1.0, 4.35), xytext=(29.5, 1.6), fontsize=5.6,
                arrowprops=dict(arrowstyle="-", lw=0.4))
    box(ax, 0.4, 6.3, 8.5 * 2.25 - 0.25, 0.8, "segment 0 (MCUs 0 .. R-1)", color=TAB[0], alpha=0.15, fs=5.8)
    box(ax, 0.4 + 10 * 2.25, 6.3, 2 * 2.25 - 0.25, 0.8, "segment 1", color=TAB[4], alpha=0.15, fs=5.8)
    save(fig, "stuffing.pdf")


def fig_jfif():
    buf = io.BytesIO()
    Image.fromarray(IMG).save(buf, "JPEG", quality=QUALITY, subsampling=2)
    d = buf.getvalue()
    segs = [("SOI", 2)]
    i = 2
    names = {0xE0: "APP0\nJFIF", 0xDB: "DQT", 0xC0: "SOF0", 0xC4: "DHT", 0xDA: "SOS", 0xDD: "DRI"}
    while i < len(d):
        m = d[i + 1]
        ln = (d[i + 2] << 8) | d[i + 3]
        segs.append((names.get(m, "FF%02X" % m), 2 + ln))
        i += 2 + ln
        if m == 0xDA:
            segs.append(("entropy-coded data", len(d) - i - 2))
            segs.append(("EOI", 2))
            break
    fig, ax = plt.subplots(figsize=(6.5, 1.5))
    blank(ax, 0, 33, 0, 5.5)
    x = 0.2
    hdr = sum(s for n, s in segs if n != "entropy-coded data")
    cols = {"SOI": C_L2, "EOI": C_L2, "DQT": C_SMEM, "DHT": C_REG, "SOF0": C_GPC, "SOS": C_GPC}
    for n, s in segs:
        if n == "entropy-coded data":
            w = 7.4
            box(ax, x, 2.2, w, 2.0, "%s\n%d B" % (n, s), color=TAB[0], alpha=0.3, fs=6)
        else:
            w = 2.15
            box(ax, x, 2.2, w, 2.0, "%s\n%d B" % (n, s), color=cols.get(n.split("\n")[0], "#dddddd"), alpha=0.45,
                fs=5.2)
        x += w + 0.12
    ax.text(0.2, 4.9, "the JFIF file of the test picture (512x384, q%d, 4:2:0, written by Pillow): %d B of headers, "
            "%d B in all" % (QUALITY, hdr, len(d)), fontsize=6.3)
    ax.text(0.2, 1.2, "SOF0: size, components, sampling (2x2, 1x1, 1x1), table ids.  SOS: component -> "
            "Huffman tables.  DQT: zigzag order.\nIn a batch (same size, one quality) every file has the same "
            "headers; only the entropy-coded data differs.", fontsize=5.6, va="top")
    save(fig, "jfif.pdf")


# ================================================================== decoding chapter
def fig_pipeline_dec():
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    blank(ax, 0, 33, 0, 8.2)
    steps = [("JFIF\nparse\nheaders", "#dddddd"), ("Huffman\ndecode\n(serial!)", C_REG), ("DC\nprefix sum", C_REG),
             ("un-zigzag", C_TC), ("dequantize\n$\\times q$", C_TC), ("IDCT\n$C^T Y C$", C_TC),
             ("+128,\nclamp", C_SMEM), ("upsample\nCb, Cr", C_SMEM), ("YCbCr\n-> RGB", C_SMEM)]
    w, gap = 3.05, 0.6
    for i, (t, col) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        box(ax, x, 3.8, w, 3.3, t, color=col, alpha=0.55, fs=6)
        if i:
            arrow(ax, (x - gap, 5.45), (x, 5.45), lw=0.6)
    box(ax, 0.2 + 3 * (w + gap), 1.6, 3 * w + 2 * gap, 1.4,
        "one GEMM: $X = Q\\,B'$,  $B' = \\mathrm{diag}(q)\\,(C\\otimes C)$", color=C_TC, alpha=0.25, fs=5.8)
    box(ax, 0.2 + 1 * (w + gap), 1.6, 2 * w + gap, 1.4, "parallel: restart\nsegments or self-sync",
        color=C_REG, alpha=0.25, fs=5.6)
    ax.text(0.2, 0.6, "H100: the NVJPG engines do all of this in hardware; nvJPEG's CUDA path and "
            "Weissenberger & Schmidt (2021) use the SMs.", fontsize=5.8, style="italic")
    save(fig, "pipeline_dec.pdf")


def fig_lookup():
    codes = AC_CODES[0]
    PEEK = 9
    covered = sum(1 for c, L in codes.values() if L <= PEEK)
    share = sum(2 ** (PEEK - L) for c, L in codes.values() if L <= PEEK) / 2 ** PEEK
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    blank(ax, 0, 33, 0, 8.6)
    first = bits(*codes[0x03])                       # (0, 3): a 4-bit code, then 3 value bits
    sample = first + "101" + "1101001110011"
    for i, ch in enumerate(sample):
        box(ax, 0.3 + i * 0.62, 6.3, 0.6, 0.9, ch, color=(TAB[1] if i < PEEK else "#eeeeee"),
            alpha=(0.75 if i < len(first) else 0.35), fs=5.5, family="monospace", lw=0.25)
    ax.text(0.3, 7.65, "1. peek the next %d bits (wherever the code ends)" % PEEK, fontsize=6)
    box(ax, 14.0, 0.4, 8.0, 6.7, "", color="#fafafa")
    ax.text(17.8, 6.65, "table: $2^{%d}$ = %d entries" % (PEEK, 2 ** PEEK), ha="center", fontsize=6)
    entries = [("000000000", "0x01 (0,1), L=2"), ("...", ""), (first + "0" * (PEEK - len(first)),
                                                               "0x03 (0,3), L=%d" % len(first)),
               (first + "1" * (PEEK - len(first)), "0x03 (0,3), L=%d" % len(first)), ("...", ""),
               ("111111111", "long code")]
    for i, (k, s) in enumerate(entries):
        ax.text(14.2, 5.7 - i * 0.95, k, fontsize=5.3, family="monospace", va="center")
        ax.text(17.6, 5.7 - i * 0.95, s, fontsize=5.0, va="center")
    arrow(ax, (0.3 + PEEK * 0.62, 6.3), (14.0, 3.8), lw=0.5)
    ax.text(22.6, 4.6, "2. entry = (symbol, length L):\n   consume L bits, then the\n   value's size bits\n"
            "   (every entry whose first L\n   bits are the code holds it)\n3. codes > %d bits: second,\n"
            "   slower path" % PEEK, fontsize=5.7, va="center")
    ax.text(0.3, 5.2, "Standard luma AC table: %d of 162 codes\nhave at most %d bits and cover %.1f %%\nof the "
            "%d-bit patterns." % (covered, PEEK, 100 * share, PEEK), fontsize=5.7, va="top")
    ax.text(0.3, 2.9, "Each step needs the previous code's\nlength: one thread decodes one stream\nin order. "
            "Parallelism: many streams\n(restarts, images) or self-sync.", fontsize=5.7, va="top", style="italic")
    save(fig, "lookup.pdf")


def decoder_states(Q, comp, mcu_shape):
    """Bit string of the (unstuffed, no restarts) scan and the decoder state at every symbol boundary."""
    per_block, _ = symbols(Q, comp, HT, mcu_shape)
    s = []
    ref = {}
    pos = 0
    for b, codes in enumerate(per_block):
        slot = b % 6
        k = 0
        ref[pos] = (slot, 0)
        i = 0
        # walk the symbols of the block to know k after each
        while i < len(codes):
            c, L = codes[i]
            s.append(bits(c, L))
            pos += L
            if 0 == k:                                       # DC: code then extra
                size = None
                for sym, (cc, LL) in DC_CODES[0 if slot < 4 else 1].items():
                    if (cc, LL) == (c, L):
                        size = sym
                if size:
                    i += 1
                    s.append(bits(*codes[i]))
                    pos += codes[i][1]
                k = 1
            else:
                rs = None
                for sym, (cc, LL) in AC_CODES[0 if slot < 4 else 1].items():
                    if (cc, LL) == (c, L):
                        rs = sym
                if 0 == rs:
                    k = 64
                elif 0xF0 == rs:
                    k += 16
                else:
                    i += 1
                    s.append(bits(*codes[i]))
                    pos += codes[i][1]
                    k += (rs >> 4) + 1
            i += 1
            if 64 > k:
                ref[pos] = (slot, k)
    return "".join(s), ref


def fig_selfsync():
    Xb, comp, mcu_shape = mcu_blocks(IMG)
    Q = quantize(Xb, comp, QT, "exact")
    stream, ref = decoder_states(Q, comp, mcu_shape)
    rev = [{(LL, cc): sym for sym, (cc, LL) in DC_CODES[t].items()} for t in (0, 1)]
    reva = [{(LL, cc): sym for sym, (cc, LL) in AC_CODES[t].items()} for t in (0, 1)]
    n = len(stream)

    def read(p, tab):
        code = 0
        for L in range(1, 17):
            if p + L > n:
                return None, 0
            code = (code << 1) | (stream[p + L - 1] == "1")
            if (L, code) in tab:
                return tab[(L, code)], L
        return None, 0

    def sync_from(o, slot=0, k=0, limit=20000):
        """Bits from offset o until the decoder's (position, slot, k) equals the true one; None if never."""
        p = int(o)
        for _ in range(limit):
            if p >= n:
                return None, "end"
            t = 0 if slot < 4 else 1
            if 0 == k:
                sym, L = read(p, rev[t])
                if sym is None:                      # no such code: a wrong start for sure, try one bit on
                    p, slot, k = p + 1, 0, 0
                    continue
                p += L + sym
                k = 1
            else:
                sym, L = read(p, reva[t])
                if sym is None:
                    p, slot, k = p + 1, 0, 0
                    continue
                if 0 == sym:
                    k = 64
                    p += L
                elif 0xF0 == sym:
                    k += 16
                    p += L
                else:
                    k += (sym >> 4) + 1
                    p += L + (sym & 15)
            if 64 <= k:
                slot, k = (slot + 1) % 6, 0
            if ref.get(p) == (slot, k):
                return p - o, "ok"
        return None, "limit"

    # self-check: from a true boundary with the true state the decoder agrees after one symbol
    for p0, (sl, kk) in list(ref.items())[:2000]:
        d, why = sync_from(p0, sl, kk)
        assert "ok" == why, (p0, sl, kk, why)
    rng = np.random.default_rng(3)
    dist = []
    reasons = {}
    for o in rng.integers(0, n - 20000, 3000):
        d, why = sync_from(o)
        reasons[why] = reasons.get(why, 0) + 1
        if d is not None:
            dist.append(d)
    fails = len([1 for _ in range(sum(v for k, v in reasons.items() if k != "ok"))])
    print("selfsync reasons", reasons)
    dist = np.array(dist)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 1.95), gridspec_kw={"width_ratios": [1.0, 1.25]})
    a = axs[0]
    blank(a, 0, 20, 0, 10)
    a.text(0, 9.4, "decoding from a wrong bit offset", fontsize=6.5, weight="bold")
    for row, (y, label, col, offs) in enumerate([(7.2, "true boundaries", C_REG, [0, 3, 7, 9, 14, 16, 19]),
                                                  (5.0, "wrong start", C_CR, [1.2, 2.4, 5.2, 8.1, 9, 14, 16, 19])]):
        a.plot([0.5, 19.5], [y, y], color="black", lw=0.4)
        for x in offs:
            a.plot([x + 0.5, x + 0.5], [y - 0.5, y + 0.5], color=col, lw=1.0)
        a.text(0.5, y + 0.8, label, fontsize=5.6, color=col)
    a.plot([9.5, 9.5], [3.8, 8.2], color="black", lw=0.4, ls="--")
    a.text(9.7, 3.4, "same boundary and same\nstate (component, position\nin block): from here on\nboth decode the same",
           fontsize=5.4, va="top")
    a = axs[1]
    a.hist(dist, bins=np.arange(0, max(400, np.percentile(dist, 99)) + 8, 8), color=C_REG, alpha=0.7)
    a.set_xlabel("bits until synchronized (state included)")
    a.set_ylabel("random starts")
    a.set_xlim(0, np.percentile(dist, 99))
    a.set_title("test picture q%d, %d random starts: median %.0f bits" % (QUALITY, len(dist) + fails,
                                                                          np.median(dist)), fontsize=6)
    save(fig, "selfsync.pdf")
    return dict(mean=float(dist.mean()), median=float(np.median(dist)), p99=float(np.percentile(dist, 99)),
                fails=fails, starts=len(dist) + fails)


# ================================================================== GEMM and precision chapters
def b_matrix(q):
    return np.kron(C, C).T[:, ZIGZAG] / q[ZIGZAG][None, :]


def fig_gemm():
    B = b_matrix(QT[0])
    fig = plt.figure(figsize=(6.5, 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    blank(ax, 0, 33, 0, 12.5)
    box(ax, 0.3, 1.0, 4.0, 10.0, "", color=C_SMEM, alpha=0.35)
    for r in range(10):
        ax.plot([0.3, 4.3], [1.0 + r, 1.0 + r], color="black", lw=0.2)
    ax.text(2.3, 11.4, "$X$: blocks as rows", ha="center", fontsize=6.3)
    ax.text(2.3, 0.4, "$n \\times 64$ (pixel $-128$,\nrow-major $8r + c$)", ha="center", va="top", fontsize=5.6)
    ax.text(5.3, 6.0, "$\\times$", fontsize=12, ha="center", va="center")
    ins = fig.add_axes([0.235, 0.14, 0.22, 0.72])
    lim = np.abs(B).max()
    ins.imshow(B, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ins.set_xticks([0, 63])
    ins.set_yticks([0, 63])
    ins.tick_params(labelsize=5)
    ins.set_xlabel("$j$: zigzag position of the output", fontsize=5.6)
    ins.set_ylabel("$k = 8r + c$: pixel", fontsize=5.6)
    ins.set_title("$B = (C\\otimes C)^T\\,\\mathrm{diag}(1/q)$, luma q%d" % QUALITY, fontsize=6.3)
    ax.text(15.3, 6.0, "$=$", fontsize=12, ha="center", va="center")
    box(ax, 16.2, 1.0, 4.0, 10.0, "", color=C_TC, alpha=0.3)
    for r in range(10):
        ax.plot([16.2, 20.2], [1.0 + r, 1.0 + r], color="black", lw=0.2)
    ax.text(18.2, 11.4, "$Y$ (then round)", ha="center", fontsize=6.3)
    ax.text(18.2, 0.4, "$n \\times 64$, each row\nalready in zigzag order", ha="center", va="top", fontsize=5.6)
    ax.text(21.0, 10.8, "Why one GEMM:", fontsize=6.3, weight="bold", va="top")
    ax.text(21.0, 9.9, "$\\mathrm{vec}(C X C^T) = (C\\otimes C)\\,\\mathrm{vec}(X)$:\n"
            "the 2D DCT of a block is one\n64x64 matrix times the block.\n"
            "Quantization divides column $j$\nby its step: fold $1/q$ into $B$.\n"
            "Permuting $B$'s columns puts\nthe output in zigzag order free.\n\n"
            "Cost: $2\\cdot64\\cdot64 = 8192$ flop per\nblock, 128 per pixel per\nGEMM; x2 for hi + lo, x1.5\n"
            "for 4:2:0 = 384 flop/pixel.\nfp16 tensor cores (~990 Tflop/s\ndense) make this cheap.",
            fontsize=5.7, va="top")
    save(fig, "gemm.pdf")


def fig_hilo_bits():
    B = b_matrix(QT[0])
    v = float(B[9, 4])
    hi = np.float16(v)
    lo = np.float16(v - float(hi))
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    blank(ax, -1, 35, -0.5, 8.2)
    ax.text(-1, 7.7, "one entry of $B$: $b = %.12f$ (float64; luma q%d, $k=9$, $j=4$)" % (v, QUALITY), fontsize=6.5)
    e = int(np.floor(np.log2(abs(v))))
    m = abs(v) / 2.0 ** e
    bitsm = []
    for i in range(34):
        bit = int(m)
        bitsm.append(bit)
        m = (m - bit) * 2
    for i, bit in enumerate(bitsm):
        col = TAB[0] if i < 11 else (TAB[1] if i < 22 else "#dddddd")
        box(ax, i, 5.2, 0.95, 1.2, str(bit), color=col, alpha=0.5, fs=5.5, lw=0.25, family="monospace")
    ax.text(-1, 6.8, "significand bits of $|b| = 1.xxx \\cdot 2^{%d}$:" % e, fontsize=6)
    box(ax, 0, 3.4, 11 * 0.95 + 0.5, 1.1, "hi = half(b): 11 bits", color=TAB[0], alpha=0.4, fs=6)
    box(ax, 11, 3.4, 11 * 0.95 + 0.5, 1.1, "lo = half(b $-$ hi): next ~11 bits", color=TAB[1], alpha=0.4, fs=6)
    box(ax, 22, 3.4, 11.5, 1.1, "dropped: |b $-$ hi $-$ lo| $\\approx 2^{-22}|b|$", color="#dddddd", alpha=0.6,
        fs=6)
    ax.text(-1, 2.4, "hi = %.10g,   lo = %.6g,   b $-$ (hi + lo) = %.3g   (relative %.1e; hi alone: %.1e)" %
            (float(hi), float(lo), v - float(hi) - float(lo), abs(v - float(hi) - float(lo)) / abs(v),
             abs(v - float(hi)) / abs(v)), fontsize=6)
    ax.text(-1, 1.2, "$X$ holds integers $-128..127$ (exact in fp16).  The tensor core multiplies both GEMMs "
            "exactly and accumulates in f32,\nso $Y = X B_{hi} + X B_{lo}$ costs two passes of the same A tile "
            "and carries ~22 significant bits of $B$.", fontsize=5.9, va="top")
    save(fig, "hilo_bits.pdf")


def parse_log():
    rows = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "h100", "*.log"))):
        for line in open(f):
            mm = re.match(r"transform,(\d+),(luma|chroma),([\d.e+-]+),(\d+),([\d.e+-]+),(\d+),(\d+)", line.strip())
            if mm:
                q, t = int(mm.group(1)), mm.group(2)
                rows[(q, t)] = dict(err_split=float(mm.group(3)), flips_split=int(mm.group(4)),
                                    err_fp16=float(mm.group(5)), flips_fp16=int(mm.group(6)), ties=int(mm.group(7)),
                                    log=os.path.basename(f))
    return rows


def fig_precision():
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.95))
    a = axs[0]
    B = b_matrix(QT[0]).ravel()
    B = B[np.abs(B) > 1e-12]
    hi = B.astype(np.float16).astype(np.float64)
    lo = (B - hi).astype(np.float16).astype(np.float64)
    e1 = np.abs(B - hi) / np.abs(B)
    e2 = np.maximum(np.abs(B - hi - lo) / np.abs(B), 1e-12)
    bins = np.logspace(-12, -2.5, 60)
    a.hist(e1, bins=bins, color=TAB[1], alpha=0.7, label="fp16 $B$")
    a.hist(e2, bins=bins, color=TAB[0], alpha=0.7, label="$B_{hi} + B_{lo}$")
    a.set_xscale("log")
    a.set_xlabel("relative error of an entry of $B$")
    a.set_ylabel("entries (of 4096)")
    a.legend(fontsize=5.5, frameon=False)
    a.set_title("the operand", fontsize=6.5)
    rows = parse_log()
    model = json.load(open(os.path.join(ROOT, "py", "jpeg_enc_model.json")))
    a = axs[1]
    if rows:
        qs = sorted({q for q, t in rows})
        for t, mk in (("luma", "o"), ("chroma", "s")):
            a.semilogy(qs, [rows[(q, t)]["err_fp16"] for q in qs], mk + "-", color=TAB[1], ms=3, lw=0.8,
                       label="fp16, " + t)
            a.semilogy(qs, [rows[(q, t)]["err_split"] for q in qs], mk + "-", color=TAB[0], ms=3, lw=0.8,
                       label="hi + lo, " + t)
        a.axhline(1e-3, color="black", lw=0.4, ls="--")
        a.text(qs[0], 1.25e-3, "test limit", fontsize=5)
        a.set_xlabel("quality")
        a.set_ylabel("max |error| (quantization steps)")
        a.set_title("H100, step 1 (%s)" % rows[(qs[0], "luma")]["log"].replace(".log", ""), fontsize=6.2)
        a.legend(fontsize=4.8, frameon=False, ncol=1, loc="center right")
    a = axs[2]
    pr = model["precision"]
    qs = [p["quality"] for p in pr]
    xs = np.arange(len(qs))
    a.bar(xs - 0.27, [1e6 * p["ties"] for p in pr], 0.27, color="#bab0ac", label="exact ties (x.5)")
    a.bar(xs, [1e6 * p["flips_fp16"] for p in pr], 0.27, color=TAB[1], label="flips, fp16 $B$")
    a.bar(xs + 0.27, [1e6 * p["flips_split"] if p["flips_split"] else np.nan for p in pr], 0.27, color=TAB[0],
          label="flips, hi + lo")
    for x, p in zip(xs, pr):
        if not p["flips_split"]:
            a.text(x + 0.27, 0.15, "0", ha="center", fontsize=5, color=TAB[0])
    a.set_ylim(0.1, None)
    a.set_yscale("log")
    a.set_xticks(xs)
    a.set_xticklabels([str(q) for q in qs])
    a.set_xlabel("quality")
    a.set_ylabel("per million coefficients")
    a.set_title("model, 1920x1080 photo (%d blocks)" % model["blocks"], fontsize=6.2)
    a.legend(fontsize=4.8, frameon=False)
    fig.tight_layout(w_pad=0.6)
    save(fig, "precision.pdf")


def fig_ties():
    fig, ax = plt.subplots(figsize=(6.4, 1.45))
    blank(ax, 1.85, 3.15, -1.25, 1.35)
    ax.plot([1.9, 3.1], [0, 0], color="black", lw=0.6)
    for t in (2.0, 2.5, 3.0):
        ax.plot([t, t], [-0.1, 0.1], color="black", lw=0.6)
        ax.text(t, -0.3, "%.1f" % t, ha="center", fontsize=6)
    ax.text(2.25, -0.35, "rounds to 2", ha="center", fontsize=5.6, color="#555555")
    ax.text(2.75, -0.35, "rounds to 3", ha="center", fontsize=5.6, color="#555555")
    y0 = 2.47
    ax.add_patch(Rectangle((y0 - 0.09, 0.45), 0.18, 0.25, color=TAB[1], alpha=0.35))
    ax.text(y0 - 0.09, 0.8, "fp16 $B$: error up to 0.09 step: crosses 2.5", fontsize=5.6, color=TAB[1])
    ax.add_patch(Rectangle((y0 - 2e-3, 0.15), 4e-3, 0.22, color=TAB[0], alpha=0.9))
    ax.text(y0 + 0.01, 0.22, "hi + lo: $\\approx 10^{-4}$, stays", fontsize=5.6, color=TAB[0])
    ax.plot([y0], [0], "o", color="black", ms=2.5)
    ax.text(y0, 1.1, "exact value $Y/q = %.2f$" % y0, ha="center", fontsize=6)
    ax.text(1.9, -0.75, "Only a coefficient within the error of a .5 can flip. Exact ties remain: the DC is "
            "sum/(8 q0), often exactly x.5; libjpeg rounds half away from zero,\nthe GEMM's f32 sum may land "
            "either side. The entropy coder therefore recomputes the DC with integers.", fontsize=5.6,
            va="top")
    save(fig, "ties.pdf")


# ================================================================== encoder kernel chapters
def fig_unit_tiles():
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    blank(ax, 0, 34, 0, 18.5)
    ax.text(0.2, 18.0, "a unit: 32 MCUs of one MCU row = 512 x 16 pixels = 192 blocks (one CTA)", fontsize=6.6,
            weight="bold")
    sc = 33.0 / 32
    for j in range(32):
        x = 0.4 + j * sc
        col = TAB[0] if j < 16 else TAB[1]
        for by in range(2):
            for bx in range(2):
                box(ax, x + bx * sc / 2, 15.4 + (1 - by) * 1.0, sc / 2, 1.0, "", color=col, alpha=0.25 + 0.2 * bx,
                    lw=0.2)
        if 0 == j % 4 or 31 == j:
            ax.text(x + sc / 2, 17.55, str(j), ha="center", fontsize=4.8)
    ax.text(0.4, 14.9, "MCU j (16x16 px, 4 Y blocks + Cb + Cr): Y of MCUs 0-15 -> tile 0, MCUs 16-31 -> tile 1, "
            "all chroma -> tile 2", fontsize=5.8)

    def tile(x0, title, label, colour_of):
        ax.text(x0 + 4.8, 13.9, title, ha="center", fontsize=6.2, weight="bold")
        for r in range(64):
            rr, cc = r % 32, r // 32
            col, alpha, txt = colour_of(r)
            box(ax, x0 + cc * 4.8, 13.2 - (rr + 1) * 0.4, 4.6, 0.4, txt, color=col, alpha=alpha, fs=3.5, lw=0.15)
        ax.text(x0 + 4.8, 0.05, label, ha="center", fontsize=5.4)

    def ycol(t):
        def f(r):
            by, rem = r >> 5, r & 31
            mcu, bx = rem >> 1, rem & 1
            return (TAB[t], 0.25 + 0.2 * bx + 0.15 * by, "row %d: MCU %d, Y%d%d" % (r, 16 * t + mcu, by, bx))
        return f

    def ccol(r):
        comp, j = r >> 5, r & 31
        return ((C_CB if 0 == comp else C_CR), 0.35, "row %d: %s of MCU %d" % (r, "Cb" if 0 == comp else "Cr", j))
    tile(0.4, "A tile 0 (64 blocks)", "row = 32 by + 2 (j mod 16) + bx", ycol(0))
    tile(11.9, "A tile 1", "same, MCUs 16..31", ycol(1))
    tile(23.4, "A tile 2", "Cb of MCU j: row j; Cr: 32 + j", ccol)
    save(fig, "unit_tiles.pdf")


def fig_smem():
    dfl = json.load(open(os.path.join(ROOT, "py", "jpeg_enc_dataflow.json")))
    ent = json.load(open(os.path.join(ROOT, "py", "jpeg_enc_entropy.json")))
    fig, ax = plt.subplots(figsize=(6.5, 1.85))
    blank(ax, -10, 232, -0.3, 6.6)
    k = 1024

    def bar(y, parts, label):
        ax.text(-10, y + 0.5, label, fontsize=6, va="center", ha="left")
        x = 38
        for name, b, col in parts:
            w = b / k * 0.85
            box(ax, x, y, w, 1.0, "%s\n%.0f KB" % (name, b / k) if w > 9 else "", color=col, alpha=0.45, fs=4.8,
                lw=0.3)
            x += w
        return x
    x = bar(4.6, [("staging", 24 * k, C_TMA), ("A tiles", 24 * k, C_SMEM), ("B (4 parts)", 32 * k, C_TC),
                  ("bar", 64, "#999999")], "step 2 kernel (today):")
    ax.text(x + 3, 5.1, "= 80 KB (+ 1 KB slack for the 1024 B alignment)", fontsize=5.5, va="center")
    sb = dfl["smem_budget"]
    eb = ent["smem_budget"]
    parts = [("staging x2", sb["staging x2"], C_TMA), ("A x2", sb["A tiles x2"], C_SMEM),
             ("B", sb["B luma+chroma hi+lo"], C_TC), ("coef.", eb["coefficients (one unit)"], C_REG),
             ("Huff", eb["Huffman tables"], C_REG), ("warp bit buffers\n(worst case)", eb["warp buffers (worst case)"],
                                                     C_L2),
             ("bar", eb["barriers etc"], "#999999")]
    x = bar(2.4, parts, "fused kernel (plan):")
    used = sum(p[1] for p in parts)
    box(ax, x, 2.4, (227 * k - used) / k * 0.85, 1.0, "free %.0f KB" % ((227 * k - used) / k), color="#ffffff", fs=4.8,
        ls="--", lw=0.3)
    ax.plot([38 + 227 * 0.85] * 2, [0.5, 6.0], color=C_DRAM, lw=0.6, ls="--")
    ax.text(38 + 227 * 0.85, 0.2, "227 KB per block", fontsize=5.4, ha="right", color=C_DRAM)
    ax.text(38, 0.2, "from py/jpeg_enc_dataflow.json and py/jpeg_enc_entropy.json", fontsize=5.2, style="italic")
    save(fig, "smem.pdf")


def fig_colour_lanes():
    fig, ax = plt.subplots(figsize=(6.5, 2.3))
    blank(ax, -2, 34, -1.2, 11.5)
    ax.text(-2, 11.0, "colour task (row pair p, segment s): lane L converts pixels 128 s + 4 L .. +3 of rows 2p, 2p+1",
            fontsize=6.4, weight="bold")
    for L in range(8):
        for i in range(4):
            for c in range(3):
                byte = 12 * L + 3 * i + c
                box(ax, byte * 0.33 - 1.6, 8.6, 0.33, 0.9, "", color=["#e15759", "#59a14f", "#4e79a7"][c],
                    alpha=0.25 + 0.5 * (L % 2), lw=0.1)
        ax.text(L * 12 * 0.33 + 2 * 0.33 * 3 - 1.6, 9.9, "lane %d" % L, ha="center", fontsize=5)
    ax.text(30.5, 9.0, "... 12 B (3 words)\nper lane per row", fontsize=5.5, va="center")
    ax.text(-2, 7.5, "load j of lane L reads word 3L + j of the segment: bank (3L + j) mod 32. 3 is coprime to 32, so "
            "the 32 lanes hit 32 different banks: 1 wavefront", fontsize=5.8)
    for j in range(3):
        for L in range(32):
            bk = (3 * L + j) % 32
            box(ax, L, 5.2 - j * 1.6, 0.95, 1.3, str(bk), color=plt.cm.twilight(bk / 32), alpha=0.6, fs=4.6, lw=0.2)
        ax.text(-0.3, 5.85 - j * 1.6, "j=%d" % j, fontsize=5.5, ha="right", va="center")
    for L in range(0, 32, 4):
        ax.text(L + 0.5, 6.75, str(L), ha="center", fontsize=4.8)
    ax.text(-2, -0.9, "stores: Y as one 8 B store per row (2 wavefronts, the minimum); Cb, Cr after h2v2 as one "
            "4 B store each (1 wavefront).", fontsize=5.6)
    save(fig, "colour_lanes.pdf")


def fig_swizzle():
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.2), gridspec_kw={"width_ratios": [1, 1]})
    for a, sw, title in ((axs[0], False, "logical: row = block, 8 chunks of 16 B = 8 halves of K"),
                         (axs[1], True, "in shared memory: chunk $c$ of row $r$ at $c \\oplus (r\\ \\mathrm{mod}\\ 8)$")):
        blank(a, -1.2, 8.3, -16.6, 1.2)
        for r in range(16):
            for c in range(8):
                pc = (c ^ (r & 7)) if sw else c
                box(a, pc, -r - 1, 1, 1, "k%d-%d" % (8 * c, 8 * c + 7), color=TAB[c], alpha=0.45, fs=3.8, lw=0.2)
            a.text(-0.2, -r - 0.5, str(r), ha="right", va="center", fontsize=4.5)
        a.plot([0, 8], [-8, -8], color="black", lw=0.9)
        a.set_title(title, fontsize=6.2)
        a.text(4, -16.5, "1 KB atom = 8 rows x 128 B; banks 4 c .. 4 c + 3", ha="center", va="top", fontsize=5.2)
    save(fig, "swizzle.pdf")


def fig_fragment():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1, 1.5]})
    m = np.zeros((64, 64))
    lane = np.zeros((64, 64), int)
    reg = np.zeros((64, 64), int)
    for t in range(128):
        for i in range(32):
            r = ((t >> 5) << 4) + ((t & 31) >> 2) + (((i >> 1) & 1) << 3)
            c = ((i >> 2) << 3) + ((t & 3) << 1) + (i & 1)
            m[r, c] = t >> 5
            lane[r, c] = t & 31
            reg[r, c] = i
    cmap = matplotlib.colors.ListedColormap([TAB[0], TAB[1], TAB[4], TAB[6]])
    a = axs[0]
    a.imshow(m, cmap=cmap, alpha=0.45, interpolation="nearest")
    a.add_patch(Rectangle((-0.5, -0.5), 16, 16, fill=False, edgecolor="black", lw=0.8))
    for w in range(4):
        a.text(32, 16 * w + 7.5, "warp %d: rows %d..%d" % (w, 16 * w, 16 * w + 15), fontsize=5.5, ha="center",
               va="center")
    a.set_xticks(range(0, 64, 16))
    a.set_yticks(range(0, 64, 16))
    a.tick_params(labelsize=5)
    a.set_xlabel("column = zigzag position $j$", fontsize=6)
    a.set_ylabel("row = block of the tile", fontsize=6)
    a.set_title("64 x 64 f32 accumulators of a tile", fontsize=6.3)
    a = axs[1]
    a.imshow(lane[:16, :16] % 4, cmap=matplotlib.colors.ListedColormap(["#f0f0f0", "#dfe8f3", "#f7e3cf", "#dcefd8"]),
             interpolation="nearest")
    for r in range(16):
        for c in range(16):
            a.text(c, r, "%d\n%d" % (lane[r, c], reg[r, c]), ha="center", va="center", fontsize=3.3,
                   color="#b00000" if 0 == lane[r, c] else "black")
    a.set_xticks(range(16))
    a.set_yticks(range(16))
    a.tick_params(labelsize=4.5)
    a.set_title("warp 0, rows and columns 0..15: lane (top), register $i$ (bottom); red: lane 0", fontsize=6)
    fig.text(0.5, -0.02, "row = 16 w + (lane >> 2) + 8 ((i >> 1) & 1),   col = 8 (i >> 2) + 2 (lane & 3) + (i & 1)",
             ha="center", fontsize=5.8)
    save(fig, "fragment.pdf")


def fig_entropy_warp():
    zz = QB.ravel()[ZIGZAG].astype(int)
    pred = int(zz[0]) - 3
    syms = codes_of(zz, pred)
    per_pos = {}
    for kind, k, v, c, L, e, s, rs in syms:
        if kind == "EOB":
            owner = k                                   # the owner of position last appends EOB
        elif kind == "ZRL":
            nxt = [kk for kk2, kk, *_ in syms if kk > k] if False else None
            owner = None
        else:
            owner = k
        if kind == "ZRL":
            # ZRLs are emitted by the lane of the next nonzero position
            later = [sk for sk in syms if sk[0] == "AC" and sk[1] >= k]
            owner = later[0][1]
        per_pos.setdefault(owner, []).append((bits(c, L) + bits(e, s), kind))
    lane_bits = np.zeros(32, int)
    lane_str = [""] * 32
    for k, lst in per_pos.items():
        for b, kind in lst:
            lane_bits[k >> 1] += len(b)
            lane_str[k >> 1] += b
    incl = np.cumsum(lane_bits)
    excl = incl - lane_bits
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    blank(ax, -3.4, 32.4, -10.2, 9.3)
    ax.text(-3.4, 9.0, "one block, one warp: lane l owns zigzag positions 2l and 2l+1 (one 4 B load: the 128 B row in "
            "one wavefront)", fontsize=6.3, weight="bold")
    nzmask = (zz != 0).astype(int)
    nzmask[0] = 1
    for l in range(32):
        for h in range(2):
            k = 2 * l + h
            v = zz[k]
            box(ax, l + 0.5 * h, 7.0, 0.5, 1.0, str(v) if v else "", color=(TAB[0] if v else "#eeeeee"),
                alpha=0.55 if v else 0.6, fs=3.6, lw=0.15)
            box(ax, l + 0.5 * h, 5.8, 0.5, 0.8, str(nzmask[k]), color=("#59a14f" if nzmask[k] else "#ffffff"),
                alpha=0.4, fs=3.6, lw=0.15)
        if 0 == l % 4:
            ax.text(l + 0.5, 8.3, str(l), ha="center", fontsize=5)
    ax.text(-0.3, 8.3, "lane", ha="right", fontsize=5.5)
    ax.text(-0.3, 7.5, "coef.", ha="right", va="center", fontsize=5.5)
    ax.text(-0.3, 6.2, "nz (ballot)", ha="right", va="center", fontsize=5.5)
    ax.text(-3.4, 4.9, "run before position k = k $-$ 1 $-$ (highest set bit of nz below k): clz on a 64-bit mask. "
            "last = highest nonzero AC; its owner appends EOB.", fontsize=5.6)
    for l in range(32):
        hgt = lane_bits[l] / max(lane_bits.max(), 1) * 2.8
        if lane_bits[l]:
            box(ax, l + 0.08, 1.2, 0.84, hgt, "", color=TAB[2], alpha=0.5, lw=0.2)
            ax.text(l + 0.5, 1.25 + hgt, str(lane_bits[l]), ha="center", fontsize=4.6)
            ax.text(l + 0.5, 0.65, str(excl[l]), ha="center", fontsize=4.4, color="#555555")
    ax.text(-0.3, 2.3, "bits per lane", ha="right", fontsize=5.5)
    ax.text(-0.3, 0.65, "offset (scan)", ha="right", fontsize=5.3, color="#555555")
    total = int(incl[-1])
    ax.text(-3.4, -0.3, "a warp scan (5 shfl_up) gives each lane its bit offset; each lane ORs its bits into the "
            "warp buffer's 32-bit words (atomicOr, shared memory):", fontsize=5.6)
    words = -(-total // 32)
    for w in range(words):
        for b in range(32):
            p = 32 * w + b
            owner = int(np.searchsorted(incl, p, side="right")) if p < total else -1
            if 0 <= owner:
                ch = lane_str[owner][p - excl[owner]]
            box(ax, b, -2.2 - 1.15 * w, 1, 1.0, ch if 0 <= owner else "", color=(TAB[owner % 10] if 0 <= owner
                                                                                  else "#ffffff"),
                alpha=0.45, fs=4.8, lw=0.15, family="monospace")
        ax.text(-0.3, -1.7 - 1.15 * w, "word %d" % w, ha="right", fontsize=5.3, va="center")
    ax.text(-3.4, -3.0 - 1.15 * words, "%d bits, the same as the serial encoder; colour = lane. A lane touches at "
            "most 5 words; only its first and last can be shared." % total, fontsize=5.6)
    save(fig, "entropy_warp.pdf")


def fig_dc_halo():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 1.9), gridspec_kw={"width_ratios": [1.4, 1]})
    a = axs[0]
    blank(a, -0.5, 13.5, -0.5, 5.7)
    nu, nr = 3, 3
    for r in range(nr):
        for u in range(nu):
            box(a, u * 4.2, (nr - 1 - r) * 1.6 + 0.2, 4.0, 1.3, "unit (%d, %d)" % (r, u), color="#eeeeee", fs=5.5)
    # unit (1,1): predecessor = last MCU of unit (1,0)
    box(a, 4.2, 1.6 + 0.2, 0.25, 1.3, "", color=TAB[2], alpha=0.8)
    box(a, 4.2 - 0.25, 1.6 + 0.2, 0.25, 1.3, "", color=TAB[0], alpha=0.8)
    arrow(a, (4.0, 3.3), (4.3, 3.0), lw=0.5)
    a.text(2.2, 3.65, "halo", fontsize=5.4, color=TAB[0])
    # unit (1,0): predecessor = last MCU of unit (0, nu-1)
    box(a, 0.0, 1.6 + 0.2, 0.25, 1.3, "", color=TAB[2], alpha=0.8)
    box(a, nu * 4.2 - 0.45, 3.2 + 0.2, 0.25, 1.3, "", color=TAB[0], alpha=0.8)
    arrow(a, (nu * 4.2 - 0.3, 3.35), (0.3, 3.0), lw=0.5, connectionstyle="arc3,rad=0.15")
    a.text(6.3, 5.25, "first MCU of a unit (red) needs the DCs of the previous MCU in scan order (blue)", fontsize=5.6,
           ha="center")
    a = axs[1]
    blank(a, 0, 10, 0, 10)
    a.text(0, 9.4, "the halo instead of waiting", fontsize=6.3, weight="bold")
    a.text(0, 8.5, "The CTA loads the 16x16 pixels of that MCU\n(edge-expanded), converts colour and sums\neach "
           "block: integer DC = round(sum / 8 q0).\nNo CTA waits for another, so units stay\nindependent and can "
           "be fused with step 2.\n\nWith one restart per MCU row the unit\nat column 0 needs no halo (predictor 0).\n"
           "Integer DCs make the halo's DC and the\nneighbour's own DC equal bit for bit.", fontsize=5.6, va="top")
    save(fig, "dc_halo.pdf")


def fig_assembly():
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    blank(ax, 0, 33, -0.5, 10.5)
    lens = [3307, 2861, 4410, 1975]
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    ax.text(0, 10.0, "step 4 (modelled in py/jpeg_enc_assembly.py): joining the unit streams of a segment",
            fontsize=6.5, weight="bold")
    for i, (L, o) in enumerate(zip(lens, off)):
        ax.text(0.2, 8.6 - i * 0.95, "unit %d: %d bits, offset %d = byte %d + %d bits" % (i, L, o, o >> 3, o & 7),
                fontsize=5.8, family="monospace")
    tot = sum(lens)
    x0, sc = 15.5, 17.0 / tot
    for i, (L, o) in enumerate(zip(lens, off)):
        box(ax, x0 + o * sc, 7.4, L * sc, 1.2, "unit %d" % i, color=TAB[i], alpha=0.4, fs=5.6)
    ax.text(x0, 9.0, "1. exclusive scan of bit lengths", fontsize=5.8)
    ax.text(0.2, 4.6, "2. unit u owns the bytes that start inside it (o <= 8 b < o + n); a byte at its end takes "
            "its last bits from the next\n    unit's first bits (or 1-bit padding at a segment end): no byte has "
            "two writers, no atomics", fontsize=5.8, va="top")
    ax.text(0.2, 2.9, "3. stuffing: count each unit's 0xFF bytes, scan raw + 0xFF counts over the image; byte j of "
            "a unit goes to j + (0xFFs before it)", fontsize=5.8, va="top")
    ax.text(0.2, 1.8, "4. RSTn after each segment (if restarts), header (same bytes for the batch, built on the "
            "host) and EOI; the file\n    size is known only after 3: written to sizes[image], with a status if "
            "the output capacity is too small", fontsize=5.8, va="top")
    save(fig, "assembly.pdf")


def fig_dataflow_enc():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    blank(ax, 0, 34, 0, 15.5)
    box(ax, 0.2, 13.2, 33.6, 1.8, "global memory (HBM): batch of RGB images, pitch multiple of 16 B", color=C_DRAM,
        alpha=0.3, fs=6.2)
    box(ax, 0.2, 0.2, 33.6, 1.8, "global memory: unit bit streams + lengths -> assembly (step 4) -> JFIF files",
        color=C_DRAM, alpha=0.3, fs=6.2)
    box(ax, 0.2, 2.6, 33.6, 10.0, "", color="#fafafa", lw=0.6)
    ax.text(33.5, 12.2, "one CTA per unit (128 threads = one warpgroup): shared memory", fontsize=6.3,
            weight="bold", ha="right")
    items = [(1.0, "staging\n16 x 1536 B\n(TMA box 192x16x1,\n8 B elements)", C_TMA),
             (7.6, "edge expansion\n(partial units)\nthen colour +\n4:2:0, 4 warps", C_SMEM),
             (14.2, "A tiles: 3 x 64\nblocks, fp16,\nK-major, 128 B\nswizzle", C_SMEM),
             (20.8, "wgmma m64n64k16:\n4 x B_hi + 4 x B_lo\nper tile, f32 in\nregisters, round", C_TC),
             (27.4, "coefficients int16\n192 x 64 zigzag;\nentropy: warp per\n8 MCUs (step 3)", C_REG)]
    for x, t, col in items:
        box(ax, x, 6.2, 5.6, 4.6, t, color=col, alpha=0.45, fs=5.7)
    for i in range(4):
        arrow(ax, (items[i][0] + 5.6, 8.5), (items[i + 1][0], 8.5), lw=0.6)
    arrow(ax, (3.8, 13.15), (3.8, 10.85), lw=0.7)
    ax.text(4.1, 12.0, "TMA, mbarrier\n(expect_tx 24 KB)", fontsize=5.3, va="center")
    box(ax, 20.8, 3.2, 5.6, 2.3, "B: 4 x 8 KB\n(once per CTA)", color=C_TC, alpha=0.25, fs=5.6)
    arrow(ax, (23.6, 5.5), (23.6, 6.15), lw=0.6)
    arrow(ax, (30.2, 6.15), (30.2, 2.05), lw=0.7)
    ax.text(14.2, 4.6, "fence.proxy.async +\n__syncthreads before\nwgmma reads A, B", fontsize=5.3, ha="left",
            va="center")
    ax.text(1.0, 4.0, "today: step 2 writes Q (int16) to\nglobal memory; step 3 reads it back.\nPlan: fuse, so "
            "coefficients never\nleave the SM.", fontsize=5.3, va="center")
    save(fig, "dataflow_enc.pdf")


def fig_timeline():
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    blank(ax, -6.5, 30, -0.4, 6.4)
    roles = ["producer warp: TMA", "colour warps", "wgmma warpgroup", "entropy warpgroup", "store (TMA)"]
    for i, r in enumerate(roles):
        ax.text(-6.4, 5 - i, r, fontsize=5.8, va="center")
    durs = [1.6, 2.4, 1.0, 3.6, 0.8]
    end = np.zeros((7, 5))
    for u in range(7):
        for i, d in enumerate(durs):
            start = max(end[u, i - 1] if i else 0, end[u - 1, i] if u else 0,
                        end[u - 2, i + 1] if (u >= 2 and i < 4) else 0)   # 2-deep buffers between stages
            end[u, i] = start + d
            if start + d < 30:
                box(ax, start, 4.65 - i, d, 0.7, "u%d" % u, color=TAB[u % 10], alpha=0.45, fs=5, lw=0.25)
    ax.text(-6.4, -0.2, "Plan (step 5), not measured: durations are invented to show the overlap. Once the pipe "
            "is full the slowest stage (expected: entropy) sets the rate.", fontsize=5.4, style="italic")
    save(fig, "timeline_plan.pdf")


def fig_decoder_plan():
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    blank(ax, 0, 33, 0, 8)
    items = [("host: parse files,\nHuffman tables once\nper batch, segments,\nsubsequences of S bits", "#dddddd"),
             ("unstuff\n(CTA per segment)", C_REG),
             ("pass 1, sync passes,\nscan, output\n(thread per\nsubsequence)", C_REG),
             ("transform: wgmma\n$X = Q\\,(B'_{hi}+B'_{lo})$\n-> 8-bit planes", C_TC),
             ("colour: fancy\nupsampling,\nlibjpeg YCbCr\n-> RGB", C_SMEM)]
    for i, (t, col) in enumerate(items):
        x = 0.2 + i * 6.6
        box(ax, x, 2.6, 6.0, 4.4, t, color=col, alpha=0.45, fs=5.5)
        if i:
            arrow(ax, (x - 0.6, 4.8), (x, 4.8), lw=0.6)
    ax.text(0.2, 7.5, "the decoder as built (D2 + D3): six kernels after the host parse", fontsize=6.3, weight="bold")
    ax.text(0.2, 1.8, "D2: src/dec_entropy.cu (coefficients int16, zigzag rows, in global memory).  "
            "D3: src/dec_transform_wgmma.cu.\nPlanned: the parse and the sync loop on the device, the colour stage "
            "fused with the transform.", fontsize=5.6, va="top")
    save(fig, "decoder_plan.pdf")


def read_csv(name):
    import csv
    path = os.path.join(ROOT, "data", "h100", name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def sweep_panels(rows, key, lines, speed_key, ref_name, name, title):
    """Gpixel/s by image size at batch 1 and 64 (q75), and hjpg's speedup over the reference."""
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.1))
    for a, b in zip(axs, (1, 64)):
        for enc, label, col, ls in lines:
            pts = sorted((float(r["megapixels"]), float(r["gpix_per_s"])) for r in rows
                         if r[key] == enc and r["batch"] == str(b) and r["quality"] == "75" and r["gpix_per_s"])
            if pts:
                a.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=col, lw=0.9, ms=2.5, label=label)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_title("batch %d, q75" % b, fontsize=6.5)
        a.set_xlabel("megapixels per image", fontsize=6)
        a.tick_params(labelsize=5)
    axs[0].set_ylabel("Gpixel/s", fontsize=6)
    axs[1].legend(fontsize=4.8, frameon=False)
    a = axs[2]
    for i, b in enumerate((1, 16, 64)):
        pts = sorted((float(r["megapixels"]), float(r[speed_key])) for r in rows
                     if r[key] == lines[0][0] and r["batch"] == str(b) and r["quality"] == "75" and r[speed_key])
        if pts:
            a.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=TAB[i], lw=0.9, ms=2.5,
                   label="batch %d" % b)
    a.axhline(1, color="black", lw=0.5, ls="--")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("megapixels per image", fontsize=6)
    a.set_ylabel("speedup", fontsize=6)
    a.set_title("hjpg / %s, q75" % ref_name, fontsize=6.5)
    a.tick_params(labelsize=5)
    a.legend(fontsize=4.8, frameon=False)
    fig.suptitle(title, fontsize=6.5, y=1.0)
    fig.tight_layout(w_pad=0.5)
    save(fig, name)


def fig_encoder_sweep():
    rows = read_csv("size_sweep.csv")
    if rows:
        sweep_panels(rows, "encoder", [("unfused", "hjpg (separate kernels)", TAB[0], "o-"),
                                       ("fused", "hjpg fused", TAB[0], "s--"),
                                       ("nvjpeg", "nvJPEG (CUDA encoder)", TAB[1], "o-"),
                                       ("gpujpeg", "GPUJPEG", TAB[4], "o-")],
                     "speedup_vs_nvjpeg", "nvJPEG", "sweep_encoder.pdf",
                     "encoder, H100: RGB in device memory -> JFIF files (data/h100/size_sweep.csv)")


def fig_decoder_sweep():
    rows = read_csv("decoder_sweep.csv")
    if rows:
        sweep_panels(rows, "decoder", [("hjpg", "hjpg (D2 + D3)", TAB[0], "o-"),
                                       ("hardware", "nvJPEG on NVJPG hardware", TAB[1], "o-"),
                                       ("nvjpeg_cuda", "nvJPEG CUDA (best path)", TAB[2], "o-"),
                                       ("jpeggpu", "jpeggpu (planes only)", TAB[4], "o-")],
                     "speedup_vs_hardware", "NVJPG", "sweep_decoder.pdf",
                     "decoder, H100: nvJPEG-encoded 4:2:0 files -> RGB in device memory "
                     "(data/h100/decoder_sweep.csv)")


def main():
    if 1 < len(sys.argv):                            # e.g. make_figures.py selfsync gemm: only these
        for name in sys.argv[1:]:
            print(globals()["fig_" + name]())
        return
    fig_pipeline_enc()
    fig_colour420()
    fig_dct_basis()
    fig_block_example()
    fig_energy()
    syms, _ = fig_symbols()
    fig_bitstream(syms)
    fig_huffman()
    fig_stuffing()
    fig_jfif()
    fig_pipeline_dec()
    fig_lookup()
    sync = fig_selfsync()
    fig_gemm()
    fig_hilo_bits()
    fig_precision()
    fig_ties()
    fig_unit_tiles()
    fig_smem()
    fig_colour_lanes()
    fig_swizzle()
    fig_fragment()
    fig_entropy_warp()
    fig_dc_halo()
    fig_assembly()
    fig_dataflow_enc()
    fig_timeline()
    fig_decoder_plan()
    fig_encoder_sweep()
    fig_decoder_sweep()
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump({"block": [int(BY), int(BX)], "quality": QUALITY, "selfsync": sync,
                   "nonzero": int(np.count_nonzero(QB))}, f, indent=1)
    print(json.dumps(sync))


if __name__ == "__main__":
    main()
