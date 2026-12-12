"""Shared-memory dataflow of the encoder kernel, stage by stage: layouts, lane mappings, banks, coverage.

Planning model, no CUDA. Step 2 of the encoder plan (README): TMA load of a unit, edge fix-up, colour
conversion with 4:2:0 subsampling, written into the A tiles of the transform GEMM (step 1).

DESIGN (step 2)
  unit      32 MCUs of one MCU row: 16 rows x 512 pixels; units of a row start at x = 512 u
  input     interleaved RGB, 8 bit, row pitch a multiple of 16 B (TMA's stride rule; nvJPEG also takes a pitch)
  load      TMA 3-dim tiled map over the batch, elements of 8 B: dims {ceil(3 W / 8), H, images},
            box {192, 16, 1} = 16 rows x 1536 B, no swizzle; outside the image TMA writes zeros
  staging   row-major, row y at 1536 y: 24 KB
  fix-up    partial units (right edge, bottom edge): copy pixel W-1 of every row into the columns
            right of it, then row H-1 into the rows below (libjpeg's edge expansion; colour conversion
            is per pixel, so expanding before it equals expanding after it)
  colour    task (row pair p = 0..7, segment s = 0..3): lane L owns pixels x = 128 s + 4 L .. + 3 of rows
            2p, 2p+1 = two 2x2 quads. Reads: 3 words per row, word 3 L + j of the segment (3 and 32 are
            coprime: one wavefront per load). libjpeg's integer RGB -> YCbCr (jccolor.c, 16 fraction bits),
            h2v2 downsampling (jcsample.c: (sum + bias) >> 2, bias 1, 2 alternating along the row)
  A tiles   K-major, 128 B swizzle (step 1's layout): tile t at 8 KB t, row m, element k at
            k_major_offset(m, k). Tiles 0, 1: Y of MCUs 0..15 / 16..31, row m = 32 by + 2 (MCU % 16) + bx
            (not 4 MCU + 2 by + bx: then the 8 blocks of a half warp share 4 values of m % 8, the swizzle
            chunks collide and the Y stores take 4 wavefronts instead of 2);
            tile 2: rows 0..31 Cb of MCU 0..31, rows 32..63 Cr. Element k = 8 (y % 8) + (x % 8), value - 128
            Y: one 8 B store per row (4 halves, k % 8 in {0, 4}); Cb, Cr: one 4 B store each (2 halves)

Checks: (1) every A element written exactly once, full and partial units; (2) the A tiles of every
unit of two test images equal the reference blocks (libjpeg integer colour, edge expansion, h2v2);
(3) wavefronts of every warp load / store against the ideal; (4) the shared memory budget.

Run:  python jpeg_enc_dataflow.py        writes jpeg_enc_dataflow.json
"""
import json
import os

import numpy as np

UNIT_W, UNIT_H = 512, 16
ROW_BYTES = 3 * UNIT_W                       # 1536
STAGING_BYTES = UNIT_H * ROW_BYTES           # 24576
TILE_BYTES = 8192
A_BYTES = 3 * TILE_BYTES

# ------------------------------------------------------------------ libjpeg's integer colour (jccolor.c)
SCALEBITS = 16
ONE_HALF = 1 << (SCALEBITS - 1)
CBCR_OFFSET = 128 << SCALEBITS


def FIX(x):
    return int(x * (1 << SCALEBITS) + 0.5)


def rgb_ycc_libjpeg(r, g, b):
    r, g, b = (np.asarray(v, np.int64) for v in (r, g, b))
    y = (FIX(0.29900) * r + FIX(0.58700) * g + FIX(0.11400) * b + ONE_HALF) >> SCALEBITS
    cb = (-FIX(0.16874) * r - FIX(0.33126) * g + FIX(0.5) * b + CBCR_OFFSET + ONE_HALF - 1) >> SCALEBITS
    cr = (FIX(0.5) * r - FIX(0.41869) * g - FIX(0.08131) * b + CBCR_OFFSET + ONE_HALF - 1) >> SCALEBITS
    return y, cb, cr


# ------------------------------------------------------------------ layouts
def k_major_offset(row, k):
    r = row & 7
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15)


def y_slot(x, y):
    """(tile, row m, element k) of luma sample (x, y) of the unit"""
    mcu = x >> 4
    return mcu >> 4, ((y >> 3) << 5) + ((mcu & 15) << 1) + ((x >> 3) & 1), ((y & 7) << 3) + (x & 7)


def c_slot(cx, cy, comp):
    """(tile, row, element) of chroma sample (cx, cy), comp 0 = Cb, 1 = Cr"""
    return 2, (comp << 5) + (cx >> 3), ((cy & 7) << 3) + (cx & 7)


# ------------------------------------------------------------------ banks
def wavefronts(addrs, width):
    """Shared memory wavefronts of one warp access: lanes' byte addresses, access width 4 / 8 / 16 B.
    A wavefront serves 128 B in 32 banks; wider accesses run in 32 * width / 128 phases of consecutive lanes."""
    phases = max(1, 32 * width // 128)
    per = 32 // phases
    total = 0
    for p in range(phases):
        banks = {}
        for a in addrs[p * per:(p + 1) * per]:
            for w in range(width // 4):
                word = (a >> 2) + w
                banks.setdefault(word & 31, set()).add(word)
        total += max(len(v) for v in banks.values())
    return total, phases


# ------------------------------------------------------------------ the stage, lane by lane
def tma_load(img, x0, y0, W, H):
    """Staging bytes of the unit at (x0, y0): rows of 1536 B, zeros outside the tensor (as TMA)."""
    st = np.zeros((UNIT_H, ROW_BYTES), np.uint8)
    flat = img.reshape(H, W * 3)
    ext = ((W * 3 + 7) // 8) * 8                 # the map's inner extent in bytes (8 B elements)
    for yy in range(UNIT_H):
        y = y0 + yy
        if y >= H:
            continue
        a, b = x0 * 3, min(x0 * 3 + ROW_BYTES, ext)
        row = np.zeros(ext, np.uint8)
        row[:W * 3] = flat[y]                    # the bytes past 3 W inside the last element are the pitch padding
        st[yy, :b - a] = row[a:b]
    return st


def fixup(st, valid_w, valid_h):
    if valid_w < UNIT_W:
        last = st[:, 3 * (valid_w - 1):3 * valid_w]
        st[:, 3 * valid_w:] = np.tile(last, (1, UNIT_W - valid_w))
    if valid_h < UNIT_H:
        st[valid_h:, :] = st[valid_h - 1, :]
    return st


def colour_stage(st):
    """Lane-by-lane emulation: A tile bytes, plus the addresses of every warp access for the bank count."""
    A = np.zeros(A_BYTES, np.uint8)
    hits = np.zeros(A_BYTES // 2, np.int32)
    words = st.reshape(-1).view(np.uint32)
    loads, ystores, cstores = [], [], []
    for p in range(8):
        for s in range(4):
            ld = [[] for _ in range(6)]           # 2 rows x 3 words
            ys = [[] for _ in range(2)]
            cs = [[] for _ in range(2)]
            for L in range(32):
                x0 = 128 * s + 4 * L
                px = np.zeros((2, 4, 3), np.int64)
                for rr in range(2):
                    y = 2 * p + rr
                    base = y * ROW_BYTES + 3 * x0  # = 1536 y + 384 s + 12 L: a multiple of 4
                    w3 = []
                    for j in range(3):
                        ld[rr * 3 + j].append(base + 4 * j)
                        w3.append(int(words[(base >> 2) + j]))
                    b12 = np.array(w3, np.uint32).view(np.uint8)  # little endian: byte order kept
                    px[rr] = b12.reshape(4, 3)
                Y, Cb, Cr = rgb_ycc_libjpeg(px[..., 0], px[..., 1], px[..., 2])
                for rr in range(2):
                    y = 2 * p + rr
                    t, m, k = y_slot(x0, y)
                    off = t * TILE_BYTES + k_major_offset(m, k)
                    ys[rr].append(off)
                    vals = (Y[rr] - 128).astype(np.float16)
                    A[off:off + 8] = vals.view(np.uint8)
                    for i in range(4):
                        hits[(off >> 1) + i] += 1
                for comp, P in ((0, Cb), (1, Cr)):
                    s0 = P[0, 0] + P[0, 1] + P[1, 0] + P[1, 1]
                    s1 = P[0, 2] + P[0, 3] + P[1, 2] + P[1, 3]
                    c = np.array([(s0 + 1) >> 2, (s1 + 2) >> 2]) - 128  # output columns 2L', 2L'+1: bias 1, 2
                    cx0 = x0 >> 1
                    t, m, k = c_slot(cx0, p, comp)
                    off = t * TILE_BYTES + k_major_offset(m, k)
                    cs[comp].append(off)
                    A[off:off + 4] = c.astype(np.float16).view(np.uint8)
                    hits[(off >> 1)] += 1
                    hits[(off >> 1) + 1] += 1
            loads += ld
            ystores += ys
            cstores += cs
    return A, hits, loads, ystores, cstores


def read_tiles(A):
    """A tile bytes -> blocks as rows of 64 values, in tile order (3 x 64 rows)."""
    h = A.view(np.float16).astype(np.int64)
    out = np.zeros((192, 64), np.int64)
    for t in range(3):
        for m in range(64):
            for k in range(64):
                out[64 * t + m, k] = h[(t * TILE_BYTES + k_major_offset(m, k)) >> 1]
    return out


def reference_tiles(img, x0, y0, W, H):
    """The same unit from the whole-image reference: edge expansion, libjpeg colour, h2v2, tile order."""
    hp, wp = -(-H // 16) * 16, -(-W // 16) * 16
    pad = np.pad(img, ((0, hp - H), (0, wp - W), (0, 0)), mode="edge").astype(np.int64)
    Y, Cb, Cr = rgb_ycc_libjpeg(pad[..., 0], pad[..., 1], pad[..., 2])

    def down(P):
        s = P[0::2, 0::2] + P[0::2, 1::2] + P[1::2, 0::2] + P[1::2, 1::2]
        bias = np.where(np.arange(s.shape[1]) % 2 == 0, 1, 2)[None, :]
        return (s + bias) >> 2
    Cbd, Crd = down(Cb), down(Cr)
    out = np.zeros((192, 64), np.int64)
    for yy in range(UNIT_H):
        for xx in range(UNIT_W):
            y, x = min(y0 + yy, hp - 1), min(x0 + xx, wp - 1)
            t, m, k = y_slot(xx, yy)
            out[64 * t + m, k] = Y[y, x] - 128
    for cy in range(8):
        for cx in range(256):
            y, x = min(y0 // 2 + cy, hp // 2 - 1), min(x0 // 2 + cx, wp // 2 - 1)
            for comp, P in ((0, Cbd), (1, Crd)):
                t, m, k = c_slot(cx, cy, comp)
                out[64 * t + m, k] = P[y, x] - 128
    return out


def test_image(W, H, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([128 + 90 * np.sin(xx / 37.0 + c) * np.cos(yy / 23.0 - c) for c in range(3)], -1)
    return np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8)


def main():
    result = {"design": {"unit": [UNIT_W, UNIT_H], "staging_bytes": STAGING_BYTES, "a_bytes": A_BYTES,
                         "tma_box": [192, 16, 1], "tma_element_bytes": 8}}
    # (1) + (3) on one full unit
    img = test_image(512, 16, 1)
    st = fixup(tma_load(img, 0, 0, 512, 16), 512, 16)
    A, hits, loads, ys, cs = colour_stage(st)
    once = bool((hits == 1).all())
    banks = {}
    for name, acc, width in (("load_u32", loads, 4), ("store_y_u64", ys, 8), ("store_c_u32", cs, 4)):
        got = [wavefronts(a, width) for a in acc]
        banks[name] = {"instructions": len(got), "wavefronts_max": max(g[0] for g in got),
                       "wavefronts_ideal": got[0][1], "wavefronts_total": sum(g[0] for g in got)}
    print(f"(1) every A element written once: {once}")
    print("(3) banks per warp instruction (32 tasks of a unit):")
    for k, v in banks.items():
        print(f"    {k:12s} {v['instructions']:4d} instructions, wavefronts max {v['wavefronts_max']}"
              f" (ideal {v['wavefronts_ideal']}), total {v['wavefronts_total']}")
    # (2) every unit of two images, one with partial units on both edges and a padded pitch
    checks = []
    for W, H in ((1920, 1080), (1000, 700)):
        img = test_image(W, H, 2)
        bad = 0
        units = 0
        for y0 in range(0, -(-H // 16) * 16, 16):
            for x0 in range(0, -(-W // 16) * 16, UNIT_W):
                vw, vh = min(UNIT_W, W - x0), min(UNIT_H, H - y0)
                st = fixup(tma_load(img, x0, y0, W, H), vw, vh)
                A, hits, *_ = colour_stage(st)
                got = read_tiles(A)
                ref = reference_tiles(img, x0, y0, W, H)
                mcus = -(-min(UNIT_W, -(-W // 16) * 16 - x0) // 16)   # MCUs of this unit that exist
                rows = [64 * (m >> 4) + 32 * (b >> 1) + 2 * (m & 15) + (b & 1) for m in range(mcus) for b in range(4)] + \
                       [128 + m for m in range(mcus)] + [160 + m for m in range(mcus)]
                bad += int((got[rows] != ref[rows]).any(axis=1).sum())
                units += 1
        print(f"(2) {W}x{H}: {units} units, blocks different from the reference: {bad}")
        checks.append({"image": [W, H], "units": units, "bad_blocks": bad})
    # (4) budget of the whole encoder CTA (2-deep pipeline), in bytes
    budget = {"staging x2": 2 * STAGING_BYTES, "A tiles x2": 2 * A_BYTES, "B luma+chroma hi+lo": 4 * TILE_BYTES,
              "coefficients int16 (192 blocks)": 192 * 128, "Huffman tables": 2048, "barriers etc": 1024}
    used = sum(budget.values())
    budget["left for bit buffers (of 227 KB)"] = 227 * 1024 - used
    print("(4) shared memory:", ", ".join(f"{k} {v / 1024:.0f} KB" for k, v in budget.items()))
    result.update({"every_element_once": once, "banks": banks, "images": checks, "smem_budget": budget})
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jpeg_enc_dataflow.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
