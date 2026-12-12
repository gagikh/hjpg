"""Baseline JPEG in numpy, stage by stage, in the order nvJPEG runs them.

Encode (Pillow / libjpeg does this for real; modelled to show the data):
    RGB -> YCbCr -> 4:2:0 chroma subsampling -> 8x8 blocks, level shift -128 -> DCT -> quantize -> zigzag
Decode (what nvJPEG does; the stage names follow its pipeline):
    Huffman decode (serial: CPU, or the hardware JPEG engine on A100/H100)
    -> dequantize -> IDCT (8x8) -> level shift +128 -> chroma upsample -> YCbCr -> RGB
The entropy-coded size is an estimate (JPEG size categories, ~4 bit Huffman codes), not a real Huffman table.
"""
import numpy as np

from dct_core import dct_matrix

LUMA_Q = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float).reshape(8, 8)
CHROMA_Q = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32, float).reshape(8, 8)

C8 = dct_matrix(8)


def quant_table(base, quality):
    """IJG quality scaling (libjpeg / Pillow): quality 1..100."""
    q = max(1, min(100, int(quality)))
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((base * s + 50) / 100), 1, 255)


def zigzag_order(n=8):
    idx = sorted(((i, j) for i in range(n) for j in range(n)),
                 key=lambda p: (p[0] + p[1], p[1] if (p[0] + p[1]) % 2 == 0 else p[0]))
    return np.array([i * n + j for i, j in idx])


ZIGZAG = zigzag_order()


def rgb_to_ycbcr(rgb):
    r, g, b = [rgb[..., i].astype(float) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], -1)


def ycbcr_to_rgb(ycc):
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], -1), 0, 255)


def pad_to(a, m):
    h, w = a.shape[:2]
    H, W = -(-h // m) * m, -(-w // m) * m
    return np.pad(a, ((0, H - h), (0, W - w)) + ((0, 0),) * (a.ndim - 2), mode="edge")


def to_blocks(plane):
    h, w = plane.shape
    return plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)       # (by, bx, 8, 8)


def from_blocks(b):
    by, bx = b.shape[:2]
    return b.transpose(0, 2, 1, 3).reshape(by * 8, bx * 8)


def block_dct(blocks):
    return np.einsum("ij,yxjk,lk->yxil", C8, blocks, C8)


def block_idct(coefs):
    return np.einsum("ji,yxjk,kl->yxil", C8, coefs, C8)


def category(v):
    """JPEG size category: bits needed for |v|."""
    a = np.abs(v).astype(np.int64)
    return np.where(a == 0, 0, np.floor(np.log2(np.maximum(a, 1))).astype(int) + 1)


def estimate_bits(q):
    """Rough entropy-coded size of quantized blocks q (by, bx, 8, 8)."""
    zz = q.reshape(q.shape[0], q.shape[1], 64)[..., ZIGZAG]
    dc = zz[..., 0].ravel()
    ddc = np.diff(np.concatenate([[0], dc]))
    bits = float(np.sum(category(ddc) + 3))
    ac = zz[..., 1:]
    nz = ac != 0
    bits += float(np.sum(np.where(nz, category(ac) + 4, 0)))
    bits += 4 * ac.shape[0] * ac.shape[1]                                    # EOB per block
    return bits


def encode(rgb, quality=75, subsample=True):
    """All encode stages; returns a dict the viewer can show."""
    h, w = rgb.shape[:2]
    st = {"rgb": rgb.astype(float), "h": h, "w": w, "quality": quality}
    ycc = rgb_to_ycbcr(rgb)
    st["ycbcr"] = ycc
    m = 16 if subsample else 8
    ycc = pad_to(ycc, m)
    planes = [ycc[..., 0]]
    for c in (1, 2):
        p = ycc[..., c]
        if subsample:
            p = p.reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2).mean((1, 3))
        planes.append(p)
    st["planes"] = planes
    tables = [quant_table(LUMA_Q, quality), quant_table(CHROMA_Q, quality), quant_table(CHROMA_Q, quality)]
    st["qtables"] = tables
    st["blocks"], st["coefs"], st["quant"] = [], [], []
    for p, t in zip(planes, tables):
        b = to_blocks(p - 128.0)
        c = block_dct(b)
        st["blocks"].append(b)
        st["coefs"].append(c)
        st["quant"].append(np.round(c / t))
    st["bits"] = sum(estimate_bits(q) for q in st["quant"])
    st["nonzero"] = sum(int(np.count_nonzero(q)) for q in st["quant"])
    st["total_coefs"] = sum(q.size for q in st["quant"])
    st["subsample"] = subsample
    return st


def decode(st):
    """The nvJPEG decode stages after Huffman decoding, from the quantized coefficients."""
    out = {"dequant": [], "idct": [], "planes": []}
    for q, t in zip(st["quant"], st["qtables"]):
        d = q * t
        r = block_idct(d)
        out["dequant"].append(d)
        out["idct"].append(r)
        out["planes"].append(np.clip(from_blocks(r) + 128.0, 0, 255))
    y = out["planes"][0]
    chroma = []
    for p in out["planes"][1:]:
        if st["subsample"]:
            p = np.repeat(np.repeat(p, 2, 0), 2, 1)
        chroma.append(p)
    ycc = np.stack([y, chroma[0][:y.shape[0], :y.shape[1]], chroma[1][:y.shape[0], :y.shape[1]]], -1)
    out["ycbcr"] = ycc[:st["h"], :st["w"]]
    out["rgb"] = ycbcr_to_rgb(out["ycbcr"])
    return out


def psnr(a, b):
    mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def synthetic_image(h=384, w=512):
    """A test picture with smooth areas, edges and fine texture (no file needed)."""
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    r = 60 + 150 * xx
    g = 80 + 120 * yy
    b = 140 + 80 * np.sin(6 * xx + 3 * yy)
    img = np.stack([r, g, b], -1)
    cy, cx = 0.45, 0.32
    disk = (yy - cy) ** 2 + ((xx - cx) * w / h) ** 2 < 0.06
    img[disk] = [230, 190, 60]
    img[(xx > 0.62) & (xx < 0.9) & (yy > 0.15) & (yy < 0.55)] = [30, 40, 70]
    stripes = (xx > 0.62) & (yy > 0.65) & (yy < 0.9)
    img[stripes] = (np.where((np.floor(xx * w / 3) % 2) == 0, 235, 20)[..., None] * np.ones(3))[stripes]
    checker = (xx < 0.25) & (yy > 0.75)
    img[checker] = (np.where(((np.floor(xx * w / 8) + np.floor(yy * h / 8)) % 2) == 0, 220, 40)[..., None]
                    * np.ones(3))[checker]
    return np.clip(img, 0, 255).astype(np.uint8)
