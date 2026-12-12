"""Step 3's bit packing with 32-bit words (funnel shifts) instead of 64-bit shifts, checked bit-exact against the
64-bit definitions on random pieces.

- append(hi, lo, c, L): (hi:lo) << L | c for L < 32: hi = funnelshift_l(lo, hi, L), lo = lo << L | c
- merge(P0, P1, n1): (P0 << n1) | P1 when n0 + n1 <= 64 (n1 >= 32: P0 fits lo)
- put_bits(pos, v, n): the words of stream bits [pos, pos + n) from the end: t = (-(pos + n)) & 31 aligns v's last
  bit; word L = lastw gets lo << t, L - 1 gets funnelshift_l(lo, hi, t), L - 2 gets hi >> (32 - t) (t > 0); words
  before pos's word are not written
"""
import random

M32 = 0xFFFFFFFF


def fsl(lo, hi, s):  # __funnelshift_l: high 32 bits of (hi:lo) << (s & 31)
    s &= 31
    return (((hi << 32) | lo) << s >> 32) & M32


def append(hi, lo, c, L):
    assert 0 <= L < 32
    return fsl(lo, hi, L), ((lo << L) & M32) | c


def merge(h0, l0, h1, l1, n1):
    if n1 < 32:
        return fsl(l0, h0, n1) | h1, ((l0 << n1) & M32) | l1
    return ((l0 << (n1 - 32)) & M32) | h1, l1


def put_ref(buf, pos, v, n):
    x = (v << (64 - n)) & ((1 << 64) - 1)
    f, sh, lastw = pos >> 5, pos & 31, (pos + n - 1) >> 5
    buf[f] |= (x >> (32 + sh)) & M32
    if lastw > f:
        buf[f + 1] |= (x >> sh) & M32
    if lastw > f + 1:
        buf[f + 2] |= (x << (32 - sh)) & M32


def put32(buf, pos, hi, lo, n):
    f, lastw = pos >> 5, (pos + n - 1) >> 5
    t = (-(pos + n)) & 31
    buf[lastw] |= (lo << t) & M32
    if lastw - 1 >= f:
        buf[lastw - 1] |= fsl(lo, hi, t)
    if lastw - 2 >= f:
        buf[lastw - 2] |= hi >> (32 - t) if t else 0


def main():
    rng = random.Random(1)
    bad = 0
    for _ in range(200000):
        n = rng.randint(1, 63)
        v = rng.getrandbits(n)
        pos = rng.randint(0, 200)
        a, b = [0] * 12, [0] * 12
        put_ref(a, pos, v, n)
        put32(b, pos, v >> 32, v & M32, n)
        bad += a != b
        # appends and merges
        n0 = rng.randint(0, 40)
        v0 = rng.getrandbits(n0) if n0 else 0
        L = rng.randint(0, min(31, 64 - n0))
        c = rng.getrandbits(L) if L else 0
        h, l = append(v0 >> 32, v0 & M32, c, L)
        bad += ((h << 32) | l) != ((v0 << L) | c)
        n1 = rng.randint(0, 64 - n0)
        v1 = rng.getrandbits(n1) if n1 else 0
        h, l = merge(v0 >> 32, v0 & M32, v1 >> 32, v1 & M32, n1)
        bad += ((h << 32) | l) != ((v0 << n1) | v1)
    print("cases 200000 x 3, mismatches", bad)
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
