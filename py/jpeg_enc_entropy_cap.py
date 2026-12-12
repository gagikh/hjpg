"""Step 3 with small warp buffers and an overflow path (encoder plan, "speed": step 3). Planning model, no CUDA:
shared memory and CTAs per SM against the buffer size, how often a warp overflows a buffer of C words (the step 3
model's coder on its images), the bounds of the capped buffer, and the overflow worklist with random orders and
mutations (as py/jpeg_enc_fused.py).

Why: job 442202 timed step 3 at 7.6 ms (4K x 64, q75), 3 CTAs per SM: each CTA holds four worst-case warp buffers
(4 x 2490 words = 39 KB, 15x the mean unit) and zeroes all of them per unit; the coder itself (shared atomics: 1.4
to 3 wavefronts per atomicOr, py/jpeg_enc_entropy.json) is not the first suspect.

DESIGN
  buffers   each warp codes into C words of shared memory (C = 512: 2 KB). Before ORing a block's bits the warp
            checks bits + block_bits <= 32 C (block_bits from its scan: warp-uniform); if not, the warp stops
            (returns -1) and writes nothing more. A block's writes end at word (bits + block_bits - 1) >> 5 <= C - 1;
            read_bits32 reads word idx + 1 only below C.
  kernel    as step 3 (one CTA of 128 per unit), smem 24 KB Q + 2.1 KB tables + 4 C words: C = 512 -> 34.5 KB,
            6 CTAs per SM (C = 256 -> 7). Only the 4 C words are zeroed. If every warp fits, the join writes the
            slot and the bit length as before. If any warp overflowed, thread 0 appends the unit to a worklist
            (atomicAdd on its counter; the slot is left alone).
  fallback  a second kernel, launched after it on the same stream, G = 3 SMs CTAs of 128 with the full 2490-word
            buffers (today's kernel body): CTA b codes worklist entries b, b + G, ... < count (count read at its
            start: the kernel boundary orders it after every append). Its output is today's, so the slot and the
            bit length of every unit are as before: steps 4 and 5 unchanged.
  counter   zeroed by a 4 B cudaMemsetAsync before the main kernel (every encode)
  quality   >= 98: the main kernel would overflow on most units of a detailed picture (py: q100 warps up to 750
            words): launch() runs the full-buffer kernel over every unit directly.

Checks: (1) shared memory, CTAs per SM for C = 256 .. 2490; (2) overflow rates per C on the step 3 model's images and
qualities; (3) the capped buffer: random and adversarial blocks, no write at or past word C, no read past it, the
stream equals the uncapped one whenever it fits; (4) the worklist over two encodes in random CTA orders: every unit's
slot written exactly once per encode by the right kernel; (5) every mutation caught.

Run:  python jpeg_enc_entropy_cap.py [--quick]      writes jpeg_enc_entropy_cap.json
"""
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "app"))
import jpeg_enc_entropy as E  # noqa: E402
from jpeg_model import synthetic_image  # noqa: E402
from jpeg_enc_dataflow import test_image  # noqa: E402

KB = 1024
SM_SMEM = 228 * KB
CTA_RESERVED = KB
FULL_WORDS = 2490
Q_BYTES = 192 * 64 * 2
TABLE_BYTES = (2 * 256 + 2 * 16) * 4
CAPS = (256, 384, 512, 768, FULL_WORDS)


# ------------------------------------------------------------------ (1) shared memory
def budget(cap):
    total = Q_BYTES + TABLE_BYTES + 4 * 4 * cap + 8 + 16 + 16 + 128   # barrier, predictors, warp bits, alignment
    return total, SM_SMEM // (total + CTA_RESERVED)


# ------------------------------------------------------------------ (2) overflow rates
def warp_words(images, qualities):
    """Words per warp stream of every warp of every unit (the step 3 model's coder)"""
    out = {}
    for name, rgb in images:
        for q in qualities:
            Qs, comp, my_mx, ht, dcinfo, qt = E.coefficients(rgb, q)
            my, mx = my_mx
            dc, ac = E.tables(ht)
            stats = {"load_wavefronts": [], "lookup_wavefronts": [], "atomic_wavefronts": [], "warp_bits": [],
                     "piece_max": 0, "lane_max": 0, "block_max": 0}
            for uy in range(my):
                for ux in range(-(-mx // E.MCUS_PER_UNIT)):
                    U, valid = E.unit_array(Qs, my_mx, uy, ux)
                    E.code_unit(U, valid, [0, 0, 0], dc, ac, stats, FULL_WORDS)
            out[(name, q)] = [(b + 31) // 32 for b in stats["warp_bits"]]
    return out


# ------------------------------------------------------------------ (3) the capped buffer
class CappedBuffer(E.WarpBuffer):
    def __init__(self, cap, mutation=None):
        super().__init__(cap + 8)        # room to see a write past the cap
        self.cap = cap
        self.m = mutation
        self.overflow = False

    def block(self, lanes):
        if self.overflow:
            return None
        total = sum(sum(L for _, L in out) for out in lanes)
        limit = 32 * self.cap + (32 if 'check_one_word_late' == self.m else 0)
        if 'no_check' != self.m and self.bits + total > limit:
            self.overflow = True
            return None
        counts = super().block(lanes)
        used = (self.bits + 31) >> 5
        assert used <= self.cap, f"a write at word {used - 1}, the buffer has {self.cap}"
        return counts


def check_capped(mutation=None, seeds=60):
    """Random sequences of blocks (photo-like and adversarial) into capped buffers; True when all is fine"""
    _, ht = E.pillow_tables(90)
    dc, ac = E.tables(ht)
    rng = np.random.default_rng(3)
    for seed in range(seeds):
        cap = [16, 40, 64][seed % 3]
        ref = E.WarpBuffer(FULL_WORDS)
        buf = CappedBuffer(cap, mutation)
        for _ in range(48):
            density = rng.choice([0.05, 0.3, 1.0])
            zz = np.where(rng.random(64) < density, rng.integers(-1023, 1024, 64), 0)
            lanes, _, _ = E.lane_bits(zz, 0, dc[0], ac[0])
            ref.block(lanes)
            buf.block(lanes)
        if not buf.overflow:
            if buf.bitstring() != ref.bitstring():
                return False
        else:
            # the stopped buffer: never past the cap, and the full stream really did not fit
            if ref.bits <= 32 * cap:
                return False
    return True


# ------------------------------------------------------------------ (4) the worklist
def encode_twice(sizes, cap, mutation=None, seed=0):
    """Two encodes of the same units (stream sizes in words per warp); main kernel CTAs in random order, then the
    fallback CTAs in random order. True: every slot written once per encode, by the right kernel."""
    rnd = random.Random(seed)
    m = mutation
    counter = [0]
    worklist = [None] * len(sizes)
    for encode in range(2):
        if 'no_reset' != m or 0 == encode:
            counter[0] = 0
        writes = [[] for _ in sizes]
        order = list(range(len(sizes)))
        rnd.shuffle(order)
        for u in order:                                       # main kernel
            fits = all(w <= cap for w in sizes[u]) if 'fits_any_warp' != m else any(w <= cap for w in sizes[u])
            if fits:
                writes[u].append("main")
            elif 'no_append' != m:
                i = counter[0]
                counter[0] += 1
                assert i < len(worklist), "worklist overrun"
                worklist[i] = u
        g = 3
        count = counter[0]
        ctas = list(range(g))
        rnd.shuffle(ctas)
        for b in ctas:                                        # fallback kernel
            start = b + (1 if 'fallback_skips_first' == m and 0 == b else 0)
            for i in range(start, count, g):
                writes[worklist[i]].append("fallback")
        for u, w in enumerate(writes):
            fits = all(x <= cap for x in sizes[u])
            if w != (["main"] if fits else ["fallback"]):
                return False
    return True


MUTATIONS_BUF = ["no_check", "check_one_word_late"]
MUTATIONS_LIST = ["no_reset", "no_append", "fits_any_warp", "fallback_skips_first"]


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    print("(1) shared memory per CTA and CTAs per SM:")
    smem = {}
    for c in CAPS:
        total, ctas = budget(c)
        smem[c] = {"bytes": total, "ctas_per_sm": ctas, "warps_per_sm": 4 * ctas, "zeroed_words": 4 * c}
        print(f"    C = {c:4d} words: {total / KB:5.1f} KB, {ctas} CTAs ({4 * ctas} warps) per SM, zeroing {4 * c} words")

    images = [("synthetic", synthetic_image()), ("noise 1000x700", test_image(1000, 700, 2))]
    qualities = (75, 95) if quick else (50, 75, 90, 95, 100)
    ww = warp_words(images, qualities)
    rates = []
    print("(2) units with a warp over C words (they go to the fallback):")
    for (name, q), words in ww.items():
        units = np.array(words).reshape(-1, 4).max(axis=1)
        row = {"image": name, "quality": q, "units": int(len(units)), "warp_words_max": int(units.max()),
               "warp_words_mean": float(np.mean(words))}
        row.update({f"overflow_{c}": float(np.mean(units > c)) for c in CAPS[:-1]})
        rates.append(row)
        print(f"    {name:16s} q{q:3d}: warp words mean {row['warp_words_mean']:6.1f} max {row['warp_words_max']:4d}; "
              + ", ".join(f"C {c}: {100 * row[f'overflow_{c}']:5.1f} %" for c in CAPS[:-1]))

    capped = check_capped()
    print(f"(3) capped buffer: {capped}")
    sizes_rnd = random.Random(1)
    ok_list = True
    for seed in range(200):
        n = sizes_rnd.randint(1, 12)
        sizes = [[sizes_rnd.choice([10, 100, 300, 600, 900]) for _ in range(4)] for _ in range(n)]
        ok_list &= encode_twice(sizes, 512, None, seed)
    print(f"(4) worklist: 200 random batches x 2 encodes ok: {ok_list}")
    caught = {}
    for mu in MUTATIONS_BUF:
        try:
            caught[mu] = not check_capped(mu)
        except (AssertionError, IndexError):   # a write past the cap (and past the model's slack)
            caught[mu] = True
    for mu in MUTATIONS_LIST:
        c = False
        for seed in range(200):
            n = 1 + seed % 12
            sizes = [[[10, 100, 300, 600, 900][(seed * 7 + u * 3 + w) % 5] for w in range(4)] for u in range(n)]
            try:
                c = not encode_twice(sizes, 512, mu, seed)
            except (AssertionError, IndexError, TypeError):
                c = True
            if c:
                break
        caught[mu] = c
    for mu, c in caught.items():
        print(f"    mutation {mu:22s} {'caught' if c else 'NOT CAUGHT'}")
    ok = capped and ok_list and all(caught.values())
    print(f"(5) every mutation caught, all ok: {ok}   ({time.time() - t0:.0f} s)")
    with open(os.path.join(HERE, "jpeg_enc_entropy_cap.json"), "w") as f:
        json.dump({"smem": {str(c): v for c, v in smem.items()}, "overflow": rates, "capped_ok": capped,
                   "worklist_ok": ok_list, "mutations_caught": caught, "all_ok": ok}, f, indent=1)
    assert ok


if __name__ == "__main__":
    main()
