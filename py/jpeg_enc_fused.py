"""The fused persistent encoder kernel (steps 2 + 3 in one kernel): step 5 of the encoder plan (README). Planning
model, no CUDA: roles, pipeline, shared memory budget, the shared Q layout, the persistent schedule, and the
mbarrier protocol with random interleavings and mutations (hfft's py/dataflow64k.py check_protocol).

DESIGN (step 5)
  grid      persistent: G = min(SMs, units) CTAs of 384 threads (three warpgroups); CTA b codes units b, b + G, ...
            (unit = (image units_y + uy) units_x + ux, the order of step 2 / 3); one CTA per SM (smem ~194 KB)
  roles     WG0 warp 0 lane 0  producer: per unit k waits stage_empty[k & 1], arms stage_full[k & 1] with 24 KB of
                               transactions and issues the TMA load of the unit's 16 x 512 pixels (step 2's map).
                               WG0's other warps have no work (setmaxnreg could give their registers away; not
                               needed: 384 threads x 168 registers fit, see (6)).
            WG1  transform     (step 2) waits stage_full, edge fix-up, colour + 4:2:0 into A, fence.proxy.async,
                               WG barrier, releases the staging slot (stage_empty, thread 0); the integer DCs from A
                               (warp sums) into dc[192]; waits q_empty[k & 1]; three tiles of wgmma (B loaded once
                               per CTA), coefficients (DC from dc[]) into Q[k & 1]; WG barrier; q_full (thread 0)
            WG2  entropy       (step 3) its halo predictors (plain loads, before the wait), waits q_full[k & 1], codes
                               (warp w: MCUs 8 w .. 8 w + 7), WG barrier, releases Q (q_empty, thread 0), joins the four
                               warp streams into the unit's slot in global memory, zeroes its buffers, WG barrier
  pipeline  2-deep on both hand-overs: the TMA of unit k + 1 and k + 2 runs while WG1 transforms k; WG1 transforms
            k + 1 while WG2 codes k. WG barriers are named barriers (bar.sync id, 128): 1 for WG1, 2 for WG2.
  Q layout  the coefficients in shared memory, swizzled: element (r, k) at byte r 128 + 4 ((k >> 1) ^ 4 (r & 7)) +
            2 (k & 1). The GEMM's fragment stores (4 B: the pair of columns of fragment registers i, i + 1) of one
            warp hit 8 rows x 4 words: without the swizzle 8-way conflicts, with it one wavefront; the entropy
            warp's row load (lane l: word l ^ 4 (r & 7)) stays one wavefront.
  output    as step 3 (enc_entropy_t): per unit a slot of SLOT_WORDS words and its bit length; step 4 unchanged.
  proxies   A and B: generic stores, then wgmma (async proxy) reads: fence.proxy.async before the WG barrier.
            staging: TMA (async) writes, generic reads after the mbarrier; the next TMA into the slot only after
            stage_empty, which WG1 arrives on after its barrier (all its reads done): the usual consumer-release.
            Q: generic only (written by WG1's fragment stores, read by WG2), ordered by q_full / q_empty.

Checks: (1) shared memory budget; (2) Q store and load wavefronts (fragment layout, swizzle); (3) the schedule:
units per CTA; (4) the protocol: random interleavings of producer, TMA deliveries, WG1, WG2 for 1, 2, 3, 7 units, no
buffer overwritten before it is read, every read sees its unit, no arrival on a full phase, no deadlock; (5) every
mutation caught; (6) registers: 384 threads, 168 per thread available with one CTA per SM.

Run:  python jpeg_enc_fused.py      writes jpeg_enc_fused.json
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "app"))
from jpeg_enc_dataflow import wavefronts  # noqa: E402

KB = 1024
SMEM_LIMIT = 227 * KB
THREADS = 384


# ------------------------------------------------------------------ (1) shared memory
def budget():
    parts = [("staging x 2", 2 * 24576), ("A (3 tiles)", 24576), ("B (luma, chroma: hi, lo)", 32768),
             ("Q x 2", 2 * 24576), ("Huffman tables", 2176), ("warp bit buffers (worst case)", 4 * 2490 * 4),
             ("dc[192] int16", 384), ("barriers (8 x 8 B), halo predictors, warp bit counts", 64 + 16 + 16)]
    off, layout = 0, []
    for name, size in parts:
        align = 1024 if name.startswith(("staging", "A", "B")) else 128
        off = (off + align - 1) // align * align
        layout.append({"name": name, "offset": off, "bytes": size})
        off += size
    total = off + 1024                                   # slack for aligning the dynamic base to 1 KB
    return layout, total


# ------------------------------------------------------------------ (2) the Q layout
def q_offset(r, k, swizzle=True):
    w = (k >> 1) ^ (4 * (r & 7)) if swizzle else k >> 1
    return r * 128 + 4 * w + 2 * (k & 1)


def frag_row(t, i):
    return ((t >> 5) << 4) + ((t & 31) >> 2) + (((i >> 1) & 1) << 3)


def frag_col(t, i):
    return ((i >> 2) << 3) + ((t & 3) << 1) + (i & 1)


def q_wavefronts(swizzle):
    """GEMM stores (per warp, per even register i: a 4 B store of columns c, c + 1) and the entropy warp's row loads"""
    stores = []
    for tile in range(3):
        for w in range(4):
            for i in range(0, 32, 2):
                addrs = [q_offset(64 * tile + frag_row(32 * w + l, i), frag_col(32 * w + l, i), swizzle)
                         for l in range(32)]
                assert all(a % 4 == 0 for a in addrs)
                stores.append(wavefronts(addrs, 4)[0])
    loads = [wavefronts([q_offset(r, 2 * l, swizzle) for l in range(32)], 4)[0] for r in range(192)]
    # every element lands once
    seen = {q_offset(r, k, swizzle) for r in range(192) for k in range(64)}
    assert len(seen) == 192 * 64
    return {"store_instructions": len(stores), "store_wavefronts_max": max(stores),
            "store_wavefronts_mean": sum(stores) / len(stores), "load_wavefronts_max": max(loads)}


# ------------------------------------------------------------------ (3) schedule
def schedule(units, sms=132):
    g = min(sms, units)
    per = [len(range(b, units, g)) for b in range(g)]
    return {"units": units, "ctas": g, "units_per_cta_min": min(per), "units_per_cta_max": max(per),
            "tail_efficiency": units / (g * max(per))}


# ------------------------------------------------------------------ (4, 5) the protocol
class Barrier:
    def __init__(self, count):
        self.count = count
        self.pending = count
        self.tx = 0
        self.phase = 0

    def _complete(self):
        if 0 == self.pending and 0 == self.tx:
            self.phase += 1
            self.pending = self.count

    def arrive(self, expect=0):
        assert 0 < self.pending, "arrival on a phase without pending arrivals"
        self.tx += expect
        self.pending -= 1
        self._complete()

    def complete_tx(self, n):
        self.tx -= n
        self._complete()

    def passes(self, parity):
        return (self.phase & 1) != parity


def run(units, mutation=None, seed=0):
    """One CTA's units 0 .. units - 1. True: ran to the end; AssertionError: a race; False: a deadlock."""
    rnd = random.Random(seed)
    m = mutation
    stage_full = [Barrier(1) for _ in range(2)]
    stage_empty = [Barrier(2 if 'stage_empty_count_2' == m else 1) for _ in range(2)]
    q_full = [Barrier(1) for _ in range(2)]
    q_empty = [Barrier(2 if 'q_empty_count_2' == m else 1) for _ in range(2)]
    stage = [None, None]           # the unit a staging slot holds
    stage_read = [True, True]      # its reader is done
    Q = [None, None]
    Q_read = [True, True]
    in_flight = []
    prod = [0]
    wg1 = {"k": 0, "st": "wait_full"}
    wg2 = {"k": 0, "st": "wait_full"}

    def producer():
        k = prod[0]
        if k >= units:
            return False
        s = k & 1
        parity = ((k >> 1) & 1) ^ (0 if 'stage_empty_parity' == m else 1)
        if 'no_stage_empty_wait' != m and not stage_empty[s].passes(parity):
            return False
        stage_full[s].arrive(24576)
        in_flight.append((s, k))
        prod[0] += 1
        return True

    def deliver(x):
        s, k = in_flight.pop(x)
        assert stage_read[s], f"staging {s}: unit {k} lands over unit {stage[s]} before it was read"
        stage[s] = k
        stage_read[s] = False
        stage_full[s].complete_tx(24576)

    def transform():
        k, st = wg1["k"], wg1["st"]
        if k >= units:
            return False
        s = k & 1
        if "wait_full" == st:
            parity = ((k >> 1) & 1) ^ (1 if 'stage_full_parity' == m else 0)
            if 'no_stage_full_wait' != m and not stage_full[s].passes(parity):
                return False
            wg1["st"] = "colour"
        elif "colour" == st:                      # starts reading staging (fix-up, colour: many steps)
            assert stage[s] == k and not stage_read[s], f"WG1 reads unit {stage[s]} for unit {k}"
            if 'early_stage_release' == m:
                stage_empty[s].arrive()
            wg1["st"] = "colour_end"
        elif "colour_end" == st:                  # the last reads, the WG barrier, the release
            assert stage[s] == k and not stage_read[s], f"staging {s} changed under WG1's reads of unit {k}"
            stage_read[s] = True
            if 'early_stage_release' != m:
                stage_empty[s].arrive()
            wg1["st"] = "wait_empty"
        elif "wait_empty" == st:
            q = (k ^ 1) & 1 if 'wrong_q_slot' == m else k & 1
            parity = ((k >> 1) & 1) ^ (0 if 'q_empty_parity' == m else 1)
            if 'no_q_empty_wait' != m and not q_empty[k & 1].passes(parity):
                return False
            assert Q_read[q], f"Q {q}: unit {k} over unit {Q[q]} before it was coded"
            Q[q] = k
            Q_read[q] = False
            q_full[k & 1].arrive()
            wg1["k"] += 1
            wg1["st"] = "wait_full"
        return True

    def entropy():
        k, st = wg2["k"], wg2["st"]
        if k >= units:
            return False
        q = k & 1
        if "wait_full" == st:
            parity = ((k >> 1) & 1) ^ (1 if 'q_full_parity' == m else 0)
            if 'no_q_full_wait' != m and not q_full[q].passes(parity):
                return False
            wg2["st"] = "code"
        elif "code" == st:                        # starts coding (reads Q block by block)
            assert Q[q] == k and not Q_read[q], f"WG2 codes unit {Q[q]} for unit {k}"
            if 'early_q_release' == m:
                q_empty[q].arrive()
            wg2["st"] = "code_end"
        elif "code_end" == st:                    # the last block, the WG barrier, the release
            assert Q[q] == k and not Q_read[q], f"Q {q} changed under WG2's coding of unit {k}"
            Q_read[q] = True
            if 'early_q_release' != m:
                q_empty[q].arrive()
            wg2["k"] += 1
            wg2["st"] = "wait_full"
        return True

    while True:
        moves = [("p", 0), ("1", 0), ("2", 0)] + [("t", x) for x in range(len(in_flight))]
        rnd.shuffle(moves)
        progressed = False
        for kind, x in moves:
            if "t" == kind:
                deliver(x)
                progressed = True
            elif "p" == kind:
                progressed = producer()
            elif "1" == kind:
                progressed = transform()
            else:
                progressed = entropy()
            if progressed:
                break
        if not progressed:
            break
    return prod[0] >= units and wg1["k"] >= units and wg2["k"] >= units and not in_flight


MUTATIONS = ["no_stage_empty_wait", "stage_empty_parity", "no_stage_full_wait", "stage_full_parity",
             "no_q_empty_wait", "q_empty_parity", "no_q_full_wait", "q_full_parity", "early_stage_release",
             "early_q_release", "stage_empty_count_2", "q_empty_count_2", "wrong_q_slot"]


def check_protocol(seeds=300, units=(1, 2, 3, 7)):
    for n in units:
        for seed in range(seeds):
            assert run(n, None, seed), f"deadlock: units {n}, seed {seed}"
    print(f"(4) protocol ok: {seeds} interleavings x units {units}")
    caught_all = {}
    for mu in MUTATIONS:
        caught = False
        for n in units:
            for seed in range(seeds):
                try:
                    caught = not run(n, mu, seed)
                except AssertionError:
                    caught = True
                if caught:
                    break
            if caught:
                break
        caught_all[mu] = caught
        print(f"    mutation {mu:22s} {'caught' if caught else 'NOT CAUGHT'}")
    return caught_all


def main():
    layout, total = budget()
    print("(1) shared memory:")
    for p in layout:
        print(f"    {p['name']:52s} at {p['offset']:6d}  {p['bytes']:6d} B")
    print(f"    total {total} B = {total / KB:.1f} KB of {SMEM_LIMIT // KB} KB")
    assert total <= SMEM_LIMIT
    plain, swz = q_wavefronts(False), q_wavefronts(True)
    print(f"(2) Q stores: wavefronts max {plain['store_wavefronts_max']} without the swizzle, "
          f"{swz['store_wavefronts_max']} with it; entropy row loads {swz['load_wavefronts_max']}")
    assert 1 == swz["store_wavefronts_max"] and 1 == swz["load_wavefronts_max"]
    sched = [schedule(n) for n in (2 * 4 * 68, 64 * 4 * 68, 256 * 8 * 135, 1 * 1 * 16, 1000 * 1 * 16)]
    print("(3) schedule:")
    for s in sched:
        print(f"    {s['units']:7d} units: {s['ctas']} CTAs, {s['units_per_cta_min']}..{s['units_per_cta_max']} per CTA, "
              f"tail efficiency {s['tail_efficiency']:.3f}")
    caught = check_protocol()
    ok = all(caught.values())
    print(f"(5) every mutation caught: {ok}")
    regs = 65536 // THREADS // 8 * 8
    print(f"(6) registers: {THREADS} threads x {regs} available (step 2 kernel 77, step 3 kernel 48)")
    with open(os.path.join(HERE, "jpeg_enc_fused.json"), "w") as f:
        json.dump({"smem": {"layout": layout, "total": total}, "q_wavefronts": {"plain": plain, "swizzled": swz},
                   "schedule": sched, "mutations_caught": caught, "registers_available": regs, "all_ok": ok}, f,
                  indent=1)
    assert ok


if __name__ == "__main__":
    main()
