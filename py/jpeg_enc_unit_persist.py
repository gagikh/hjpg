"""Step 2 persistent and pipelined (encoder plan, "speed" after step 5's timing): planning model, no CUDA: shared
memory budget and occupancy, the Q-in-A layout against TMA's 128 B swizzle, the persistent schedule, and the
mbarrier / bulk-group protocol with random interleavings and mutations (as py/jpeg_enc_fused.py, hfft's
py/dataflow64k.py check_protocol).

Why: job 442202 timed step 2 (src/enc_unit_wgmma.cu) at 275 GB/s of RGB (of 3352): one unit per CTA, the TMA load,
the B copy (32 KB from L2 per unit) and the stores never overlap, and the coefficient stores are 2 B scattered
fragment stores (8 rows x 8 B per warp store: a quarter of each 32 B sector used).

DESIGN
  grid      persistent: G = min(2 SMs, units) CTAs of 160 threads, two per SM (smem ~105 KB each); CTA b transforms
            units b, b + G, ... (unit = (image units_y + uy) units_x + ux); B copied into shared memory once.
  roles     warps 0..3 (the warpgroup)  transform: per unit k (slot s = k & 1)
                1 wait full[s] (parity (k >> 1) & 1)
                2 thread 0: cp.async.bulk.wait_group.read 0 (the previous unit's Q store has read A); WG barrier
                3 edge fix-up, colour + 4:2:0 into A (staging reads), fence.proxy.async, WG barrier, thread 0
                  arrives on empty[s]
                4 integer DCs from A into dc[192]; WG barrier
                5 three tiles of wgmma (B resident): accumulators of all three in registers (96 floats); WG barrier
                  (every wgmma read of A done)
                6 the coefficients (DC from dc[]) into A as int16: A's layout IS TMA's 128 B swizzle (row r of the
                  192: 128 B, 16 B chunk c at c ^ (r & 7)), packed pairs (fragment registers i, i + 1) as 4 B stores;
                  fence.proxy.async; WG barrier; thread 0 issues one TMA tensor store (box 64 x 192 int16) of A to
                  the unit's Q rows and commits the bulk group
              after the last unit thread 0 waits for the group (wait_group 0) before the CTA exits.
            warp 4 lane 0  producer: per unit k waits empty[s] (parity ((k >> 1) & 1) ^ 1), arms full[s] with 24 KB
              and issues the TMA load (step 2's map). Warp 4's other lanes have no work.
  pipeline  2-deep staging: the load of k + 1 (and k + 2 once k's colour ends) runs while k is transformed; the Q
            store of k runs during k + 1's wait and colour until step 2's wait (the read of 24 KB of shared memory:
            short). Two CTAs per SM overlap each other's phases as well.
  output    unchanged (Q in global memory, row-major, unit-major): steps 3 and 4 and every test as before.
  proxies   staging: TMA writes, generic reads after full; next TMA after empty, which follows the WG barrier.
            A: generic writes (colour, Q), then async reads (wgmma, the TMA store): fence.proxy.async before the
            barrier each time; the async read of the store must finish before generic writes: wait_group.read.

Checks: (1) shared memory and CTAs per SM; (2) the Q-in-A layout equals TMA's 128 B swizzle (and A's own layout)
and the packed fragment stores take one wavefront; (3) schedule; (4) protocol: random interleavings of producer,
TMA loads, the warpgroup, TMA stores, for 1, 2, 3, 7 units: no buffer overwritten before it is read, every read sees
its unit, no deadlock, nothing in flight at exit; (5) every mutation caught; (6) registers: 160 threads x 2 CTAs.

Run:  python jpeg_enc_unit_persist.py      writes jpeg_enc_unit_persist.json
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jpeg_enc_fused import Barrier, q_wavefronts  # noqa: E402

KB = 1024
SM_SMEM = 228 * KB          # per SM
CTA_RESERVED = 1 * KB       # the runtime's per-CTA reservation
SMEM_LIMIT = 227 * KB
THREADS = 160
STAGES = 2


# ------------------------------------------------------------------ (1) shared memory
def budget():
    parts = [("staging x %d (TMA box 16 x 1536 B)" % STAGES, STAGES * 24 * KB), ("A / Q (3 tiles, 128 B swizzle)", 24 * KB),
             ("B (luma hi, lo, chroma hi, lo)", 32 * KB), ("barriers full[2], empty[2]", 64), ("dc[192] int16", 384)]
    layout, off = [], 0
    for name, n in parts:
        layout.append({"name": name, "offset": off, "bytes": n})
        off += n
    total = off + 1024          # slack: aligned to 1024 B by hand
    ctas = SM_SMEM // (total + CTA_RESERVED)
    return layout, total, ctas


# ------------------------------------------------------------------ (2) layouts
def a_offset(row, k):
    """src/jpeg_enc_common.cuh k_major_offset over the 3 tiles (row 0..191, k = int16 / half column)"""
    t, r = row >> 6, row & 63
    return (t << 13) + ((r >> 3) << 10) + ((r & 7) << 7) + ((((k << 1) >> 4) ^ (r & 7)) << 4) + ((k << 1) & 15)


def tma_swizzle128(row, k):
    """TMA SWIZZLE_128B: box rows of 128 B (64 int16), 16 B chunk c of row r at c ^ (r & 7) (1024 B aligned)"""
    byte = k * 2
    return row * 128 + ((((byte >> 4) ^ (row & 7)) << 4) | (byte & 15))


def q_word_offset(row, k):
    """src/jpeg_entropy_common.cuh q_word<true>: word (row, k >> 1) at row 32 + ((k >> 1) ^ 4 (row & 7))"""
    return 4 * ((row << 5) + ((k >> 1) ^ ((row & 7) << 2))) + 2 * (k & 1)


def check_layouts():
    same_a = all(a_offset(r, k) == tma_swizzle128(r, k) for r in range(192) for k in range(64))
    same_q = all(q_word_offset(r, k) == tma_swizzle128(r, k) for r in range(192) for k in range(64))
    return same_a, same_q


# ------------------------------------------------------------------ (3) schedule
def schedule(units, sms=132, per_sm=2):
    g = min(per_sm * sms, units)
    per = [len(range(b, units, g)) for b in range(g)]
    return {"units": units, "ctas": g, "units_per_cta_min": min(per), "units_per_cta_max": max(per),
            "tail_efficiency": units / (g * max(per))}


# ------------------------------------------------------------------ (4, 5) the protocol
def run(units, mutation=None, seed=0):
    """One CTA's units 0 .. units - 1. True: ran to the end; AssertionError: a race; False: a deadlock."""
    rnd = random.Random(seed)
    m = mutation
    full = [Barrier(1) for _ in range(STAGES)]
    empty = [Barrier(2 if 'empty_count_2' == m else 1) for _ in range(STAGES)]
    stage = [None] * STAGES        # the unit a staging slot holds
    stage_read = [True] * STAGES   # its reader is done
    a = [None]                     # ("rgb", k) or ("q", k)
    loads = []                     # TMA loads in flight: (slot, unit)
    stores = []                    # TMA stores in flight: [unit, reading done?]
    prod = [0]
    wg = {"k": 0, "st": "wait_full", "exited": False}

    def producer():
        k = prod[0]
        if k >= units:
            return False
        s = k % STAGES
        parity = ((k // STAGES) & 1) ^ (0 if 'empty_parity' == m else 1)
        if 'no_empty_wait' != m and not empty[s].passes(parity):
            return False
        full[s].arrive(24576)
        loads.append((s, k))
        prod[0] += 1
        return True

    def deliver(x):
        s, k = loads.pop(x)
        assert stage_read[s], f"staging {s}: unit {k} lands over unit {stage[s]} before it was read"
        stage[s] = k
        stage_read[s] = False
        full[s].complete_tx(24576)

    def store_step(x):             # a store reads A in two steps, then its group is "read"; the write is not modelled
        st = stores[x]
        assert not wg["exited"], f"the Q store of unit {st[0]} reads shared memory of a CTA that has exited"
        assert a[0] == ("q", st[0]), f"Q store of unit {st[0]} reads A holding {a[0]}"
        if st[1]:
            stores.pop(x)
        else:
            st[1] = True

    def transform():
        k, st = wg["k"], wg["st"]
        if k >= units:
            if wg["exited"]:
                return False
            if 'no_final_wait' != m and stores:
                return False       # wait_group 0
            wg["exited"] = True
            return True
        s = (k + 1) % STAGES if 'wrong_slot' == m else k % STAGES
        if "wait_full" == st:
            parity = ((k // STAGES) & 1) ^ (1 if 'full_parity' == m else 0)
            if 'no_full_wait' != m and not full[k % STAGES].passes(parity):
                return False
            wg["st"] = "wait_read"
        elif "wait_read" == st:    # thread 0: wait_group.read 0 (mutation: read 1, i.e. one group may be pending)
            allowed = 1 if 'wait_read_1' == m else 0
            if 'no_store_wait' != m and len(stores) > allowed:
                return False
            wg["st"] = "colour"
        elif "colour" == st:       # first staging reads, first A writes
            assert stage[s] == k and not stage_read[s], f"WG reads unit {stage[s]} for unit {k}"
            assert not stores, f"colour of unit {k} overwrites A while a Q store reads it"
            a[0] = ("rgb", k)
            if 'early_release' == m:
                empty[s].arrive()
            wg["st"] = "colour_end"
        elif "colour_end" == st:   # the last reads, the WG barrier, the release
            assert stage[s] == k and not stage_read[s], f"staging {s} changed under the WG's reads of unit {k}"
            assert a[0] == ("rgb", k)
            stage_read[s] = True
            if 'early_release' != m:
                empty[s].arrive()
            wg["st"] = "gemm"
        elif "gemm" == st:         # DCs and the wgmma reads of A
            assert a[0] == ("rgb", k), f"the GEMM of unit {k} reads A holding {a[0]}"
            wg["st"] = "qwrite"
        elif "qwrite" == st:       # Q into A, fence, barrier, the store
            a[0] = ("q", k)
            stores.append([k, False])
            wg["k"] += 1
            wg["st"] = "wait_full"
        return True

    while True:
        moves = [("p", 0), ("w", 0)] + [("t", x) for x in range(len(loads))] + [("s", x) for x in range(len(stores))]
        rnd.shuffle(moves)
        progressed = False
        for kind, x in moves:
            if "t" == kind:
                deliver(x)
                progressed = True
            elif "s" == kind:
                store_step(x)
                progressed = True
            elif "p" == kind:
                progressed = producer()
            else:
                progressed = transform()
            if progressed:
                break
        if not progressed:
            break
    assert not (wg["exited"] and stores), "the CTA exits while a Q store still reads its shared memory"
    return prod[0] >= units and wg["exited"] and not loads and not stores


MUTATIONS = ["no_empty_wait", "empty_parity", "no_full_wait", "full_parity", "early_release", "empty_count_2",
             "wrong_slot", "no_store_wait", "wait_read_1", "no_final_wait"]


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
        print(f"    mutation {mu:16s} {'caught' if caught else 'NOT CAUGHT'}")
    return caught_all


def main():
    layout, total, ctas = budget()
    print("(1) shared memory:")
    for p in layout:
        print(f"    {p['name']:40s} at {p['offset']:6d}  {p['bytes']:6d} B")
    print(f"    total {total} B = {total / KB:.1f} KB (with alignment slack): {ctas} CTAs per SM")
    assert total <= SMEM_LIMIT and 2 <= ctas
    same_a, same_q = check_layouts()
    swz = q_wavefronts(True)
    print(f"(2) A layout == TMA 128 B swizzle: {same_a}; q_word<true> == TMA 128 B swizzle: {same_q}; "
          f"packed fragment stores: {swz['store_wavefronts_max']} wavefront")
    assert same_a and same_q and 1 == swz["store_wavefronts_max"]
    sched = [schedule(n) for n in (1 * 1 * 16, 64 * 1 * 32, 1 * 4 * 68, 64 * 4 * 68, 64 * 8 * 135)]
    print("(3) schedule:")
    for s in sched:
        print(f"    {s['units']:6d} units: {s['ctas']} CTAs, {s['units_per_cta_min']}..{s['units_per_cta_max']} per CTA, "
              f"tail efficiency {s['tail_efficiency']:.3f}")
    caught = check_protocol()
    ok = all(caught.values())
    print(f"(5) every mutation caught: {ok}")
    regs = 65536 // (THREADS * ctas) // 8 * 8
    print(f"(6) registers: {THREADS} threads x {ctas} CTAs: {min(regs, 255)} per thread available "
          f"(96 accumulators + step 2's 77)")
    with open(os.path.join(HERE, "jpeg_enc_unit_persist.json"), "w") as f:
        json.dump({"smem": {"layout": layout, "total": total, "ctas_per_sm": ctas},
                   "layouts": {"a_is_tma_swizzle": same_a, "q_word_is_tma_swizzle": same_q},
                   "schedule": sched, "mutations_caught": caught, "registers_available": min(regs, 255),
                   "all_ok": ok}, f, indent=1)
    assert ok


if __name__ == "__main__":
    main()
