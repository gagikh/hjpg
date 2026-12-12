"""The fused encoder kernel, second design (steps 2 + 3 in one persistent kernel with the capped warp buffers):
planning model, no CUDA. Roles, shared memory and register budgets, a throughput estimate from measured H100
timings, and the mbarrier protocol with random interleavings and mutations (as py/jpeg_enc_fused.py, hfft's
py/dataflow64k.py check_protocol).

WHY A SECOND DESIGN
  The first fused kernel (step 5, py/jpeg_enc_fused.py) has one entropy warpgroup per SM: its 4 KB x 4 worst-case
  warp buffers and two Q slots fill shared memory. Step 3 needs many warps (H100, 4K x 64 q75, jobs 442420-6):
      coding warps per SM     24     16     12      8      4
      step 3 (ms)           3.47   4.06   4.86   6.70  12.87
  while step 2 runs nearly as fast with one warpgroup per SM as with two (2.92 vs 2.74 ms). Step 3's capped
  buffers (512 words, py/jpeg_enc_entropy_cap.py) and Q written into the A tile it came from leave room for more.

DESIGN
  grid      persistent: G = min(SMs, units) CTAs; CTA b takes units b, b + G, ... (k = its k-th unit)
  threads   WG0 transform (warps 0..3: wgmma needs a warpgroup-aligned warpgroup), WG1 .. WGE entropy, then one
            producer warp: 128 (E + 1) + 32 threads
  slots     staging[2] (24 KB, TMA -> transform); AQ[S] (24 KB, S = E + 1): the transform writes a unit's A tiles
            into AQ[k % S], the GEMM reads them and its coefficients overwrite them (step 2 persistent's q_word
            layout, which the entropy warps read: q_word<true>); entropy WG k % E codes it from there
  producer  unit k: wait stage_empty[k & 1] (parity ((k >> 1) & 1) ^ 1), arm stage_full[k & 1] with 24 KB, TMA
  transform unit k: wait stage_full[k & 1] (parity (k >> 1) & 1); wait aq_empty[k % S] (parity ((k / S) & 1) ^ 1);
            edge fix-up, colour -> AQ[k % S]; fence.proxy.async; bar; arrive stage_empty[k & 1]; DCs -> dc[]; three
            wgmma tiles; bar (all wgmma reads of A done: wait_group 0 per thread before it); Q into AQ[k % S];
            bar; arrive aq_full[k % S]
  entropy   WG e, units k = e, e + E, ...: halo predictors (global reads, before the wait); wait aq_full[k % S]
            (parity (k / S) & 1); code (capped, warp w: MCUs 8 w ..); bar; arrive aq_empty[k % S]; overflow ->
            the worklist (step 3's list kernel runs after the fused kernel) or join into the unit's slot; zero the
            warp buffers; bar
  output    as step 3: unit slots and bit lengths, the worklist; step 4 unchanged

  S = E would be safe too (the protocol passes: each WG then owns a slot), but the transform would wait for a WG to
  finish before it starts the next unit's colour stage; S = E + 1 lets it run one unit ahead.

Checks: (1) shared memory for E = 2, 3, 4 (double or single staging); (2) registers per thread; (3) the throughput
estimate; (4) the protocol for E = 2, 3: random interleavings of producer, TMA deliveries, transform, E entropy
WGs over 1 .. 9 units: no slot overwritten before it is read, every read sees its unit, no arrival on a full phase,
no deadlock; (5) every mutation caught.

Run:  python jpeg_enc_fused2.py      writes jpeg_enc_fused2.json
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
KB = 1024
SMEM_LIMIT = 227 * KB
REGS = 65536
UNIT = 24576
B_BYTES = 32768
HUFF = 2176
CAP = 512

# measured (jobs 442420-6, 4K x 64, q75): step 3 ms by coding warps per SM; step 2 ms by warpgroups per SM
STEP3_MS = {24: 3.47, 16: 4.06, 12: 4.86, 8: 6.70, 4: 12.87}
STEP2_MS = {2: 2.74, 1: 2.92}
TRANSFORM_REGS = 109  # the first fused kernel's transform warpgroup (3 accumulator tiles); persistent step 2: 168
ENTROPY_REGS = 56


# ------------------------------------------------------------------ (1, 2) budgets
def budget(E, stagings=2):
    S = E + 1
    parts = [("staging", stagings * UNIT, 1024), ("B", B_BYTES, 1024), (f"AQ x {S}", S * UNIT, 1024),
             ("Huffman tables", HUFF, 128), (f"warp buffers {E} x 4 x {CAP} words", E * 4 * CAP * 4, 128),
             ("dc[192]", 384, 128), (f"barriers (4 + 2 x {S}) x 8 B", (4 + 2 * S) * 8, 8),
             (f"predictors, warp bits ({E} WGs)", E * 32, 16)]
    off, layout = 0, []
    for name, size, align in parts:
        off = (off + align - 1) // align * align
        layout.append({"name": name, "offset": off, "bytes": size})
        off += size
    total = off + 1024  # the hand alignment of the dynamic base
    threads = 128 * (E + 1) + 32
    regs = REGS // threads // 8 * 8
    return {"E": E, "stagings": stagings, "layout": layout, "smem": total, "fits": total <= SMEM_LIMIT,
            "threads": threads, "regs_per_thread": regs, "regs_ok": regs >= TRANSFORM_REGS}


# ------------------------------------------------------------------ (3) throughput
def estimate(E):
    """Steps 2 + 3 fused, 4K x 64 q75: bounded below by the slower role alone (one transform warpgroup, 4 E coding
    warps) and above by the two sharing the issue slots completely (their times added, as unfused)"""
    t3 = STEP3_MS.get(4 * E)
    lo = max(STEP2_MS[1], t3)
    hi = STEP2_MS[2] + STEP3_MS[24]
    return {"E": E, "coding_warps": 4 * E, "lower_ms": lo, "unfused_ms": hi}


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


def run(units, E, mutation=None, seed=0):
    """One CTA's units 0 .. units - 1. True: ran to the end; AssertionError: a race; False: a deadlock."""
    rnd = random.Random(seed)
    m = mutation
    S = E + 1
    stage_full = [Barrier(1) for _ in range(2)]
    stage_empty = [Barrier(1) for _ in range(2)]
    aq_full = [Barrier(1) for _ in range(S)]
    aq_empty = [Barrier(2 if 'aq_empty_count_2' == m else 1) for _ in range(S)]
    stage = [None, None]
    stage_read = [True, True]
    aq = [None] * S             # the unit a slot holds
    aq_state = ["free"] * S     # free / a (transform writing A, GEMM) / q (coded by an entropy WG)
    in_flight = []
    prod = [0]
    tr = {"k": 0, "st": "wait_stage"}
    ent = [{"k": e, "st": "wait_full"} for e in range(E)]

    def producer():
        k = prod[0]
        if k >= units:
            return False
        s = k & 1
        parity = ((k >> 1) & 1) ^ (0 if 'stage_empty_parity' == m else 1)
        if 'no_stage_empty_wait' != m and not stage_empty[s].passes(parity):
            return False
        stage_full[s].arrive(UNIT)
        in_flight.append((s, k))
        prod[0] += 1
        return True

    def deliver(x):
        s, k = in_flight.pop(x)
        assert stage_read[s], f"staging {s}: unit {k} lands over unit {stage[s]} before it was read"
        stage[s] = k
        stage_read[s] = False
        stage_full[s].complete_tx(UNIT)

    def transform():
        k, st = tr["k"], tr["st"]
        if k >= units:
            return False
        s, a = k & 1, k % S
        if "wait_stage" == st:
            parity = ((k >> 1) & 1) ^ (1 if 'stage_full_parity' == m else 0)
            if 'no_stage_full_wait' != m and not stage_full[s].passes(parity):
                return False
            tr["st"] = "wait_slot"
        elif "wait_slot" == st:
            parity = ((k // S) & 1) ^ (0 if 'aq_empty_parity' == m else 1)
            if 'no_aq_empty_wait' != m and not aq_empty[a].passes(parity):
                return False
            tr["st"] = "colour"
        elif "colour" == st:                       # reads staging, writes A into the slot
            assert stage[s] == k and not stage_read[s], f"transform reads unit {stage[s]} for unit {k}"
            assert "free" == aq_state[a], f"AQ {a}: unit {k}'s A over unit {aq[a]} ({aq_state[a]})"
            aq[a], aq_state[a] = k, "a"
            if 'early_stage_release' == m:
                stage_empty[s].arrive()
            tr["st"] = "colour_end"
        elif "colour_end" == st:
            assert stage[s] == k and not stage_read[s], f"staging {s} changed under the colour stage of {k}"
            stage_read[s] = True
            if 'early_stage_release' != m:
                stage_empty[s].arrive()
            tr["st"] = "gemm"
        elif "gemm" == st:                         # DCs, wgmma reading A, then Q over A
            assert aq[a] == k and "a" == aq_state[a], f"AQ {a} changed under unit {k}'s GEMM"
            aq_state[a] = "q"
            if 'early_aq_full' != m:
                aq_full[a].arrive()
            tr["k"] += 1
            tr["st"] = "wait_stage"
        if 'early_aq_full' == m and "colour_end" == tr["st"]:
            aq_full[a].arrive()
        return True

    def entropy(e):
        w = ent[e]
        k, st = w["k"], w["st"]
        if k >= units:
            return False
        a = (k + 1) % S if 'wrong_aq_slot' == m else k % S
        if "wait_full" == st:
            parity = ((k // S) & 1) ^ (1 if 'aq_full_parity' == m else 0)
            if 'no_aq_full_wait' != m and not aq_full[a].passes(parity):
                return False
            w["st"] = "code"
        elif "code" == st:                         # reads Q block by block
            assert aq[a] == k and "q" == aq_state[a], f"WG {e} codes slot {a} = unit {aq[a]} ({aq_state[a]}) for {k}"
            if 'early_aq_release' == m:
                aq_empty[a].arrive()
            w["st"] = "code_end"
        elif "code_end" == st:
            assert aq[a] == k and "q" == aq_state[a], f"AQ {a} changed under WG {e}'s coding of unit {k}"
            aq_state[a] = "free"
            if 'early_aq_release' != m:
                aq_empty[a].arrive()
            w["k"] += 1 if 'wrong_wg_stride' == m else E
            w["st"] = "wait_full"
        return True

    while True:
        moves = [("p", 0), ("t", 0)] + [("e", e) for e in range(E)] + [("d", x) for x in range(len(in_flight))]
        rnd.shuffle(moves)
        progressed = False
        for kind, x in moves:
            if "d" == kind:
                deliver(x)
                progressed = True
            elif "p" == kind:
                progressed = producer()
            elif "t" == kind:
                progressed = transform()
            else:
                progressed = entropy(x)
            if progressed:
                break
        if not progressed:
            break
    return prod[0] >= units and tr["k"] >= units and all(w["k"] >= units for w in ent) and not in_flight


MUTATIONS = ["no_stage_empty_wait", "stage_empty_parity", "no_stage_full_wait", "stage_full_parity",
             "no_aq_empty_wait", "aq_empty_parity", "no_aq_full_wait", "aq_full_parity", "early_stage_release",
             "early_aq_release", "early_aq_full", "aq_empty_count_2", "wrong_aq_slot", "wrong_wg_stride"]


def check_protocol(Es=(2, 3), seeds=300, units=(1, 2, 3, 4, 5, 9)):
    for E in Es:
        for n in units:
            for seed in range(seeds):
                assert run(n, E, None, seed), f"deadlock: E {E}, units {n}, seed {seed}"
    print(f"(4) protocol ok: E {Es}, {seeds} interleavings x units {units}")
    caught_all = {}
    for mu in MUTATIONS:
        caught = False
        for E in Es:
            for n in units:
                for seed in range(seeds):
                    try:
                        caught = not run(n, E, mu, seed)
                    except AssertionError:
                        caught = True
                    if caught:
                        break
                if caught:
                    break
            if caught:
                break
        caught_all[mu] = caught
        print(f"    mutation {mu:22s} {'caught' if caught else 'NOT CAUGHT'}")
    return caught_all


def main():
    budgets = [budget(2), budget(3), budget(4), budget(4, stagings=1)]
    print("(1, 2) shared memory and registers:")
    for b in budgets:
        print(f"    E {b['E']} ({b['stagings']} staging): {b['smem'] / KB:6.1f} KB {'fits' if b['fits'] else 'DOES NOT FIT'}; "
              f"{b['threads']} threads -> {b['regs_per_thread']} registers "
              f"({'>=' if b['regs_ok'] else '<'} the transform's {TRANSFORM_REGS})")
    est = [estimate(E) for E in (2, 3, 4)]
    print("(3) steps 2 + 3, 4K x 64 q75 (ms): unfused " + f"{est[0]['unfused_ms']:.2f}; fused at best " +
          ", ".join(f"E {e['E']} ({e['coding_warps']} coding warps) {e['lower_ms']:.2f}" for e in est))
    caught = check_protocol()
    ok = all(caught.values())
    print(f"(5) every mutation caught: {ok}")
    chosen = budget(3)
    print(f"choice: E 3, two stagings: {chosen['smem'] / KB:.1f} KB, {chosen['threads']} threads, "
          f"{chosen['regs_per_thread']} registers per thread")
    for p in chosen["layout"]:
        print(f"    {p['name']:40s} at {p['offset']:6d}  {p['bytes']:6d} B")
    with open(os.path.join(HERE, "jpeg_enc_fused2.json"), "w") as f:
        json.dump({"budgets": budgets, "estimate": est, "mutations_caught": caught, "all_ok": ok}, f, indent=1)
    assert ok


if __name__ == "__main__":
    main()
