"""Decoder step D1: parallel Huffman decoding by self-synchronization (Weissenberger and Schmidt, ICPP 2018 and
HiPC 2021), the model of the GPU entropy decoder.

A segment (the whole scan without restart markers, or one restart interval) is a bit stream of N bits after
unstuffing. It is cut into subsequences of S bits; thread i decodes from bit i S in a guessed state, the state being
(b, k): b = block of the MCU (selects the DC/AC tables), k = zigzag index (0: a DC code is next). Decoding from a
wrong place or state produces garbage until it reaches a symbol start that the true decode also has, in the same
state; from there on both are identical (the decoder is deterministic). Jpeg's codes are self-synchronizing in
practice: the garbage decode falls onto the true codeword boundaries after a few codewords, and EOB codes align k.
The block phase b aligns too, because a block decoded with the wrong tables desynchronizes again.

The algorithm (as the GPU will run it):
  pass 1   every thread decodes its own subsequence from (i S, b = 0, k = 0) and records its symbol starts;
           it also records its exit: the first symbol start at or after (i + 1) S, with the state there
  sync     thread i - 1 continues from its exit into subsequence i until it reaches a symbol start (p, b, k) that
           thread i recorded: from p on, thread i's records are right. If it reaches the end of subsequence i first,
           its own decode replaces thread i's, and subsequence i + 1 is checked in the next pass the same way.
           passes = 1 + the longest chain of subsequences that did not synchronize
  output   per subsequence the number of finished blocks; an exclusive scan of these counts gives every
           subsequence its first block (MCU and block of the MCU follow; b is only needed for the tables); the DC
           differences become DCs by a prefix sum per component within the segment (a segmented scan)
The model never uses the true decode to synchronize (only to measure): the joined records of all subsequences
must equal the serial decode's records exactly (bit position, state, symbol, value), so every coefficient and every
DC equals D0's (py/jpeg_dec_model.py, whose coefficients re-encode to the file byte for byte).

Measured:
  sync distance  from a start every 1024 bits in the guessed state: bits and codewords until the speculative
                 decode meets the true decode in position and full state (b, k), and until it meets in position and
                 k only (the bit/coefficient phase; the block phase may follow later)
  per S          subsequences not synchronized after pass 1, passes, decoded symbols / true symbols (work)
Files: Pillow 4:4:4 / 4:2:2 / 4:2:0 / gray, q50/75/95, standard and optimized tables, without restarts (with
restart markers each interval is a short segment of its own); our GPU encoder's files (data/h100/assembly_out/).

  phase          4:2:0 with the best of the 6 block phases as the guess, and S = 4096 / 8192 / 16384 (--photo)
Images: synthetic 512x384, noise 1000x700 and 1920x1080 (sinusoids + Gaussian noise, jpeg_enc_dataflow.test_image),
and with --photo a real photograph (run of 11 December: accelerated_features/assets/ref.png, 800x600).

Run:  python jpeg_dec_entropy.py [--quick] [--photo image.png]     writes jpeg_dec_entropy.json
      python jpeg_dec_entropy.py --phase-only --photo image.png     adds the phase experiment to the json
"""
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jpeg_dec_model import (decode_symbols, coefficients, parse, pillow_file, test_files,  # noqa: E402
                            synthetic_image, test_image)

SUBSEQ_BITS = (256, 512, 1024, 2048, 4096)
PHASE_S = (4096, 8192, 16384)
START_EVERY = 1024


def sync_distances(seg, guess=(0, 0)):
    """From a start every START_EVERY bits: (bits, codewords) to full sync and to position + k sync."""
    truth = {r[0]: (r[1], r[2]) for r in seg["rec"]}
    tpos = {r[0]: r[2] for r in seg["rec"]}
    end = seg["end"]
    full, phase, never = [], [], 0
    for s in range(START_EVERY, end - 64, START_EVERY):
        st = {"invalid": 0, "overrun": 0}
        hit_k = []

        def stop(p, b, k):
            if tpos.get(p) == k and not hit_k:
                hit_k.append(p)
            return truth.get(p) == (b, k)
        rec, e = decode_symbols(seg["win"], end, s, guess[0], guess[1], seg["tabs"], stop=stop, stats=st)
        if e[0] >= end:
            never += 1
            continue
        full.append((e[0] - s, len(rec)))
        if hit_k:
            phase.append((hit_k[0] - s, sum(1 for r in rec if r[0] < hit_k[0])))
    return full, phase, never


def self_sync(seg, S):
    """The algorithm above on one segment; returns the joined records and counters."""
    win, tabs, end = seg["win"], seg["tabs"], seg["end"]
    n = -(-end // S)
    spec, exits, work = [], [], 0
    st = {"invalid": 0, "overrun": 0}
    for i in range(n):                                      # pass 1 (thread 0 starts in the true state)
        rec, e = decode_symbols(win, end, i * S, 0, 0, tabs, limit=(i + 1) * S, stats=st)
        spec.append(rec)
        exits.append(e[:3])
        work += len(rec)
    joined = list(spec[0])
    exit_prev = exits[0]
    unsynced = []
    for i in range(1, n):                                   # sync: thread i - 1 continues into subsequence i
        recorded = {r[0]: j for j, r in enumerate(spec[i])}
        hit = []

        def stop(p, b, k):
            j = recorded.get(p)
            if j is not None and spec[i][j][1] == b and spec[i][j][2] == k:
                hit.append(j)
                return True
            return False
        p, b, k = exit_prev
        if p >= end:
            break
        cont, e = decode_symbols(win, end, p, b, k, tabs, limit=(i + 1) * S, stop=stop, stats=st)
        work += len(cont)
        if hit:
            joined += cont + spec[i][hit[0]:]
            exit_prev = exits[i]
            unsynced.append(False)
        else:
            joined += cont                                  # thread i - 1's decode stands for subsequence i
            exit_prev = e[:3]
            unsynced.append(True)
    run = best = 0
    for u in unsynced:
        run = run + 1 if u else 0
        best = max(best, run)
    return joined, dict(subsequences=n, unsynced=int(sum(unsynced)), passes=1 + best, work=work,
                        invalid=st["invalid"], overrun=st["overrun"])


def blocks_in(rec, nbl):
    return sum(1 for r in rec if r[2] == 0)


def run_file(name, d):
    frame, scans = parse(d)
    segs = []
    coefficients(frame, scans, collect=segs)
    out = dict(file=name, bytes=len(d), segments=len(segs), bits=sum(s["end"] for s in segs),
               symbols=sum(len(s["rec"]) for s in segs))
    full, phase, never = [], [], 0
    for s in segs:
        f, ph, nv = sync_distances(s)
        full += f
        phase += ph
        never += nv
    if full:
        fb = np.array([x[0] for x in full])
        fc = np.array([x[1] for x in full])
        pb = np.array([x[0] for x in phase]) if phase else np.zeros(1)
        out["sync"] = dict(starts=len(full) + never, never=never,
                           bits_mean=round(float(fb.mean()), 1), bits_p50=int(np.percentile(fb, 50)),
                           bits_p99=int(np.percentile(fb, 99)), bits_max=int(fb.max()),
                           codewords_mean=round(float(fc.mean()), 1), codewords_max=int(fc.max()),
                           phase_bits_mean=round(float(pb.mean()), 1), phase_bits_max=int(pb.max()))
    out["per_S"] = {}
    exact = True
    for S in SUBSEQ_BITS:
        agg = dict(subsequences=0, unsynced=0, passes=0, work=0, invalid=0, overrun=0)
        for s in segs:
            joined, c = self_sync(s, S)
            exact &= joined[:len(s["rec"])] == s["rec"]
            for key in agg:
                agg[key] = max(agg[key], c[key]) if key == "passes" else agg[key] + c[key]
        agg["work_ratio"] = round(agg["work"] / out["symbols"], 3)
        out["per_S"][S] = agg
    out["exact"] = bool(exact)
    return out


def phase_experiment(rgb):
    """4:2:0 (6 blocks per MCU): sync distance when the guess is the best of all 6 block phases (what a thread
    trying every phase would get), and the algorithm with larger subsequences."""
    out = {}
    for q in (50, 75, 95):
        d = pillow_file(rgb, q, "420")
        frame, scans = parse(d)
        segs = []
        coefficients(frame, scans, collect=segs)
        s = segs[0]
        per = [[x[0] for x in sync_distances(s, (b, 0))[0]] for b in range(6)]
        n = min(len(x) for x in per)
        mn = np.min(np.array([x[:n] for x in per]), 0)
        row = dict(best_phase_bits_mean=round(float(mn.mean()), 1), best_phase_bits_p99=int(np.percentile(mn, 99)),
                   best_phase_bits_max=int(mn.max()), per_S={})
        for S in PHASE_S:
            j, c = self_sync(s, S)
            assert j[:len(s["rec"])] == s["rec"]
            row["per_S"][S] = dict(unsynced=c["unsynced"], subsequences=c["subsequences"], passes=c["passes"],
                                   work_ratio=round(c["work"] / len(s["rec"]), 3))
        out[f"q{q}"] = row
        print("phase experiment", q, row, flush=True)
    return out


def main():
    if "--phase-only" in sys.argv:            # add the phase experiment to an existing jpeg_dec_entropy.json
        photo = sys.argv[sys.argv.index("--photo") + 1]
        path = os.path.join(HERE, "jpeg_dec_entropy.json")
        out = json.load(open(path))
        out["phase_experiment_420"] = phase_experiment(np.asarray(Image.open(photo).convert("RGB")))
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        return 0
    quick = "--quick" in sys.argv
    photo = sys.argv[sys.argv.index("--photo") + 1] if "--photo" in sys.argv else None
    t0 = time.time()
    files = [(n, d) for n, d in test_files(quick) if "_r1" not in n]
    if photo:
        rgb = np.asarray(Image.open(photo).convert("RGB"))
        for sub in ("444", "422", "420", "gray"):
            for q in (50, 75, 95):
                for opt in (False, True):
                    files.append((f"pil_photo_{sub}_q{q}{'_opt' if opt else ''}", pillow_file(rgb, q, sub, opt)))
    rows = []
    for name, d in files:
        r = run_file(name, d)
        rows.append(r)
        s = r.get("sync", {})
        p = r["per_S"][1024]
        print(f"{name:34s} exact={int(r['exact'])} sync bits mean {s.get('bits_mean')} p99 {s.get('bits_p99')} "
              f"max {s.get('bits_max')} cw {s.get('codewords_mean')} never {s.get('never')} | phase "
              f"{s.get('phase_bits_mean')} | S=1024 unsynced {p['unsynced']}/{p['subsequences']} passes "
              f"{p['passes']} work {p['work_ratio']}", flush=True)
    groups = {}
    for r in rows:
        if "sync" not in r:
            continue
        parts = r["file"].split("_")
        key = "gpu_420" if parts[0] == "gpu" else f"pil_{parts[2]}{'_opt' if r['file'].endswith('_opt') else ''}"
        groups.setdefault(key, []).append(r)
    summary = {}
    for key, rs in sorted(groups.items()):
        summary[key] = dict(files=len(rs),
                            sync_bits_mean=round(float(np.mean([r["sync"]["bits_mean"] for r in rs])), 1),
                            sync_bits_max=max(r["sync"]["bits_max"] for r in rs),
                            sync_codewords_mean=round(float(np.mean([r["sync"]["codewords_mean"] for r in rs])), 1),
                            never=sum(r["sync"]["never"] for r in rs),
                            per_S={S: dict(unsynced_share=round(sum(r["per_S"][S]["unsynced"] for r in rs)
                                                                / max(1, sum(r["per_S"][S]["subsequences"]
                                                                             for r in rs)), 4),
                                           passes_max=max(r["per_S"][S]["passes"] for r in rs),
                                           work_ratio_mean=round(float(np.mean([r["per_S"][S]["work_ratio"]
                                                                                for r in rs])), 3))
                                   for S in SUBSEQ_BITS})
    if photo:
        summary["phase_experiment_420"] = phase_experiment(np.asarray(Image.open(photo).convert("RGB")))
    out = dict(photo=os.path.basename(photo) if photo else None, files=len(rows),
               exact=sum(r["exact"] for r in rows), summary=summary, rows=rows,
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(HERE, "jpeg_dec_entropy.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"{len(rows)} files, joined records exact {out['exact']}, {out['seconds']} s")
    return 0 if out["exact"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
