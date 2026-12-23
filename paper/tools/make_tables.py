#!/usr/bin/env python3
"""make_tables.py - table bodies of the paper from the measured CSVs (never edit generated/ by hand)

    python paper/tools/make_tables.py

reads   data/h100/size_sweep.csv     (py/plots.py: test_benchmark and gpujpeg_bench logs of the full rerun)
        data/h100/decoder_sweep.csv  (py/plots_decoder.py: test_decoder_bench and jpeggpu_bench logs)
        data/h100/hjpg_456440.log    (test_decoder_bench --ops=d2, S = 512 .. 8192, the current build)
writes  paper/generated/encoder.tex  (Table tab:encoder)
        paper/generated/subseq.tex   (Table tab:subseq)
        paper/generated/decoder.tex  (Table tab:decoder)
        paper/generated/decoder_planes.tex  (Table tab:decoder-planes)
        paper/generated/decoder_single.tex  (Table tab:decoder-single)
        paper/generated/ablation.tex (Table tab:ablation; data/h100/hjpg_452479.log, hjpg_452527.log)
        paper/generated/decoder_real.tex (Table tab:decoder-real; data/h100/hjpg_<REAL jobs>.log)
The job numbers are those of the logs the CSVs were made from (JOBS below); keep them in step with the CSVs.
"""
import csv
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMMIT = "full rerun of 11-12 December, ours and nvJPEG of 18 December"
COMMIT_DECODER = COMMIT + "; ours and hardware of 18 December"
JOBS = {"encoder": "460154 (hjpg, nvJPEG one thread and four threads: 100 distinct synthetic pictures), "
                   "443357-443358 (GPUJPEG, 4 pictures)",
        "decoder": "460155-460157 (hjpg end to end, hjpg, nvJPEG hardware; 100 distinct pictures; the best of the three "
                   "jobs: hjpg_syn100_best.log), 443349-443356, 443368 (nvJPEG CUDA), 443359-443360 (jpeggpu), "
                   "443435-443442 (planes, colour, nvJPEG YUV; 4 pictures)"}
SIZES = [(256, 256), (512, 512), (1024, 768), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (7680, 4320)]


# --- medians (second review round): every round of every job, not the best one -------------------------------------
def review_jobs(name):
    """job ids of sh/review_run.sh's jobs called @p name (data/h100/review2_jobs.txt), [] before they ran"""
    path = os.path.join(ROOT, "data", "h100", "review2_jobs.txt")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [l.split()[0] for l in f if l.split() and l.split()[1] == name
                and os.path.exists(os.path.join(ROOT, "data", "h100", f"hjpg_{l.split()[0]}.log"))]


def bench_median(jobs, ops=None):
    """{(op, w, h, batch, q): median ms} over the 'bench' lines (one per round) of the jobs' logs"""
    vals = {}
    for job in jobs:
        with open(os.path.join(ROOT, "data", "h100", f"hjpg_{job}.log")) as f:
            for line in f:
                c = line.strip().split(",")
                if "bench" == c[0] and "op" != c[1] and len(c) > 7 and (ops is None or c[1] in ops):
                    vals.setdefault((c[1], int(c[2]), int(c[3]), int(c[4]), int(c[5])), []).append(float(c[7]))
    return {k: statistics.median(v) for k, v in vals.items()}


OLD_DECODER = ["443349", "443350", "443351", "443352", "443353", "443354", "443355", "443356", "443368"]
OLD_PLANES = ["443435", "443436", "443437", "443438", "443439", "443440", "443441", "443442"]
OLD_JPEGGPU = ["443359", "443360"]
OLD_GPUJPEG = ["443357", "443358"]


def median_tables():
    """encoder and decoder tables of medians; ours, nvJPEG and the engines from the review jobs (100 different
    pictures, three jobs of three rounds), the other columns from the medians of the earlier jobs' three rounds;
    None when the review jobs have not run yet"""
    enc_jobs, dec_jobs = review_jobs("enc_med"), review_jobs("dec_med")
    if not enc_jobs or not dec_jobs:
        return None, None
    enc = bench_median(enc_jobs, ("unfused", "nvjpeg", "nvjpeg_threads"))
    enc.update({k: v for k, v in bench_median(OLD_GPUJPEG, ("gpujpeg",)).items()})
    dec = bench_median(dec_jobs, ("hjpg_e2e", "hjpg", "hardware"))
    old = bench_median(OLD_DECODER, ("batched", "gpu", "hybrid"))
    planes = bench_median(OLD_PLANES, ("hjpg_planes", "hardware_yuv", "batched_yuv", "colour"))
    jg = bench_median(OLD_JPEGGPU, ("jpeggpu",))
    for k in {k[1:] for k in old}:
        v = [old[(o,) + k] for o in ("batched", "gpu", "hybrid") if (o,) + k in old]
        if v:
            dec[("nvjpeg_cuda",) + k] = min(v)
    for k, v in planes.items():
        if "colour" != k[0]:
            dec[k] = v
    for k, v in jg.items():
        dec[k] = v
        if ("colour",) + k[1:] in planes:
            dec[("jpeggpu_colour",) + k[1:]] = v + planes[("colour",) + k[1:]]
    return enc, dec


def rows(name, key):
    with open(os.path.join(ROOT, "data", "h100", name)) as f:
        table = {}
        for r in csv.DictReader(f):
            table[(r[key], int(r["width"]), int(r["height"]), int(r["batch"]), int(r["quality"]))] = float(r["ms"])
    return table


def ms(t, op, size, batch, q):
    v = t.get((op, size[0], size[1], batch, q))
    if v is None:
        return "--"
    return f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 100 else f"{v:.0f}"


def ratio(t, a, b, size, batch, q):
    x, y = t.get((a, size[0], size[1], batch, q)), t.get((b, size[0], size[1], batch, q))
    return "--" if x is None or y is None else f"{y / x:.2f}"


def label(size):
    return f"${size[0]}\\times{size[1]}$"


def write(name, header, lines, source, commit=COMMIT):
    path = os.path.join(ROOT, "paper", "generated", name)
    with open(path, "w", newline="\n") as f:
        f.write(f"% written by paper/tools/make_tables.py ({source}; {commit}; ms, best of 3 rounds). Do not edit.\n")
        f.write(header)
        f.write("\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("wrote", path)


# repeated runs (variance; nvJPEG's encoder on four host threads), one job per node, four CPU cores each
REPEAT = ["456487", "456488", "456514", "456515", "456516"]


def best_over(jobs, ops=None):
    """{(op, w, h, batch, q): [ms per job]} from the best lines of the jobs' logs"""
    t = {}
    for job in jobs:
        with open(os.path.join(ROOT, "data", "h100", f"hjpg_{job}.log")) as f:
            for line in f:
                c = line.strip().split(",")
                if "best" == c[0] and (ops is None or c[1] in ops):
                    t.setdefault((c[1], int(c[2]), int(c[3]), int(c[4]), int(c[5])), []).append(float(c[7]))
    return t


def encoder():
    t = rows("size_sweep.csv", "encoder")
    med, _ = median_tables()
    if med:
        t.update(med)
    header = ("\\small\n\\setlength{\\tabcolsep}{2.4pt}\n\\begin{tabular}{@{}lrrrrrrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{2}{c}{batch 1, q75} & \\multicolumn{6}{c}{batch 64, q75} & \\multicolumn{5}{c}{batch 64, q95} \\\\\n"
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}\\cmidrule(lr){10-14}\n"
              "size & ours & \\nvjpeg & ours & \\nvjpeg & 4T & GPUJPEG & $\\times$ & $\\times$4T & ours & \\nvjpeg & 4T"
              " & $\\times$ & $\\times$4T \\\\\n\\midrule\n")
    lines = []
    for s in SIZES:
        lines.append(" & ".join([label(s), ms(t, "unfused", s, 1, 75), ms(t, "nvjpeg", s, 1, 75),
                                 ms(t, "unfused", s, 64, 75), ms(t, "nvjpeg", s, 64, 75),
                                 ms(t, "nvjpeg_threads", s, 64, 75), ms(t, "gpujpeg", s, 64, 75),
                                 ratio(t, "unfused", "nvjpeg", s, 64, 75), ratio(t, "unfused", "nvjpeg_threads", s, 64, 75),
                                 ms(t, "unfused", s, 64, 95), ms(t, "nvjpeg", s, 64, 95),
                                 ms(t, "nvjpeg_threads", s, 64, 95), ratio(t, "unfused", "nvjpeg", s, 64, 95),
                                 ratio(t, "unfused", "nvjpeg_threads", s, 64, 95)]) + " \\\\")
    write("encoder.tex", header, lines, "jobs " + JOBS["encoder"])


def decoder():
    """to RGB, batch 64, quality 75 and 95 side by side: ours end to end, our GPU part, the others, HW / ours"""
    t = rows("decoder_sweep.csv", "decoder")
    _, med = median_tables()
    if med:
        t.update(med)
    header = ("\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}lrrrrrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{6}{c}{quality 75} & \\multicolumn{6}{c}{quality 95} \\\\\n"
              "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n"
              "size" + " & ours & GPU & HW & CUDA & jpeggpu$^\\dagger$ & $\\times$" * 2 + " \\\\\n\\midrule\n")
    lines = []
    for s in SIZES:
        cells = [label(s)]
        for q in (75, 95):
            cells += [ms(t, "hjpg_e2e", s, 64, q), ms(t, "hjpg", s, 64, q), ms(t, "hardware", s, 64, q),
                      ms(t, "nvjpeg_cuda", s, 64, q), ms(t, "jpeggpu_colour", s, 64, q),
                      ratio(t, "hjpg_e2e", "hardware", s, 64, q)]
        lines.append(" & ".join(cells) + " \\\\")
    write("decoder.tex", header, lines, "jobs " + JOBS["decoder"], COMMIT_DECODER)


def decoder_planes():
    """to the Y / Cb / Cr planes, batch 64: our GPU part (no end-to-end variant was measured), nvJPEG, jpeggpu"""
    t = rows("decoder_sweep.csv", "decoder")
    _, med = median_tables()
    if med:
        t.update(med)
    header = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{4}{c}{quality 75} & \\multicolumn{4}{c}{quality 95} \\\\\n"
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
              "size" + " & GPU & HW & CUDA & jpeggpu" * 2 + " \\\\\n\\midrule\n")
    lines = []
    for s in SIZES:
        cells = [label(s)]
        for q in (75, 95):
            cells += [ms(t, "hjpg_planes", s, 64, q), ms(t, "hardware_yuv", s, 64, q), ms(t, "batched_yuv", s, 64, q),
                      ms(t, "jpeggpu", s, 64, q)]
        lines.append(" & ".join(cells) + " \\\\")
    write("decoder_planes.tex", header, lines, "jobs 443349-443356, 443359-443360, 443435-443442")


def decoder_single():
    t = rows("decoder_sweep.csv", "decoder")
    _, med = median_tables()
    if med:
        t.update(med)
    header = ("\\setlength{\\tabcolsep}{1.6pt}\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{5}{c}{quality 75} & \\multicolumn{3}{c}{quality 95} \\\\\n"
              "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\n"
              "size & ours & GPU & HW & jpeggpu$^\\dagger$ & $\\times$ & ours & HW & $\\times$ \\\\\n\\midrule\n")
    lines = [" & ".join([label(s), ms(t, "hjpg_e2e", s, 1, 75), ms(t, "hjpg", s, 1, 75), ms(t, "hardware", s, 1, 75),
                         ms(t, "jpeggpu_colour", s, 1, 75), ratio(t, "hjpg_e2e", "hardware", s, 1, 75),
                         ms(t, "hjpg_e2e", s, 1, 95), ms(t, "hardware", s, 1, 95),
                         ratio(t, "hjpg_e2e", "hardware", s, 1, 95)]) + " \\\\"
             for s in SIZES]
    write("decoder_single.tex", header, lines, "jobs " + JOBS["decoder"], COMMIT_DECODER)


def ablation():
    """the transform without tensor cores: separable C X C^T and the dense product on the CUDA cores (builds with
    HJPG_TRANSFORM_CUDA_CORES = 2 / 1), each against the tensor-core build of the same job, batch 64, quality 75"""
    def parse(job):
        t, v = {}, None
        with open(os.path.join(ROOT, "data", "h100", f"hjpg_{job}.log")) as f:
            for line in f:
                if line.startswith("=== encoder") or line.startswith("=== decoder"):
                    v = line.split()[2]
                    continue
                c = line.strip().split(",")
                if "best" == c[0]:
                    t[(v, c[1], int(c[2]), int(c[5]))] = float(c[7])
        return t
    dense, sep = parse("452479"), parse("452527")  # variants tc / cc and tc2 / sep
    header = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{3}{c}{encoder (steps 2--4)} & \\multicolumn{3}{c}{decoder D3 (transform, colour)}"
              " & \\multicolumn{3}{c}{decoder end to end} \\\\\n"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
              "size" + " & TC & separable & dense" * 3 + " \\\\\n\\midrule\n")
    lines = []
    for s in [(512, 512), (1920, 1080), (3840, 2160), (7680, 4320)]:
        cells = [label(s)]
        for op in ("unfused", "d3", "hjpg_e2e"):
            tc = sep[("tc2", op, s[0], 75)]
            a = sep[("sep", op, s[0], 75)]
            b = dense[("cc", op, s[0], 75)]
            ref = dense[("tc", op, s[0], 75)]
            fmt = lambda v: f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 100 else f"{v:.0f}"
            cells += [fmt(tc), f"{fmt(a)} ({a / tc:.2f})", f"{fmt(b)} ({b / ref:.2f})"]
        lines.append(" & ".join(cells) + " \\\\")
    write("ablation.tex", header, lines, "jobs 452479 (dense) and 452527 (separable), each with its own tensor-core runs",
          "builds of 16 December")


def subseq():
    t, S = {}, None
    for job, keep in (("456440", (512, 1024, 2048, 4096, 8192)),):
        with open(os.path.join(ROOT, "data", "h100", f"hjpg_{job}.log")) as f:
            for line in f:
                if line.startswith("S="):
                    S = int(line[2:])
                elif line.startswith("best,d2,") and S in keep:
                    c = line.split(",")
                    t[(S, int(c[2]), int(c[4]))] = float(c[7])
    cases = [(256, 1, "$256^2$, 1"), (256, 64, "$256^2$, 64"), (1920, 1, "1080p, 1"), (1920, 64, "1080p, 64"),
             (7680, 1, "8K, 1"), (7680, 64, "8K, 64")]
    sizes = sorted({k[0] for k in t})
    header = ("\\small\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}l" + "r" * len(sizes) + "@{}}\n\\toprule\n"
              "size, batch & " + " & ".join(f"$S={x}$" for x in sizes) + " \\\\\n\\midrule\n")
    lines = []
    for w, b, name in cases:
        vals = [t.get((x, w, b)) for x in sizes]
        best = min(v for v in vals if v is not None)
        lines.append(name + " & " + " & ".join("--" if v is None else (f"\\textbf{{{v:.2f}}}" if v == best else f"{v:.2f}")
                                               for v in vals) + " \\\\")
    write("subseq.tex", header, lines, "job 456440, D2 only, q75", "build of 17 December")


# real pictures (four CPUs per job, our parse on one thread); synthetic: the same protocol in one job. nvJPEG's
# hardware decoder ran in separate processes (it hangs on some batches of mixed real pictures): real_hw.sh (three
# rounds) and real_hw2.sh (one round per process, the best of up to three that finished)
REAL = {"synthetic": (["syn100_best"], ["syn100_best"]),  # 100 distinct pictures, best of three jobs
        "DIV2K": (["452954", "458886"], ["452968", "453051", "453052"]),  # ours: the better of 17 and 18 December
        "CLIC": (["452955", "458887"], ["452969", "453040"]),
        "Kodak": (["452953", "458885"], ["452967", "453039"])}


def real_logs(ours, hw):
    """{(op, w, h, batch, q): ms} and {(w, h, batch, q): bytes per image}; hardware: the least median over the jobs"""
    t, size = {}, {}
    for job in ours + hw:
        with open(os.path.join(ROOT, "data", "h100", f"hjpg_{job}.log")) as f:
            for line in f:
                c = line.strip().split(",")
                if c[0] not in ("best", "bench") or len(c) < 8 or c[1] not in ("hjpg_e2e", "hjpg", "hardware"):
                    continue
                if ("hardware" == c[1] and job not in hw) or ("hardware" != c[1] and job not in ours) \
                        or ("bench" == c[0] and "hardware" != c[1]):
                    continue
                k = (c[1], int(c[2]), int(c[3]), int(c[4]), int(c[5]))
                t[k] = min(float(c[7]), t.get(k, 1e30))
                if "best" == c[0] and "hjpg_e2e" == c[1]:
                    size[k[1:]] = int(c[c.index("bytes_per_image") + 1])
    return t, size


def decoder_real():
    """to RGB, batch 64: ours end to end and the hardware engines on synthetic, DIV2K and CLIC pictures"""
    sets = ["synthetic", "DIV2K", "CLIC"]
    data = {k: real_logs(*REAL[k]) for k in sets}
    header = ("\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}llrrrrrrrrrrrr@{}}\n\\toprule\n"
              " & & \\multicolumn{4}{c}{synthetic} & \\multicolumn{4}{c}{DIV2K} & \\multicolumn{4}{c}{CLIC} \\\\\n"
              "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}\n"
              "q & size" + " & KB & ours & HW & $\\times$" * 3 + " \\\\\n\\midrule\n")
    lines = []
    for q in (75, 95):
        if 95 == q:
            lines.append("\\midrule")
        for s in [(512, 512), (1280, 720), (1920, 1080), (3840, 2160), (7680, 4320)]:
            cells = [str(q) if s == (512, 512) else "", label(s)]
            for k in sets:
                t, size = data[k]
                kb = size.get((s[0], s[1], 64, q))
                cells.append("--" if kb is None else f"{kb / 1024:.0f}")
                cells.append(ms(t, "hjpg_e2e", s, 64, q))
                cells.append(ms(t, "hardware", s, 64, q))
                cells.append(ratio(t, "hjpg_e2e", "hardware", s, 64, q))
            lines.append(" & ".join(cells) + " \\\\")
    write("decoder_real.tex", header, lines,
          "jobs " + ", ".join(f"{k} {'/'.join(o)} + {'/'.join(h)}" for k, (o, h) in REAL.items() if k in sets),
          "builds of 16 December, four CPUs per job")


# the decoder with the two-part upload overlap from 128 MB (decoder_t default): the table's job (one core), 3 repeats
DECODER_SPLIT = ["458884", "458888", "458889", "458890"]


def repeat():
    """spread over jobs: the evening of 17 December (5 jobs, a loaded cluster, our decoder in one part) and the morning
    of 18 December (4 jobs, the two-part decoder); min / median / max of each job's best median, ms"""
    eve, morn = best_over(REPEAT), best_over(DECODER_SPLIT)
    rows_ = [("encoder, ours", "unfused", (1920, 1080), 64), ("encoder, ours", "unfused", (3840, 2160), 64),
             ("encoder, \\nvjpeg", "nvjpeg", (3840, 2160), 64), ("encoder, \\nvjpeg 4T", "nvjpeg_threads", (3840, 2160), 64),
             ("decoder, GPU part", "hjpg", (3840, 2160), 64), ("decoder, ours", "hjpg_e2e", (256, 256), 1),
             ("decoder, ours", "hjpg_e2e", (1920, 1080), 64), ("decoder, ours", "hjpg_e2e", (3840, 2160), 64),
             ("decoder, ours", "hjpg_e2e", (7680, 4320), 64), ("decoder, HW", "hardware", (3840, 2160), 64)]
    fmt = lambda v: f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 100 else f"{v:.0f}"
    header = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule\n"
              " & & \\multicolumn{4}{c}{17 Dec., evening} & \\multicolumn{4}{c}{18 Dec., morning} \\\\\n"
              "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"
              "what & size, batch" + " & min & median & max & spread" * 2 + " \\\\\n\\midrule\n")
    lines = []
    for name, op, size, batch in rows_:
        cells = [name, (f"${size[0]}^2$" if size[0] == size[1] else {1920: "1080p", 3840: "4K", 7680: "8K"}[size[0]])
                 + f", {batch}"]
        for t in (eve, morn):
            v = sorted(t.get((op, size[0], size[1], batch, 75), []))
            if len(v) < 2:
                cells += ["--"] * 4
                continue
            med = v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
            cells += [fmt(v[0]), fmt(med), fmt(v[-1]), f"{(v[-1] / v[0] - 1) * 100:.0f}\\,\\%"]
        lines.append(" & ".join(cells) + " \\\\")
    write("repeat.tex", header, lines, "evening jobs " + ", ".join(REPEAT) + "; morning jobs " + ", ".join(DECODER_SPLIT),
          "builds of 17 December, quality 75")


FORMATS = "460159"  # nvJPEG's encoder with other samplings, restart markers, optimized tables; 100 distinct pictures


def decoder_formats():
    """batch 64 to RGB on other kinds of files: ours end to end and the engines, against 4:2:0 standard (syn100)"""
    def parse(job, sectioned):
        t, sec = {}, "4:2:0"
        with open(os.path.join(ROOT, "data", "h100", f"hjpg_{job}.log")) as f:
            for line in f:
                if sectioned and line.startswith("=== --"):
                    sec = line[6:].strip()
                    continue
                c = line.strip().split(",")
                if "best" == c[0] and c[1] in ("hjpg_e2e", "hardware"):
                    t[(sec, c[1], int(c[2]), int(c[4]), int(c[5]))] = float(c[7])
        return t
    t = parse("syn100_best", False)
    t.update(parse(FORMATS, True))
    kinds = [("4:2:0", "4:2:0"), ("sampling=444", "4:4:4"), ("sampling=422", "4:2:2"), ("sampling=gray", "gray"),
             ("restart=32", "4:2:0, restart every 32 MCUs"), ("optimized=1", "4:2:0, optimized tables")]
    sizes = [512, 1920, 3840]
    fmt = lambda v: f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 100 else f"{v:.0f}"
    header = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrrrrrrrrr@{}}\n\\toprule\n"
              " & & \\multicolumn{3}{c}{$512^2$} & \\multicolumn{3}{c}{1080p} & \\multicolumn{3}{c}{4K} \\\\\n"
              "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n"
              "q & files" + " & ours & HW & $\\times$" * 3 + " \\\\\n\\midrule\n")
    lines = []
    for q in (75, 95):
        if 95 == q:
            lines.append("\\midrule")
        for i, (key, name) in enumerate(kinds):
            cells = [str(q) if 0 == i else "", name]
            for w in sizes:
                a, b = t.get((key, "hjpg_e2e", w, 64, q)), t.get((key, "hardware", w, 64, q))
                cells += ["--" if a is None else fmt(a), "--" if b is None else fmt(b),
                          "--" if a is None or b is None else f"{b / a:.2f}"]
            lines.append(" & ".join(cells) + " \\\\")
    write("decoder_formats.tex", header, lines, f"jobs {FORMATS} and syn100_best (4:2:0)", "build of 18 December")


def natural():
    """natural 4K and 8K photographs (Unsplash, centre crops): medians of the rounds, encoder and decoder"""
    jobs = review_jobs("real_u")
    if not jobs:
        return
    t = bench_median(jobs)
    size = {}
    with open(os.path.join(ROOT, "data", "h100", f"hjpg_{jobs[0]}.log")) as f:
        for line in f:
            c = line.strip().split(",")
            if "best" == c[0] and "hjpg_e2e" == c[1]:
                size[(int(c[2]), int(c[4]), int(c[5]))] = int(c[c.index("bytes_per_image") + 1])
    fmt = lambda v: "--" if v is None else (f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 100 else f"{v:.0f}")
    rat = lambda a, b: "--" if a is None or b is None else f"{b / a:.2f}"
    header = ("\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}lllrrrrrrr@{}}\n\\toprule\n"
              " & & & & \\multicolumn{3}{c}{encoder} & \\multicolumn{3}{c}{decoder to RGB} \\\\\n"
              "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
              "size & batch & q & KB & ours & \\nvjpeg & $\\times$ & ours & HW & $\\times$ \\\\\n\\midrule\n")
    lines = []
    for w, h, name in ((3840, 2160, "4K"), (7680, 4320, "8K")):
        if 7680 == w:
            lines.append("\\midrule")
        for b in (1, 64):
            for q in (75, 95):
                g = lambda op: t.get((op, w, h, b, q))
                kb = size.get((w, b, q))
                lines.append(" & ".join([name if (1, 75) == (b, q) else "", str(b) if 75 == q else "", str(q),
                                         "--" if kb is None else f"{kb / 1024:.0f}", fmt(g("unfused")), fmt(g("nvjpeg")),
                                         rat(g("unfused"), g("nvjpeg")), fmt(g("hjpg_e2e")), fmt(g("hardware")),
                                         rat(g("hjpg_e2e"), g("hardware"))]) + " \\\\")
    write("natural.tex", header, lines, f"job {jobs[0]} (Unsplash, 64 photographs per size), medians of the rounds",
          "build of 22 December")


def file_quality():
    """file size and PSNR of ours and nvJPEG against libjpeg (Pillow) at the same settings, every photograph once"""
    jobs = review_jobs("compare")
    if not jobs:
        return
    r = {}
    with open(os.path.join(ROOT, "data", "h100", f"hjpg_{jobs[0]}.log")) as f:
        for line in f:
            c = line.strip().split(",")
            if "compare" == c[0]:
                d = dict(zip(c[5::2], c[6::2]))
                r[(c[1], c[2], int(c[3][1:]), c[4])] = d
    names = {"kodak": "Kodak", "div2k": "DIV2K", "clic": "CLIC", "unsplash": "Unsplash"}
    header = ("\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{@{}llrrrrrrrrr@{}}\n\\toprule\n"
              " & & & \\multicolumn{4}{c}{quality 75} & \\multicolumn{4}{c}{quality 95} \\\\\n"
              "\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\n"
              "set & size & n & KB & dB & ours & \\nvjpeg & KB & dB & ours & \\nvjpeg \\\\\n\\midrule\n")
    lines = []
    for st, sz in (("kodak", "768x512"), ("div2k", "1920x1080"), ("clic", "1920x1080"), ("unsplash", "3840x2160"),
                   ("unsplash", "7680x4320")):
        lib75 = r.get((st, sz, 75, "libjpeg"))
        if not lib75:
            continue
        cells = [names[st], sz.replace("x", "$\\times$"), lib75["pictures"]]
        for q in (75, 95):
            lib = r[(st, sz, q, "libjpeg")]
            cells += [f"{float(lib['bytes']) / 1024:.0f}", f"{float(lib['psnr_db']):.2f}"]
            for enc in ("hjpg", "nvjpeg"):
                d = r[(st, sz, q, enc)]
                cells.append(f"{float(d['bytes_vs_libjpeg_pct']):+.2f}\\,\\%/{float(d['psnr_vs_libjpeg_db']):+.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    write("file_quality.tex", header, lines, f"job {jobs[0]}, py/compare_files.py", "build of 22 December")


if __name__ == "__main__":
    subseq()
    encoder()
    decoder()
    decoder_planes()
    ablation()
    decoder_single()
    decoder_real()
    repeat()
    decoder_formats()
    natural()
    file_quality()
