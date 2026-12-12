#!/usr/bin/env python3
"""make_tables.py - table bodies of the paper from the measured CSVs (never edit generated/ by hand)

    python paper/tools/make_tables.py

reads   data/h100/size_sweep.csv     (py/plots.py: test_benchmark and gpujpeg_bench logs of the full rerun)
        data/h100/decoder_sweep.csv  (py/plots_decoder.py: test_decoder_bench and jpeggpu_bench logs)
        data/h100/hjpg_442539.log    (test_decoder_bench --ops=d2, S = 512 .. 2048; the job hit its time limit at 4096)
        data/h100/hjpg_442546.log    (the same at S = 8192; that build also had a register bit buffer, no change)
        both before the decoder state moved to registers and the tables to shared memory
writes  paper/generated/encoder.tex  (Table tab:encoder)
        paper/generated/subseq.tex   (Table tab:subseq)
        paper/generated/decoder.tex  (Table tab:decoder)
The job numbers are those of the logs the CSVs were made from (JOBS below); keep them in step with the CSVs.
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMMIT = "full rerun of 11-12 December"
JOBS = {"encoder": "443340-443347 (hjpg, nvJPEG), 443465 (hjpg 8K x 64), 443357-443358 (GPUJPEG)",
        "decoder": "443349-443356, 443368 (hjpg, nvJPEG), 443359-443360 (jpeggpu), 443435-443442 (planes, colour, nvJPEG YUV)"}
SIZES = [(256, 256), (512, 512), (1024, 768), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (7680, 4320)]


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


def encoder():
    t = rows("size_sweep.csv", "encoder")
    header = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{2}{c}{batch 1, q75} & \\multicolumn{4}{c}{batch 64, q75} & \\multicolumn{3}{c}{batch 64, q95} \\\\\n"
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-10}\n"
              "size & ours & \\nvjpeg & ours & \\nvjpeg & GPUJPEG & $\\times$ & ours & \\nvjpeg & $\\times$ \\\\\n\\midrule\n")
    lines = []
    for s in SIZES:
        lines.append(" & ".join([label(s), ms(t, "unfused", s, 1, 75), ms(t, "nvjpeg", s, 1, 75),
                                 ms(t, "unfused", s, 64, 75), ms(t, "nvjpeg", s, 64, 75), ms(t, "gpujpeg", s, 64, 75),
                                 ratio(t, "unfused", "nvjpeg", s, 64, 75), ms(t, "unfused", s, 64, 95),
                                 ms(t, "nvjpeg", s, 64, 95), ratio(t, "unfused", "nvjpeg", s, 64, 95)]) + " \\\\")
    write("encoder.tex", header, lines, "jobs " + JOBS["encoder"])


def decoder():
    t = rows("decoder_sweep.csv", "decoder")
    header = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule\n"
              " & \\multicolumn{5}{c}{to RGB} & \\multicolumn{5}{c}{to Y/Cb/Cr planes} \\\\\n"
              "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"
              "size & ours & HW & CUDA & jpeggpu$^\\dagger$ & $\\times$ & ours & HW & CUDA & jpeggpu & $\\times$ \\\\\n\\midrule\n")
    lines = []
    for s in SIZES:
        lines.append(" & ".join([label(s), ms(t, "hjpg", s, 64, 75), ms(t, "hardware", s, 64, 75),
                                 ms(t, "nvjpeg_cuda", s, 64, 75), ms(t, "jpeggpu_colour", s, 64, 75),
                                 ratio(t, "hjpg", "hardware", s, 64, 75),
                                 ms(t, "hjpg_planes", s, 64, 75), ms(t, "hardware_yuv", s, 64, 75),
                                 ms(t, "batched_yuv", s, 64, 75), ms(t, "jpeggpu", s, 64, 75),
                                 ratio(t, "hjpg_planes", "hardware_yuv", s, 64, 75)]) + " \\\\")
    write("decoder.tex", header, lines, "jobs " + JOBS["decoder"])


def decoder_single():
    t = rows("decoder_sweep.csv", "decoder")
    header = ("\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
              "size & ours & HW & jpeggpu$^\\dagger$ & $\\times$ \\\\\n\\midrule\n")
    lines = [" & ".join([label(s), ms(t, "hjpg", s, 1, 75), ms(t, "hardware", s, 1, 75),
                         ms(t, "jpeggpu_colour", s, 1, 75), ratio(t, "hjpg", "hardware", s, 1, 75)]) + " \\\\"
             for s in SIZES]
    write("decoder_single.tex", header, lines, "jobs " + JOBS["decoder"])


def subseq():
    t, S = {}, None
    for job, keep in (("442539", (512, 1024, 2048)), ("442546", (8192,))):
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
    header = ("\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}l" + "r" * len(sizes) + "@{}}\n\\toprule\n"
              "size, batch & " + " & ".join(f"$S={x}$" for x in sizes) + " \\\\\n\\midrule\n")
    lines = []
    for w, b, name in cases:
        vals = [t.get((x, w, b)) for x in sizes]
        best = min(v for v in vals if v is not None)
        lines.append(name + " & " + " & ".join("--" if v is None else (f"\\textbf{{{v:.2f}}}" if v == best else f"{v:.2f}")
                                               for v in vals) + " \\\\")
    write("subseq.tex", header, lines, "jobs 442539 and 442546, D2 only, q75", "builds of 11 December, before the register state")


if __name__ == "__main__":
    subseq()
    encoder()
    decoder()
    decoder_single()
