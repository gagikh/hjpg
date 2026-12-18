# Paper: a batched JPEG codec on Hopper tensor cores

LaTeX source of the paper about the hjpg encoder and decoder on the H100, laid out as hfft's paper.

```
cd paper && latexmk && cp build/main.pdf main.pdf   # build/ (latexmkrc); main.pdf: the built copy in the repo
```

- `main.tex`: article class, two columns (replace with the venue template); authors as in hfft's paper.
- `sections/*.tex`: abstract, introduction, background, related, design (the transform as one GEMM, the codec),
  kernels (encoder steps 2-4, decoder D2-D3), methodology, results, negative (the measured designs that lost),
  discussion (with the batch layout and what was not measured), conclusion, appendix (the constant operands);
  sections/sidenote.tex is no longer included.
- `generated/*.tex`: table bodies, from `tools/make_tables.py` and the CSVs / logs in `data/h100` (each file names
  its jobs). Never edit them by hand.
- `figures/`: drawn by `tools/make_figures.py` from `data/h100/size_sweep.csv` and `decoder_sweep.csv`
  (written by `py/plots.py` and `py/plots_decoder.py` from the full rerun's logs).
- `references.bib`: only works whose data were checked (OpenAlex); entries marked TODO need checking.

Open TODOs are marked `TODO(Gagik)` (venue, system details, access dates) and `TODO(data)`
(repeated runs on other nodes and days).
