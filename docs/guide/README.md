# The developer guide

`guide.tex` explains JPEG (encoding and decoding, end to end), the transform as a tensor-core GEMM and
its fp16 hi + lo precision scheme, and the code of this repository: the Hopper features it uses, the
encoder kernels step by step, the entropy coder's design, the plans for assembly, the fused encoder and the
decoder, the Python models, the tests and the lessons carried over from [hfft](https://github.com/gagikh/hfft). Its structure and
style follow hfft's `docs/guide`.

```
python3 docs/guide/tools/make_figures.py        # from the repository root: figures/*.pdf (about 30 s)
cd docs/guide && latexmk && cp build/guide.pdf guide.pdf
```

Every figure is drawn by `tools/make_figures.py` from real data: the test picture of `app/jpeg_model.py`,
the tables Pillow writes (as the models read them), the model outputs `py/*.json` and the H100 logs in
`data/h100/`. It only imports from `py/` and `app/` and changes nothing there. `python3 tools/make_figures.py
selfsync gemm` redraws only the named figures.

Text in orange, marked *to check*, is a statement nobody has measured or checked yet (plans, estimates,
guesses). Boxes headed *Plan, not code yet* describe steps 4-6 and the decoder, which do not exist as code.
Code excerpts are copied from the sources of the date on the title page; when the code changes, update the
excerpt next to the text that explains it.
