# hjpg: a batched JPEG codec on Hopper tensor cores

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25134447.svg)](https://doi.org/10.5281/zenodo.25134447)

Batched baseline JPEG encoder and decoder for NVIDIA Hopper (H100). The 8x8 block DCT, quantization and
zigzag order (and, in the decoder, their inverses) run as one `wgmma` GEMM per 64 blocks with a constant
operand split into two fp16 halves, exact to the rounding of a float64 transform. Around it: TMA-staged colour
conversion, a warp-parallel Huffman coder, on-GPU file assembly, a self-synchronizing Huffman decoder and
libjpeg-exact upsampling and colour.

## Results (H100 SXM, batch of 64, quality 75, milliseconds, medians of nine rounds)

| | 1080p | 4K | 8K |
|---|---|---|---|
| encode, hjpg | 1.63 | 6.60 | 20.5 |
| encode, nvJPEG (CUDA) | 8.43 | 15.12 | fails (memory) |
| encode, nvJPEG on 4 host threads | 4.66 | 10.01 | fails (memory) |
| encode, GPUJPEG | 9.30 | 18.45 | 52.3 |
| decode to RGB, hjpg end to end (JPEG files in host memory, one CPU thread) | 4.48 | 14.95 | 77.0 |
| decode to RGB, hjpg GPU part (files already in device memory) | 2.80 | 9.05 | 42.1 |
| decode to RGB, nvJPEG hardware engines | 10.49 | 40.77 | 162 |
| decode to RGB, jpeggpu + hjpg's colour kernel | 81.2 | 90.5 | 127 |

Batches of 64 different synthetic pictures. All sizes, batches 1 and 64, qualities 75 and 95:
`data/h100/size_sweep.csv`, `data/h100/decoder_sweep.csv` and the paper, which also has photographs (Kodak, DIV2K,
CLIC, natural 4K and 8K photographs from Unsplash), file sizes and PSNR against libjpeg on 195 photographs (within
1 % and 0.02 dB), other kinds of files (4:4:4, 4:2:2, gray, restart markers, optimized tables, mixed sizes) and repeated runs.

hjpg is built for batches, as a data loader for training or inference uses them. A single small image is the
hardware engines' case: they decode one 256x256 file in 0.075 ms, hjpg needs 0.50 ms end to end. The end-to-end
decode includes the upload of the files from pageable host memory, which slows down severalfold on a host whose
memory bandwidth other jobs use; the GPU parts vary by a few per cent. On photographs the files are larger and the
decoder's lead shrinks (about 2x for 64 4K or 8K photographs at quality 75).

Build options: `HJPG_ENC_TRANSFORM_CUDA_CORES` and `HJPG_DEC_TRANSFORM_CUDA_CORES` (0: the 8x8 transform on the
tensor cores, the default; 2: on the CUDA cores, separable, to leave the tensor cores to other work; the tensor cores are
1.4x as fast for the encoder, but only 1.02-1.08x for the decoder end to end). The fused encoder needs the tensor-core transform.

## Documents

- `paper/main.pdf`: the method, the kernels, the measurements and the designs that lost.
- `docs/guide/guide.pdf`: the implementation guide (the H100 features used, every file, the kernels, the models,
  the tests).

## Repository

| Path | What |
|---|---|
| `py/` | numpy models written before each kernel (`*.json`: their outputs) |
| `app/` | PyQt viewer: the DCT step by step, 8x8 blocks, the JPEG pipeline and nvJPEG |
| `include/`, `src/` | the library: `common.hpp` (errors, build and device report), `tensor_map.hpp`, `jpeg_tables.hpp` (quantization and Huffman tables, zigzag, the encoder's B = B_hi + B_lo and its shared memory layout), `enc_unit.hpp`, `enc_entropy.hpp`, `enc_assembly.hpp`, `enc_fused.hpp`, `encoder.hpp` (end to end: `encoder_t`) (JFIF header builder in `jpeg_tables.hpp`), `dec_entropy.hpp, dec_transform.hpp` (decoder: parser, plan, GPU Huffman decoder); kernels in `src/*_wgmma.cu`: `probe_transform_wgmma.cu` (step 1), `enc_unit_wgmma.cu` (step 2), `enc_entropy_wgmma.cu` (step 3), `enc_fused_wgmma.cu` (step 5), device code shared in `jpeg_enc_common.cuh` and `jpeg_entropy_common.cuh`; plain CUDA: `enc_assembly.cu` (step 4) |
| `tst/` | QtTest suite (`test_unit_tests`), timing and result helpers |
| `sh/` | build-and-submit scripts for the Slurm cluster (`sh/remote_run.sh`, `sh/cluster/`); `sh/nvrtc_ptxas.py`: compile a kernel file for sm_90a with pip's NVRTC + ptxas (registers, spills) without a toolkit |
| `data/` | measurements from the cluster |

## Models

| File | Checks |
|---|---|
| `py/dct_model.py` | (later DCT project) DCT-II/III of 32K on hfft's 16K FFT: load map, epilogue pairs, round trip, f16 error |
| `py/fht_model.py` | (later DCT project) real FFT through a Hartley first stage: G[k] = H[k] + i H[N-k] |
| `py/jpeg_enc_model.py` | encoder: transform GEMM precision (fp16, hi + lo), JFIF files opened by Pillow, parallel bitstream == serial |
| `py/jpeg_enc_dataflow.py` | encoder kernel dataflow, step 2: TMA staging, edge fix-up, libjpeg colour + 4:2:0 into the A tiles; banks, coverage, shared memory budget |
| `py/jpeg_enc_entropy.py` | encoder step 3: warp entropy coding of a unit lane by lane (ballot runs, EOB owner, warp scan, atomicOr packing); integer DCs (exact, equal in every CTA; float64 differs only at x.5 ties), first-MCU predictors from a 16x16 halo (no inter-CTA wait); joined unit streams == serial encoder bit for bit (3 images, q50..100, with and without restarts), adversarial blocks, banks, buffer and shared memory budget |
| `py/jpeg_enc_assembly.py` | encoder step 4: unit slots -> JFIF files: bit scan per segment, owned bytes with the next unit's first bits or 1-padding, 0xFF scan for stuffing, RSTn / EOI, staging aligned as the file (16 B stores); byte-identical to the serial encoder and opened by Pillow (2 images, q 50..100, with and without restarts); a too small buffer gives status 1 and no write |
| `py/jpeg_enc_fused.py` | encoder step 5: warp roles, 2-deep pipelines, shared memory budget (195 KB), swizzled Q layout (fragment stores 8 -> 1 wavefront), persistent schedule; the mbarrier protocol with random interleavings, 13 mutations all caught |
| `py/jpeg_enc_fused2.py` | encoder step 5, second design (the kernel now): one transform and three entropy warpgroups, step 3's 512-word warp buffers, the coefficients over their A tiles in four A / Q slots; shared memory (203.7 KB) and registers, a throughput estimate from step 3's measured speed by coding warps per SM; the mbarrier protocol with random interleavings, 14 mutations all caught |
| `py/jpeg_dec_model.py` | decoder D0: serial baseline decoder (any tables, 4:4:4 / 4:2:2 / 4:2:0 / gray, restarts, non-interleaved scans; progressive refused): coefficients re-encode to each file's scan bytes exactly (160 files), pixels within 3 levels of Pillow |
| `py/jpeg_dec_entropy.py` | decoder D1: self-synchronizing parallel Huffman decoding (subsequences of S bits, sync passes, block counts by scan): equal to the serial decoder symbol for symbol on 104 files; sync distances per subsampling, quality and tables; plan in `docs/decoder_plan.md` |
| `py/jpeg_dec_transform.py` | decoder D3: dequantization + IDCT as one GEMM X = Q . B' (q folded into the zigzag rows of the IDCT matrix), fp16 B' vs the hi + lo split against float64 on 64 files; then fancy upsampling and colour against Pillow; the split differs only at exact ties |
| `py/check_files.py` | decoder check of the files the GPU wrote (`encoderEnd` -> `data/h100/assembly_out/`): Pillow opens them, header as the model's, PSNR as Pillow's own file |

## Encoder steps (`tst/unit_tests.cpp`)

| Step | Test | Status |
|---|---|---|
| 1 | `transformTile`: 64 blocks x (B_hi + B_lo) on wgmma m64n64k16 against float64, qualities 50..100 | passes on the H100 (80 registers, no spills): split flips 0, max error 2.3e-4 step |
| 2 | `unitTransform`: every unit of two images (one with partial units and a padded pitch), TMA, edge fix-up, libjpeg colour, 4:2:0, transform; A tiles and coefficients against the host reference | written (`src/enc_unit_wgmma.cu`); passes on the H100 (77 registers, no spills): bad A blocks 0, flips 0; every DC is the integer round_half_away(sum / (8 q0)) summed from the A tiles |
| 3 | `entropyUnit`: step 2 then the warp entropy coder (`src/enc_entropy_wgmma.cu`) on every unit of both images, q 50/75/95/100, with and without a restart per MCU row, against a serial host encoder | passes on the H100 (48 registers, no spills): bad units 0, DCs 0 different |
| 4 | `encoderEnd`: steps 2, 3, 4 (`src/enc_assembly.cu`: scan, count, scan, write) to whole JFIF files, q 50/75/95/100, with and without restarts, against a serial host encoder byte for byte; a buffer one byte too small: status 1, sizes, nothing written | passes on the H100 (31-56 registers, no spills); the written files open in Pillow (`py/check_files.py`), PSNR within 0.005 dB of Pillow's |
| 5 | `encoderFused`: the persistent warp-specialized kernel (`src/enc_fused_wgmma.cu`: TMA producer warp, a transform warpgroup, three entropy warpgroups with 512-word warp buffers, mbarrier pipelines; the overflowing units through step 3's full-buffer kernel; protocol checked in `py/jpeg_enc_fused2.py`) against the separate kernels unit by unit (full grid and 7 CTAs) and `encoder_t`'s files against the serial host encoder | passes on the H100 (84 registers, no spills; job 442430); 4K x 64 q75 7.6 ms, still slower than the separate kernels (6.7 ms): `encoder_t` defaults to unfused |
| 6 | `test_benchmark`: fused / unfused / nvJPEG (`nvjpeg_ref.hpp`), cool-down protocol, per-step ops and `--phases=1` (clock-stamp builds) | first numbers (job 442172): unfused 1.04-1.06x nvJPEG at 4K; now (job 442431, batch 64 q75): unfused 2.24x at 4K (6.66 vs 14.94 ms), 5.1x at 1080p, 29x at 512^2, batch 1 1080p 1.8x; fused 1.96x at 4K |

## Decoder steps (`tst/decoder_tests.cpp`, plan in `docs/decoder_plan.md`)

| Step | Test | Status |
|---|---|---|
| D0, D1 | `py/jpeg_dec_model.py`, `py/jpeg_dec_entropy.py` | serial decoder and self-synchronization model, see Models |
| D2 | `entropyDecode`: host parser (`dec_plan_t`, any baseline JPEG) and the GPU Huffman decoder (`src/dec_entropy.cu`: unstuff, pass 1, sync passes with checkpoints, scan, output) on one mixed batch of 168 files (nvJPEG's encoder at 4:4:4 / 4:2:2 / 4:2:0 / gray, q50/75/95, standard and optimized tables, with and without restarts; hjpg's encoder q50..100 with and without restarts; 1920x1080, 1000x700, 72x40), subsequences of 1024 / 4096 / 8192 bits, every block against `nvjpeg_ref.hpp`'s host decoder | passes on the H100 (job 442484): 4.44 M blocks, 0 bad, 0 bad status; S = 8192: 30501 subsequences, 3 sync passes (180 / 7 / 0 exits changed); 31 MB in 5.8 ms including the host's pass loop (not yet tuned) |
| D3 | dequantization + IDCT on wgmma (B' = q folded into the IDCT matrix, hi + lo split) into 8-bit planes, then fancy upsampling and libjpeg colour to RGB: `dec_transform.hpp`, `decoderEnd`. Job 442493: 168 files, 724 of 283 M samples differ from float64 by 1 (ties), RGB exact, 1.43 ms |

## Build

As hfft:

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=90a-real ..
make -j
```

CUDA 12.8 or later, CMake 3.17 or later; the tests need Qt 5 (Core, Test), cuFFT and nvJPEG (both in the
toolkit). Options as hfft's: `PRODUCTION_CODE`, `USE_NVTX`, `HJPG_SETMAXNREG`, `HJPG_BUILD_TESTS`,
`HJPG_VKFFT` (VkFFT, for the later DCT work). Until `src/` has kernels the library is an interface
target, so the skeleton configures and the tests link.

Cluster: `sh/remote_run.sh` (set `BUILD_HOST`, `CLUSTER`; one-time setup in `sh/cluster/README.md`,
with `libnvjpeg` added to `~/hjpg/lib-cu13/`).

## Code style (as [hfft](https://github.com/gagikh/hfft))

- constants on the left of comparisons: `CUDA_SUCCESS != result`
- `auto` wherever the type is clear
- power-of-two index math with bit operations: `tid >> 7`, `tid & 127`
- device helpers in an anonymous namespace in `src/*_common.cuh`; `HJPG_DEVICE_CODE` guards sm_90a-only code
  so other architectures compile to stubs, and `available(why)` says why

## Licence and citation

MIT (`LICENSE`). To cite hjpg, use `CITATION.cff` (GitHub shows it as "Cite this repository"); DOI
[10.5281/zenodo.25134447](https://doi.org/10.5281/zenodo.25134447). hjpg builds on hfft: G. Hakobyan, S. Sargsyan, V. Sargsyan, E. Saroyan, *hfft: half-precision FFTs as
tensor-core GEMMs on the H100*, Zenodo, 2026, [10.5281/zenodo.24750455](https://doi.org/10.5281/zenodo.24750455).
