# hjpg decoder plan

Status: models D0, D1 and step D2 (the GPU Huffman decoder, `src/dec_entropy.cu`) done and exact on the H100 (job 442484); D3 next. Encoder work is paused (Gagik, 11 December);
the table-driven entropy coder stays on the encoder's later list.

## Scope (Gagik's card, 11 December: "Any baseline JPEG")

- Baseline and extended sequential Huffman JPEG (SOF0/SOF1), 8-bit samples.
- Any Huffman and quantization tables, read from each file (DHT/DQT may come anywhere before their scan).
- 1 or 3 components, any sampling factors: 4:4:4, 4:2:2, 4:2:0, 4:4:0, grayscale.
- With or without restart markers (DRI), interleaved or non-interleaved scans (GPUJPEG writes one scan per component).
- Batches of files of different sizes and subsamplings in one call.
- Output: interleaved RGB (gray: one channel) in device memory, one pitch per image.
- Out of scope: progressive and arithmetic coding, 12-bit, lossless, CMYK / Adobe transforms. These files are
  refused by the parser, which reports them so a caller can send them to another decoder.

## Pipeline

| Stage | Where | What | Data per image (4K, q75: about 1 MB of file) |
|---|---|---|---|
| parse | host (and later a small kernel) | markers, tables, geometry, byte ranges of the scans and restart segments; Huffman lookup tables built once per distinct DHT | reads the header (about 600 B); writes a descriptor of about 2 KB per distinct table set |
| unstuff | GPU | remove `FF 00` stuffing and split at `RSTn`: a stream compaction (flag, scan, scatter) | reads 1 MB, writes 1 MB |
| entropy | GPU | parallel Huffman decoding by self-synchronization (below); zigzag coefficients as int16, DC as differences | reads 1 MB, writes 12.4 MB of coefficients (int16, 4:2:0) |
| DC + layout | GPU (in the entropy output pass) | exclusive scan of finished blocks per subsequence gives every symbol's block; segmented scan of the DC differences per component and restart segment | small |
| transform | GPU, wgmma | dequantization and IDCT as one GEMM per 64-block tile: rows of 64 coefficients times B' = diag(q) (C ⊗ C), zigzag rows of B' so coefficients need no reordering; the coefficients are integers ≤ 2047, exact in fp16 | reads 12.4 MB, A operand in shared memory |
| upsample + colour | GPU, fused with the transform | libjpeg's fancy upsampling (h2v1, h2v2; replication otherwise) and integer YCbCr → RGB, from the GEMM's fragments through shared memory; TMA stores of whole RGB rows | writes 24.9 MB of RGB |

Transform and colour mirror encoder steps 1 and 2. Entropy decoding is the new part, and the step most likely to limit speed.

Precision of the transform: B' in fp16 or with the encoder's hi + lo split. The decoder's output is rounded to 0..255 and
decoders are not expected to be bit-exact (libjpeg's own IDCTs differ by a level). The model's float64 IDCT is
within 3 levels of Pillow's (libjpeg-turbo ISLOW) on all test files, PSNR ≥ 59.9 dB. Step D3's model will measure
fp16 B' alone against the split.

## Entropy decoding on the H100 (step D2)

- With restart markers: every segment is independent. Segments are units of work as in the encoder; short
  segments (one MCU row) go one per warp-thread, long ones are cut into subsequences as below.
- Without restart markers: self-synchronization (Weißenberger & Schmidt, ICPP 2018; HiPC 2021, arXiv 2111.09219).
  - The unstuffed segment is cut into subsequences of S bits; one thread per subsequence.
  - Pass 1: every thread decodes its subsequence from a guessed state (b = 0: first block of the MCU, k = 0: DC
    next) and records its exit, the first symbol start at or after its end and the state there. The decoder state
    is (bit position, b, k), where b selects the tables and k is the zigzag position.
  - Sync passes: thread i − 1 continues from its exit into subsequence i until it meets a symbol start that thread
    i recorded with the same (b, k). From there, thread i's decode is right. If it does not meet one before the
    end of subsequence i, its own decode replaces thread i's and the check moves on in the next pass. A flag per
    subsequence and a loop until no flag changes, as in the paper.
  - Output pass: the count of finished blocks per subsequence → exclusive scan → block index of each subsequence's
    first block. Then every thread decodes its subsequence once more from its now-known true state and writes the
    coefficients to their blocks (the paper's second decoding pass; no symbol buffer is stored).
  - DC: the decoded DC differences, summed per component within the segment by a segmented scan, in the output pass.
  - Mapping: S = 8192 bits (1 KB, see below), 128-thread CTAs of 128
    subsequences each, sync within a CTA by shared memory flags and across CTAs by a decoupled look-back on the
    exit states, as the encoder's assembly scan. Huffman lookup in shared memory: a 9–10 bit first-level table per
    DC/AC table (2–4 KB), longer codes by a second-level walk.
  - Parallelism: a 4K q75 file has about 8 Mbit = 1000 subsequences of 8192 bits, a batch of 64 about 64k threads:
    enough to fill 132 SMs. A 256² file has only 10, which is the batch's job (and a smaller S).
- The D1 model (`py/jpeg_dec_entropy.py`) runs exactly this. Its joined output equals the serial decoder
  symbol for symbol on every test file. Results are in the section below.

### What D1 found

104 files without restart markers, every one decoded symbol for symbol equal to the serial decoder, for every S.
The sync distance is measured from a start every 1024 bits, in the guessed state, until the speculative decode
meets the true one. The real photograph is 800x600; "noise" is our synthetic test picture (sinusoids plus Gaussian
noise, much harder to compress than a photo).

| File set | sync, bits (mean / p99) | bits to bit-and-k sync only (mean) |
|---|---|---|
| photo, gray, q50 / 75 / 95 | 67 / 170, 88 / 279, 372 / 2344 | same (gray has one block phase) |
| photo, 4:4:4, q50 / 75 / 95 | 80 / 232, 106 / 368, 314 / 1481 | 74, 97, 226 |
| photo, 4:2:2, q50 / 75 / 95 | 276 / 1501, 338 / 1900, 703 / 3343 | 68, 91, 314 |
| photo, 4:2:0, q50 / 75 / 95 | 1146 / 7079, 1440 / 6737, 1954 / 9952 | 67, 91, 357 |
| our GPU encoder's files, noise 1920x1080 4:2:0, q50 / 75 / 95 | 1204 / 6067, 928 / 4031, 2589 / 11405 | 69, 136, 892 |
| our GPU encoder's files, q100 | 14162 / 63362 | 3652 |

- Bit-level synchronization is fast, as the paper says (about 70 bits on photos at q50–75). What is slow is the
  block phase b: in 4:2:0 the four Y blocks share tables, so a decoder that is in sync on bits can be in the wrong
  Y block, and it finds out only at the next chroma block, desynchronizes, and tries again.
- With the best of the 6 phases as its guess, a 4:2:0 thread synchronizes like a 4:4:4 one: 68 / 110 / 399 bits
  mean at q50 / 75 / 95 (photo).
- Optimized (per-image) Huffman tables synchronize somewhat more slowly than the standard tables, mostly at q95.
- q100 is pathological (most coefficients nonzero, few EOBs); it also needs the encoder's fallback path.

Per subsequence size S (photo, 4:2:0): subsequences that did not synchronize in pass 1, passes, and decoded symbols
divided by true symbols (the work, pass 1 and sync passes; the output pass adds 1.0):

| q | S = 4096 | S = 8192 | S = 16384 |
|---|---|---|---|
| 50 | 5 / 135, 2 passes, 1.26 | 1 / 68, 2, 1.14 | 0 / 34, 1, 1.07 |
| 75 | 13 / 208, 3, 1.31 | 0 / 104, 1, 1.16 | 0 / 52, 1, 1.07 |
| 95 | 59 / 504, 5, 1.43 | 4 / 252, 2, 1.26 | 0 / 126, 1, 1.12 |

Decision for the first kernel: S = 8192 bits (1 KB of unstuffed data per thread), tunable. A 1080p q75 file then has
about 256 subsequences and a batch of 64 about 16k threads; a 4K q75 file about 1000. Smaller files have fewer
threads, so S should shrink with the batch's total size (a launch parameter). Trying every block phase in pass 1
(×6 work in 4:2:0) is not worth it while S = 8192 needs 1–2 passes.

## Steps and checks

| Step | Model / test | Check |
|---|---|---|
| D0 | `py/jpeg_dec_model.py` | serial decoder: coefficients re-encode to each file's scan bytes exactly; pixels within 3 levels of Pillow; a non-interleaved rewrite decodes the same |
| D1 | `py/jpeg_dec_entropy.py` | self-synchronizing decode == serial, symbol for symbol; sync statistics per subsampling, quality and table set |
| D2 | `src/dec_entropy.cu`, `entropyDecode` (`tst/decoder_tests.cpp`) | coefficients == the host decoder's (`nvjpeg_ref.hpp`) for every file of a mixed batch of 168 (nvJPEG's and hjpg's encoders), S = 1024 / 4096 / 8192: passes (job 442484) |
| D3 | `py/jpeg_dec_transform.py`, kernel | B' precision (fp16 vs split) against float64; pixels against D0 |
| D4 | `decoderEnd` | whole batch: RGB against D0 (≤ 1–2 levels), Pillow PSNR |
| D5 | `test_benchmark --decode` | timing against nvJPEG hardware and GPU backends and GPUJPEG; size sweep and graphs as for the encoder |

## Baselines

Measured nvJPEG decode on the H100 (`data/h100/nvjpeg_baseline/`, synthetic pictures, q75, batch 64, no restarts):

| Size | hardware engine | GPU (hybrid GPU) | default batched | hybrid |
|---|---|---|---|---|
| 256² | 1.26 ms, 3.3 Gpix/s | 108 ms | 15.7 ms | 15.4 ms |
| 1080p | 10.5 ms, 12.6 Gpix/s | 137 ms, 0.97 Gpix/s | 244 ms | 219 ms |
| 4K | 40.8 ms, 13.0 Gpix/s | 372 ms, 1.43 Gpix/s | 1033 ms | 884 ms |

The hardware engine (NVJPG) is the baseline to beat: about 13 Gpix/s from 1080p up, 10× its GPU backends.
GPUJPEG's decoder (needs restart markers for parallel decoding) and the Weißenberger & Schmidt decoder (reported
up to 3.4× nvJPEG's hardware path on an A100) are the other two. The target, as for the encoder: ahead of the
hardware engine at batch 64 from 1080p up; the encoder's 80–100 Gpix/s shows the transform side will not limit.

## Open questions

1. Whether the files of the benchmark have restart markers: nvJPEG's and our encoder's files have none by default,
   GPUJPEG's always have them. The sweep should run both.
2. The block phase (see "What D1 found"): S = 8192 hides it. If small images need a small S, a thread could try the
   Y-block phases only (2 or 4 instead of 6), or guess the phase from its position's share of the file.
3. Mixed batches: one descriptor per file (tables, geometry, offsets); kernels index work by a scan over the files'
   subsequence counts.

## D2 as built (first version, correctness first)

- Host: `dec_plan_t::build` parses the files, finds the restart segments (a byte scan on the host for now) and cuts
  every segment into subsequences of the stuffed length; identical Huffman tables of the batch are stored once.
- `unstuff`: one CTA per segment, 4 KB tiles, block scan of the kept bytes, written at the segment's own offset.
- `pass 1`: one thread per subsequence, 8 checkpoints (every S / 8 bits) with the blocks begun and DC sums.
- `sync`: a subsequence whose entry changed decodes again and stops at the first checkpoint where it meets its
  earlier decode (the counts after it are shifted); empty subsequences (past the unstuffed end) never propagate.
  The host loops until no exit changes. On the test batch (S = 8192): 30501 subsequences, 180 exits changed in the
  first sync pass, 7 in the second, 0 in the third.
- `scan` (one CTA per segment) and `output` (one thread per subsequence, stops after the segment's last block).
- Not tuned yet: tables are read through L1 (no shared memory), each thread reads its bits with two 32-bit loads per
  symbol, the state and the segment descriptor spill to local memory (144 B stack), coefficients are written as
  scattered int16 after a memset. 31 MB of files decode in 5.8 ms including the host's pass loop.

## D3: the transform (model `py/jpeg_dec_transform.py`)

X = Q . B' with B'[j, n] = q[zz_j] (C ⊗ C)[zz_j, n]: the coefficients as D2 writes them (rows of 64 in zigzag order,
|Q| ≤ 2047, exact in fp16) times the IDCT matrix with the quantization steps folded into its rows. One wgmma
m64n64k16 chain of 4 k-steps per 64 blocks, fp32 accumulate. On 64 files (Pillow 4:4:4 / 4:2:2 / 4:2:0 / gray,
q50 / 75 / 95, standard and optimized tables, synthetic, noise and a photograph, the photograph also at q100):

| B' | samples differing from float64 | largest difference | largest error of X | RGB PSNR vs Pillow (lowest change) |
|---|---|---|---|---|
| fp16 | about 1 in 1000 (max 0.4 %) | 1 level | 0.06 | -0.9 dB at most, typically -0.05 dB |
| split (hi + lo) | exact ties only (X64 = x.5 exactly: flat blocks) | 1 level | 3e-5 | unchanged |

Extremes (|Q| up to 2047 / 1023, uniform q): fp16 B' is off by 0.2 (q = 1), 3.3 (q = 16) and 82 (q = 255) before
rounding; the split by 0.0003, 0.0045 and 0.07. Decision: the split, as in the encoder (two GEMMs per tile; the
tensor cores are far from the limit), B' built once per quantization table.

Kernel plan (first version, two kernels; fuse later as the encoder's steps 2 and 3 were not):
- `transform`: one CTA per 64 blocks of one component (a component's blocks gathered MCU by MCU from D2's decode
  order: 64 / (h v) MCUs per tile), A from global int16 converted to fp16 in shared memory (128 B swizzle as the
  encoder's operands), B'_hi / B'_lo per table in shared memory (16 KB), wgmma, then round, clamp and store the 8x8
  samples into the component's plane (8-bit, padded to whole blocks).
- `colour`: one CTA per strip of rows of an image: reads the planes with a one-sample halo, libjpeg's fancy
  upsampling (h2v1, h2v2; replication otherwise), integer YCbCr -> RGB, 16 B stores of RGB rows. Gray: plane
  copied as is.
- Fused later: the colour stage from the GEMM's shared memory tile with the halo rows recomputed (one row / column
  of the neighbouring blocks: an 8-sample partial IDCT on CUDA cores), saving the planes' round trip (1.5 B / pixel
  written and read).

### D3 as built (job 442493)

`include/dec_transform.hpp`, `src/dec_transform_wgmma.cu`: `transform` (one warpgroup per tile of 64 blocks of one
component, gathered from D2's MCU order; int16 -> fp16 in shared memory; B'_hi, B'_lo per quantization table, 16 KB,
copied in the swizzled operand layout the host wrote; 8 wgmma m64n64k16; floor(X + 128.5) clamped into 8-bit planes)
and `colour` (per pixel: fancy upsampling h2v1 / h2v2, replication otherwise; libjpeg's integer colour; gray to
R = G = B). Test `decoderEnd` on D2's 168-file batch (nvJPEG 4:4:4 / 4:2:2 / 4:2:0 / gray, q50 / 75 / 95, standard
and optimized tables, restart markers; hjpg 4:2:0 q50..100): 283,200,960 samples, 724 differ from a float64 host
IDCT (2.6e-6, all 1 level: ties), RGB exact against the host's upsampling and colour of the GPU planes; 69,652
tiles, 1.43 ms for both kernels (unoptimized: one tile per CTA, colour reads the planes per pixel).
A first comparison in RGB against a float64 reference failed on ties: flat chroma blocks with q / 8 odd (X = k + 1/2
exactly, which the GPU computes exactly) rounded either way in the reference's cosine products and the colour
matrix turned one level of Cr into two of R. The reference now snaps X to 2^-20 and the stages are checked apart.

## D4: timing against nvJPEG (jobs 442500..442508)

`tst/decoder_bench.cpp` (test_decoder_bench), `py/plots_decoder.py` -> `data/h100/decoder_sweep.csv`,
`decoder_sweep_throughput` / `_speedup` (.png, .svg). nvJPEG-encoded 4:2:0 files, 8 sizes x batch 1 / 16 / 64 x q75 / 95,
best of 3 rounds after a 1 s cool-down. hjpg = D2 + D3, files in device memory -> RGB in device memory.
- batch 64, q75: hjpg vs nvJPEG hardware 2.03 / 0.92 ms (256^2), 4.25 / 10.49 ms (1080p), 11.7 / 40.7 ms (4K),
  64.0 / 162 ms (8K): 2.5..3.5x faster from 1024x768 up, slower at 256^2 and 512^2; nvJPEG's CUDA paths 8..50x slower
  than the hardware at batch 16 / 64.
- batch 1: about 1.4 ms fixed in D2 (each pass decodes a whole subsequence serially per thread, three passes, host
  round trips between sync passes); hjpg wins only from about 1080p.
- the host parse (dec_plan_t::build) is not competitive yet: 19 ms for 64 x 1080p, 578 ms for 64 x 8K.
- every segment decodes; RGB vs nvJPEG hardware: max difference 66, PSNR >= 39.6 dB (nvJPEG upsamples chroma
  differently from libjpeg's fancy upsampling, which hjpg follows).
Next: D2 latency (a bit buffer in registers instead of two loads per symbol, tables in shared memory, the sync loop on
the device), the host parse, then the jpeggpu baseline.

### jpeggpu baseline (jobs 442525..442528)

jpeggpu 3ae7ac0 (github.com/nolmoonen/jpeggpu), built outside the repo; harness `tst/jpeggpu/jpeggpu_bench.cu` (one
decoder and buffer per image, all enqueued without synchronizing). It writes the Y / Cb / Cr planes (no upsampling, no
colour), so it is compared with `hjpg_planes` (D2 + the transform kernel; test_decoder_bench op). Its planes match the
float64 IDCT to 1 level (PSNR >= 64.7 dB). hjpg_planes / jpeggpu: batch 1: jpeggpu 1.2..2x faster (D2's fixed cost);
batch 16: hjpg 2.7..10x faster; batch 64: 2.3..35x (1080p x 64: 3.0 vs 81 ms; 8K x 64: 49 vs 121 ms).

### D2 subsequence length, automatic (jobs 442539, 442657..442664)

`dec_plan_t::build(files)` (subseq_bits 0) picks S from the batch's JPEG bytes: < 1 MB 1024 bits, < 32 MB 2048, else
8192. hjpg (D2 + D3) vs before (S = 8192 always): 256^2 x 1 1.41 -> 0.74 ms, 256^2 x 64 2.03 -> 1.04 ms, 1080p x 1
2.30 -> 1.05 ms (now level with nvJPEG hardware), 1080p x 64 4.25 -> 3.71 ms (2.8x hardware), 4K and 8K x 64 unchanged
(3.4x, 2.5x). A register bit buffer for the Huffman reader was tried: exact, no gain, not kept. The remaining small-
batch gap (256^2 x 1: 0.74 ms vs 0.07 ms for the hardware) is D2's serial passes and host round trips.

### Fixed-cost pass (jobs 442670, 443272)

Sync passes are enqueued 4 at a time between host checks (a pass after a converged one only copies the exits), the
batch's Huffman tables (up to 16) are staged in shared memory for pass 1, sync and output (plain loads: `__ldg` on a
shared address faulted, found with compute-sanitizer), and the colour kernel runs one CTA per output row, 4 pixels per
thread stored as 3 words. Exact (entropyDecode, decoderEnd). hjpg ms, before -> after: 256^2 x 1 0.74 -> 0.67,
256^2 x 64 1.04 -> 0.92, 1080p x 1 1.05 -> 0.95, 1080p x 64 3.71 -> 3.30, 4K x 64 11.8 -> 10.6. D2 alone still costs
0.66 ms for one 256^2 image: the remaining fixed cost is not table latency; next is per-kernel timing of D2.

### Fixed cost, second pass (jobs 443291..443316)

`HJPG_D2_TRACE=1` prints D2's stage times. For one 256^2 image (79 subsequences) each decode kernel took ~0.11 ms of
serial decoding: the decoder indexed the segment's per-block table and component arrays dynamically, so every symbol
went through local memory. They are now packed into registers (2-bit components, 16-bit table indices per component):
pass 1 and output 0.096 ms each, a sync group 0.25 ms; D2 0.66 -> 0.45 ms. The register bit buffer, tried again on
top of this, still gives nothing (dropped). D3 at 4K x 64: transform 1.2 ms, colour 3.0 ms, so the colour kernel, not
the planes' round trip, was the cost (fusing would save at most ~0.7 ms of traffic); it now has a 4:2:0 path that
shares the chroma columns of 8 output pixels (edge cases as clamped neighbours): d3 4.15 -> 3.19 ms. Exact.
hjpg ms: 256^2 x 1 0.46, 1080p x 1 0.72, 1080p x 64 2.67, 4K x 64 8.96.
