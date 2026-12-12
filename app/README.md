# DCT viewer

PyQt5 app that walks through the DCT and the JPEG pipeline nvJPEG decodes.

```bash
pip install -r requirements.txt
python dct_viewer.py [image]          # without an image it uses a synthetic test picture
```

| Tab | Shows |
|---|---|
| 1. DCT step by step | a 1D signal, its mirror to 2N, the DFT of the mirror, the half-sample shift that makes it real (= the DCT), the matrix C, the sum of cosines, and DCT vs DFT when only K numbers are kept |
| 2. 8x8 blocks | click a block: pixels, its 2D DCT (C X C^T), the 64 basis images, quantization at a chosen quality, zigzag order, decoded block |
| 3. JPEG pipeline / nvJPEG | encode stages (YCbCr, 4:2:0, 8x8 DCT, quantize, bitstream estimate) and nvJPEG's decode stages (dequantize, IDCT, upsample + colour, error); "Decode with nvJPEG" encodes the image with Pillow at the same quality and decodes it on the GPU, with time and the difference from Pillow's decode |

| File | What |
|---|---|
| `dct_core.py` | DCT matrix, the mirrored-FFT route, truncation (numpy) |
| `jpeg_model.py` | baseline JPEG stage by stage in numpy (IJG quality tables, as libjpeg / Pillow) |
| `nvjpeg_backend.py` | real nvJPEG decoding, no GUI: `nvidia-nvimgcodec-cu12` (hardware engine or CUDA nvJPEG) or `torchvision.io.decode_jpeg(device="cuda")`; reusable for the H100 benchmark |
| `screenshots/` | what the tabs look like |

The bitstream size is an estimate (JPEG size categories with ~4-bit codes), not real Huffman coding; it lands within ~15 % of Pillow's file size on the test picture.
