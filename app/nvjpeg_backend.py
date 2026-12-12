"""Real nvJPEG decoding from Python, kept free of the GUI so a benchmark script can reuse it.

Two routes, whichever is installed:
  nvimgcodec   pip install nvidia-nvimgcodec-cu12   NVIDIA's Python codec library on top of nvJPEG; can pick
               the hardware JPEG engine (A100 / H100) or the CUDA nvJPEG decoder explicitly
  torchvision  torchvision.io.decode_jpeg(..., device="cuda") calls nvJPEG (CUDA decoder)
"""
import io
import time

import numpy as np

BACKENDS = ["auto", "nvimgcodec: hardware engine", "nvimgcodec: CUDA (nvJPEG GPU)", "torchvision (nvJPEG)"]


def jpeg_bytes(rgb, quality, subsample=True):
    """Encode with Pillow (libjpeg): same IJG quality tables as jpeg_model.py."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=int(quality), subsampling=2 if subsample else 0)
    return buf.getvalue()


def pillow_decode(data):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _nvimgcodec_decoder(kind):
    from nvidia import nvimgcodec
    if kind is None:
        return nvimgcodec.Decoder()
    k = getattr(nvimgcodec.BackendKind, kind)
    return nvimgcodec.Decoder(backends=[nvimgcodec.Backend(k)])


def _decode_nvimgcodec(data, kind, repeats):
    dec = _nvimgcodec_decoder(kind)
    img = dec.decode(data)
    if img is None:
        raise RuntimeError("nvimgcodec returned no image (backend not available on this GPU?)")
    out = np.asarray(img.cpu())
    t0 = time.perf_counter()
    for _ in range(repeats):
        np.asarray(dec.decode(data).cpu())                       # .cpu() waits for the decode
    dt = (time.perf_counter() - t0) / max(repeats, 1)
    return out[..., :3], dt


def _decode_torchvision(data, repeats):
    import torch
    from torchvision.io import decode_jpeg
    t = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    img = decode_jpeg(t, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        decode_jpeg(t, device="cuda")
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / max(repeats, 1)
    return img.permute(1, 2, 0).cpu().numpy(), dt


def decode(data, backend="auto", repeats=10):
    """Decode JPEG bytes on the GPU. Returns (rgb uint8, seconds per decode incl. copy to host, route name).
    Raises RuntimeError listing why each route failed."""
    errors = []
    routes = {
        "nvimgcodec: hardware engine": lambda: _decode_nvimgcodec(data, "HW_GPU_ONLY", repeats),
        "nvimgcodec: CUDA (nvJPEG GPU)": lambda: _decode_nvimgcodec(data, "GPU_ONLY", repeats),
        "torchvision (nvJPEG)": lambda: _decode_torchvision(data, repeats),
    }
    order = list(routes) if backend == "auto" else [backend]
    for name in order:
        try:
            img, dt = routes[name]()
            return img, dt, name
        except Exception as e:          # report every route's reason to the user
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError("no nvJPEG route worked\n" + "\n".join(errors))
