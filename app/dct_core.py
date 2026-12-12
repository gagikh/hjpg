"""DCT math for the viewer: matrices, the mirrored-FFT route, truncation. numpy only."""
import numpy as np


def dct_matrix(n):
    """Orthonormal DCT-II matrix C (n x n): X = C x, x = C^T X."""
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * m + 1) * k / (2 * n))
    c[0] *= np.sqrt(1.0 / n)
    c[1:] *= np.sqrt(2.0 / n)
    return c


def dct(x):
    return dct_matrix(x.shape[-1]) @ x


def idct(X):
    return dct_matrix(X.shape[-1]).T @ X


def dct2(b):
    c = dct_matrix(b.shape[0])
    return c @ b @ c.T


def idct2(B):
    c = dct_matrix(B.shape[0])
    return c.T @ B @ c


def mirror(x):
    """The 2N-point even extension x0..x_{N-1}, x_{N-1}..x0 (mirror lines at -1/2 and N - 1/2)."""
    return np.concatenate([x, x[::-1]])


def dct_via_fft(x):
    """The DCT as the DFT of the mirrored signal: returns (Y, shifted, X).
    Y = DFT_2N(mirror(x)) (complex), shifted = W^(k/2) Y (real up to rounding), X = orthonormal DCT."""
    n = x.shape[-1]
    y = np.fft.fft(mirror(x))
    k = np.arange(2 * n)
    shifted = np.exp(-1j * np.pi * k / (2 * n)) * y          # half-sample shift: W_4N^k
    X = shifted[:n].real / 2
    X[0] *= np.sqrt(1.0 / n)
    X[1:] *= np.sqrt(2.0 / n)
    return y, shifted, X


def dft_truncate(x, keep):
    """Keep `keep` real numbers of the DFT (lowest frequencies), as a fair comparison with the DCT."""
    n = x.shape[-1]
    F = np.fft.fft(x)
    mask = np.zeros(n, bool)
    mask[0] = True
    f = (keep - 1) // 2
    mask[1:f + 1] = True
    mask[n - f:] = True
    if keep % 2 == 0 and f + 1 <= n // 2:
        mask[f + 1] = True
        mask[n - f - 1] = True
    return np.fft.ifft(np.where(mask, F, 0)).real


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def test_signal(name, n):
    t = np.linspace(0, 1, n)
    if "ramp" in name:
        return 0.2 + 1.3 * t + 0.6 * np.exp(-((t - 0.35) / 0.09) ** 2) - 0.4 * np.sin(3 * t)
    if "step" in name:
        return np.where(t < 0.45, 0.2, 1.0) + 0.1 * t
    if "sine" in name:
        return np.sin(2 * np.pi * 2.3 * t)
    if "smooth" in name:
        rng = np.random.default_rng(3)
        c = rng.standard_normal(6) / (1 + np.arange(6)) ** 1.5
        return sum(ci * np.cos(np.pi * i * t) for i, ci in enumerate(c))
    rng = np.random.default_rng(7)
    return rng.standard_normal(n)


SIGNALS = ["ramp + bump", "step", "sine (non-integer periods)", "smooth random", "white noise"]
