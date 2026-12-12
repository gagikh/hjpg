"""DCT-II / DCT-III of length M = 32768 on top of the hfft N = 16384 complex FFT: index maps and arithmetic.

Planning model, no CUDA. Convention as FFTW REDFT10 / scipy.fft.dct(type=2, norm=None):
    X[k] = 2 sum_m x[m] cos(pi (2m + 1) k / (2M)),   k = 0..M-1
DCT-III (REDFT01) is its transpose; REDFT01(REDFT10(x)) = 2M x.

Forward = Makhoul reorder + real FFT of length M done as a complex FFT of length N = M / 2:
    v[j] = x[2j], v[M-1-j] = x[2j+1]                         (j < N)
    z[n] = v[2n] + i v[2n+1]                                 (n < N)
    Z    = FFT_N(z)                                          <- unchanged hfft 16K kernel (3 radix-16 GEMM stages)
    E[k] = (Z[k] + conj Z[N-k]) / 2,  O[k] = (Z[k] - conj Z[N-k]) / 2i
    V[k] = E[k] + W_M^k O[k],  V[k+N] = E[k] - W_M^k O[k],  V[M-k] = conj V[k]
    X[k] = 2 Re(W_4M^k V[k])

Load (fused into the radix-4 read of staging): one 8 B chunk x[4p .. 4p+3], p < N/2, gives TWO inputs
    z[p] = x[4p] + i x[4p+2],   z[N-1-p] = x[4p+3] + i x[4p+1]
With n = n' + 4096 n3, group n' needs chunks p = n', n' + 4096 (-> n3 = 0, 1) and p = 4095 - n', 8191 - n'
(-> n3 = 3, 2), and the same four chunks are all that group 4095 - n' needs: a thread does the mirrored
pair of radix-4 groups, 32 B read, nothing read twice.

Store (epilogue after stage 2, from staging): the pair (Z[k], Z[N-k]) gives exactly four outputs
    X[k], X[N-k], X[N+k], X[M-k]          (k = 1 .. N/2 - 1; k = 0 and k = N/2 are self-paired, 2 outputs each)
so the epilogue reads 8 B and writes 8 B per pair, one twiddle base W_4M^k per pair.

Run:  python dct_model.py     (checks the maps exactly, then f16 error of the planned precision)
"""
import numpy as np

N = 16384
M = 2 * N


def reference(x):
    """DCT-II by the 4M-point FFT of the even-symmetric, half-sample-shifted extension (independent path)."""
    m = x.shape[-1]
    y = np.zeros(x.shape[:-1] + (4 * m,), dtype=np.float64)
    y[..., 1:2 * m:2] = x
    y[..., 2 * m + 1::2] = x[..., ::-1]
    return np.fft.fft(y)[..., :m].real


def load(x):
    """z (N complex) from x (M real) exactly as the radix-4 read will do it: 8 B chunks, mirrored pairs."""
    c = x.reshape(x.shape[:-1] + (N // 2, 4))        # chunk p = x[4p .. 4p+3]
    z = np.empty(x.shape[:-1] + (N,), dtype=np.complex128)
    z[..., :N // 2] = c[..., 0] + 1j * c[..., 2]
    z[..., N - 1:N // 2 - 1:-1] = c[..., 3] + 1j * c[..., 1]
    return z


def radix4_chunks(np_):
    """Chunks p the radix-4 group n' reads, and which n3 each feeds (the mirrored-pair claim)."""
    out = {}
    for p in (np_, np_ + 4096, 4095 - np_, 8191 - np_):
        for n in (p, N - 1 - p):
            if n % 4096 == np_:
                out[n // 4096] = p
    return out


def epilogue(Z, f16=False):
    """X (M real) from Z by pairs (k, N-k); the arithmetic of the planned epilogue (f32)."""
    k = np.arange(N)
    Zr = np.conj(Z[..., (-k) % N])
    E = 0.5 * (Z + Zr)
    O = -0.5j * (Z - Zr)
    wM = np.exp(-2j * np.pi * k / M)
    V = np.concatenate([E + wM * O, E - wM * O], axis=-1)           # V[0 .. M-1]
    kk = np.arange(M)
    X = 2 * (np.exp(-0.5j * np.pi * kk / M) * V).real
    return X.astype(np.float16) if f16 else X


def pair_outputs():
    """Every output index produced exactly once over the pairs (k, N-k), k = 0 .. N/2."""
    seen = np.zeros(M, dtype=int)
    for k in range(N // 2 + 1):
        outs = {k, (N - k) % M, N + k, (M - k) % M} if 0 < k < N // 2 else {k, N + k}
        for o in outs:
            seen[o] += 1
    return seen


def dct3(X):
    """Inverse of the forward map (DCT-III / (2M)): pre-process pairs -> inverse FFT_N -> un-reorder."""
    kk = np.arange(M)
    Xs = np.concatenate([X, np.zeros(X.shape[:-1] + (1,))], axis=-1)      # X[M] = 0
    V = 0.5 * np.exp(0.5j * np.pi * kk / M) * (Xs[..., :M] - 1j * Xs[..., M:0:-1])
    k = np.arange(N)
    E = 0.5 * (V[..., :N] + V[..., N:])
    O = 0.5 * (V[..., :N] - V[..., N:]) * np.exp(2j * np.pi * k / M)
    z = np.fft.ifft(E + 1j * O)                                     # z = v_even + i v_odd
    v = np.empty(X.shape[:-1] + (M,))
    v[..., 0::2] = z.real
    v[..., 1::2] = z.imag
    x = np.empty_like(v)
    x[..., 0::2] = v[..., :N]
    x[..., 1::2] = v[..., :N - 1:-1]
    return x


def main():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, M))
    ref = reference(x)

    # 1. small-size sanity of the reference against the cosine matrix
    m = 64
    xs = rng.standard_normal(m)
    C = 2 * np.cos(np.pi * np.outer(np.arange(m), 2 * np.arange(m) + 1) / (2 * m))
    print("reference vs cosine matrix (M=64):", np.abs(reference(xs) - C @ xs).max())

    # 2. load map, radix-4 mirrored pairs, epilogue, output coverage
    Z = np.fft.fft(load(x))
    X = epilogue(Z)
    print("load + FFT_N + epilogue vs reference, rel. err:", np.linalg.norm(X - ref) / np.linalg.norm(ref))
    ok = all(sorted(radix4_chunks(n)) == [0, 1, 2, 3] for n in range(4096))
    print("radix-4 group n' gets all four n3 from chunks {n', n'+4096, 4095-n', 8191-n'}:", ok)
    s = pair_outputs()
    print("epilogue pairs cover each output once:", bool((s == 1).all()))

    # 3. inverse
    xr = dct3(ref)
    print("DCT-III round trip, rel. err:", np.linalg.norm(xr - x) / np.linalg.norm(x))

    # 4. f16 at the planned points: x f16 in, z f16 (work buffer), Z f16 (staging), X f16 out.
    #    The FFT itself is f32 accumulate with f16 between stages in hfft; modelled here as an
    #    f16 rounding of z and Z only, so this is a lower bound on the error.
    xh = x.astype(np.float16).astype(np.float64)
    zh = load(xh).astype(np.complex64)
    zh = zh.real.astype(np.float16) + 1j * zh.imag.astype(np.float16)
    Zh = np.fft.fft(zh.astype(np.complex128)) / 128.0               # hfft scales? see note below
    Zh = (Zh.real.astype(np.float16) + 1j * Zh.imag.astype(np.float16)).astype(np.complex128) * 128.0
    Xh = epilogue(Zh).astype(np.float16).astype(np.float64)
    print("f16 model, rel. L2 err (lower bound):", np.linalg.norm(Xh - ref) / np.linalg.norm(ref))

    # 5. bytes per signal, the number the kernel is judged by
    print("bytes per signal: in", 2 * M, "out", 2 * M, "= same as hfft 16K complex (64 KB + 64 KB)")


if __name__ == "__main__":
    main()
