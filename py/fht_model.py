"""Real FFT through a Hartley first stage: the factorization, checked in numpy. Planning model, no CUDA.

N = N1 * N2 real points, n = n1 + N1 n2, k = k2 + N2 k1.

Stage A (real, tensor cores):   T[n1, k2] = DHT_N2 over n2 of x[n1 + N1 n2]          (16 x 16 real matrix for N2 = 16)

Key identity (derived from cas(u + v) = cos v cas u + sin v cas(-u)):
    G[k] := H[k] + i H[N - k] = sum_n1 W_N^(n1 k) * ( T[n1, k2] + i T[n1, -k2] )
so pair each column k2 with its mirror column N2 - k2 into one complex column A[n1, k2] = T[n1,k2] + i T[n1,-k2],
then a COMPLEX FFT step: twiddle W_N^(n1 k2), DFT_N1 over n1  ->  G[k2 + N2 k1].
Only k2 = 0 .. N2/2 are needed (A[., -k2] = i conj A[., k2]):  N2/2 + 1 complex columns of length N1.

Last step, per element, no partner needed (Re G = H[k], Im G = H[-k]):
    F[k] = ( (Re G + Im G) - i (Re G - Im G) ) / 2          (real-input DFT, k = k2 + N2 k1, k2 <= N2/2)
          and F[N - k] = conj F[k]

Run: python fht_model.py
"""
import numpy as np


def dht(x):
    X = np.fft.fft(x, axis=-1)
    return X.real - X.imag


def real_fft_via_hartley(x, N1, N2):
    N = N1 * N2
    assert x.shape[-1] == N
    xm = x.reshape(N2, N1).T                      # xm[n1, n2] = x[n1 + N1 n2]
    T = dht(xm)                                   # stage A: real DHT_N2 per row n1 -> T[n1, k2]
    k2 = np.arange(N2 // 2 + 1)
    A = T[:, k2] + 1j * T[:, (-k2) % N2]          # pair mirror columns (register-local if B's columns are ordered)
    n1 = np.arange(N1)[:, None]
    A = A * np.exp(-2j * np.pi * n1 * k2[None, :] / N)   # complex twiddle W_N^(n1 k2)
    G = np.fft.fft(A, axis=0)                     # complex DFT_N1 over n1 -> G[k1, k2]
    F = 0.5 * ((G.real + G.imag) - 1j * (G.real - G.imag))
    out = np.empty(N, complex)                    # scatter F[k2 + N2 k1] and its conjugate mirror
    k = k2[None, :] + N2 * np.arange(N1)[:, None]
    out[k.ravel()] = F.ravel()
    out[(-k.ravel()) % N] = np.conj(F.ravel())
    return out, G, T


def main():
    rng = np.random.default_rng(0)
    for N1, N2 in [(4, 16), (2048, 16), (16, 16)]:
        N = N1 * N2
        x = rng.standard_normal(N)
        F, G, T = real_fft_via_hartley(x, N1, N2)
        H = dht(x)
        k = np.arange(N2 // 2 + 1)[None, :] + N2 * np.arange(N1)[:, None]
        e1 = np.abs(G - (H[k] + 1j * H[(-k) % N])).max() / np.abs(H).max()
        e2 = np.abs(F - np.fft.fft(x)).max() / np.abs(np.fft.fft(x)).max()
        print(f"N = {N1} x {N2} = {N}:  G = H[k] + iH[-k]: {e1:.1e}   real FFT: {e2:.1e}")

    # work and data for a 32K real FFT, both routes, per signal
    N = 32768
    print("\n32K real FFT, per signal")
    print("packing route : complex FFT of 16384 = radix-4 (CUDA cores) + 3 x radix-16 GEMM stages (1024 rows x 32 x 32)")
    print("                + epilogue pairing Z[k], Z[N/2-k]: different rows/tiles -> one extra shared-memory pass")
    mac_pack = 3 * 1024 * 32 * 32
    cols = 16 // 2 + 1
    rows_c = 2048 * cols // 16                     # complex values / 16 per GEMM row
    mac_h = 2048 * 16 * 16 + 2 * rows_c * 32 * 32   # DHT16 stage + two radix-16 complex stages
    print("hartley route : DHT16 GEMM (2048 rows x 16 x 16, real) + complex FFT of 2048 on 9 columns")
    print(f"                = radix-8 + 2 x radix-16 on {2048 * cols} complex values ({2048 * cols / 16384:.3f} x the packing route's 16384)")
    print("                + per-element G -> F in registers, no partner exchange")
    print(f"tensor-core MACs: packing {mac_pack / 1e6:.2f} M, hartley {mac_h / 1e6:.2f} M (+ radix-8 stage)")


if __name__ == "__main__":
    main()
