#!/usr/bin/env python3
"""Minimal NumPy DFT via matrix multiply (+ real-signal half-spectrum).
No CLI. Edit params in main(). Compares to numpy.fft for verification.
"""

from __future__ import annotations

import math
import numpy as np


def dft(x: np.ndarray) -> np.ndarray:
    N = x.shape[0]
    k = np.arange(N)[:, None]
    n = np.arange(N)[None, :]
    W = np.exp(-1j * 2 * np.pi * (k * n) / N)  # shape (N, N)
    return W @ x


def idft(X: np.ndarray) -> np.ndarray:
    N = X.shape[0]
    k = np.arange(N)[:, None]
    n = np.arange(N)[None, :]
    W = np.exp(1j * 2 * np.pi * (k * n) / N) / N  # shape (N, N)
    return W @ X


def rfft_manual(x: np.ndarray) -> np.ndarray:
    N = x.shape[0]
    K = N // 2 + 1  # non-redundant bins for real signals
    k = np.arange(K)[:, None]
    n = np.arange(N)[None, :]
    W = np.exp(-1j * 2 * np.pi * (k * n) / N)  # shape (K, N)
    return W @ x


def irfft_manual(R: np.ndarray, N: int) -> np.ndarray:
    """Inverse of rfft_manual for real signals of length N.
    Assumes R has length K = N//2 + 1 and contains non-redundant bins.
    """
    X = np.zeros(N, dtype=np.complex128)
    X[0] = R[0]
    if N % 2 == 0:
        # Nyquist bin exists and is real-valued
        X[N // 2] = R[-1]
        kpos = np.arange(1, R.shape[0] - 1)
    else:
        kpos = np.arange(1, R.shape[0])
    X[kpos] = R[kpos]
    X[-kpos] = np.conj(R[kpos])
    return idft(X).real


def main() -> None:
    # Signal parameters (real signal)
    fs = 400.0
    duration = 1.0
    f0, f1 = 7.0, 35.0
    A0, A1 = 1.0, 0.6

    N = int(fs * duration)
    t = np.arange(N) / fs
    x = A0 * np.cos(2 * math.pi * f0 * t) + A1 * np.cos(2 * math.pi * f1 * t + 0.7)
    x = x.astype(np.float64)

    # Full DFT/IDFT via matrices
    X = dft(x)
    x_rec = idft(X).real

    # Real half-spectrum (manual) vs numpy.fft.rfft
    R = rfft_manual(x)
    R_np = np.fft.rfft(x)

    # Errors
    err_time = np.max(np.abs(x - x_rec))
    err_spec = np.max(np.abs(R - R_np))
    x_rec_r = irfft_manual(R, N)
    x_rec_r_np = np.fft.irfft(R_np, n=N)
    err_ir = np.max(np.abs(x - x_rec_r))
    err_ir_np = np.max(np.abs(x - x_rec_r_np))

    print(f"N={N}, fs={fs}")
    print(f"max |x - IDFT(DFT(x))| = {err_time:.3e}")
    print(f"max |rfft_manual(x) - np.fft.rfft(x)| = {err_spec:.3e}")
    print(f"max |x - irfft_manual(rfft_manual(x))| = {err_ir:.3e}")
    print(f"max |x - np.fft.irfft(rfft(x))| = {err_ir_np:.3e}")


if __name__ == "__main__":
    main()


