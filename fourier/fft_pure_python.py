#!/usr/bin/env python3
"""Minimal radix-2 FFT/IFTT in pure Python with a tiny demo.
Edit params in main(); prints reconstruction error.
"""

from __future__ import annotations

import cmath
import math
from typing import List


def fft(a: List[complex]) -> List[complex]:
    n = len(a)
    if n == 1:
        return [a[0]]
    even = fft(a[0::2])
    odd = fft(a[1::2])
    tw = [cmath.exp(-2j * math.pi * k / n) * odd[k] for k in range(n // 2)]
    return [even[k] + tw[k] for k in range(n // 2)] + [even[k] - tw[k] for k in range(n // 2)]


def ifft(A: List[complex]) -> List[complex]:
    n = len(A)
    conj = [z.conjugate() for z in A]
    inv = fft(conj)
    return [z.conjugate() / n for z in inv]


def next_pow2(m: int) -> int:
    p = 1
    while p < m:
        p <<= 1
    return p


def main() -> None:
    # Demo signal: real cosine + sine
    fs = 256.0
    duration = 1.0
    f0, f1 = 7.0, 20.0

    n0 = int(fs * duration)
    n = next_pow2(n0)
    t = [i / fs for i in range(n0)] + [0.0] * (n - n0)  # zero-pad to power-of-two
    x = [math.cos(2 * math.pi * f0 * ti) + 0.5 * math.sin(2 * math.pi * f1 * ti + 0.3) for ti in t[:n0]]
    x += [0.0] * (n - n0)

    X = fft([complex(v, 0.0) for v in x])
    xr = [z.real for z in ifft(X)]
    err = max(abs(x[i] - xr[i]) for i in range(n))

    print(f"n0={n0} padded-> n={n}")
    print(f"max |x - ifft(fft(x))| = {err:.3e}")
    # Show a few magnitudes to verify peaks near bins ~7 and ~20 Hz
    print("first 10 magnitudes:", [abs(X[k]) for k in range(10)])


if __name__ == "__main__":
    main()


