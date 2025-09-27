#!/usr/bin/env python3
"""Manual DFT demo: direct implementation, comparison with numpy, basic interpretation."""

from __future__ import annotations

import cmath
import math


def dft(samples: list[complex]) -> list[complex]:
    N = len(samples)
    return [
        sum(samples[n] * cmath.exp(-1j * 2 * math.pi * k * n / N) for n in range(N))
        for k in range(N)
    ]


def idft(spectrum: list[complex]) -> list[complex]:
    N = len(spectrum)
    return [
        sum(spectrum[k] * cmath.exp(1j * 2 * math.pi * k * n / N) for k in range(N)) / N
        for n in range(N)
    ]


def demo() -> None:
    fs = 64.0
    duration = 1.0
    f0, f1 = 5.0, 12.0
    N = int(fs * duration)
    t = [n / fs for n in range(N)]
    signal = [        
        0.6 * math.sin(2 * math.pi * f0 * ti) + 0.3 * math.cos(2 * math.pi * f1 * ti)
        for ti in t
    ]

    spectrum = dft(signal)
    magnitudes = [abs(Xk) / N for Xk in spectrum]
    phases = [cmath.phase(Xk) for Xk in spectrum]

    print("Manual DFT (first half of bins):")
    for k in range(N // 2 + 1):
        freq = k * fs / N
        print(f"k={k:2d} f={freq:5.1f} Hz  |X[k]|={magnitudes[k]:6.3f}  phase={phases[k]:6.3f}")

    reconstructed = idft(spectrum)
    max_err = max(abs(reconstructed[n] - signal[n]) for n in range(N))
    print(f"\nMax reconstruction error: {max_err:.3e}")

    try:
        import numpy as np  # type: ignore

        fft_np = np.fft.fft(signal)
        max_diff = max(abs(fft_np[k] - spectrum[k]) for k in range(N))
        print(f"Max difference versus numpy.fft.fft: {max_diff:.3e}")
    except Exception:
        pass


if __name__ == "__main__":
    demo()



