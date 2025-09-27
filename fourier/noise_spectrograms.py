#!/usr/bin/env python3
"""Minimal spectrograms of different noise types (white, pink, brown, blue).
Edit params below; saves /Users/tomek/workspace/tmp/noise_spectrograms.png
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt


def main() -> None:
    fs = 1000.0
    duration = 5.0
    N = int(fs * duration)

    rng = np.random.default_rng(42)

    def colored_noise(alpha: float) -> np.ndarray:
        # Power ~ 1/f^alpha ⇒ amplitude ~ 1/f^(alpha/2)
        freqs = np.fft.rfftfreq(N, d=1.0 / fs)
        mag = np.ones_like(freqs, dtype=np.float64)
        nz = freqs > 0
        mag[nz] = 1.0 / np.power(freqs[nz], alpha / 2.0)
        phase = rng.uniform(0.0, 2.0 * math.pi, size=freqs.shape)
        S = mag * np.exp(1j * phase)
        S[0] = 0.0  # no DC bias
        x = np.fft.irfft(S, n=N)
        x = x / (np.std(x) + 1e-12)
        return x.astype(np.float64)

    signals = [
        ("White (α=0)", colored_noise(0.0)),
        ("Pink (α=1)", colored_noise(1.0)),
        ("Brown (α=2)", colored_noise(2.0)),
            ("Blue (α=-1)", colored_noise(-1.0)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for ax, (title, x) in zip(axes.ravel(), signals):
        Pxx, freqs, bins, im = ax.specgram(
            x,
            NFFT=256,
            Fs=fs,
            noverlap=128,
            cmap="magma",
            scale="dB",
        )
        ax.set_title(title)
        ax.set_ylabel("Hz")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")

    fig.tight_layout()
    out_path = "/Users/tomek/workspace/tmp/noise_spectrograms.png"
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()


