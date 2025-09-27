#!/usr/bin/env python3
"""Ultra-minimal Fourier intuition demo (3Blue1Brown circle wrap).
Requires matplotlib. Single function, no CLI, ~60 lines.
"""

from __future__ import annotations

import cmath
import math
import matplotlib.pyplot as plt


def demo() -> None:
    # Parameters
    fs = 40.0            # samples per second
    duration = 10.0        # seconds
    f0, f1 = 5.3, 1.0    # two tones present in the signal
    num_freqs, f_max = 1200, 20

    # Time samples and signal: dual tone
    N = int(fs * duration)
    t = [n / fs for n in range(N)]
    x0 = [0.5 * math.sin(2 * math.pi * f0 * ti) for ti in t]
    x1 = [0.5 * math.sin(2 * math.pi * f1 * ti) for ti in t]
    x = [a + b for a, b in zip(x0, x1)]

    # Frequency swee
    freqs = [i * (f_max / (num_freqs - 1)) for i in range(num_freqs)]

    # Center-of-mass at each frequency: average of wrapped points x(t) * e^{-i 2π f t}
    def com_at(f: float) -> complex:
        return sum(xn * cmath.exp(-1j * 2 * math.pi * f * tn) for xn, tn in zip(x, t)) / N

    centers = [com_at(f) for f in freqs]
    mags = [abs(c) for c in centers]

    # Pick frequency closest to f0 to visualize the circle
    idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - f0))
    f_sel = freqs[idx]
    pts = [xn * cmath.exp(-1j * 2 * math.pi * f_sel * tn) for xn, tn in zip(x, t)]
    c = sum(pts) / N

    # Plot: time-domain (components + sum), wrapped points (with center), spectrum
    fig, (ax_t, ax_c, ax_s) = plt.subplots(1, 3, figsize=(12, 4))

    ax_t.plot(t, x, color="black", linewidth=1.0, label="x(t)=x0+x1")
    ax_t.plot(t, x0, color="red", alpha=0.8, label=f"{f0} Hz tone")
    ax_t.plot(t, x1, color="orange", alpha=0.8, label=f"{f1} Hz tone")
    ax_t.set_title("Time-domain signal and components")
    ax_t.set_xlabel("t [s]")
    ax_t.set_ylabel("amplitude")
    ax_t.legend(loc="upper right")

    ax_c.scatter([p.real for p in pts], [p.imag for p in pts], s=6, alpha=0.6)
    ax_c.scatter([c.real], [c.imag], color="red", s=40, label="center")
    ax_c.add_artist(plt.Circle((0, 0), 1.0, color="gray", fill=False, linestyle=":"))
    ax_c.axhline(0, color="black", linewidth=0.5)
    ax_c.axvline(0, color="black", linewidth=0.5)
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_title(f"Wrapped points at f={f_sel:.2f} Hz (|center|={abs(c):.3g})")
    ax_c.legend(loc="upper right")

    ax_s.plot(freqs, mags, color="tab:green")
    ax_s.axvline(f0, color="red", linestyle="--", linewidth=1.0)
    ax_s.axvline(f1, color="orange", linestyle=":", linewidth=1.0)
    ax_s.set_xlabel("frequency [Hz]")
    ax_s.set_ylabel("|center| (strength)")
    ax_s.set_title("Spectrum via center-of-mass magnitude")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    demo()


