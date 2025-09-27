#!/usr/bin/env python3
"""
Educational demo of the Fourier transform via the 3Blue1Brown circle-wrapping intuition.

Idea: For each frequency f, wrap the signal x(t) around the unit circle by multiplying
by e^{-i 2π f t}. The average (center of mass) of the resulting points in the complex
plane indicates how well the signal correlates with that rotating frequency. The
magnitude gives the strength; the angle gives the phase.

No hard dependencies. If matplotlib is available, plots are shown. Otherwise
text output is printed.
"""

from __future__ import annotations

import argparse
import cmath
import math
import random
import sys
from typing import Optional


def try_import_matplotlib():
    try:
        import matplotlib.pyplot as plt  # type: ignore
        return plt
    except Exception:
        return None


def generate_time_array(sample_rate_hz: float, duration_s: float) -> list[float]:
    num_samples = max(1, int(sample_rate_hz * duration_s))
    dt = 1.0 / sample_rate_hz
    return [n * dt for n in range(num_samples)]


def fractional_part(x: float) -> float:
    return x - math.floor(x)


def generate_signal(
    t: list[float],
    kind: str,
    f0_hz: float,
    f1_hz: float,
    duration_s: float,
    noise_level: float,
) -> list[float]:
    two_pi = 2.0 * math.pi
    x: list[float] = []

    if kind == "tone":
        for ti in t:
            x.append(math.sin(two_pi * f0_hz * ti))
    elif kind == "dual":
        for ti in t:
            s = 0.5 * math.sin(two_pi * f0_hz * ti) + 0.5 * math.sin(two_pi * f1_hz * ti)
            x.append(s)
    elif kind == "square":
        for ti in t:
            s = 1.0 if math.sin(two_pi * f0_hz * ti) >= 0.0 else -1.0
            x.append(s)
    elif kind == "saw":
        for ti in t:
            # Sawtooth in [-1, 1]
            frac = fractional_part(f0_hz * ti)
            x.append(2.0 * frac - 1.0)
    elif kind == "tri":
        for ti in t:
            frac = fractional_part(f0_hz * ti)
            # Triangle in [-1, 1]
            x.append(2.0 * abs(2.0 * frac - 1.0) - 1.0)
    elif kind == "chirp":
        # Linear chirp: f(t) = f0 + k t, with k = (f1 - f0)/duration
        k = (f1_hz - f0_hz) / max(duration_s, 1e-12)
        for ti in t:
            phase = 2.0 * math.pi * (f0_hz * ti + 0.5 * k * ti * ti)
            x.append(math.sin(phase))
    elif kind == "noise":
        rng = random.Random(42)
        for _ in t:
            x.append(rng.uniform(-1.0, 1.0))
    else:
        raise ValueError(f"Unknown signal kind: {kind}")

    if noise_level > 0.0:
        rng = random.Random(123)
        x = [xi + noise_level * rng.gauss(0.0, 1.0) for xi in x]

    # Simple amplitude clamp for extreme noise
    x = [max(-3.0, min(3.0, xi)) for xi in x]
    return x


def wrap_points(signal: list[float], t: list[float], freq_hz: float) -> list[complex]:
    two_pi = 2.0 * math.pi
    return [
        signal[i] * cmath.exp(-1j * two_pi * freq_hz * t[i])
        for i in range(len(t))
    ]


def center_of_mass(points: list[complex]) -> complex:
    if not points:
        return 0.0 + 0.0j
    total = 0.0 + 0.0j
    for p in points:
        total += p
    return total / len(points)


def sweep_frequencies(
    signal: list[float], t: list[float], freq_list_hz: list[float]
) -> list[complex]:
    centers: list[complex] = []
    for f in freq_list_hz:
        pts = wrap_points(signal, t, f)
        centers.append(center_of_mass(pts))
    return centers


def linspace(start: float, stop: float, num: int) -> list[float]:
    if num <= 1:
        return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


def top_k_peaks(freqs: list[float], mags: list[float], k: int = 5) -> list[tuple[float, float]]:
    pairs = list(zip(freqs, mags))
    pairs.sort(key=lambda p: p[1], reverse=True)
    return pairs[:k]


def plot_results(
    plt,
    t: list[float],
    x: list[float],
    freqs: list[float],
    centers: list[complex],
    select_f: float,
) -> None:
    import numpy as np  # type: ignore

    mags = [abs(c) for c in centers]

    # Find index closest to selected frequency
    select_idx = int(np.argmin(np.abs(np.array(freqs) - select_f)))
    pts = wrap_points(x, t, freqs[select_idx])
    com = center_of_mass(pts)

    fig, axes = plt.subplots(3, 1, figsize=(8, 10))

    # Time-domain signal
    axes[0].plot(t, x, color="tab:blue")
    axes[0].set_title("Time-domain signal x(t)")
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("amplitude")

    # Complex plane wrapping at selected frequency
    axes[1].scatter([p.real for p in pts], [p.imag for p in pts], s=6, alpha=0.6)
    axes[1].scatter([com.real], [com.imag], color="red", s=40, label="center")
    circle = plt.Circle((0.0, 0.0), 1.0, color="gray", fill=False, linestyle=":")
    axes[1].add_artist(circle)
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].axvline(0, color="black", linewidth=0.5)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_title(f"Wrapped points at f = {freqs[select_idx]:.3g} Hz; center magnitude = {abs(com):.3g}")
    axes[1].legend(loc="upper right")

    # Spectrum (magnitude of centers)
    axes[2].plot(freqs, mags, color="tab:green")
    axes[2].axvline(freqs[select_idx], color="red", linestyle="--", linewidth=1.0)
    axes[2].set_title("Frequency response via center-of-mass magnitude")
    axes[2].set_xlabel("frequency [Hz]")
    axes[2].set_ylabel("magnitude (arbitrary units)")

    fig.tight_layout()
    plt.show()


def print_text_results(
    t: list[float],
    x: list[float],
    freqs: list[float],
    centers: list[complex],
    select_f: float,
    top_k: int = 8,
) -> None:
    mags = [abs(c) for c in centers]
    peaks = top_k_peaks(freqs, mags, top_k)

    print("Top frequency magnitudes (frequency Hz -> magnitude):")
    for f, m in peaks:
        print(f"  {f:10.4f} -> {m:.6f}")

    # Find closest frequency to display circle stats
    closest_f = min(freqs, key=lambda f: abs(f - select_f))
    pts = wrap_points(x, t, closest_f)
    com = center_of_mass(pts)
    print()
    print(f"Selected frequency: {select_f:.6f} Hz (closest grid {closest_f:.6f} Hz)")
    print(f"Center-of-mass magnitude: {abs(com):.6f}")
    print(f"Center-of-mass phase (radians): {cmath.phase(com):.6f}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fourier circle-wrapping intuition demo. If matplotlib is installed, plots are shown.\n"
            "Otherwise, prints top frequencies and the center-of-mass at a selected frequency."
        )
    )

    parser.add_argument("--signal", choices=["tone", "dual", "square", "saw", "tri", "chirp", "noise"], default="tone")
    parser.add_argument("--fs", type=float, default=500.0, help="sample rate in Hz")
    parser.add_argument("--duration", type=float, default=2.0, help="duration in seconds")
    parser.add_argument("--f0", type=float, default=5.0, help="primary frequency in Hz")
    parser.add_argument("--f1", type=float, default=12.0, help="secondary/ending frequency in Hz")
    parser.add_argument("--noise", type=float, default=0.0, help="additive Gaussian noise stddev")
    parser.add_argument("--num-freqs", type=int, default=200, help="number of frequency samples for the sweep")
    parser.add_argument("--max-freq", type=float, default=None, help="maximum frequency to sweep (default fs/2)")
    parser.add_argument("--select-f", type=float, default=None, help="frequency to visualize circle (default f0)")
    parser.add_argument("--no-plot", action="store_true", help="force text output even if matplotlib is available")

    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    t = generate_time_array(args.fs, args.duration)
    x = generate_signal(t, args.signal, args.f0, args.f1, args.duration, args.noise)

    max_freq = args.max_freq if args.max_freq is not None else 0.5 * args.fs
    freqs = linspace(0.0, max_freq, max(2, args.num_freqs))
    centers = sweep_frequencies(x, t, freqs)

    select_f = args.select_f if args.select_f is not None else args.f0

    plt = try_import_matplotlib()
    if plt is None or args.no_plot:
        print_text_results(t, x, freqs, centers, select_f)
        return 0

    # Matplotlib found: try to plot. If numpy not installed, fall back to text.
    try:
        plot_results(plt, t, x, freqs, centers, select_f)
    except Exception as e:
        print("Plotting failed (missing numpy/matplotlib backend?). Falling back to text.\n", file=sys.stderr)
        print(f"Reason: {e}", file=sys.stderr)
        print_text_results(t, x, freqs, centers, select_f)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


