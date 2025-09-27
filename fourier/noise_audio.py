#!/usr/bin/env python3
"""Synthesize white, pink, brown, and blue noise and save as WAV.
No deps beyond the stdlib. Edit params below to experiment.
"""

from __future__ import annotations

import math
import random
import wave
from array import array


def main() -> None:
    fs = 44100
    duration_s = 10.0
    num = int(fs * duration_s)
    rng = random.Random(42)

    def white() -> list[float]:
        return [rng.gauss(0.0, 1.0) for _ in range(num)]

    def pink() -> list[float]:
        b0 = b1 = b2 = 0.0
        out: list[float] = []
        for _ in range(num):
            w = rng.gauss(0.0, 1.0)
            b0 = 0.99765 * b0 + 0.0990460 * w
            b1 = 0.96300 * b1 + 0.2965164 * w
            b2 = 0.57000 * b2 + 1.0526913 * w
            y = b0 + b1 + b2 + 0.1848 * w
            out.append(y)
        return out

    def brown() -> list[float]:
        # Leaky integrator of white noise (approx 1/f^2)
        y = 0.0
        out: list[float] = []
        a = 0.997  # leak factor
        g = 0.05   # drive gain
        for _ in range(num):
            w = rng.gauss(0.0, 1.0)
            y = a * y + g * w
            out.append(y)
        return out

    def blue() -> list[float]:
        # First difference of white noise (emphasizes HF ~ +6 dB/oct)
        prev = 0.0
        out: list[float] = []
        for _ in range(num):
            w = rng.gauss(0.0, 1.0)
            y = w - prev
            prev = w
            out.append(y)
        return out

    def black() -> list[float]:
        # Cascaded leaky integrators (~ 1/f^4). Very bass-heavy.
        y1 = 0.0
        y2 = 0.0
        out: list[float] = []
        a = 0.998  # leak factor per stage
        g = 0.03   # drive gain
        for _ in range(num):
            w = rng.gauss(0.0, 1.0)
            y1 = a * y1 + g * w
            y2 = a * y2 + g * y1
            out.append(y2)
        return out

    def alpha3() -> list[float]:
        # Approx ~ 1/f^3 via pinking filter (+1 slope) then leaky integrator (+2)
        b0 = b1 = b2 = 0.0
        y = 0.0
        out: list[float] = []
        a = 0.998
        g = 0.03
        for _ in range(num):
            w = rng.gauss(0.0, 1.0)
            # pinking (Paul Kellet approx)
            b0 = 0.99765 * b0 + 0.0990460 * w
            b1 = 0.96300 * b1 + 0.2965164 * w
            b2 = 0.57000 * b2 + 1.0526913 * w
            p = b0 + b1 + b2 + 0.1848 * w
            # integrate
            y = a * y + g * p
            out.append(y)
        return out

    def exp_rolloff() -> list[float]:
        # Approximate exponential spectral roll-off using a cascade of identical 1st-order low-pass filters.
        # Each stage contributes ~1/(1 + (f/fc)^2); cascading many stages gives an envelope ~exp(-const * f^2),
        # which is not exactly 1/e^f but gives a strong exponential-like high-frequency attenuation without NumPy.
        stages = 4
        # Time-domain one-pole low-pass: y[n] = (1 - a)*x[n] + a*y[n-1]; a close to 1 => lower cutoff
        a = 0.995
        ys = [0.0] * stages
        out: list[float] = []
        for _ in range(num):
            x = rng.gauss(0.0, 1.0)
            y = x
            for s in range(stages):
                ys[s] = a * ys[s] + (1.0 - a) * y
                y = ys[s]
            out.append(y)
        return out

    def explosion() -> list[float]:
        # Layered burst: fast HF burst + decaying low-pass noise + low thump
        out: list[float] = []
        y_lp = 0.0
        prev_white = 0.0
        # Envelopes
        tau_attack = 0.012
        tau_decay = 1.2
        hf_tau = 0.06
        f_thump = 60.0
        thump_tau = 0.18
        for n in range(num):
            t = n / fs
            # White and blue components
            w = rng.gauss(0.0, 1.0)
            blue_step = w - prev_white
            prev_white = w
            # Time-varying low-pass coefficient (starts bright, gets darker)
            u = n / max(1, num - 1)
            a_t = 0.98 + (0.9996 - 0.98) * (u ** 1.6)
            y_lp = a_t * y_lp + (1.0 - a_t) * w
            # Envelopes
            attack = 1.0 - math.exp(-t / tau_attack)
            decay = math.exp(-t / tau_decay)
            hf_env = math.exp(-t / hf_tau)
            thump_env = math.exp(-t / thump_tau)
            # Low bass thump
            thump = math.sin(2 * math.pi * f_thump * t) * thump_env
            # Mix
            y = 0.75 * y_lp * attack * decay + 0.45 * blue_step * hf_env + 0.35 * thump
            out.append(y)
        return out

    def normalize(x: list[float], peak: float = 0.95) -> list[float]:
        m = max(1e-12, max(abs(v) for v in x))
        s = peak / m
        return [v * s for v in x]

    def write_wav(path: str, x: list[float]) -> None:
        # 16-bit PCM
        pcm = array('h', (max(-32767, min(32767, int(v * 32767.0))) for v in x))
        with wave.open(path, 'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(fs)
            f.writeframes(pcm.tobytes())

    sounds = {
        'white': normalize(white()),
        'pink': normalize(pink()),
        'brown': normalize(brown()),
        'blue': normalize(blue()),
        'black': normalize(black()),
        'alpha3': normalize(alpha3()),
        'exp': normalize(exp_rolloff()),
        'explosion': normalize(explosion()),
    }

    base = "/Users/tomek/workspace/tmp"
    for name, sig in sounds.items():
        path = f"{base}/{name}_noise.wav"
        write_wav(path, sig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()


