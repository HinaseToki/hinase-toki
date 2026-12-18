"""A fixed eight seconds of voice and band, and a mix as a few numbers (tools/make_mix_golden.py, test_mix_golden.py).

The numbers, not a hash: float results differ a little by platform."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from hinase_toki._audio import SR
from hinase_toki.song import master as ms

CENTRES = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


def signal(seconds: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(voice, band left, band right): a sung-like tone with two rests; two different noises over a bass and a pulse."""
    rng = np.random.default_rng(7)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    saw = 2 * ((220 * t) % 1) - 1
    voice = 0.3 * saw * (0.7 + 0.3 * np.sin(2 * np.pi * 2 * t))
    for a in (2.0, 5.0):  # two rests of half a second
        voice[int(a * SR) : int((a + 0.5) * SR)] = 0

    def pink() -> np.ndarray:
        spec = np.fft.rfft(rng.standard_normal(n))
        spec /= np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / SR), 20))
        y = np.fft.irfft(spec, n)
        return y / np.abs(y).max()

    low = 0.3 * np.sin(2 * np.pi * 110 * t)
    click = np.zeros(n)
    for k in range(int(seconds * 4)):
        a = int(k * SR / 4)
        click[a : a + 400] += 0.5 * np.exp(-np.arange(400) / 60) * rng.standard_normal(400)
    left, right = (0.25 * pink() + low + click for _ in range(2))
    return voice.astype(np.float32), left.astype(np.float32), right.astype(np.float32)


def fingerprint(st: np.ndarray) -> dict:
    """Loudness, true peak, and per octave the level of the middle and of the sides (dB, two decimals)."""
    mid, side = (st[:, 0] + st[:, 1]) / 2, (st[:, 0] - st[:, 1]) / 2
    f, pm = welch(mid, SR, nperseg=8192)
    _, ps = welch(side, SR, nperseg=8192)
    df = f[1] - f[0]

    def bands(p: np.ndarray) -> list[float]:
        out = []
        for c in CENTRES:
            m = (f >= c / 2**0.5) & (f < c * 2**0.5)
            out.append(round(float(10 * np.log10(p[m].sum() * df + 1e-20)), 2))
        return out

    return {
        "lufs": round(ms.lufs(st), 2),
        "peak": round(float(20 * np.log10(ms.true_peak(st) + 1e-12)), 2),
        "mid": bands(pm),
        "side": bands(ps),
    }
