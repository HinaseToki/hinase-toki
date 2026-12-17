"""Loudness of a finished mix: integrated loudness (ITU-R BS.1770-4), a look-ahead limiter, and the two
together to reach a streaming level without passing the true-peak ceiling.

    python -m hinase_toki.song.master in.wav out.wav [--target -14] [--ceiling -1]
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import lfilter, resample_poly

from .._audio import SR


def _k_weight(x: np.ndarray) -> np.ndarray:
    """The two filters of BS.1770 (head shelf, then high-pass), from their analog prototypes."""
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    Vh = 10 ** (G / 20)
    Vb = Vh**0.4996667741545416
    k = np.tan(np.pi * f0 / SR)
    a0 = 1 + k / Q + k * k
    b = np.array([(Vh + Vb * k / Q + k * k), 2 * (k * k - Vh), (Vh - Vb * k / Q + k * k)]) / a0
    a = np.array([a0, 2 * (k * k - 1), 1 - k / Q + k * k]) / a0
    y = lfilter(b, a, x, axis=0)
    f0, Q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / SR)
    a0 = 1 + k / Q + k * k
    return lfilter([1, -2, 1], [1, 2 * (k * k - 1) / a0, (1 - k / Q + k * k) / a0], y, axis=0)


def lufs(x: np.ndarray) -> float:
    """Integrated loudness of [n, channels] (gated: silence does not count)."""
    x = np.atleast_2d(np.asarray(x, float).T).T
    y = _k_weight(x) ** 2
    n, hop = int(0.4 * SR), int(0.1 * SR)
    if len(y) < n:
        y = np.pad(y, ((0, n - len(y)), (0, 0)))
    c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y, axis=0)])
    starts = np.arange(0, len(y) - n + 1, hop)
    z = ((c[starts + n] - c[starts]) / n).sum(axis=1)
    db = lambda p: -0.691 + 10 * np.log10(np.maximum(p, 1e-20))  # noqa: E731
    z = z[db(z) > -70]
    if not len(z):
        return float("-inf")
    z = z[db(z) > db(z.mean()) - 10]
    return float(db(z.mean()))


def lra(x: np.ndarray) -> float:
    """Loudness range (EBU Tech 3342): the spread of three-second loudness, 10th to 95th percentile, silence and
    what lies 20 LU under the rest left out. 0 for what is too short or silent."""
    x = np.atleast_2d(np.asarray(x, float).T).T
    n, hop = int(3.0 * SR), int(1.0 * SR)
    if len(x) < n:
        return 0.0
    y = _k_weight(x) ** 2
    c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y, axis=0)])
    starts = np.arange(0, len(y) - n + 1, hop)
    z = ((c[starts + n] - c[starts]) / n).sum(axis=1)
    lv = -0.691 + 10 * np.log10(np.maximum(z, 1e-20))
    lv = lv[lv > -70]
    if not len(lv):
        return 0.0
    mean = -0.691 + 10 * np.log10(np.mean(10 ** ((lv + 0.691) / 10)))
    lv = lv[lv > mean - 20]
    if len(lv) < 2:
        return 0.0
    lo, hi = np.percentile(lv, [10, 95])
    return float(hi - lo)


def crest(x: np.ndarray, window: float = 10.0) -> float:
    """How far the peaks stand over the level (dB): the median over `window`-second stretches (a shorter sound: over
    all of it). 0 for silence."""
    x = np.atleast_2d(np.asarray(x, float).T).T
    n = int(window * SR)
    out = []
    for a in range(0, max(1, len(x) - n + 1), n):
        seg = x[a : a + n]
        if not len(seg):
            continue
        r, p = float(np.sqrt(np.mean(seg**2))), float(np.abs(seg).max())
        if r > 1e-6:
            out.append(20 * np.log10(p / r))
    return float(np.median(out)) if out else 0.0


def true_peak(x: np.ndarray) -> float:
    """Highest level between the samples too (four times oversampled)."""
    return float(np.abs(resample_poly(np.asarray(x, float), 4, 1, axis=0)).max()) if len(x) else 0.0


def limit(x: np.ndarray, ceiling: float, look: float = 0.005, release: float = 0.08) -> np.ndarray:
    """Nothing passes `ceiling` (linear): the gain starts down `look` seconds before a peak and comes back
    over `release`; both channels move together, so the image does not shift."""
    peak = np.abs(resample_poly(x, 4, 1, axis=0)).max(axis=1)[: len(x) * 4].reshape(-1, 4).max(axis=1)
    need = np.minimum(1, ceiling / np.maximum(peak, 1e-9))
    w = int(look * SR) | 1
    g = minimum_filter1d(need, 2 * w + 1)
    r = np.exp(-1 / (release * SR))
    red = -np.log(g)  # reduction: attack at once, release slowly
    out = np.empty_like(red)
    for a in range(0, len(red), 1 << 16):  # peak hold with exponential release, by blocks
        seg = red[a : a + (1 << 16)]
        t = np.arange(len(seg))
        prev = out[a - 1] if a else 0.0
        decay = np.maximum.accumulate(np.concatenate([[prev], seg + t * -np.log(r)]))[1:]
        out[a : a + len(seg)] = np.maximum(seg, decay - t * -np.log(r))
    g = uniform_filter1d(np.exp(-out), w)
    return x * g[:, None]


def master(x: np.ndarray, target: float = -14.0, ceiling: float = -1.0) -> np.ndarray:
    """[n, 2] at `target` LUFS with true peaks under `ceiling` dB (the limiter takes what sticks out)."""
    x = np.asarray(x, float)
    loud = lufs(x)
    if not np.isfinite(loud):
        return x
    top = 10 ** (ceiling / 20)
    y = limit(x, top)  # a mix already at the target still gets its ceiling
    for _ in range(3):  # limiting lowers the loudness a little
        loud = lufs(y)
        if abs(target - loud) < 0.1:
            break
        x = x * 10 ** ((target - loud) / 20)
        y = limit(x, top)
    return y


def read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != SR or w.getsampwidth() != 2:
            raise SystemExit(f"{path}: 16-bit {SR} Hz expected")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float).reshape(-1, w.getnchannels()) / 32768
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x


def write(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--target", type=float, default=-14.0, help="integrated loudness (LUFS)")
    ap.add_argument("--ceiling", type=float, default=-1.0, help="true peak (dB)")
    a = ap.parse_args()
    x = read(a.inp)
    y = master(x, a.target, a.ceiling)
    write(a.out, y)
    print(f"{a.out}: {lufs(x):.1f} -> {lufs(y):.1f} LUFS, true peak {20 * np.log10(true_peak(y)):.1f} dB")


if __name__ == "__main__":
    main()
