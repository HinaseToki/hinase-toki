"""The pieces of the profile mix (hinase_toki/song/mix_profile.py): the band as wide in each band as a profile has
it and in the middle at the bottom, a slow bus compressor, a little saturation, a short plate for the voice, the
band's tone toward a profile.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, firwin, sosfilt

from .._audio import SR
from .mix import eq
from .profile import CENTRES, Profile

SPLITS = (120.0, 500.0, 2000.0)  # the width's four bands
TAPS = 4095


def _split(x: np.ndarray, edges: tuple[float, ...]) -> list[np.ndarray]:
    """x in bands that sum back to x exactly, none of them late (odd linear-phase low-passes, centred)."""
    out, rest = [], np.asarray(x, float)
    for hz in edges:
        low = fftconvolve(rest, firwin(TAPS, hz, fs=SR), "same")
        out.append(low)
        rest = rest - low
    return [*out, rest]


def _db(p: float) -> float:
    return float(10 * np.log10(max(p, 1e-30)))


def width_by_band(
    L: np.ndarray, R: np.ndarray, want: Profile, mono_below: float = 120.0, most: float = 6.0
) -> tuple[np.ndarray, np.ndarray]:
    """The band with its sides, in each of four bands (split at 120, 500 and 2000 Hz), brought toward what the
    profile has there against the middle, by `most` dB at most; under `mono_below` Hz nothing stays on the sides.
    The middle is not touched. A band with nothing on its sides stays as it is: there is nothing to widen."""
    L, R = np.asarray(L, float), np.asarray(R, float)
    mid, side = (L + R) / 2, (L - R) / 2
    if not len(side) or float(np.abs(side).max()) < 1e-9:
        return L.astype(np.float32), R.astype(np.float32)
    s_bands, m_bands = _split(side, SPLITS), _split(mid, SPLITS)
    edges = (0.0, *SPLITS, float("inf"))
    out = np.zeros_like(side)
    for i, (sb, mb) in enumerate(zip(s_bands, m_bands)):
        lo, hi = edges[i], edges[i + 1]
        if hi <= mono_below + 1e-9:
            continue  # the bottom: in the middle
        ps, pm = float(np.mean(sb**2)), float(np.mean(mb**2))
        inside = [w for c, w in zip(CENTRES, want.side) if lo <= c < hi]
        if ps < 1e-14 or pm < 1e-14 or not inside:
            out += sb
            continue
        gain = float(np.clip(np.mean(inside) - (_db(ps) - _db(pm)), -most, most))
        out += sb * 10 ** (gain / 20)
    return (mid + out).astype(np.float32), (mid - out).astype(np.float32)


def _gain_follow(level_db: np.ndarray, threshold: float, ratio: float, attack: float, release: float, block: int):
    """The gain (dB, <= 0) per block of a feed-forward compressor: down quickly, back slowly."""
    want = -np.maximum(level_db - threshold, 0.0) * (1 - 1 / ratio)
    att, rel = np.exp(-block / (attack * SR)), np.exp(-block / (release * SR))
    out, g = np.empty_like(want), 0.0
    for i, w in enumerate(want):
        g = att * g + (1 - att) * w if w < g else rel * g + (1 - rel) * w
        out[i] = g
    return out


def compress(
    x: np.ndarray, threshold: float, ratio: float, attack: float = 0.03, release: float = 0.25, look: float = 0.005
) -> np.ndarray:
    """What stands over `threshold` (dBFS, of a 10 ms level; the louder channel) brought down by `ratio`; both
    channels by the same gain, no make-up; the gain moves `look` seconds ahead of the sound, so a short attack
    catches a hit's front. [n] or [n, 2]."""
    x = np.asarray(x, float)
    if not len(x):
        return x
    block = 64
    power = (x**2).max(axis=1) if x.ndim == 2 else x**2
    level = np.sqrt(uniform_filter1d(power, size=int(0.01 * SR), mode="nearest"))
    n = -(-len(x) // block)
    peak = np.pad(level, (0, n * block - len(level))).reshape(n, block).max(axis=1)
    g = _gain_follow(20 * np.log10(peak + 1e-9), threshold, ratio, attack, release, block)
    ahead = int(round(look * SR / block))
    if ahead:
        g = np.concatenate([g[ahead:], np.full(min(ahead, len(g)), g[-1])])[: len(g)]
    gain = 10 ** (np.repeat(g, block)[: len(x)] / 20)
    gain = uniform_filter1d(gain, size=block, mode="nearest")  # no steps between blocks
    return x * (gain[:, None] if x.ndim == 2 else gain)


def parallel(x: np.ndarray, threshold: float = -30.0, ratio: float = 8.0, mix: float = 0.35) -> np.ndarray:
    """The sound with a hard-compressed copy under it (a drum bus: the hits as they were, what lies between
    them fuller). The copy is made up to the level of the sound before it is added."""
    x = np.asarray(x, float)
    wet = compress(x, threshold, ratio, attack=0.005, release=0.12)
    rms = lambda v: float(np.sqrt(np.mean(v**2))) if len(v) else 0.0
    if rms(wet) < 1e-9:
        return x
    return x + mix * wet * (rms(x) / rms(wet))


def saturate(x: np.ndarray, drive_db: float = 3.0) -> np.ndarray:
    """A soft curve over the sound (tanh, driven `drive_db` over its own peak level), at the level it came in."""
    x = np.asarray(x, float)
    top = float(np.abs(x).max()) if len(x) else 0.0
    if top < 1e-9:
        return x
    k = 10 ** (drive_db / 20) / top
    y = np.tanh(k * x) / k
    return y * float(np.sqrt(np.mean(x**2)) / (np.sqrt(np.mean(y**2)) + 1e-12))


def plate_ir(sec: float = 1.0, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """A short bright room for the voice: 60 dB down after `sec` seconds, nothing under 250 Hz (no mud under the
    band), 10 ms before it starts; left and right differ."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(1.15 * sec * SR)) / SR
    out = []
    for _ in range(2):
        x = rng.standard_normal(len(t)) * np.exp(-t * 6.91 / sec)
        x = sosfilt(butter(4, 250, "high", fs=SR, output="sos"), x)
        x = sosfilt(butter(2, 9000, "low", fs=SR, output="sos"), x)
        x *= np.minimum(1.0, (len(t) - np.arange(len(t))) / (0.02 * SR))  # no step at the end
        out.append(np.concatenate([np.zeros(int(0.010 * SR)), x / np.sqrt(np.sum(x**2))]).astype(np.float32))
    return out[0], out[1]


def tone_toward(
    L: np.ndarray,
    R: np.ndarray,
    mix_mid: list[float],
    want: Profile,
    most: float = 4.0,
    no_lift: tuple[float, float] = (1000.0, 4000.0),
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """The band's tone moved so that the mix's balance (`mix_mid`: per octave, as a profile has it, measured with
    the voice in) comes toward the profile's: per octave by the difference, `most` dB at most, and between the
    `no_lift` octaves only ever down: that is where the words are. Returns the band and the gains (dB)."""
    gains = []
    for c, got, w in zip(CENTRES, mix_mid, want.mid):
        g = float(np.clip(w - got, -most, most))
        if no_lift[0] <= c <= no_lift[1]:
            g = min(g, 0.0)
        gains.append(round(g, 2))
    bands = [("peak", float(c), g, 1.4) for c, g in zip(CENTRES, gains) if abs(g) >= 0.25]
    if not bands:
        return L, R, gains
    return eq(np.asarray(L, float), bands), eq(np.asarray(R, float), bands), gains
