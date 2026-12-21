"""The mix toward a profile (song.yaml `mix: {profile: band}`; hinase_toki/song/profile.py): the voice as in the
plain mix but in a short plate with an echo on the beat, the band as wide in each band as the profile has it and
in the middle at the bottom, its tone moved so the whole mix's balance comes toward the profile's (never lifted
where the words are), held together by a slow compressor and a little saturation, then the dense master.

With the band's stems (band.source stems) the drums get a hard-compressed copy under them and the bass sits in
the middle, before all of the above.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import fftconvolve

from .._audio import SR
from . import backing_mix as bm
from . import bus
from . import master as ms
from . import mix as mx
from . import profile as pf

Stems = dict[str, tuple[np.ndarray, np.ndarray]]


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, float)
    return np.pad(x, (0, max(0, n - len(x))))[:n]


def _rms(x: np.ndarray) -> float:
    loud = np.abs(x) > 1e-3
    return float(np.sqrt(np.mean(x[loud] ** 2))) if loud.any() else 1.0


def from_stems(stems: Stems, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The band from its stems: the drums with a hard-compressed copy under them, the bass in the middle."""
    L, R = np.zeros(n), np.zeros(n)
    for name, (left, right) in stems.items():
        left, right = _fit(left, n), _fit(right, n)
        if name == "drums":
            both = bus.parallel(np.stack([left, right], 1))
            left, right = both[:, 0], both[:, 1]
        elif name == "bass":
            left = right = (left + right) / 2
        L, R = L + left, R + right
    return L, R


def mix(
    vocal: np.ndarray,
    L: np.ndarray,
    R: np.ndarray,
    s: dict,
    sides: Sequence[mx.Side] | None = None,
    stems: Stems | None = None,
    beat: float | None = None,
    band_fir: np.ndarray | None = None,
) -> np.ndarray:
    """The lead (centre), the voices beside it and the band, mixed and mastered toward s['profile']. [n, 2]."""
    want = pf.load(s["profile"])
    T = len(L)
    v = mx.voice_chain(_fit(vocal, T), s.get("intent"))
    beside_it = [(mx.beside(v, p.audio, p.db, p.delay), p.pan) for p in sides or ()]
    v = mx.voice_tone(v, s)
    vl, vr = v, v
    for part, where in beside_it:
        part = mx.voice_tone(part, s)
        left, right = mx.pan(part, where)
        vl, vr, v = vl + left, vr + right, v + part
    wet = [fftconvolve(v, h)[:T] * float(s.get("plate") or 0.0) for h in bus.plate_ir()]
    if beat and s.get("echo") is not None:
        echo = bm.delay(v.astype(np.float32), beat / 2) * 10 ** (float(s["echo"]) / 20)
        wet = [w + echo for w in wet]
    if stems:
        L, R = from_stems(stems, T)
    L, R = np.asarray(L, float), np.asarray(R, float)
    if band_fir is not None:
        L, R = (fftconvolve(x, band_fir, "same") for x in (L, R))
    L, R = (mx.eq(x, [("peak", 2000, -float(s["dip"]), 0.6)]) for x in (L, R))
    k = _rms(v) / _rms((L + R) / 2) * s["level"]
    t = np.arange(T) / SR
    pts = s.get("quiet") or []
    sections = 10 ** (np.interp(t, [p[0] for p in pts], [p[1] for p in pts]) / 20) if pts else 1.0
    d = bm.ducking(v.astype(np.float32), s["duck"]) * sections
    bl, br = k * L * d, k * R * d
    voices = (vl + wet[0] + vr + wet[1]) / 2
    bl, br = bus.width_by_band(bl, br, want, middle=voices + (bl + br) / 2)  # as wide as the profile, voice counted
    whole = pf.measure(np.stack([vl + wet[0] + bl, vr + wet[1] + br], 1))  # the balance with the voice in
    bl, br, _ = bus.tone_toward(bl, br, whole.mid, want)
    band = np.stack([bl, br], 1)
    level = float(np.sqrt(np.mean(band**2)))
    if level > 1e-7:  # held together: what stands 2 dB over the band's own level comes down, slowly
        band = bus.saturate(bus.compress(band, 20 * np.log10(level) + 2.0, 2.0), 1.5)
    st = np.stack([vl + wet[0], vr + wet[1]], 1) + band
    st = st / max(1e-9, float(np.abs(st).max())) * 0.89
    return ms.master_dense(st, float(s.get("profile_loudness", -12.0)), s["ceiling"], lra_want=want.lra)
