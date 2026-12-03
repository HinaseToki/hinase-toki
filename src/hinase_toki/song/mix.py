"""The plain mix: the band rendered from the MIDI (backing_mix.backing), the voice through the same chain as
ever (de-ess, phrase levelling, gentle compression), one hall for both. Nothing moves with the words except
2 dB of ducking: earlier mixes that dug holes in the band wherever she sang made voice and band come apart.

The band can be shaped to a reference's tone (a FIR saved as .npy, and fixed EQ bands), gets a gentle fixed
dip where words are heard, a little width, and optional slow level changes by section (`quiet`: [time, dB]
points). `presence` lifts the voice around 3.5 kHz (dB) so its words cut through the band; `voice_eq` shapes the
voice's tone further ([kind, Hz, dB, q] bands: peak, lowshelf, highshelf). The result is
brought to a loudness with a true-peak ceiling (hinase_toki.song.master).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .._audio import SR, db, envelope
from . import backing_mix as bm
from . import master as ms

BAND_TONE = [
    ("lowshelf", 80, -1.2, 0.7),
    ("peak", 180, -2.6, 0.9),
    ("peak", 1300, 1.8, 0.7),
    ("highshelf", 6500, 1.5, 0.7),
]


def biquad(kind: str, f: float, gain_db: float, q: float, sr: int = SR) -> np.ndarray:
    """RBJ cookbook section (peak, lowshelf, highshelf) as a scipy sos row."""
    a, w = 10 ** (gain_db / 40), 2 * np.pi * f / sr
    c, s = np.cos(w), np.sin(w)
    al = s / (2 * q)
    if kind == "peak":
        b = [1 + al * a, -2 * c, 1 - al * a]
        d = [1 + al / a, -2 * c, 1 - al / a]
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * np.sqrt(a) * al
        sign = 1 if kind == "lowshelf" else -1
        b = [
            a * ((a + 1) - sign * (a - 1) * c + sq),
            sign * 2 * a * ((a - 1) - sign * (a + 1) * c),
            a * ((a + 1) - sign * (a - 1) * c - sq),
        ]
        d = [
            (a + 1) + sign * (a - 1) * c + sq,
            -sign * 2 * ((a - 1) + sign * (a + 1) * c),
            (a + 1) + sign * (a - 1) * c - sq,
        ]
    else:
        raise ValueError(kind)
    return np.array([[*(np.array(b) / d[0]), 1.0, d[1] / d[0], d[2] / d[0]]])


def eq(x: np.ndarray, bands: list) -> np.ndarray:
    if not bands:
        return x
    return sosfilt(np.concatenate([biquad(*b) for b in bands]), x)


def band(midi: Path, melody_track: int, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The band's two channels, kept in `cache` (.npy) next to the MIDI's size and time."""
    key = f"{Path(midi).resolve()}:{Path(midi).stat().st_size}:{Path(midi).stat().st_mtime_ns}:{melody_track}"
    if (
        cache
        and cache.exists()
        and cache.with_suffix(".key").exists()
        and cache.with_suffix(".key").read_text(encoding="utf-8") == key
    ):
        L, R = np.load(cache)
        return L, R
    L, R = bm.backing(str(midi), melody_track)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, np.array([L, R], np.float32))
        cache.with_suffix(".key").write_text(key, encoding="utf-8")
    return L, R


def voice_chain(v: np.ndarray) -> np.ndarray:
    v = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), v).astype(np.float32)
    v = bm.compress(bm.level(bm.de_ess(v))).astype(float)
    return v / max(1e-9, float(np.abs(v).max()))


def mix(vocal: np.ndarray, L: np.ndarray, R: np.ndarray, s: dict, band_fir: np.ndarray | None = None) -> np.ndarray:
    T = len(L)
    v = voice_chain(np.pad(vocal, (0, max(0, T - len(vocal))))[:T])
    if s.get("presence"):  # the voice's consonants and edge forward (dB around 3.5 kHz)
        v = eq(v, [("peak", 3500, float(s["presence"]), 0.8)])
    if s.get("voice_eq"):  # the voice's own tone: [kind, Hz, dB, q] bands
        v = eq(v, [(k, float(f), float(g), float(q)) for k, f, g, q in s["voice_eq"]])
    shape = (BAND_TONE if s.get("band_tone") else []) + [("peak", 2000, -float(s["dip"]), 0.6)]
    L, R = (eq(fftconvolve(x, band_fir, "same") if band_fir is not None else x, shape) for x in (L, R))
    hall = bm.reverb_ir()
    wet = [fftconvolve(v, h)[:T] * s["reverb"] for h in hall]
    bl, br = (x + 0.18 * fftconvolve(x, h)[:T] for x, h in zip((L, R), hall))
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-3] ** 2)) if (np.abs(x) > 1e-3).any() else 1.0  # noqa: E731
    k = rms(v) / rms((bl + br) / 2) * s["level"]
    t = np.arange(T) / SR
    pts = s.get("quiet") or []
    sections = 10 ** (np.interp(t, [p[0] for p in pts], [p[1] for p in pts]) / 20) if pts else 1.0
    d = bm.ducking(v.astype(np.float32), s["duck"]) * sections
    mid, side = (bl + br) / 2, (bl - br) / 2 * 10 ** (s["wide"] / 20)
    bl, br = mid + side, mid - side
    st = np.stack([v + wet[0] + k * bl * d, v + wet[1] + k * br * d], 1)
    return ms.master(st / max(1e-9, np.abs(st).max()) * 0.89, s["loudness"], s["ceiling"])


def mix_clear(
    vocal: np.ndarray, L: np.ndarray, R: np.ndarray, s: dict, band_fir: np.ndarray | None = None, step: float = 1.0
) -> tuple[np.ndarray, float, float]:
    """mix(), with the band brought down `step` dB at a time (to s['band_floor'] dB at most) until the voice's
    clarity in it (judge.clarity, STOI) reaches s['clarity']; None: as set. Returns the mix, the dB the band
    was lowered and the clarity."""
    from . import judge as jd

    clean = voice_chain(np.pad(vocal, (0, max(0, len(L) - len(vocal))))[: len(L)])
    st = mix(vocal, L, R, s, band_fir)
    c = jd.clarity(clean, st.mean(1), SR)
    target, low = s.get("clarity"), float(s.get("band_floor", -6.0))
    down = 0.0
    while target and c < target and down - step >= low - 1e-9:
        down -= step
        st = mix(vocal, L, R, {**s, "level": s["level"] * 10 ** (down / 20)}, band_fir)
        c = jd.clarity(clean, st.mean(1), SR)
    return st, down, c


# ---------------------------------------------------------------- polish and harmony (2026-12-02)
def tame(v: np.ndarray, lo: float, hi: float, over: float, most: float) -> tuple[np.ndarray, float]:
    """The lo-hi band turned down by how far (dB) it stands above `over` dB over its usual share of the voice, at
    most `most` dB, eased in over 5 ms and out over 60 ms (a dynamic EQ: normal consonants and the rest of the voice
    untouched). Returns the voice and the share of time touched."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import sosfiltfilt

    band = sosfiltfilt(butter(3, [lo, hi], "bandpass", fs=SR, output="sos"), v)
    whole = envelope(v)
    rel = 20 * np.log10(envelope(band) / whole + 1e-9)
    sung = 20 * np.log10(whole + 1e-9) > 20 * np.log10(whole.max()) - 45
    if not sung.any():
        return np.asarray(v, np.float32), 0.0
    cut = np.clip(rel - (np.median(rel[sung]) + over), 0, most) * sung
    held = uniform_filter1d(maximum_filter1d(cut, size=int(0.06 * SR)), size=int(0.005 * SR))
    return (v - band * (1 - 10 ** (-held / 20))).astype(np.float32), float((held > 0.5).mean())


def even_phrases(v: np.ndarray, gap: float = 0.25, most: float = 3.0) -> np.ndarray:
    """Each sung stretch (between silences of `gap` s) brought halfway to the median level, at most `most` dB."""
    from scipy.ndimage import uniform_filter1d

    e = envelope(v, 50)
    idx = np.flatnonzero(e > e.max() * 10 ** (-40 / 20))
    if not len(idx):
        return np.asarray(v, np.float32)
    cuts = np.flatnonzero(np.diff(idx) > gap * SR)
    spans = list(zip(np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]] + 1))
    lv = np.array([db(v[a:b]) for a, b in spans])
    g = np.ones(len(v))
    for (a, b), l in zip(spans, lv):
        g[a:b] = 10 ** (np.clip((np.median(lv) - l) / 2, -most, most) / 20)
    return (v * uniform_filter1d(g, size=int(0.03 * SR))).astype(np.float32)


def polish(v: np.ndarray) -> np.ndarray:
    """Only s/sh far sharper than the voice's usual ones, only a shrill edge far above its usual tone, phrase levels
    evened (s/sh peaks 5 dB down in a test song, clarity unchanged)."""
    v, _ = tame(v, 5000, 10000, over=15, most=5)
    v, _ = tame(v, 2500, 4500, over=10, most=3)
    return even_phrases(v)


def with_harmony(lead: np.ndarray, harm: np.ndarray, db: float = -8.0, delay: float = 0.012) -> np.ndarray:
    """The lead with the harmony under it: the harmony softened (6.5 kHz low-pass, its s/sh tamed), `db` under the
    lead where both sing, `delay` s behind (two voices, not one)."""
    harm = np.pad(np.asarray(harm, float), (0, max(0, len(lead) - len(harm))))[: len(lead)]
    harm = sosfilt(butter(2, 6500, "low", fs=SR, output="sos"), harm)
    harm, _ = tame(harm, 5000, 10000, over=12, most=6)
    both = (np.abs(harm) > 1e-3) & (np.abs(lead) > 1e-3)
    if both.any():
        harm = harm * 10 ** (db / 20) * np.sqrt(np.mean(lead[both] ** 2)) / np.sqrt(np.mean(harm[both] ** 2) + 1e-12)
    harm = np.r_[np.zeros(int(delay * SR), np.float32), harm][: len(lead)]
    return (lead + harm).astype(np.float32)
