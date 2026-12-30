"""The plain mix: the band rendered from the MIDI (backing_mix.backing), the voice through the same chain as
ever (de-ess, phrase levelling, gentle compression), one hall for both. Nothing moves with the words except
2 dB of ducking: earlier mixes that dug holes in the band wherever she sang made voice and band come apart.

The band can be shaped to a reference's tone (a FIR saved as .npy, and fixed EQ bands), gets a gentle fixed
dip where words are heard, a little width, and optional slow level changes by section (`quiet`: [time, dB]
points). `presence` lifts the voice around 3.5 kHz (dB) so its words cut through the band; `voice_eq` shapes the
voice's tone further ([kind, Hz, dB, q] bands: peak, lowshelf, highshelf). The result is
brought to a loudness with a true-peak ceiling (hinase_toki.song.master).

`reverb` is the hall on the voice, `band_reverb` the hall on the band (0.18 when not given, as it always was).
`reverb_duck` (dB, 6 when not given; 0: off) turns the voice's hall down while she sings and lets it back in the
pauses: the hall otherwise fills the closures of k and t (28 dB under the vowel as sung, 16 dB with the hall at
0.15, 19 dB with it ducked; hinase_toki.song.diction).

The voice's levelling and compression (2:1) work around what the singing means, not toward one level: `intent`
(dB per sample, `mix.intent(score, samples)` from the score as it was performed) in the settings, or, without it,
the voice's own slow level (`backing_mix.ride`).  A soft verse stays under its chorus; what is evened is what was
not meant.
Named mixes (`PRESETS`: sweet, dry, bright, loud; song.yaml `mix: {preset: dry}`) are sets of these settings:
`mix(vocal, L, R, preset("dry"))`.

The lead is always in the centre. Other voices (`sides`: a harmony, a double) may sit beside it: each a
:class:`Side` with its place (-1 left .. 1 right), its level under the lead and how far behind it comes in. They
get the voice's tone and hall, not its compression: their level is set against the lead where both sing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .._audio import SR, db, envelope
from . import backing_mix as bm
from . import master as ms
from . import spec as _sp

PRESETS = _sp.MIX_PRESETS


def preset(name: str, **own: object) -> dict:
    """Every mix setting for a named mix (see spec.MIX_PRESETS), with `own` on top: what `mix` takes as `s`."""
    return {**_sp.MIX, **_sp.mix_preset(name), "preset": name, **own}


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


@dataclass
class Side:
    """A voice beside the lead in the mix: its audio (sung on the lead's clock), where it sits (-1 left .. 1 right,
    0 the centre), how many dB under the lead it is where both sing, and how far behind it comes in (s)."""

    audio: np.ndarray
    pan: float = 0.0
    db: float = -8.0
    delay: float = 0.012


def pan(x: np.ndarray, where: float) -> tuple[np.ndarray, np.ndarray]:
    """(left, right) of a voice at `where` (-1 left .. 1 right), equal power: the centre keeps its level on both
    sides, a quarter to the right is 3.5 dB louder there than on the left."""
    a = (float(np.clip(where, -1.0, 1.0)) + 1) * np.pi / 4
    return x * np.cos(a) * np.sqrt(2), x * np.sin(a) * np.sqrt(2)


def stage(x: np.ndarray, where: float, far: float = 0.0) -> np.ndarray:
    """A mono part as (samples, 2) on a stage around the listener, for headphones: a direction and a distance
    instead of a level between two speakers.  where: -1 .. 1 is 80 degrees left .. right.  The ear turned away
    hears the sound up to 0.66 ms later and duller (the head's shadow: up to 9 dB off above 1.5 kHz, 1.5 dB
    below); two early reflections (the wall across at 14 ms, the wall behind at 23 ms) say how far away it is:
    far 0 is at arm's length, 1 at the back wall.  On speakers it still reads as a wide stage; summed to mono the
    delays colour the sides a little (about 1 dB in a full mix)."""
    from scipy.signal import butter, sosfilt

    x = np.asarray(x, float)
    s = float(np.sin(np.deg2rad(80 * max(-1.0, min(1.0, where)))))
    lp = lambda y, hz: sosfilt(butter(2, hz, "lowpass", fs=SR, output="sos"), y)  # noqa: E731
    hp = lambda y, hz: sosfilt(butter(2, hz, "highpass", fs=SR, output="sos"), y)  # noqa: E731
    shadow = lp(x, 1500) * 10 ** (-1.5 * abs(s) / 20) + hp(x, 1500) * 10 ** (-9 * abs(s) / 20)
    late = int(round(0.00066 * abs(s) * SR))
    shadow = np.concatenate([np.zeros(late), shadow])[: len(x)]
    near = x * (1 + 0.25 * abs(s))
    if abs(s) < 1e-6:
        shadow = near  # straight ahead: both ears hear the same
    left, right = (near, shadow) if s <= 0 else (shadow, near)
    out = np.stack([left, right], axis=1) * (1 - 0.35 * far)
    echo = lp(hp(x, 300), 3500)
    for delay, level, side in ((0.014, -13.0, -np.sign(s)), (0.023, -16.0, 0.0)):
        d = int(delay * SR * (1 + 0.6 * far))
        e = np.concatenate([np.zeros(d), echo])[: len(x)] * 10 ** ((level + 7 * far) / 20)
        out[:, 0] += e * (0.5 - 0.4 * side)
        out[:, 1] += e * (0.5 + 0.4 * side)
    return out


def beside(front: np.ndarray, part: np.ndarray, db: float = -8.0, delay: float = 0.012) -> np.ndarray:
    """A voice to put beside the lead (`front`, after its chain), kept apart from it: no rumble, softened (6.5 kHz
    low-pass, its s/sh tamed) as with_harmony softens it, `db` under the lead where both sing, `delay` s behind."""
    T = len(front)
    part = np.pad(np.asarray(part, float), (0, max(0, T - len(part))))[:T]
    part = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), part)
    part = sosfilt(butter(2, 6500, "low", fs=SR, output="sos"), part)
    part, _ = tame(part, 5000, 10000, over=12, most=6)
    both = (np.abs(part) > 1e-3) & (np.abs(front) > 1e-3)
    if both.any():
        part = part * 10 ** (db / 20) * np.sqrt(np.mean(front[both] ** 2)) / np.sqrt(np.mean(part[both] ** 2) + 1e-12)
    out: np.ndarray = np.r_[np.zeros(int(delay * SR)), part][:T]
    return out


def intent(score, samples: int, offset: float = 0.0) -> np.ndarray:
    """dB per sample: how loud the score means each moment to be, around its usual level: each note's `dyn` with
    the dynamics curve at its middle (hinase_toki.song.diction.asked_levels), held to the next note and eased over
    0.1 s, within +-15.  For a score as it was performed (`song.plan.performance.score`, what `audit.refine`
    returns): given to `polish`, `voice_chain` and `mix` (`s["intent"]`), their levelling and compression even
    out only what was not meant.  offset: where the score's 0 is in the audio (s)."""
    from scipy.ndimage import uniform_filter1d

    from . import diction

    asked = diction.asked_levels(score)
    out = np.zeros(samples)
    if not asked or not any(asked.values()):
        return out
    rows, beat = [], 0.0
    for i, n in enumerate(score):
        if i in asked:
            rows.append((score.time_at(beat) + offset, asked[i]))
        beat += n.beats
    level = np.array([v for _, v in rows])
    level = np.clip(level - np.median(level), -15.0, 15.0)
    at = np.clip(np.searchsorted([t for t, _ in rows], np.arange(samples) / SR, side="right") - 1, 0, len(rows) - 1)
    return uniform_filter1d(level[at], size=int(0.1 * SR), mode="nearest")


def voice_chain(v: np.ndarray, intent: np.ndarray | None = None) -> np.ndarray:
    """The lead's chain: no rumble, de-essed, levelled and compressed 2:1 around what the singing means (intent:
    dB per sample, see `intent`; None: the voice's own slow level, `backing_mix.ride`), at full scale."""
    v = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), v).astype(np.float32)
    v = bm.riding(v, lambda x: bm.compress(bm.level(bm.de_ess(x)), ratio=bm.VOICE_RATIO), intent)
    return v / max(1e-9, float(np.abs(v).max()))


def voice_tone(x: np.ndarray, s: dict) -> np.ndarray:
    """The voice's tone in the mix (s: the mix settings)."""
    if s.get("presence"):  # the voice's consonants and edge forward (dB around 3.5 kHz)
        x = eq(x, [("peak", 3500, float(s["presence"]), 0.8)])
    if s.get("voice_eq"):  # the voice's own tone: [kind, Hz, dB, q] bands
        x = eq(x, [(k, float(f), float(g), float(q)) for k, f, g, q in s["voice_eq"]])
    return x


def mix(
    vocal: np.ndarray,
    L: np.ndarray,
    R: np.ndarray,
    s: dict,
    band_fir: np.ndarray | None = None,
    sides: Sequence[Side] | None = None,
) -> np.ndarray:
    """The lead (centre), the voices beside it (`sides`) and the band, mixed and mastered. Without sides the lead
    alone is the voice, as ever."""
    if s.get("profile"):  # toward a profile (hinase_toki/song/mix_profile.py); "_stems", "_beat": set by the run
        from . import mix_profile

        return mix_profile.mix(vocal, L, R, s, sides, s.get("_stems"), s.get("_beat"), band_fir)
    T = len(L)
    v = voice_chain(np.pad(vocal, (0, max(0, T - len(vocal))))[:T], s.get("intent"))
    beside_it = [(beside(v, p.audio, p.db, p.delay), p.pan) for p in sides or ()]  # against the lead before its tone
    v = voice_tone(v, s)
    vl, vr = v, v  # the lead: the centre, untouched
    for part, where in beside_it:
        part = voice_tone(part, s)
        left, right = pan(part, where)
        vl, vr, v = vl + left, vr + right, v + part  # v: every voice together (the hall, the level, the ducking)
    shape = (BAND_TONE if s.get("band_tone") else []) + [("peak", 2000, -float(s["dip"]), 0.6)]
    L, R = (eq(fftconvolve(x, band_fir, "same") if band_fir is not None else x, shape) for x in (L, R))
    hall = bm.reverb_ir()
    band_hall = float(s.get("band_reverb", 0.18))  # the hall the band shares with the voice
    wet = [fftconvolve(v, h)[:T] * s["reverb"] if s["reverb"] else np.zeros(T) for h in hall]
    if s["reverb"] and s.get("reverb_duck", 6.0):  # the hall steps back under the words and returns in the pauses
        under = bm.ducking(v.astype(np.float32), float(s.get("reverb_duck", 6.0)))
        wet = [w * under for w in wet]
    bl, br = (x + band_hall * fftconvolve(x, h)[:T] if band_hall else x for x, h in zip((L, R), hall))
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-3] ** 2)) if (np.abs(x) > 1e-3).any() else 1.0  # noqa: E731
    k = rms(v) / rms((bl + br) / 2) * s["level"]
    t = np.arange(T) / SR
    pts = s.get("quiet") or []
    sections = 10 ** (np.interp(t, [p[0] for p in pts], [p[1] for p in pts]) / 20) if pts else 1.0
    d = bm.ducking(v.astype(np.float32), s["duck"]) * sections
    mid, side = (bl + br) / 2, (bl - br) / 2 * 10 ** (s["wide"] / 20)
    bl, br = mid + side, mid - side
    st = np.stack([vl + wet[0] + k * bl * d, vr + wet[1] + k * br * d], 1)
    return ms.master(st / max(1e-9, np.abs(st).max()) * 0.89, s["loudness"], s["ceiling"])


def mix_clear(
    vocal: np.ndarray,
    L: np.ndarray,
    R: np.ndarray,
    s: dict,
    band_fir: np.ndarray | None = None,
    step: float = 1.0,
    sides: Sequence[Side] | None = None,
) -> tuple[np.ndarray, float, float | None]:
    """mix(), with the band brought down `step` dB at a time (to s['band_floor'] dB at most) until the voice's
    clarity in it (judge.clarity, STOI) reaches s['clarity']; None: as set. Returns the mix, the dB the band
    was lowered and the clarity (None: too little is sung to measure it, and the band stays as set)."""
    from . import judge as jd

    clean = voice_chain(np.pad(vocal, (0, max(0, len(L) - len(vocal))))[: len(L)], s.get("intent"))
    st = mix(vocal, L, R, s, band_fir, sides)
    c = jd.clarity(clean, st.mean(1), SR)
    target, low = s.get("clarity"), float(s.get("band_floor", -6.0))
    if not (np.abs(L) > 1e-6).any() and not (np.abs(R) > 1e-6).any():
        target = None  # no band (band.source none): there is nothing to bring down
    down = 0.0
    while target and c is not None and c < target and down - step >= low - 1e-9:
        down -= step
        st = mix(vocal, L, R, {**s, "level": s["level"] * 10 ** (down / 20)}, band_fir, sides)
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


def polish(v: np.ndarray, even: bool = True, intent: np.ndarray | None = None) -> np.ndarray:
    """Only s/sh far sharper than the voice's usual ones, only a shrill edge far above its usual tone, phrase levels
    evened (s/sh peaks 5 dB down in a test song, clarity unchanged). even=False: the levels left to the voice's
    chain (the profile mix: levelled twice, not three times). The levels are evened around what the singing means
    (intent: dB per sample, see `intent`; None: the voice's own slow level): a soft verse stays under its chorus."""
    v, _ = tame(v, 5000, 10000, over=15, most=5)
    v, _ = tame(v, 2500, 4500, over=10, most=3)
    return bm.riding(v, even_phrases, intent).astype(np.float32) if even else v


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
