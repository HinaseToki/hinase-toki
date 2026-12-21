"""How close a take is to a person's singing, and how rough it is, in numbers (numpy + scipy; nothing here hears).

    from hinase_toki.song import human
    human.roughness(audio, a, e)                 # jitter %, shimmer %, HNR dB, modulation, sub-harmonics of a stretch
    human.manner(audio, score)                   # entries, vibrato, dynamics and note-start timing of a take
    human.timing(written, performed)             # how far the performed score's notes start from the written one's
    human.distance(human.manner(audio, score))   # each trait's distance from the ranges below (0: inside)

Ranges a person's singing falls in (`HUMAN`; from the literature, for pop and lyric singing; a take outside them
is not wrong, a take inside them is not thereby good):
  timing_ms     note starts spread 10-50 ms around the grid (sung onsets lie tens of ms off the beat and are not
                all alike: Sundberg, The Science of the Singing Voice, 1987, ch. 8; Rasch 1979 for ensemble onsets)
  vibrato_hz    4.5-7.0 Hz (mean 6.0 in ten lyric singers, Prame 1994, JASA 96; slower in pop)
  vibrato_cents +-20..120 cents (mean +-71 in lyric singing, Prame 1997, JASA 102; pop is shallower)
  vibrato_delay vibrato starts 0.15-0.6 s into a held note (a late onset marks popular singing)
  scoop         entries from 0.2 to 2.5 semitones below on a part of the notes, never all of them
  range_db      note levels spread 6-20 dB (10th to 90th percentile) over a song

Roughness (`ROUGH`; what a clean and a rough voice measure):
  jitter   under 1.04 % clean, shimmer under 3.81 % clean (MDVP thresholds; Teixeira, Oliveira & Lopes 2013,
           Procedia Technology 9); rough voices measure several times that
  hnr      about 20 dB for a healthy sustained vowel (Boersma 1993, IFA Proceedings 17); under about 7 dB a voice
           is heard as hoarse (Yumoto, Gould & Baer 1982, JASA 71)
  modulation  the level's movement at 30-80 Hz against its mean (roughness is felt most near 70 Hz: Fastl &
           Zwicker, Psychoacoustics, ch. 11): growl
  sub      energy halfway between the harmonics against the harmonics (dB): the f0/2 of growl and fry
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._audio import SR
from ..score import Score
from . import judge as jd

HUMAN = {
    "timing_ms": (10.0, 50.0),
    "vibrato_hz": (4.5, 7.0),
    "vibrato_cents": (20.0, 120.0),
    "vibrato_delay": (0.15, 0.6),
    "scoop_share": (0.05, 0.6),
    "range_db": (6.0, 20.0),
}
ROUGH = {"jitter_clean": 1.04, "shimmer_clean": 3.81, "hnr_clean": 20.0, "hnr_hoarse": 7.0}


def _band(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    """x with only lo..hi Hz left (a brick wall in the spectrum: for a stretch, not a stream)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def cycles(x: np.ndarray, sr: int, f0: float) -> tuple[np.ndarray, np.ndarray]:
    """(period s, peak-to-peak level) of each cycle of a voiced stretch whose pitch is near f0: the cycles are cut at
    the rising zero crossings of its fundamental (0.6-1.6 f0)."""
    x = np.asarray(x, float)
    low = _band(x, sr, 0.6 * f0, 1.6 * f0)
    up = np.flatnonzero((low[:-1] < 0) & (low[1:] >= 0))
    if len(up) < 4:
        return np.zeros(0), np.zeros(0)
    at = up + low[up] / (low[up] - low[up + 1])  # where the line between the two samples crosses 0
    periods = np.diff(at) / sr
    body = _band(x, sr, 0.6 * f0, 5000.0)
    level = np.array([np.ptp(body[int(a) : int(b) + 1]) for a, b in zip(at, at[1:])])
    ok = (periods > 0.6 / f0) & (periods < 1.6 / f0)  # a crossing lost or doubled is not a cycle
    return periods[ok], level[ok]


def hnr(x: np.ndarray, sr: int, f0: float) -> float:
    """Harmonics-to-noise ratio (dB) of a voiced stretch: from the autocorrelation at one period, the window's own
    taken out (Boersma 1993), the median over windows of about six periods."""
    x = np.asarray(x, float)
    period = sr / f0
    win = int(6 * period)
    if len(x) < win + 2 or win < 16:
        return float("nan")
    w = np.hanning(win)
    ww = np.correlate(w, w, "full")[win - 1 :]
    out = []
    for a in range(0, len(x) - win, max(1, win // 2)):
        seg = x[a : a + win]
        seg = (seg - seg.mean()) * w
        r = np.correlate(seg, seg, "full")[win - 1 :]
        if r[0] <= 1e-12:
            continue
        r = r[: win // 2] / r[0] / (ww[: win // 2] / ww[0])  # the half where the window still overlaps itself
        lo, hi = int(0.85 * period), min(int(1.15 * period) + 2, win // 2)
        peak = float(np.clip(r[lo:hi].max(), 1e-6, 1 - 1e-6))
        out.append(10 * np.log10(peak / (1 - peak)))
    return float(np.median(out)) if out else float("nan")


def roughness(audio: np.ndarray, start: float, end: float, sr: int = SR, f0: float | None = None) -> dict[str, float]:
    """A voiced stretch (start..end s) measured: jitter (%, local: the mean change of the period from one cycle to
    the next against the mean period), shimmer (%, the same of the cycles' level), hnr (dB), modulation (the
    level's movement at 30-80 Hz against its mean, 0..1) and sub (dB: the energy halfway between the harmonics
    against the harmonics). f0: its pitch in Hz (default: found)."""
    x = np.asarray(audio, float)[int(start * sr) : int(end * sr)]
    if f0 is None:
        got = jd.yin(x, sr)[0]
        f0 = float(np.nanmedian(got)) if np.isfinite(got).any() else float("nan")
    if not np.isfinite(f0) or len(x) < int(8 * sr / f0):
        return {k: float("nan") for k in ("f0", "jitter", "shimmer", "hnr", "modulation", "sub")}
    periods, level = cycles(x, sr, f0)
    jitter = 100 * float(np.abs(np.diff(periods)).mean() / periods.mean()) if len(periods) > 3 else float("nan")
    shimmer = 100 * float(np.abs(np.diff(level)).mean() / level.mean()) if len(level) > 3 else float("nan")
    env = np.abs(x)
    k = max(1, int(sr / 400))
    env = np.convolve(env, np.ones(k) / k, "same")
    spec = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env))))
    f = np.fft.rfftfreq(len(env), 1 / sr)
    band = (f >= 30) & (f <= min(80.0, 0.45 * f0))
    modulation = float(2 * np.sqrt((spec[band] ** 2).sum()) / (np.hanning(len(env)).sum() * env.mean() + 1e-12))
    full = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    ff = np.fft.rfftfreq(len(x), 1 / sr)
    k_max = int(min(4000.0, sr / 2 - f0) / f0)
    on = sum(full[np.abs(ff - k * f0) < 0.08 * f0].sum() for k in range(1, k_max + 1))
    half = sum(full[np.abs(ff - (k + 0.5) * f0) < 0.08 * f0].sum() for k in range(0, k_max))
    return {
        "f0": round(float(f0), 1),
        "jitter": round(jitter, 2),
        "shimmer": round(shimmer, 2),
        "hnr": round(hnr(x, sr, f0), 1),
        "modulation": round(modulation, 3),
        "sub": round(float(10 * np.log10((half + 1e-20) / (on + 1e-20))), 1),
    }


def notes(score: Score) -> list[tuple[int, float, float, int]]:
    """(place in the score, start s, end s, midi) of every sung note."""
    out, beat = [], 0.0
    for i, n in enumerate(score):
        if n.midi is not None and n.lyric not in ("", "AP"):
            out.append((i, score.time_at(beat), score.time_at(beat + n.beats), int(n.midi)))
        beat += n.beats
    return out


def timing(written: Score, performed: Score) -> dict[str, Any]:
    """How far each sung note of the performed score starts from the written one's (ms; + late): the spread a
    performance adds to the grid. The two hold the same sung notes in the same order."""
    a, b = notes(written), notes(performed)
    if len(a) != len(b):
        raise ValueError(f"the scores hold {len(a)} and {len(b)} sung notes")
    dev = np.array([1000 * (y[1] - x[1]) for x, y in zip(a, b)])
    return _spread(dev)


def _spread(dev: np.ndarray) -> dict[str, Any]:
    if not len(dev):
        return {"notes": 0}
    return {
        "notes": int(len(dev)),
        "mean_ms": round(float(dev.mean()), 1),
        "std_ms": round(float(dev.std()), 1),
        "late": round(float((dev > 5).mean()), 2),
        "early": round(float((dev < -5).mean()), 2),
        "p5_ms": round(float(np.percentile(dev, 5)), 1),
        "p95_ms": round(float(np.percentile(dev, 95)), 1),
    }


def onsets(audio: np.ndarray, score: Score, sr: int = SR, tr: Any = None) -> dict[str, Any]:
    """Where the take's notes start against the score (ms; + late), for the notes that follow a note of another
    pitch with no rest between: the moment the sung pitch crosses halfway between the two."""
    t, m, _, _ = tr if tr is not None else jd.track(np.asarray(audio, np.float32), sr)
    sung = notes(score)
    dev = []
    for (_, a0, e0, m0), (_, a1, e1, m1) in zip(sung, sung[1:]):
        if abs(a1 - e0) > 1e-3 or m0 == m1:
            continue
        w = (t >= a1 - min(0.15, 0.5 * (e0 - a0))) & (t <= a1 + min(0.15, 0.5 * (e1 - a1)))
        mid = (m0 + m1) / 2
        side = np.where(np.isfinite(m[w]), np.sign(m[w] - mid) * np.sign(m1 - m0), np.nan)
        hit = np.flatnonzero(side > 0)
        if len(hit) and np.nansum(side < 0):
            dev.append(1000 * (float(t[w][hit[0]]) - a1))
    return _spread(np.array(dev))


def manner(audio: np.ndarray, score: Score, sr: int = SR) -> dict[str, Any]:
    """The take's traits against its score: `entries` (the share of notes that come in 0.2 semitones or more under
    themselves over their first 50 ms, and by how much), `vibrato` (on notes of 0.5 s or more: the share that have one, its rate Hz, its
    extent in cents, how late it starts), `dynamics` (the spread of the notes' levels, dB) and `onsets`."""
    y = np.asarray(audio, np.float32)
    tr = jd.track(y, sr)
    t, m, _, db = tr
    scoops, levels, rates, extents, delays, held = [], [], [], [], [], 0
    for _, a, e, midi in notes(score):
        w = (t >= a) & (t < e)
        ok = w & np.isfinite(m)
        if ok.sum() < 6:
            continue
        levels.append(float(np.percentile(db[ok], 75)))
        steady = float(np.median(m[ok & (t >= a + 0.3 * (e - a))])) if (ok & (t >= a + 0.3 * (e - a))).any() else midi
        head = ok & (t < a + min(0.05, 0.3 * (e - a)))  # where the voice comes in
        if head.any():
            scoops.append(steady - float(np.median(m[head])))
        if e - a < 0.5:
            continue
        held += 1
        x, tt = m[ok], t[ok]
        k = max(3, int(0.3 / (tt[1] - tt[0])) | 1)
        slow = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(x)]
        wob = x - slow
        late = wob[int(0.4 * len(wob)) :]  # where a vibrato is, once it has begun
        late = late - np.polyval(np.polyfit(np.arange(len(late)), late, 1), np.arange(len(late)))  # less a fall
        spec = np.abs(np.fft.rfft(late * np.hanning(len(late)), 4096))
        f = np.fft.rfftfreq(4096, tt[1] - tt[0])
        band = (f >= 3.5) & (f <= 8.5)
        peak = int(np.argmax(spec * band))
        extent = 100 * float(np.percentile(np.abs(wob[len(wob) // 3 :]), 90))
        if extent < 12 or spec[peak] < 3 * np.median(spec[(f > 1) & (f < 12)]):
            continue
        rates.append(float(f[peak]))
        extents.append(extent)
        big = np.flatnonzero((np.abs(wob) > 0.5 * extent / 100) & (tt >= a + 0.12))  # past the way into the note
        delays.append(float(tt[big[0]] - a) if len(big) else 0.0)
    sc = np.array(scoops)
    return {
        "entries": {
            "notes": int(len(sc)),
            "scoop_share": round(float((sc >= 0.2).mean()), 2) if len(sc) else 0.0,
            "scoop": round(float(sc[sc >= 0.2].mean()), 2) if (sc >= 0.2).any() else 0.0,
            "over_share": round(float((sc <= -0.2).mean()), 2) if len(sc) else 0.0,
        },
        "vibrato": {
            "held": held,
            "share": round(len(rates) / held, 2) if held else 0.0,
            "hz": round(float(np.mean(rates)), 2) if rates else None,
            "hz_spread": round(float(np.std(rates)), 2) if rates else None,
            "cents": round(float(np.mean(extents)), 1) if extents else None,
            "delay": round(float(np.mean(delays)), 2) if delays else None,
        },
        "dynamics": {
            "range_db": round(float(np.percentile(levels, 90) - np.percentile(levels, 10)), 1) if levels else 0.0
        },
        "onsets": onsets(y, score, sr, tr),
    }


def distance(traits: dict[str, Any]) -> dict[str, float]:
    """Each trait's distance from a person's range (`HUMAN`), in units of the range's width: 0 inside it. Takes
    what `manner` returns; `timing_ms` is the spread of the note starts."""
    got = {
        "timing_ms": traits.get("onsets", {}).get("std_ms"),
        "vibrato_hz": traits.get("vibrato", {}).get("hz"),
        "vibrato_cents": traits.get("vibrato", {}).get("cents"),
        "vibrato_delay": traits.get("vibrato", {}).get("delay"),
        "scoop_share": traits.get("entries", {}).get("scoop_share"),
        "range_db": traits.get("dynamics", {}).get("range_db"),
    }
    out = {}
    for key, value in got.items():
        if value is None:
            continue
        lo, hi = HUMAN[key]
        out[key] = round(max(0.0, lo - value, value - hi) / (hi - lo), 2)
    return out
