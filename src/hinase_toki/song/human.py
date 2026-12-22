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
from .._measure import _band, cycles, hnr  # noqa: F401  (they moved; the names stay here)
from .._measure import roughness as _roughness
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


def roughness(audio: np.ndarray, start: float, end: float, sr: int = SR, f0: float | None = None) -> dict[str, float]:
    """A voiced stretch (start..end s) measured: jitter (%, local: the mean change of the period from one cycle to
    the next against the mean period), shimmer (%, the same of the cycles' level), hnr (dB), modulation (the
    level's movement at 30-80 Hz against its mean, 0..1) and sub (dB: the energy halfway between the harmonics
    against the harmonics). f0: its pitch in Hz (default: found). The measuring is hinase_toki._measure's."""
    if f0 is None:
        got = jd.yin(np.asarray(audio, float)[int(start * sr) : int(end * sr)], sr)[0]
        f0 = float(np.nanmedian(got)) if np.isfinite(got).any() else float("nan")
    return _roughness(audio, start, end, sr, f0)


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
