"""Rule-based note scores for cover-run (design of 2026-11-30, P1).

Each sung note gets a badness b in [0, 1] per item (0 fine, 1 that item fully wrong), from raw measures:

    pitch    |offset| from the target (semitones, 25-85 % of the note)   clip((|d| - .11) / .50)
    timing   |vowel start - target start| (s, forced alignment)          clip((|t| - .15) / .15)
    pron     GOP, worst phoneme of the note (<= 0)                        clip((-GOP - 4.3) / 2.5)
    voiced   voiced share of the note                                     clip((.7 - v) / .4)
    clean    periodic against noise (dB)                                  clip((6 - c) / 6)
    hiss     aperiodic 4-12 kHz noise at the note start (ms)              clip((h - 40) / 80)
    level    against the phrase's sung level (dB)                         clip((-L - 6) / 8)

An unknown measure (nan) counts as .5. A note's badness is 1 - prod(1 - w_i b_i), a phrase's the sum over its notes
plus up to two notes for naturalness (2 clip((3.5 - MOS) / 1)): its unit is "notes spoiled". A phrase passes at
<= .5 with no note over .5.
Edges checked on three finished covers (2026-11-30, hinase_toki/song/score_check.py): 80 % of the notes the old judge calls
clean get 0 on every item; the aligner is unsure on this voice, so timing and pronunciation catch gross faults only.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.signal import stft

from . import judge as jd

COLS = ("pitch", "timing", "pron", "voiced", "clean", "hiss", "level")
WEIGHTS = np.array([1, 0.8, 1, 1, 0.6, 0.6, 0.5])
PASS = 0.5


def badness(raw: np.ndarray) -> np.ndarray:
    raw = np.atleast_2d(np.asarray(raw, float))
    x = [raw[:, k] for k in range(7)]
    b = np.stack(
        [
            (x[0] - 0.11) / 0.50,
            (x[1] - 0.15) / 0.15,
            (-x[2] - 4.3) / 2.5,
            (0.7 - x[3]) / 0.4,
            (6 - x[4]) / 6,
            (x[5] - 40) / 80,
            (-x[6] - 6) / 8,
        ],
        axis=1,
    )
    return np.where(np.isnan(b), 0.5, np.clip(b, 0, 1))


def note_bad(b: np.ndarray) -> np.ndarray:
    b = np.atleast_2d(b)
    return 1 - np.prod(1 - WEIGHTS[None] * b, axis=1)


def phrase_bad(nb: np.ndarray, mos: float | None) -> float:
    extra = 0.0 if mos is None else 2 * float(np.clip((3.5 - mos) / 1.0, 0, 1))
    return float(np.sum(nb)) + extra


def passes(nb: np.ndarray, pb: float) -> bool:
    return pb <= PASS and (len(nb) == 0 or float(np.max(nb)) <= PASS)


def gop(logp: np.ndarray, segments: list[list], classes: list[str], frame: float = 0.01) -> list[float]:
    """Goodness of pronunciation per aligned segment [phoneme, start, end]: mean over its frames of log p of the
    phoneme minus log p of the most likely class (0 where the phoneme wins every frame, below 0 otherwise)."""
    best = logp.max(axis=1)
    out = []
    for p, a, b in segments:
        i0 = min(len(logp) - 1, int(round(a / frame)))
        i1 = max(i0 + 1, min(len(logp), int(round(b / frame))))
        out.append(float(np.mean(logp[i0:i1, classes.index(p)] - best[i0:i1])) if p in classes else float("nan"))
    return out


def hiss_ms(y: np.ndarray, sr: int, notes: list[jd.Sung]) -> np.ndarray:
    """ms of aperiodic, 4-12 kHz-heavy frames from each note's start (note_noise.py's rule)."""
    if not notes:
        return np.zeros(0)
    _, _, ap, _ = jd.track(y, sr)
    f, ft, z = stft(y, sr, nperseg=1024, noverlap=1024 - jd.HOP)
    pw = np.abs(z) ** 2
    share = 10 * np.log10(pw[(f > 4000) & (f < 12000)].sum(0) / (pw[(f > 150) & (f < 4000)].sum(0) + 1e-12) + 1e-12)
    n = min(len(share), len(ap))
    share, ap, ft = share[:n], ap[:n], ft[:n]
    out = []
    for x in notes:
        i0, i1 = np.searchsorted(ft, x.start - 0.03), np.searchsorted(ft, x.start + x.dur)
        run = 0
        for i in range(i0, min(i1, i0 + 60)):  # type: ignore[call-overload]  # moved code: the value is set on this path
            if ap[i] > 0.5 and share[i] > -12:
                run += 1
            elif run > 2:
                break
        out.append(run * jd.HOP / sr * 1000)
    return np.array(out, float)


class Ears(Protocol):
    def logp(self, y: np.ndarray, sr: int) -> np.ndarray: ...


class AlignerEars:
    """The forced aligner (hinase_toki.song._align; weights from HinaseToki/toki-aligner)."""

    def __init__(self, path=None):
        from . import _align as aligner

        self._a = aligner
        self.net = aligner.Aligner(path)

    def logp(self, y: np.ndarray, sr: int) -> np.ndarray:
        return self.net.logp(self._a.features(y, sr))


def measure(
    y: np.ndarray,
    sr: int,
    notes: list[jd.Sung],
    phonemes: list[list[str]],
    targets: list[float] | None,
    ears: Ears | None,
) -> np.ndarray:
    return measure_all(y, sr, notes, phonemes, targets, ears)[0]


def measure_all(
    y: np.ndarray,
    sr: int,
    notes: list[jd.Sung],
    phonemes: list[list[str]],
    targets: list[float] | None,
    ears: Ears | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw measures (n, 7) in COLS order for one phrase's audio (note times relative to y) and the judge.analyse
    rows they were made from (signed offset in column 1). targets: where each note's vowel should start
    (default: the note's start). phonemes: each note's phonemes (SP/AP left out)."""
    rows = jd.analyse(y, sr, notes)
    raw = np.full((len(notes), 7), np.nan)
    raw[:, 0], raw[:, 3], raw[:, 4], raw[:, 6] = rows[:, 0], rows[:, 2], rows[:, 4], rows[:, 3]
    raw[:, 5] = hiss_ms(y, sr, notes)
    if ears is None or not notes:
        return raw, rows
    from . import _align as aligner
    from . import _en as en

    flat = [p for ph in phonemes for p in ph]
    logp = ears.logp(y, sr)
    try:
        if len(logp) < 3 * len(flat):
            raise ValueError("too few frames")
        segs, _ = aligner.align(logp, flat, len(y) / sr)
    except Exception:  # noqa: BLE001  an unalignable phrase: unknown, not fatal
        return raw, rows
    segs = [x for x in segs if x[0] not in ("SP", "AP")]  # the aligner adds pauses where it hears them
    g = gop(logp, segs, aligner.CLASSES, aligner.FRAME)
    k = 0
    for i, ph in enumerate(phonemes):
        mine, gs = segs[k : k + len(ph)], g[k : k + len(ph)]
        k += len(ph)
        vowel = next((s for s in mine if s[0] in en.VOWELS), mine[0] if mine else None)
        target = targets[i] if targets is not None else notes[i].start
        if vowel is not None:
            raw[i, 1] = abs(vowel[1] - target)
        if gs:
            raw[i, 2] = min(gs)
    return raw, rows
