"""A sung phrase made exact (`exact`, 0..1, on a note): level through held vowels, a light tap for r, n and m.

What the `exact` style (hinase_toki.styles) asks for beside a straight pitch (hinase_toki._pitch.exact_notes, which
the voice is told before it sings).  Two things can only be made afterwards, from the sung audio and the phonemes'
own times:

- **a tap**: r, n and m between two vowels fall by `TAP` dB at most, each in the shape it was sung.  In a fast line
  articulated in full they fall further, several times a second, which is heard as a tongue that trembles.
- **a held vowel**: its level follows a straight line; what swings around it is taken out.

Consonants without a voice, bursts, breaths and rests are left as sung, and so is a phrase without the key (the same
samples).  numpy only.
"""

from __future__ import annotations

import numpy as np

from ._audio import HOP, SR, Array
from ._score import Note
from ._text import SUNG

TAPPED = ("r", "n", "m")
TAP = 5.0  # dB a tap falls under the line from the vowel before it to the vowel after it, at most
AROUND = (0.040, 0.030)  # s before and after the consonant over which the level is led
MOST = 9.0  # dB a tap is raised at most
HELD = 0.10  # s: a vowel this long or longer is held
INSIDE = (0.045, 0.035)  # s left alone at its start and its end
SWING = 5.0  # dB a held vowel is moved at most
SLOPE = (-2.0, 1.0)  # dB from its middle to its end: how far a held vowel may fall or grow
FAR = 9.0  # dB under the vowel's middle: not the vowel any more


def wanted(notes: list[Note]) -> bool:
    """Whether any note of a phrase asks for it."""
    return any(n.expr.get("exact") for n in notes)


def _mean(x: Array, seconds: float) -> Array:
    w = np.hanning((int(seconds * SR) | 1) + 2)[1:-1]
    n, fft = len(x), 1 << int(np.ceil(np.log2(len(x) + len(w))))
    out: Array = np.fft.irfft(np.fft.rfft(x, fft) * np.fft.rfft(w / w.sum(), fft), fft)[len(w) // 2 : len(w) // 2 + n]
    return out


def _level(x: Array, seconds: float) -> Array:
    """dB per sample, over so many seconds."""
    out: Array = 10 * np.log10(np.maximum(_mean(x**2, seconds), 1e-9))
    return out


def _ease(gain: Array, seconds: float) -> Array:
    """The gain with its first and last moments eased to nothing."""
    h = min(int(seconds * SR), len(gain) // 3)
    if h > 0:
        gain[:h] *= np.linspace(0, 1, h)
        gain[-h:] *= np.linspace(1, 0, h)
    return gain


def taps(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """dB per sample (0 or over) that make each r, n and m between two vowels no deeper than `TAP`."""
    at, level, gain = np.concatenate([[0], np.cumsum(durs)]) * HOP, _level(wav, 0.010), np.zeros(len(wav))
    for j in range(1, len(ph) - 1):
        share = float(np.clip(notes[ph_note[j]].expr.get("exact", 0.0), 0.0, 1.0))
        if not share or ph[j] not in TAPPED or ph[j - 1] not in SUNG or ph[j + 1] not in SUNG:
            continue
        # no further into a vowel than to its middle
        a = max(int(at[j] - AROUND[0] * SR), int(at[j - 1] + at[j]) // 2)
        b = min(int(at[j + 1] + AROUND[1] * SR), int(at[j + 1] + at[j + 2]) // 2, len(wav))
        if b - a < int(0.03 * SR):
            continue
        edge = max(1, int(0.006 * SR))
        first, last = float(np.median(level[a : a + edge])), float(np.median(level[b - edge : b]))
        under = np.maximum(first + (last - first) * np.arange(b - a) / (b - a) - level[a:b], 0.0)
        deepest = float(under.max())
        if deepest > TAP:  # its own shape, less deep: a shape drawn anew over it leaves ripples, a second tap
            gain[a:b] = np.maximum(gain[a:b], share * _ease(np.minimum((1 - TAP / deepest) * under, MOST), 0.010))
    return _mean(gain, 0.006)


def held(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """dB per sample that take the swing out of every held vowel."""
    at, level, gain = np.concatenate([[0], np.cumsum(durs)]) * HOP, _level(wav, 0.028), np.zeros(len(wav))
    for j, p in enumerate(ph):
        share = float(np.clip(notes[ph_note[j]].expr.get("exact", 0.0), 0.0, 1.0))
        a, b = int(at[j] + INSIDE[0] * SR), min(int(at[j + 1] - INSIDE[1] * SR), len(wav))
        if not share or p not in SUNG or durs[j] * HOP < HELD * SR or b - a < int(0.02 * SR):
            continue
        v = level[a:b]
        middle = float(np.median(v))
        on = v > middle - FAR
        if on.mean() < 0.6 or middle < -60:
            continue
        t = np.linspace(-1, 1, len(v))
        slope = float(np.polyfit(t[on][::16], v[on][::16], 1)[0])
        move = np.clip(middle + float(np.clip(slope, *SLOPE)) * t - v, -SWING, SWING)
        move[~on] = 0.0
        gain[a:b] = share * _ease(move, 0.025)
    return _mean(gain, 0.008)


def apply(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """The phrase's audio with its notes' `exact` made (see the module's notes)."""
    out = np.asarray(wav, np.float64).copy()
    for step in (taps, held):
        out *= 10 ** (step(out, ph, durs, ph_note, notes) / 20)
    done: Array = out.astype(np.float32)
    return done
