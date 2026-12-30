"""A harmony part for a score: every note a third (or another step) up or down inside the song's key,
sung a little softer and breathier than the lead. Render it like any score and mix it with --harmony.

    python -m hinase_toki.song.harmony score.txt harmony.txt --steps 2      # a third above; -2 below, -5 a sixth below

A harmony that fits the band: a fixed third rubs wherever the chord under it does not hold that note. `fitted`
chooses for every note a third, a fourth or a sixth below (inside the key) by which of the three pitch classes
the backing plays most while the note sounds (hinase_toki.song.band.chroma), leaning toward the third and toward
the interval of the note before, so the line stays a line. `under` does it for a Score:

    from hinase_toki.song import harmony
    second = harmony.under(score, band=backing, offset=1.2)     # backing: mono at 44.1 kHz; offset as band.offset
    second = harmony.under(score, spans=[(64, 96)])             # no band: a third below, in these beats only

It sings in `spans` (from beat, to beat) and rests elsewhere; without spans, in the song's sung-out sections
(hinase_toki.song.feel.sections), or all through a song that has none.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._audio import SR
from . import _en as en

BELOW = {-2: "third", -3: "fourth", -5: "sixth"}  # scale steps under the lead, the first preferred

# Krumhansl-Kessler key profiles
_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
_SCALE = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def key(notes: list[en.Note]) -> tuple[int, str]:
    """(tonic 0-11, "major" | "minor") whose profile fits the sung time per pitch class best."""
    w = np.zeros(12)
    for n in notes:
        if n.midi is not None:
            w[n.midi % 12] += n.beats
    fits = [
        (np.corrcoef(np.roll(p, t), w)[0, 1], t, m)
        for m, p in (("major", _MAJOR), ("minor", _MINOR))
        for t in range(12)
    ]
    _, t, m = max(fits, key=lambda f: f[0])
    return t, m


def _octaves(line: list[int | None], beats: list[float], low: int, high: int) -> list[int | None]:
    """The line inside low..high (MIDI). A phrase (between rests) that goes over `high` is an octave lower all
    through, one mostly under `low` an octave higher, so that the line does not jump inside it; where that would put
    it out at the other end, only the notes that are out move."""
    out = list(line)
    at = 0
    while at < len(out):
        end = at
        while end < len(out) and out[end] is not None:
            end += 1
        run = [(m, b) for m, b in zip(out[at:end], beats[at:end]) if m is not None]
        ms = [m for m, _ in run]
        under = sum(b for m, b in run if m < low)
        by = 0
        if ms and max(ms) > high and min(ms) - 12 >= low:
            by = -12
        elif ms and under > 0.5 * sum(beats[at:end]) and max(ms) + 12 <= high:
            by = 12
        for i in range(at, end):
            m = (out[i] or 0) + by
            out[i] = m + 12 if m < low else m - 12 if m > high else m
        at = end + 1
    return out


def harmony(
    notes: list[en.Note], steps: int, in_key: tuple[int, str] | None = None, low: int = 48, high: int = 84
) -> list[en.Note]:
    """steps: scale degrees up (2 = a third) or down (-2). A phrase outside the voice's range moves an octave (_octaves)."""
    tonic, mode = in_key or key(notes)
    scale = sorted({(tonic + s) % 12 for s in _SCALE[mode]})
    ladder = [m for m in range(low - 24, high + 25) if m % 12 in scale]
    line: list[int | None] = []
    for n in notes:
        if n.midi is None:
            line.append(None)
            continue
        i = min(range(len(ladder)), key=lambda k: abs(ladder[k] - n.midi))  # type: ignore[operator]  # moved code: the value is set on this path
        line.append(ladder[i + steps] + (n.midi - ladder[i]))
    return _sung_softer(notes, _octaves(line, [n.beats for n in notes], low, high))


def _sung_softer(notes: list[en.Note], line: list[int | None]) -> list[en.Note]:
    """The lead's notes on the line's pitches, softer and breathier; its rests as they are."""
    out = []
    for n, m in zip(notes, line):
        if n.midi is None or m is None:
            out.append(n)
            continue
        e = dict(n.expr)
        e["br"], e["dyn"] = e.get("br", 0) + 1.5, e.get("dyn", 0) - 2
        out.append(n.copy(midi=m, expr=e))
    return out


SILENT = 0.02  # a pitch class with less of the backing's energy than this (a quarter of an even share) is not played
PLAYED = 0.1  # one with this much is


def _played(chroma: tuple[np.ndarray, np.ndarray] | None, a: float, e: float) -> np.ndarray | None:
    """The backing's energy by pitch class between a and e (s); None without a backing."""
    if chroma is None or not len(chroma[0]):
        return None
    times, c = chroma
    w = (times >= a) & (times < e)
    if not w.any():  # shorter than a frame: the frame nearest its middle
        w = np.zeros(len(times), bool)
        w[int(np.argmin(np.abs(times - (a + e) / 2)))] = True
    out: np.ndarray = c[w].mean(0)
    return out


def _off_the_rub(m: int, lead: int, played: np.ndarray | None) -> int:
    """A harmony note `m` the backing does not play while it plays the note a semitone from it (a song that has
    changed key, a passing note): the nearest one the backing plays, a minor third to a major sixth below the lead.
    Every other note as it is, and one with no such note near."""
    if played is None or played[m % 12] >= SILENT or max(played[(m + 1) % 12], played[(m - 1) % 12]) < PLAYED:
        return m
    near = [k for k in range(lead - 9, lead - 2) if played[k % 12] >= PLAYED]
    return min(near, key=lambda k: (abs(k - m), -played[k % 12]), default=m)


def choose(
    notes: list[en.Note],
    beat: float,
    chroma: tuple[np.ndarray, np.ndarray] | None = None,
    offset: float = 0.0,
    in_key: tuple[int, str] | None = None,
    prefer: float = 0.15,
    smooth: float = 0.15,
) -> list[int | None]:
    """For each note the scale steps under the lead its harmony takes (-2 a third, -3 a fourth, -5 a sixth; None
    for a rest or a breath).

    chroma: (frame times s, energy by pitch class) of the backing (band.chroma); offset: the backing's time of the
    score's 0.  A candidate's fit is the share of the backing's energy on its pitch class while the note sounds;
    the third counts `prefer` more, the interval of the note before `smooth` more (a rest starts a new line).
    Where the backing plays none of the three (or there is no backing), the interval of the note before, else
    the third."""
    lines = {k: harmony(notes, k, in_key or key(notes), low=0, high=127) for k in BELOW}
    out: list[int | None] = []
    t, last = 0.0, None
    for i, n in enumerate(notes):
        a = t * beat + offset
        t += n.beats
        if not n.sung:
            out.append(None)
            if n.midi is None and n.lyric == "":
                last = None
            continue
        fits = dict.fromkeys(BELOW, 0.0)
        played = _played(chroma, a, a + n.beats * beat)
        if played is not None:
            for k in BELOW:
                share = float(played[int(lines[k][i].midi or 0) % 12])
                fits[k] = share if share >= SILENT else 0.0
        marks = {k: v * (1 + prefer * (k == -2) + smooth * (k == last)) for k, v in fits.items()}
        best = max(BELOW, key=lambda k: (marks[k], k == last, k == -2))
        out.append(best)
        last = best
    return out


def fitted(
    notes: list[en.Note],
    beat: float,
    chroma: tuple[np.ndarray, np.ndarray] | None = None,
    offset: float = 0.0,
    in_key: tuple[int, str] | None = None,
    low: int = 48,
    high: int = 84,
) -> list[en.Note]:
    """The harmony line with each note's interval chosen by `choose` (softer and breathier than the lead, as
    `harmony` makes it; a phrase outside the voice's range moves an octave). A note that would still sound a
    semitone from what the backing plays there goes to one it plays (_off_the_rub)."""
    k = in_key or key(notes)
    steps = choose(notes, beat, chroma, offset, k)
    lines = {st: harmony(notes, st, k, 0, 127) for st in BELOW}
    line: list[int | None] = []
    t = 0.0
    for i, (n, st) in enumerate(zip(notes, steps)):
        a = t * beat + offset
        t += n.beats
        m = lines[st][i].midi if st is not None else None
        line.append(
            None if m is None or n.midi is None else _off_the_rub(m, n.midi, _played(chroma, a, a + n.beats * beat))
        )
    return _sung_softer(notes, _octaves(line, [n.beats for n in notes], low, high))


def under(
    score: Any,
    band: np.ndarray | None = None,
    *,
    offset: float = 0.0,
    spans: Sequence[tuple[float, float]] | None = None,
    sr: int = SR,
    in_key: tuple[int, str] | None = None,
) -> Any:
    """A second voice under a Score, fitted to the backing (see the module's notes): a Score of the same length,
    singing in `spans` (from beat, to beat; default: the sung-out sections, or everything) and resting elsewhere.

    band: the backing, mono (sr Hz); offset: its time (s) of the score's 0, as song.yaml band.offset."""
    from .._audio import resample
    from ..score import Note

    chroma = None
    if band is not None and len(band) and float(np.abs(band).max()) > 1e-6:
        from . import band as bd

        chroma = bd.chroma(np.asarray(band if sr == SR else resample(np.asarray(band, np.float32), sr), float))
    tempo, notes = score._for_engine()
    line = fitted(notes, 60 / tempo, chroma, offset, in_key)
    if spans is None:
        from . import feel

        spans = [(a, e) for a, e, kind in feel.sections(score) if kind == "out"] or [(0.0, float("inf"))]
    out, at = [], 0.0
    for lead, h in zip(score, line):
        on = lead.midi is not None and lead.lyric not in ("", "AP") and any(a - 1e-6 <= at < e for a, e in spans)
        out.append(lead.replace(pitch=h.midi, br=h.expr["br"], dyn=h.expr["dyn"]) if on else Note.rest(lead.beats))
        at += lead.beats
    return score._with(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=2, help="scale degrees: 2 a third above, -2 below, -5 a sixth below")
    a = ap.parse_args()
    notes = en.read_score(a.score)
    en.write_score(a.out, harmony(notes, a.steps), en.score_tempo(a.score))
    print(a.out, "key:", "C C# D D# E F F# G G# A A# B".split()[key(notes)[0]], key(notes)[1])


if __name__ == "__main__":
    main()
