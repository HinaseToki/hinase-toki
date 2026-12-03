"""A harmony part for a score: every note a third (or another step) up or down inside the song's key,
sung a little softer and breathier than the lead. Render it like any score and mix it with --harmony.

    python -m hinase_toki.song.harmony score.txt harmony.txt --steps 2      # a third above; -2 below, -5 a sixth below
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import _en as en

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


def harmony(
    notes: list[en.Note], steps: int, in_key: tuple[int, str] | None = None, low: int = 48, high: int = 84
) -> list[en.Note]:
    """steps: scale degrees up (2 = a third) or down (-2). A note outside the voice's range moves an octave."""
    tonic, mode = in_key or key(notes)
    scale = sorted({(tonic + s) % 12 for s in _SCALE[mode]})
    ladder = [m for m in range(low - 24, high + 25) if m % 12 in scale]
    out = []
    for n in notes:
        if n.midi is None:
            out.append(n)
            continue
        i = min(range(len(ladder)), key=lambda k: abs(ladder[k] - n.midi))  # type: ignore[operator]  # moved code: the value is set on this path
        m = ladder[i + steps] + (n.midi - ladder[i])
        m += 12 if m < low else -12 if m > high else 0
        e = dict(n.expr)
        e["br"], e["dyn"] = e.get("br", 0) + 1.5, e.get("dyn", 0) - 2
        out.append(n.copy(midi=m, expr=e))
    return out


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
