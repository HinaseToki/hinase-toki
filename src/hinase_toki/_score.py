"""Scores: notes with per-note expression, the score file format, and phrases."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._audio import FT, midi_to_note, note_to_midi

EXPRESSION = ("vib", "cents", "scoop", "fall", "dyn", "br", "gen", "ten", "high", "center", "vs", "voi", "flat")


@dataclass
class Note:
    lyric: str  # "" rest, "AP" breath
    midi: int | None
    beats: float
    expr: dict[str, float] = field(default_factory=dict)

    @property
    def sung(self) -> bool:
        """A note the voice sings: not a rest, not a breath."""
        return self.midi is not None and self.lyric not in ("", "AP")


# ---------------------------------------------------------------- score
def read_score(path: Path) -> list[Note]:
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        p = line.split()
        if not p or line.lstrip().startswith("#") or p[0].rstrip(":").lower() in ("tempo", "mode"):
            continue
        if len(p) < 3:
            raise ValueError(f"line {i}: expected 'lyric NOTE beats', got {line!r}")
        expr = {}
        for kv in p[3:]:
            k, _, v = kv.partition("=")
            if k not in EXPRESSION:
                raise ValueError(f"line {i}: unknown expression {k!r} (one of {', '.join(EXPRESSION)})")
            expr[k] = float(v)
        rest = p[0] in ("-", "R")
        out.append(Note("" if rest else p[0], None if rest else note_to_midi(p[1]), float(p[2]), expr))
    return out


def write_score(path: Path, notes: list[Note], tempo: float | None = None) -> None:
    lines = [f"tempo: {tempo:g}"] if tempo else []
    for n in notes:
        kv = "".join(f" {k}={v:g}" for k, v in n.expr.items())
        lines.append(f"- 0 {n.beats:.6g}" if n.midi is None else f"{n.lyric} {midi_to_note(n.midi)} {n.beats:.6g}{kv}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_tempo(path: Path) -> float | None:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("tempo:"):
            return float(line.split(":", 1)[1])
    return None


def breath_len(rest_s: float) -> float:
    """Breath before a phrase: up to 0.35 s, never more than 60 % of the rest; none in short rests."""
    return min(0.35, 0.6 * rest_s) if rest_s >= 0.25 else 0.0


def _trim(notes: list[Note]) -> list[Note]:
    notes = [n for n in notes if n.beats > 1e-6]
    while notes and notes[-1].midi is None:
        notes.pop()
    return notes


CEILING = 0.98  # a render is turned down only above this peak: no per-file normalising,
# so a retake of a few phrases has their level in the whole song
CUT_PAUSE = 0.3  # a long phrase is cut where the voice pauses at least this long (s)


def _cut(start: float, notes: list[Note], beat: float, max_seconds: float) -> list[tuple[float, list[Note]]]:
    """A phrase longer than max_seconds in two at an inner rest, again if needed: the one nearest its middle
    among the pauses of CUT_PAUSE s or more (a rest and the breath after it), else the longest pause. A cut in a
    pause shorter than the phrase's release would sing the end of one part over the start of the next."""
    length = sum(n.beats for n in notes) * beat
    rests, t = [], 0.0
    for i, n in enumerate(notes):
        if n.midi is None and n.lyric == "" and 0 < i < len(notes) - 1 and any(m.midi is not None for m in notes[:i]):
            pause = (n.beats + (notes[i + 1].beats if notes[i + 1].lyric == "AP" else 0)) * beat
            rests.append((i, t, pause))
        t += n.beats
    if length <= max_seconds or not rests:
        return [(start, _trim(notes))]
    long = [r for r in rests if r[2] >= CUT_PAUSE - 1e-9] or [max(rests, key=lambda r: r[2])]
    i, at, _ = min(long, key=lambda r: abs(r[1] * beat - length / 2))
    return _cut(start, notes[:i], beat, max_seconds) + _cut(
        start + at + notes[i].beats, notes[i + 1 :], beat, max_seconds
    )


def phrases(
    notes: list[Note], beat: float, split: float = 1.0, max_seconds: float = 12.0
) -> tuple[list[tuple[float, list[Note]]], float]:
    """[(start in beats, notes)] and the score's length in beats. Rests of `split` beats or more separate
    phrases; breaths ("AP") are taken from the rests."""
    out: list[tuple[float, list[Note]]] = []
    # before the first note: as if a long rest (the first phrase breathes in; in a file that starts on the first note
    # that breath falls before 0 and is cut, but the phrase is sung as it would be in the song)
    cur: list[Note] = []
    t, start, rest_before = 0.0, 0.0, 10.0
    for n in notes:
        if n.midi is None:
            if n.beats >= split:
                if cur:
                    out.append((start, cur))
                cur, rest_before = [], n.beats * beat
            elif cur:
                cur.append(Note("", None, n.beats))
            else:  # a short rest before anything is sung
                rest_before += n.beats * beat
        else:
            if not cur:  # breathe in during the rest before
                ap = breath_len(rest_before)
                start = t - ap / beat
                if ap:
                    cur.append(Note("AP", None, ap / beat))
            elif cur[-1].midi is None and cur[-1].lyric == "":  # a short rest inside the phrase
                ap = breath_len(cur[-1].beats * beat)
                if ap:
                    cur[-1].beats -= ap / beat
                    cur.append(Note("AP", None, ap / beat))
            cur.append(Note(n.lyric, n.midi, n.beats, dict(n.expr)))
        t += n.beats
    if cur:
        out.append((start, cur))
    cut = [p for s, ns in out for p in _cut(s, ns, beat, max_seconds)]
    return [(s, ns) for s, ns in cut if any(n.midi is not None for n in ns)], t


# ---------------------------------------------------------------- durations
def frame_counts(seconds: list[float]) -> list[int]:
    """Frames per note (cumulative rounding: no drift), at least one each."""
    edges = np.round(np.concatenate([[0], np.cumsum(seconds)]) / FT).astype(int)
    return [max(1, int(b - a)) for a, b in zip(edges, edges[1:])]
