"""How she sings a score, written into it: level and air by section, a lean toward each line's top, a push on the
beat, vibrato on held notes, and where she breathes.

    from hinase_toki.song import feel
    score = feel.shape(score, "lead")                               # a manner by name
    score = feel.shape(score, "close", arc=[(0, 96, -1.2, -0.9, 0.5), (96, 160, -0.5, 0.0, 0.0, True)])
    score = feel.shape(score, "bright")                             # the arc found from the score itself
    feel.bake(score).save("score.txt")                              # the curves as per-note dyn / br
    toki sing song.ust --feel rock -o vocal.wav

The manners:
  close   at the ear: soft, a little air, straight notes, nothing pushed
  lead    carrying the song: a voice with hardly any air, a small push on the beat, a slow shallow vibrato
  rock    over a loud band: full, the beat pushed, held notes opening into vibrato from a small scoop
  plain   nothing added (only what `arc` and `breaths` ask for)
  bright  open and forward: less air than lead, a light push, a quick shallow vibrato
  sweet   soft-edged: a little under, a little air, no push, a slow gentle vibrato on held notes
  clear   every word plain: hardly any air, straight notes, a small push (a song that must not sound human)

arc: sections as (from beat, to beat, level dB at its start, level dB at its end, breathiness dB[, sung out]); a
section marked sung out gets the manner's push and vibrato even in a soft manner.  Without an arc the manner's own
level and air hold all through.  arc="auto" builds the arc from the score: `sections` finds its soft and sung-out
parts (lines split at rests; the high, dense blocks are the choruses), a soft part is sung a little under the
manner's level, rising, with a little more air; a sung-out part over it, rising, with less air.  bright, sweet
and clear use the automatic arc unless another is given (arc=[] for none); plain, close, lead and rock have none
unless asked, as before.

`bake` turns the dynamics and breathiness curves into each note's own dyn and br (the mean over the note), for a
file that holds no curves (.txt, and so a song folder's score).

breaths: "keep" (the score's own), "none", "few" (only where a rest of 0.6 s or more gives room) or "normal"
(rests of 0.3 s or more).  cut: rests shorter than this many seconds stay silent whatever `breaths` says (a song
whose short rests are cuts).  These are written into the score as AP notes: the engine sings them as written only
with SingOptions(breaths="score"); its default, auto, takes its own breaths in the rests instead.

Everything is added to the score's own curves and expression; a note's own vibrato is kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .. import perform as _perform
from ..score import Curve, Note, Score

# level dB, air dB, lean toward a line's top (dB), push on the beat (dB), vibrato (depth semitones, share of the
# note, rate Hz) on notes of `held` s or more, scoop into them (semitones)
MANNERS: dict[str, dict[str, Any]] = {
    "plain": {
        "level": 0.0,
        "air": 0.0,
        "lean": 0.0,
        "push": 0.0,
        "vib": 0.0,
        "share": 0.0,
        "rate": 5.3,
        "held": 0.55,
        "scoop": 0.0,
    },
    "close": {
        "level": -1.0,
        "air": 0.5,
        "lean": 0.3,
        "push": 0.0,
        "vib": 0.0,
        "share": 0.0,
        "rate": 5.0,
        "held": 0.55,
        "scoop": 0.0,
    },
    "lead": {
        "level": 0.0,
        "air": 0.0,
        "lean": 0.5,
        "push": 0.6,
        "vib": 0.14,
        "share": 0.45,
        "rate": 5.0,
        "held": 0.55,
        "scoop": 0.0,
    },
    "rock": {
        "level": 0.6,
        "air": -0.2,
        "lean": 0.6,
        "push": 1.0,
        "vib": 0.2,
        "share": 0.5,
        "rate": 5.3,
        "held": 0.55,
        "scoop": 0.03,
    },
    "bright": {
        "level": 0.3,
        "air": -0.5,
        "lean": 0.5,
        "push": 0.5,
        "vib": 0.12,
        "share": 0.4,
        "rate": 5.6,
        "held": 0.55,
        "scoop": 0.0,
        "auto": True,
    },
    "sweet": {
        "level": -0.5,
        "air": 0.3,
        "lean": 0.4,
        "push": 0.0,
        "vib": 0.1,
        "share": 0.4,
        "rate": 4.8,
        "held": 0.6,
        "scoop": 0.0,
        "auto": True,
    },
    "clear": {
        "level": 0.0,
        "air": -0.8,
        "lean": 0.2,
        "push": 0.3,
        "vib": 0.0,
        "share": 0.0,
        "rate": 5.0,
        "held": 0.55,
        "scoop": 0.0,
        "auto": True,
    },
}
BREATHS = {"keep": None, "none": None, "few": 0.6, "normal": 0.3}
Section = tuple[Any, ...]


def _add(score: Score, lane: str, points: list[tuple[float, float]]) -> None:
    """Points (seconds, dB) added to a lane of the score (on top of what it holds)."""
    if not points:
        return
    old = score.curves.get(lane)
    if old is None:
        score.curves[lane] = Curve(points, unit="dB")
        return
    times = sorted({t for t, _ in old.points} | {t for t, _ in points})

    def at(pts: Sequence[tuple[float, float]], t: float) -> float:
        if t < pts[0][0]:
            return 0.0
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t0 <= t <= t1:
                return v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v1
        return pts[-1][1]

    new = sorted(points)
    score.curves[lane] = Curve(
        [(t, at(old.points, t) + at(new, t)) for t in times], unit=old.unit, mode=old.mode, interp=old.interp
    )


def breathe(score: Score, breaths: str = "keep", cut: float = 0.0) -> Score:
    """The score with its breaths as `breaths` says (see the module's notes)."""
    if breaths not in BREATHS:
        raise ValueError(f"breaths: one of {', '.join(BREATHS)}, not {breaths!r}")
    notes = list(score)
    if breaths != "keep":  # the score's own breaths become rests first
        notes = [Note.rest(n.beats) if n.lyric == "AP" else n for n in notes]
    room = BREATHS[breaths]

    def joined(ns: list[Note]) -> list[Note]:  # rests side by side are one rest
        got: list[Note] = []
        for n in ns:
            if got and n.lyric == "" and got[-1].lyric == "":
                got[-1] = Note.rest(got[-1].beats + n.beats)
            else:
                got.append(n)
        return got

    notes = joined(notes)
    out: list[Note] = []
    beat = 0.0
    for i, n in enumerate(notes):
        secs = score.time_at(beat + n.beats) - score.time_at(beat)
        nxt = notes[i + 1] if i + 1 < len(notes) else None
        sung_next = nxt is not None and nxt.midi is not None and nxt.lyric not in ("", "AP")
        if n.lyric == "AP" and secs < cut:
            out.append(Note.rest(n.beats))
        elif n.lyric == "" and room is not None and secs >= max(room, cut) and sung_next and out:
            take = min(0.35, 0.6 * secs) / secs * n.beats  # the breath ends where the line starts
            out += [Note.rest(n.beats - take), Note.breath(take)]
        else:
            out.append(n)
        beat += n.beats
    merged = joined(out)
    return score._with(merged)


def _sung(n: Note) -> bool:
    return n.midi is not None and n.lyric not in ("", "AP")


sections = _perform.sections  # the song's parts, found from the score (hinase_toki.perform.sections)


def arc(score: Score, manner: str = "lead") -> list[Section]:
    """The automatic arc for a manner (see the module's notes): one section for each of `sections(score)`; empty
    for a song that is one part."""
    return _auto_arc(score, manner)


def _auto_arc(score: Score, manner: str) -> list[Section]:
    if manner not in MANNERS:
        raise ValueError(f"manner: one of {', '.join(MANNERS)}, not {manner!r}")
    m = MANNERS[manner]
    level, air = float(m["level"]), float(m["air"])
    full = m["push"] > 0 or m["vib"] > 0
    parts = sections(score)
    if len(parts) < 2 and all(k == "mid" for _, _, k in parts):
        return []
    out: list[Section] = []
    for a, e, kind in parts:
        if kind == "soft":
            out.append((a, e, round(level - 0.8, 2), round(level - 0.4, 2), round(air + 0.4, 2), False))
        elif kind == "out":
            out.append((a, e, round(level + 0.4, 2), round(level + 0.8, 2), round(air - 0.4, 2), True))
        else:
            out.append((a, e, round(level - 0.2, 2), level, air, full))
    return out


def bake(score: Score, lanes: Sequence[str] = ("dynamics", "breathiness")) -> Score:
    """The score with its dynamics and breathiness curves written on the notes instead: each sung note's dyn / br
    raised by the curve's mean over the note (0.1 dB steps), the curve taken out.  For a file that holds no curves
    (.txt).  A curve that scales or replaces is left as it is."""
    names = {"dynamics": "dyn", "breathiness": "br"}
    notes = list(score)
    out = score._with(notes)
    for lane in lanes:
        curve = score.curves.get(lane)
        if curve is None or lane not in names or curve.mode != "add":
            continue
        beat = 0.0
        for i, n in enumerate(notes):
            a, e = score.time_at(beat), score.time_at(beat + n.beats)
            beat += n.beats
            if not _sung(n) or e <= a:
                continue
            vals, on = curve._lane().values(np.linspace(a, e, 9)[:-1])
            add = round(float(np.where(on, vals, 0.0).mean()), 1)
            if add:
                notes[i] = n.replace(**{names[lane]: round(n.expr.get(names[lane], 0.0) + add, 1)})
        del out.curves[lane]
    baked = out._with(notes)
    return baked


def shape(
    score: Score,
    manner: str = "lead",
    *,
    arc: Sequence[Section] | str | None = None,
    breaths: str = "keep",
    cut: float = 0.0,
) -> Score:
    """The score sung in a manner (see the module's notes): a new Score; the one given is not changed.
    arc: sections, "auto" (found from the score), or None (bright, sweet, clear: auto; the others: none)."""
    if manner not in MANNERS:
        raise ValueError(f"manner: one of {', '.join(MANNERS)}, not {manner!r}")
    m = MANNERS[manner]
    out = breathe(score, breaths, cut)
    if arc is None and m.get("auto"):
        arc = "auto"
    if isinstance(arc, str):
        if arc != "auto":
            raise ValueError(f'arc: sections or "auto", not {arc!r}')
        arc = _auto_arc(out, manner)
    full = m["push"] > 0 or m["vib"] > 0
    out_m = MANNERS["lead"] if not full else m  # what a section marked sung out gets in a soft manner
    sections = [
        (float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4]), bool(s[5]) if len(s) > 5 else full)
        for s in arc or ()
    ]
    total = sum(n.beats for n in out)

    def section(beat: float) -> tuple[float, float, float, float, float, bool]:
        for s in sections:
            if s[0] <= beat < s[1]:
                return s
        return (0.0, max(total, 1e-9), m["level"], m["level"], m["air"], full)

    def level(beat: float) -> float:
        a, e, v0, v1, _, _ = section(beat)
        return v0 + (v1 - v0) * min(1.0, max(0.0, (beat - a) / max(1e-9, e - a)))

    notes = list(out)
    starts = [0.0]
    for n in notes:
        starts.append(starts[-1] + n.beats)
    lines: list[list[int]] = [[]]
    for i, n in enumerate(notes):  # a line: sung notes with nothing between them
        if n.midi is not None and n.lyric not in ("", "AP"):
            lines[-1].append(i)
        elif lines[-1]:
            lines.append([])
    lines = [ln for ln in lines if ln]
    dyn: list[tuple[float, float]] = []
    air: list[tuple[float, float]] = []
    step = 0.5
    b = 0.0
    while b <= total:
        dyn.append((out.time_at(b), level(b)))
        air.append((out.time_at(b), section(b)[4]))
        b += step
    lean: list[tuple[float, float]] = []
    push: list[tuple[float, float]] = []
    for ln in lines:
        pitches = [int(notes[i].midi) for i in ln]  # type: ignore[arg-type]
        lo, hi = min(pitches), max(pitches)
        lean.append((out.time_at(starts[ln[0]]), 0.0))
        for i, p in zip(ln, pitches):
            sung_out = section(starts[i])[5]
            mm = m if full else (out_m if sung_out else m)
            a, e = out.time_at(starts[i]), out.time_at(starts[i + 1])
            if hi > lo and m["lean"]:
                lean.append((a + (e - a) / 3, m["lean"] * (p - lo) / (hi - lo)))
            on_beat = abs(starts[i] - round(starts[i])) < 0.01
            if sung_out and mm["push"] and on_beat and e - a >= 0.11:
                push += [(a - 1e-4, 0.0), (a + 0.025, mm["push"]), (a + 0.6 * (e - a), 0.0)]
            if sung_out and mm["vib"] and e - a >= mm["held"] and "vib" not in notes[i].expr:
                length = mm["share"] * (e - a)
                notes[i] = notes[i].replace(
                    vib=mm["vib"],
                    vib_rate=mm["rate"],
                    vib_delay=(e - a) - length,
                    vib_in=0.45 * length,
                    vib_out=0.1 * length,
                )
        lean.append((out.time_at(starts[ln[-1] + 1]), 0.0))
    shaped = out._with(notes)
    for lane, pts in (
        ("dynamics", dyn),
        ("dynamics", sorted(dict(lean).items())),
        ("dynamics", sorted(dict(push).items())),
        ("breathiness", air),
    ):
        if any(v for _, v in pts):
            _add(shaped, lane, pts)
    return shaped
