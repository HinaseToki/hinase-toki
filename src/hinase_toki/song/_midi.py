"""Standard MIDI files: tempo map, tracks (a file with every instrument on one track is split by channel)
and the notes as they are meant to sound (program, volume, expression, pan, sustain pedal, pitch bend)."""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any


def paired(events: Iterable[tuple[int, Any]]) -> list[tuple[int, int, Any]]:
    """[(on tick, off tick, the note_on)] of a track's events [(tick, message)], in the order the notes end. A pitch
    struck again before or as it ends is another note: each note_off ends the strike that has sounded longest, and a
    strike that is never ended is no note (as Score.from_midi reads a file)."""
    from .._score_io import _paired

    ev = [(t, m) for t, m in events if m.type in ("note_on", "note_off")]
    struck: dict[int, list[tuple[int, bool]]] = {}
    for i, (_, m) in enumerate(ev):  # places in `ev` stand in for ticks: they are in time order
        struck.setdefault(m.channel * 128 + m.note, []).append((i, m.type == "note_on" and m.velocity > 0))
    return [(ev[a][0], ev[b][0], ev[a][1]) for a, b, _ in _paired(struck)]


def timed(track: Any) -> list[tuple[int, Any]]:
    """A mido track's messages with the tick each comes at."""
    out, tick = [], 0
    for m in track:
        tick += m.time
        out.append((tick, m))
    return out


def tempo_changes(mid: Any) -> list[tuple[int, int]]:
    """[(tick, microseconds a beat)] of a mido file, from tick 0 on: 120 BPM until a first change that comes later."""
    changes = sorted(
        ((t, m.tempo) for tr in mid.tracks for t, m in timed(tr) if m.type == "set_tempo"), key=lambda c: c[0]
    )
    return changes if changes and changes[0][0] == 0 else [(0, 500000), *changes]


def beat_clock(mid: Any) -> tuple[Callable[[float], float], Callable[[float, float], float]]:
    """(beat, span) of a mido file: a tick as a beat, and the beats between two ticks. In a file at one tempo
    these are ticks / ticks per beat, as written. In a file that changes tempo they are real time counted in
    beats of the first tempo (MidiFile.beats), so what is read from the file (band layers, flourishes, a melody)
    stays in time with a song sung at that one tempo, where ticks alone drift apart from it after the change."""
    tpb = mid.ticks_per_beat
    changes = tempo_changes(mid)
    if len({us for _, us in changes}) == 1:
        return (lambda tick: tick / tpb), (lambda a, b: (b - a) / tpb)
    first = changes[0][1]
    ticks = [t for t, _ in changes]
    at = [0.0]  # beats of the first tempo at each change
    for (t0, us), (t1, _) in zip(changes, changes[1:]):
        at.append(at[-1] + (t1 - t0) / tpb * us / first)

    def beat(tick: float) -> float:
        i = bisect.bisect_right(ticks, tick) - 1
        return round(at[i] + (tick - ticks[i]) / tpb * changes[i][1] / first, 9)

    return beat, (lambda a, b: beat(b) - beat(a))


@dataclass
class Played:
    start: float  # seconds
    dur: float
    note: int
    velocity: int
    program: int = 0
    gain: float = 1.0  # channel volume x expression
    pan: float | None = None  # -1..1 when the file sets one
    bend: list[tuple[float, float]] = field(default_factory=list)  # (seconds after the start, semitones)


class MidiFile:
    def __init__(self, path: Path | str):
        import mido

        mid = mido.MidiFile(str(path), clip=True)
        self.tpb, self.type = mid.ticks_per_beat, mid.type
        self.tempos: list[tuple[int, int]] = []  # (tick, microseconds per beat)
        raw = []
        for tr in mid.tracks:
            tick, ev = 0, []
            for m in tr:
                tick += m.time
                if m.type == "set_tempo":
                    self.tempos.append((tick, m.tempo))
                elif not m.is_meta and hasattr(m, "channel"):
                    ev.append((tick, m))
            raw.append((tr.name, ev))
        self.tempos.sort(key=lambda t: t[0])
        if not self.tempos or self.tempos[0][0] > 0:
            self.tempos.insert(0, (0, 500000))
        sounding = [(name, ev) for name, ev in raw if any(m.type == "note_on" for _, m in ev)]
        channels = sorted({m.channel for _, ev in sounding for _, m in ev if m.type == "note_on"})
        if len(sounding) == 1 and len(channels) > 1:  # one track holds every instrument: one track per channel
            name, ev = sounding[0]
            self.tracks = [(f"{name} ch{c + 1}".strip(), [(t, m) for t, m in ev if m.channel == c]) for c in channels]
        else:
            self.tracks = raw

    @property
    def bpm(self) -> float:
        return 60_000_000 / self.tempos[0][1]

    @property
    def tempo_changes(self) -> int:
        return sum(1 for (_, a), (_, b) in zip(self.tempos, self.tempos[1:]) if a != b)

    def seconds(self, tick: float) -> float:
        s, (last, tempo) = 0.0, self.tempos[0]
        for t, new in self.tempos[1:]:
            if t >= tick:
                break
            s += (t - last) * tempo / 1e6 / self.tpb
            last, tempo = t, new
        return s + (tick - last) * tempo / 1e6 / self.tpb

    def beats(self, tick: float) -> float:
        """Time in beats of the first tempo: a score at one tempo keeps every note at its real time."""
        return round(self.seconds(tick) * self.bpm / 60, 9)

    @cached_property
    def length(self) -> float:
        return max((self.seconds(t) for _, ev in self.tracks for t, _ in ev), default=0.0)

    def channel(self, track: int) -> int | None:
        return next((m.channel for _, m in self.tracks[track][1] if m.type == "note_on"), None)

    def spans(self, track: int) -> list[tuple[int, int, int]]:
        """[(note, on tick, off tick)] of a track."""
        return [(m.note, a, b) for a, b, m in paired(self.tracks[track][1]) if b > a]

    def played(self, track: int) -> list[Played]:
        """The track's notes with everything the channel does to them."""
        out: list[Played] = []
        on: dict[int, list[Played]] = {}
        held: list[Played] = []  # released keys the pedal still holds
        program, volume, expr, pan, pedal, bend, bend_range = 0, 100, 127, None, False, 0.0, 2.0
        rpn = (127, 127)
        for tick, m in self.tracks[track][1]:
            t = self.seconds(tick)
            if m.type == "program_change":
                program = m.program
            elif m.type == "pitchwheel":
                bend = m.pitch / 8192 * bend_range
                for p in [x for ps in on.values() for x in ps] + held:
                    p.bend.append((t - p.start, bend))
            elif m.type == "control_change":
                c, v = m.control, m.value
                if c == 7:
                    volume = v
                elif c == 11:
                    expr = v
                elif c == 10:
                    pan = (v - 64) / 64
                elif c == 101:
                    rpn = (v, rpn[1])
                elif c == 100:
                    rpn = (rpn[0], v)
                elif c == 6 and rpn == (0, 0):
                    bend_range = float(v)
                elif c == 64:
                    pedal = v >= 64
                    if not pedal:
                        for p in held:
                            p.dur = max(0.03, t - p.start)
                        held = []
            elif m.type == "note_on" and m.velocity > 0:
                for p in [h for h in held if h.note == m.note]:  # struck again under the pedal
                    p.dur = max(0.03, t - p.start)
                    held.remove(p)
                p = Played(
                    t,
                    0.03,
                    m.note,
                    m.velocity,
                    program,
                    volume / 100 * (expr / 127),
                    pan,
                    [(0.0, bend)] if bend else [],
                )
                on.setdefault(m.note, []).append(p)
                out.append(p)
            elif m.type in ("note_off", "note_on") and on.get(m.note):
                p = on[m.note].pop(0)
                p.dur = max(0.03, t - p.start)
                if pedal:
                    held.append(p)
        for p in held + [x for ps in on.values() for x in ps]:
            p.dur = max(p.dur, self.length - p.start)
        return out
