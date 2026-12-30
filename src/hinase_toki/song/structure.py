"""A song's structure, read once: its bars (level, drums, voice, chord), its sections and how loud each is.

The harmony, the band's layers and a video each used to work this out for themselves, each a little differently;
here it is in one place and kept as cover/structure.json. The three older readings are carried as they were
(`loud_spans`, `energy`, `starts`), so what used them sounds the same.

Sections: before the first sung phrase `intro`, after the last `outro`, where nobody sings `inst`; a sung bar
is `chorus` where the MIDI's drums play (without a MIDI: where the band is at its loudest) and `verse` elsewhere.
A stretch under six seconds joins the one before it.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .._audio import SR, db, loud_threshold
from . import _en as en
from ._band_reading import chords, energy, midi_notes, midi_parts, section_starts

KINDS = ("intro", "verse", "chorus", "inst", "outro")
SHORT = 6.0  # seconds: a shorter stretch is no section of its own
LOUD = 0.66  # without a MIDI: a bar at this energy or over is the chorus


@dataclass
class Bar:
    start: float  # seconds
    db: float  # the band's level
    drums: bool
    sung: bool
    chord: tuple[int, str] | None


@dataclass
class Section:
    kind: str  # one of KINDS
    start: float
    end: float
    level: float  # 0..1 within the song


@dataclass
class Structure:
    beat: float
    beats_per_bar: float
    bars: list[Bar]
    sections: list[Section]
    loud_spans: list[tuple[float, float]]
    energy: list[float]  # per beat
    starts: list[float]  # where the band gets louder (bar starts, seconds)


def phrase_spans(notes: list[en.Note], beat: float) -> list[tuple[float, float]]:
    """The sung phrases (seconds)."""
    segs, _ = en.phrases(notes, beat)
    return [(s * beat, (s + sum(n.beats for n in ns)) * beat) for s, ns in segs]


def loud_spans(notes: list[en.Note], beat: float, band: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """The phrases (engine.phrases, seconds) where the band is loudest (core.audio.loud_threshold over the phrases'
    band levels)."""
    spans = phrase_spans(notes, beat)
    lv = []
    for a, b in spans:
        lv.append(db(band[int(a * sr) : int(b * sr)]))
    th = loud_threshold(lv)
    if th is None:  # no louder part to speak of: no harmony
        return []
    return [sp for sp, l in zip(spans, lv) if l >= th]


def _kinds(centres: np.ndarray, sung: list[tuple[float, float]], full: np.ndarray, bar: float) -> list[str]:
    """Each bar's kind (by its middle), short stretches joined to the one before."""
    if not sung:
        return ["inst"] * len(centres)
    first, last = sung[0][0], sung[-1][1]
    out = []
    for i, t in enumerate(centres):
        if t < first - 0.5:
            out.append("intro")
        elif t > last + 1.0:
            out.append("outro")
        elif not any(a - 1.0 <= t <= b + 1.0 for a, b in sung):
            out.append("inst")
        else:
            out.append("chorus" if full[i] else "verse")
    runs: list[list] = []
    for i, k in enumerate(out):
        if runs and runs[-1][2] == k:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, k])
    for j in range(1, len(runs)):
        a, b, k = runs[j]
        if (b - a) * bar < SHORT and k not in ("intro", "outro"):
            runs[j][2] = runs[j - 1][2]
    return [k for a, b, k in runs for _ in range(b - a)]


def read(
    notes: list[en.Note],
    beat: float,
    L: np.ndarray,
    R: np.ndarray,
    midi: Path | None = None,
    melody_track: int | None = None,
    beats_per_bar: float = 4.0,
) -> Structure:
    """The structure of a song from its score, its band (as it sounds) and, where there is one, its MIDI."""
    bar = beats_per_bar * beat
    total = max(len(L), 1) / SR
    n_bars = max(1, int(np.ceil(total / bar - 1e-9)))
    n_beats = max(1, int(np.ceil(total / beat - 1e-9)))
    en_beat = energy(L, R, beat, n_beats)
    sung = phrase_spans(notes, beat)
    drums = np.zeros(n_beats, bool)
    chord: list = [None] * n_beats
    if midi is not None:
        drums = midi_parts(midi, melody_track if melody_track is not None else -1, n_beats, beats_per_bar)[0]
        skip = {melody_track} if melody_track is not None else set()
        chord = chords(midi_notes(midi, skip)[0], n_beats)
    mono = (L + R) / 2
    bars, full = [], np.zeros(n_bars, bool)
    for i in range(n_bars):
        a, b = i * bar, (i + 1) * bar
        first = min(int(round(i * beats_per_bar)), n_beats - 1)  # a bar of 3.5 beats: 4 and 3 in turn
        beats = slice(first, max(first + 1, min(int(round((i + 1) * beats_per_bar)), n_beats)))
        has_drums = bool(drums[beats].any())
        full[i] = has_drums if midi is not None else bool(en_beat[beats].mean() >= LOUD)
        bars.append(
            Bar(
                start=round(a, 4),
                db=round(float(db(mono[int(a * SR) : int(b * SR)])), 2),
                drums=has_drums,
                sung=any(x < b and y > a for x, y in sung),
                chord=chord[beats.start],
            )
        )
    kinds = _kinds((np.arange(n_bars) + 0.5) * bar, sung, full, bar)
    sections: list[Section] = []
    for i, k in enumerate(kinds):
        if sections and sections[-1].kind == k:
            sections[-1].end = round(min(total, (i + 1) * bar), 4)
        else:
            sections.append(Section(k, round(i * bar, 4), round(min(total, (i + 1) * bar), 4), 0.0))
    for s in sections:
        a, b = int(round(s.start / beat)), max(int(round(s.start / beat)) + 1, int(round(s.end / beat)))
        s.level = round(float(en_beat[a:b].mean()), 3) if a < n_beats else 0.0
    return Structure(
        beat=beat,
        beats_per_bar=beats_per_bar,
        bars=bars,
        sections=sections,
        loud_spans=loud_spans(notes, beat, mono, SR),
        energy=[float(x) for x in en_beat],
        starts=[float(x) for x in section_starts(L, R, 4 * beat)],
    )


def spans(st: Structure, kind: str) -> list[tuple[float, float]]:
    """Where the song is of this kind (seconds)."""
    return [(s.start, s.end) for s in st.sections if s.kind == kind]


def save(st: Structure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclasses.asdict(st), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load(path: Path) -> Structure:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    bars = [Bar(**{**b, "chord": tuple(b["chord"]) if b["chord"] else None}) for b in d["bars"]]
    return Structure(
        beat=d["beat"],
        beats_per_bar=d["beats_per_bar"],
        bars=bars,
        sections=[Section(**s) for s in d["sections"]],
        loud_spans=[(a, b) for a, b in d["loud_spans"]],
        energy=list(d["energy"]),
        starts=list(d["starts"]),
    )
