"""Score input: MIDI melodies with lyrics, tempo lines of the .txt format, kana as sung syllables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ScoreError


def from_midi(cls: Any, Note: Any, path: str | Path, track: int | None, lyrics: str) -> Any:
    """Score.from_midi (cls: Score, Note: Note)."""
    import mido

    from ._text import hangul_to_kana

    mid = mido.MidiFile(str(path))
    tracks = [i for i, tr in enumerate(mid.tracks) if any(m.type == "note_on" and m.velocity for m in tr)]
    if not tracks:
        raise ScoreError(f"{path}: no notes")
    tr = mid.tracks[track if track is not None else tracks[0]]
    tpb, tick, on, notes_t = mid.ticks_per_beat, 0, {}, []
    tempos: list[tuple[float, float]] = []
    for tr2 in mid.tracks:
        t2 = 0
        for m in tr2:
            t2 += m.time
            if m.type == "set_tempo":
                tempos.append((t2 / tpb, mido.tempo2bpm(m.tempo)))
    for m in tr:
        tick += m.time
        if m.type == "note_on" and m.velocity:
            on[m.note] = tick
        elif m.type in ("note_off", "note_on") and m.note in on:
            notes_t.append((on.pop(m.note), tick, m.note))
    notes_t.sort()
    syl = syllables(hangul_to_kana(lyrics))
    out: list[Note] = []
    pos = 0
    for i, (a, b, midi) in enumerate(notes_t):
        if a > pos:
            out.append(Note.rest((a - pos) / tpb))
        out.append(Note(syl[i] if i < len(syl) else "ー", midi, (b - a) / tpb))
        pos = b
    return cls(out, tempo_map(tempos))


def tempo_map(changes: list[tuple[float, float]]) -> float | list[tuple[float, float]]:
    """A MIDI file's tempo changes [(beat, bpm)] as a Score's tempo: the last change at a beat wins, a file that
    names no tempo at beat 0 starts at MIDI's 120, and changes that change nothing are dropped."""
    at: dict[float, float] = {0.0: 120.0}
    for beat, bpm in changes:  # in file order: a later event at the same beat replaces the earlier
        at[beat] = bpm
    out: list[tuple[float, float]] = []
    for beat, bpm in sorted(at.items()):
        if not out or out[-1][1] != bpm:
            out.append((beat, bpm))
    return out if len(out) > 1 else out[0][1]


def tempo_lines(text: str) -> float | list[tuple[float, float]] | None:
    """`tempo: 120` and, for later changes, `tempo: 140 at 32` (beats)."""
    out: list[tuple[float, float]] = []
    for line in text.splitlines():
        if line.lower().startswith("tempo:"):
            v = line.split(":", 1)[1].split()
            try:
                out.append((float(v[2]) if len(v) >= 3 and v[1] == "at" else 0.0, float(v[0])))
            except (IndexError, ValueError):
                raise ScoreError(f"bad tempo line {line!r}") from None
    if not out:
        return None
    return out[0][1] if len(out) == 1 else out


_SMALL = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮっッー")


def syllables(text: str) -> list[str]:
    """Kana as sung syllables: small kana and っ join the syllable before."""
    out: list[str] = []
    for c in text:
        if c.isspace() or c in "、。！？!?・「」『』,.":
            continue
        if out and c in _SMALL:
            out[-1] += c
        else:
            out.append(c)
    return out
