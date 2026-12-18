"""UTAU scores (.ust) as Toki scores.

A UST is written for a voicebank, and what is in its lyric field is the bank's sample names, not words: VCV
aliases ("a か"), pitch suffixes ("か D4"), breath samples (息, br2), a lone consonant that only cuts the note
before it (t, k), a vowel's release ("a R").  Toki sings syllables, so each of those is read as what it means.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .errors import ScoreError

TICKS = 480  # a UST's ticks a beat
_SUFFIX = re.compile(r"\s*[A-G]#?\d$")
_BREATH = re.compile(r"^(息|ブレス|breath|br\d*|AP)$", re.IGNORECASE)
_STOP = {"t", "k", "x", "'", "っ", "ッ", "cl", "q"}
_REST = {"", "R", "r", "-", "pau", "sil", "SP"}
HOLD = "+"  # what syllable() gives for a note that only carries the syllable before it into the next consonant


def syllable(raw: str) -> str:
    """A UST lyric as what Toki sings: a kana syllable, "AP" (a breath), "っ" (a stop that cuts the note before
    it) or "" (a rest)."""
    from ._score_io import romaji_to_kana
    from ._text import kata_to_hira

    ly = _SUFFIX.sub("", raw.strip())
    parts = ly.split()
    ly = parts[-1] if parts else ""  # "a か" (a VCV alias) is か; "a R" (a vowel's release) is a rest
    if _BREATH.match(ly):
        return "AP"
    lone = ly.isascii() and ly.isalpha() and not set(ly.lower()) & set("aiueo")
    if len(parts) > 1 and lone and ly not in _STOP and ly not in _REST:
        return HOLD  # "a s", "a n" (a CVVC bank's vowel-to-consonant sample): the syllable before it goes on
    if ly in _REST:
        return ""
    if ly in _STOP:
        return "っ"
    return kata_to_hira(romaji_to_kana(ly))


def read(path: str | Path) -> tuple[list[tuple[int, int, int, str]], list[tuple[float, float]]]:
    """A UST's sung notes [(start tick, ticks, pitch, syllable)] and its tempo changes [(beat, bpm)]."""
    data = Path(path).read_bytes()
    text = None
    for enc in ("utf-8", "cp932", "cp949"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or "[#" not in text:
        raise ScoreError(f"{path}: not a UST")
    notes: list[tuple[int, int, int, str]] = []
    tempos: list[tuple[float, float]] = []
    now = 0
    for tag, body in re.findall(r"\[#([^\]]+)\]([^\[]*)", text):
        kv = dict(line.split("=", 1) for line in body.splitlines() if "=" in line)
        if "Tempo" in kv and (tag == "SETTING" or tag.isdigit()):
            try:
                tempos.append((now / TICKS, float(kv["Tempo"].replace(",", "."))))
            except ValueError:
                raise ScoreError(f"{path}: bad tempo {kv['Tempo']!r}") from None
        if not tag.isdigit():
            continue
        try:
            length, pitch = int(float(kv["Length"])), int(kv.get("NoteNum", 60))
        except (KeyError, ValueError):
            raise ScoreError(f"{path}: note #{tag} has no length or pitch") from None
        ly = syllable(kv.get("Lyric", ""))
        if ly == HOLD:
            if notes and notes[-1][0] + notes[-1][1] == now and notes[-1][3] != "AP":
                s0, n0, p0, l0 = notes[-1]
                notes[-1] = (s0, n0 + length, p0, l0)
            now += length
            continue
        if ly == "っ" and notes and notes[-1][0] + notes[-1][1] == now and notes[-1][3] != "AP":
            s0, n0, p0, l0 = notes[-1]  # the stop belongs to the syllable before it (あ + t -> あっ)
            notes[-1] = (s0, n0 + length, p0, l0 if l0.endswith("っ") else l0 + "っ")
        elif ly and ly != "っ":
            notes.append((now, length, pitch, ly))
        now += length
    if not notes:
        raise ScoreError(f"{path}: no notes")
    return notes, tempos


def shape(
    notes: list[tuple[int, int, int, str]], *, shortest: int, through: int, breath: int
) -> list[tuple[int, int, int, str]]:
    """shortest: a syllable shorter than this (ticks) takes the difference from the note it follows (a bank's
    clipped 15-tick く is its k alone; no voice sings a syllable in that).  through: a gap of up to this many
    ticks inside a line is sung through (the note before it is held), because a bank's samples overlap where a
    singer would stop dead and start again.  breath: a breath shorter than this grows back into the rest before
    it, or is left out if there is no room."""
    start = [n[0] for n in notes]
    ticks = [n[1] for n in notes]
    for i, n in enumerate(notes):
        if i and n[3] != "AP" and ticks[i] < shortest:
            need = shortest - ticks[i]
            if start[i - 1] + ticks[i - 1] == start[i] and ticks[i - 1] - need >= 2 * shortest:
                ticks[i - 1] -= need
                start[i] -= need
                ticks[i] = shortest
    kept: list[int] = []
    for i, n in enumerate(notes):
        if n[3] == "AP" and ticks[i] < breath:
            room = start[i] - (start[kept[-1]] + ticks[kept[-1]] if kept else 0)
            grow = min(breath - ticks[i], max(0, room))
            start[i], ticks[i] = start[i] - grow, ticks[i] + grow
            if ticks[i] < breath:
                continue
        kept.append(i)
    for a, b in zip(kept, kept[1:]):
        if notes[a][3] != "AP" and 0 < start[b] - start[a] - ticks[a] <= through:
            ticks[a] = start[b] - start[a]
    return [(start[i], ticks[i], notes[i][2], notes[i][3]) for i in kept]


def load(cls: Any, Note: Any, path: str | Path, *, shortest: float, through: float, breath: float) -> Any:
    """Score.from_ust (cls: Score, Note: Note); the three lengths are in beats."""
    from ._score_io import tempo_map

    notes, tempos = read(path)
    notes = shape(notes, shortest=round(shortest * TICKS), through=round(through * TICKS), breath=round(breath * TICKS))
    out: list[Any] = []
    pos = 0
    for start, ticks, pitch, ly in notes:
        if start > pos:
            out.append(Note.rest((start - pos) / TICKS))
        out.append(Note.breath(ticks / TICKS) if ly == "AP" else Note(ly, pitch, ticks / TICKS))
        pos = start + ticks
    return cls(out, tempo_map(tempos))
