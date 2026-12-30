"""Step 0 of a cover: the score made singable before anything is sung.

- legato: a rest inside a phrase shorter than `legato` s (a gap between MIDI notes) is added to the note before
  it, so the voice does not stop and start again;
- lending: a note shorter than its vowel's minimum plus the next note's leading consonants (sung in its time)
  takes time from the sung neighbour with the most to spare, at most `borrow` s and never below that neighbour's
  own need; a held vowel (ー) never lends and nothing crosses a phrase's rests;
- check: every lyric can be read by the voice's dictionary and has a vowel.

The song's length never changes; a note starts at most `borrow` s earlier or later.
"""

from __future__ import annotations

from typing import Callable

from .._score import read_text, tempo_words
from . import _en as en

HOLD = ("ー", "-")
Read = Callable[..., list[str]]


def note_lines(path) -> list[int]:
    """The score line (1-based) of each note engine.read_score reads from `path`."""
    out = []
    for i, line in enumerate(read_text(path).splitlines(), 1):
        p = line.split()
        if not p or line.lstrip().startswith("#") or p[0].rstrip(":").lower() in ("mode", "signature"):
            continue
        if tempo_words(line) is None:
            out.append(i)
    return out


def check(notes: list[en.Note], read: Read, lines: list[int] | None = None) -> list[str]:
    """Problems with the lyrics, by score line (lines: from note_lines; else the note's number, rests counted)."""
    out = []
    for i, n in enumerate(notes):
        if not n.sung or n.lyric in HOLD:
            continue
        where = f"line {lines[i]}" if lines and i < len(lines) else f"note {i + 1}"
        try:
            ph = read(n.lyric)
        except ValueError as e:
            out.append(f"{where} ({n.lyric}): {e}")
            continue
        if not any(p in en.VOWELS for p in ph):
            out.append(f"{where} ({n.lyric}): no vowel to sing")
    return out


def _consonants(n: en.Note | None, read: Read) -> float:
    """Seconds the leading consonants of n need (sung in the time of the note before it)."""
    if n is None or not n.sung or n.lyric in HOLD:
        return 0.0
    total = 0.0
    for p in read(n.lyric):
        if p in en.VOWELS:
            break
        total += max(en.MIN_CONS, en.MIN_DUR.get(p, 0.0))
    return total


def _own(n: en.Note, read: Read) -> float:
    if n.lyric in HOLD:
        return en.MIN_VOWEL
    head = next((p for p in read(n.lyric) if p in en.VOWELS), "a")
    return max(en.MIN_VOWEL, en.MIN_DUR.get(head, 0.0))


def tidy(
    notes: list[en.Note], beat: float, read: Read, legato: float = 0.06, borrow: float = 0.04, split: float = 1.0
) -> tuple[list[en.Note], dict]:
    """The tidied score (new Note objects) and what was done: {legato, borrowed, short (start s of notes still
    too short)}."""
    out: list[en.Note] = []
    joined = 0
    for k, n in enumerate(notes):
        inner = (
            n.midi is None
            and n.lyric == ""
            and out
            and out[-1].sung
            and k + 1 < len(notes)
            and notes[k + 1].sung
            and n.beats < split
            and n.beats * beat < legato
        )
        if inner:
            out[-1] = en.Note(out[-1].lyric, out[-1].midi, out[-1].beats + n.beats, dict(out[-1].expr))
            joined += 1
        else:
            out.append(n.copy())

    def need(i: int) -> float:
        nxt = out[i + 1] if i + 1 < len(out) else None
        return _own(out[i], read) + _consonants(nxt, read)

    lent, short = 0, []
    for i, n in enumerate(out):
        if not n.sung:
            continue
        lack = need(i) - n.beats * beat
        if lack <= 1e-9:
            continue
        budget = borrow
        sides = [j for j in (i - 1, i + 1) if 0 <= j < len(out) and out[j].sung and out[j].lyric not in HOLD]
        for j in sorted(sides, key=lambda j: -(out[j].beats * beat - need(j))):
            take = min(lack, budget, out[j].beats * beat - need(j))
            if take <= 1e-9:
                continue
            out[j].beats -= take / beat
            n.beats += take / beat
            lack -= take
            budget -= take
        lent += budget < borrow
        if lack > 1e-9:
            short.append(i)
    starts, t = [], 0.0  # after all lending: where each short note now starts
    for x in out:
        starts.append(t)
        t += x.beats * beat
    return out, {"legato": joined, "borrowed": lent, "short": [starts[i] for i in short]}
