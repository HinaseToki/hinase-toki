"""Score rules applied before singing, as a cover sings (each from a listening test or a measurement).

- sokuon: a small っ the score leaves out (UST lyrics often do: なて for なって) put back on the note before the
  geminate, where the song's lyrics (kana) have it; the voice then sings a short stop there;
- devoice: a short き/く/し/す/ち/つ/ひ/ふ/ぴ/ぷ before a voiceless onset (k s sh t ch ts h f p), or く before わ,
  whispered (voi, br): Japanese devoices that i/u (ぼくは bo(k)wa, なくて na(k)te); sung full it sounds foreign.
  Only below `devoice_top` (a MIDI number, default 72 = C5): a note at or above it stays voiced, because a
  whispered syllable on a high chorus note is a hole in the line (five covers, 2026-12-17). devoice_top: null
  whispers at any pitch, as before 16.0;
- center_long: notes of that many seconds or more kept on pitch (center=.35); centring every note fights the
  glides of fast ones, while long ones sagged;
- flat_long: notes of that many seconds or more held level (flat=1): long high notes otherwise sank a few
  semitones halfway, in every seed.

Each rule only adds to a note's lyric (っ) or expression, never moves or retimes a note.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Mapping
from typing import Any

from ._score import Note
from ._text import AS_SUNG

RULES = ("sokuon", "devoice", "devoice_br", "devoice_top", "center_long", "flat_long")
DEVOICE_TOP = 72  # C5: notes at or above it are never whispered

DEVOICE = set("きくしすちつひふぴぷ")
VOICELESS = ("k", "s", "t", "c", "h", "f", "p")
SAME = {**AS_SUNG, "ゐ": "い", "ゑ": "え"}  # the particles as sung, old kana as now


def _sung(notes: list[Note]) -> list[int]:
    return [i for i, n in enumerate(notes) if n.sung]


def restore_sokuon(notes: list[Note], lyrics: str) -> list[str]:
    """っ from the lyrics (kana, any line breaks) appended to the notes before a geminate where the score left it out.
    Returns the notes changed (their new lyrics)."""

    def norm(c: str) -> str:
        return SAME.get(c, c)

    text = [c for c in lyrics if not c.isspace() and c not in "ー「」『』、。！？!?…・ "]
    ref: list[str] = []
    small: list[bool] = []  # the lyrics without っ, and where one followed
    for c in text:
        if c in "っッ":
            if small:
                small[-1] = True
            continue
        ref.append(norm(c))
        small.append(False)
    idx = _sung(notes)
    chars = [(k, norm(c)) for k, i in enumerate(idx) for c in notes[i].lyric if c not in "っッー"]
    sm = difflib.SequenceMatcher(a=ref, b=[c for _, c in chars], autojunk=False)
    changed = []
    for a, b, size in sm.get_matching_blocks():
        for d in range(size):
            k = chars[b + d][0]
            last = b + d + 1 >= len(chars) or chars[b + d + 1][0] != k  # the note's last sung character
            n = notes[idx[k]]
            if small[a + d] and last and not n.lyric.endswith(("っ", "ッ")) and k + 1 < len(idx):
                n.lyric += "っ"
                changed.append(n.lyric)
    return changed


def _seconds(n: Note, beat: float) -> float:
    """A note's length as the rules see it. In a style (revision 2) the length the score gives it, to the
    microsecond as the performance reads it: a few ms of lateness, drawn from the seed, must not decide whether a
    note is whispered. Otherwise the length it is sung with."""
    if n.expr.get("rev", 1) < 2:
        return n.beats * beat
    return round((n.beats if n.written is None else n.written) * beat, 6)


def devoice(
    notes: list[Note],
    beat: float,
    read: Callable[[str], list[str]],
    longest: float = 0.25,
    voi: float = -30.0,
    br: float = 6.0,
    top: int | None = DEVOICE_TOP,
) -> list[str]:
    """voi (and br) on the short morae Japanese devoices (see the module doc). read: kana -> phonemes. top: notes
    at this MIDI number or above stay voiced (None: no limit). Returns '<this><next>' for each note marked."""
    marked = []
    for a, b in zip(notes, notes[1:]):
        if (
            a.midi is None
            or b.midi is None
            or a.lyric not in DEVOICE
            or "voi" in a.expr
            or _seconds(a, beat) > longest
            or (top is not None and a.midi >= top)
            or not b.lyric
            or b.lyric == "AP"
        ):
            continue
        onset = read(b.lyric)[0]
        if onset.startswith(VOICELESS) or (a.lyric == "く" and b.lyric == "わ"):
            a.expr["voi"] = voi
            a.expr.setdefault("br", br)
            marked.append(a.lyric + b.lyric)
    return marked


def long_notes(
    notes: list[Note], beat: float, center_from: float | None = 0.4, flat_from: float | None = 1.0
) -> tuple[int, int]:
    """center=.35 on notes of center_from s or more, flat=1 on notes of flat_from s or more (a note's own marks
    kept). Returns (centred, held level)."""
    c = f = 0
    for n in notes:
        if n.midi is None:
            continue
        sec = _seconds(n, beat)
        if center_from is not None and sec >= center_from and "center" not in n.expr:
            n.expr["center"] = 0.35
            c += 1
        if flat_from is not None and sec >= flat_from and "flat" not in n.expr:
            n.expr["flat"] = 1.0
            f += 1
    return c, f


def apply(
    notes: list[Note],
    beat: float,
    read: Callable[[str], list[str]],
    settings: Mapping[str, Any],
    lyrics: str | None = None,
) -> dict[str, int]:
    """The rules turned on in settings (sokuon, devoice with devoice_br and devoice_top, center_long, flat_long), in
    place. read: kana -> phonemes; lyrics: the song's lyrics in kana (sokuon needs them). What a rule writes on a
    note is marked as the engine's (`Note.auto`), not a person's."""
    info: dict[str, int] = {}
    was = [set(n.expr) for n in notes]
    if settings.get("sokuon") and lyrics:
        info["sokuon"] = len(restore_sokuon(notes, lyrics))
    if settings.get("devoice") is not None:
        info["devoiced"] = len(
            devoice(
                notes,
                beat,
                read,
                voi=settings["devoice"],
                br=settings.get("devoice_br", 6.0),
                top=settings.get("devoice_top", DEVOICE_TOP),
            )
        )
    if settings.get("center_long") is not None or settings.get("flat_long") is not None:
        info["centred"], info["held_level"] = long_notes(
            notes, beat, settings.get("center_long"), settings.get("flat_long")
        )
    for n, old in zip(notes, was):
        if len(n.expr) != len(old):
            n.auto = n.auto | (set(n.expr) - old)
    return info
