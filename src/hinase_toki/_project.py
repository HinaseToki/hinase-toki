"""`.toki.yaml`: a whole project in one file, nothing lost: notes with every expression, phonemes and lengths,
the tempo map, curves, phrase seeds, and how to sing it (voice, seed, options, rules, lyrics).

    tempo: 120                     # or [[0, 120], [32, 140]]
    voice: toki-1.6
    seed: 1
    feel: lead:0.7                 # how `toki render` performs it (a manner, plain, or a .feel.yaml)
    options: {vowel_br: -6}
    rules: {devoice: false}
    lyrics: かぜがふいて
    notes:
      - [か, A4, 1, {vib: 0.3}]
      - [-, 0, 0.5]
      - [ら, C5, 1, {phonemes: [r, a], ph_len: [0.04, null]}]
      - [あ, D5, 2, {ten: -1.5, auto: [ten]}]   # auto: which of br, voi and ten the performance wrote, not a person
      - [い, D5, 0.98, {rev: 2, written: 1}]     # written: its length before a style moved it (the score rules' one)
    curves:
      pitch: {points: [[12.0, 0], [12.4, 80]], unit: cents, mode: add, interp: linear}
    phrase_seeds: {3: 9}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from . import _limits, _yaml, styles
from ._audio import midi_to_note
from ._score import WRITTEN, written_beats
from .errors import ScoreError
from .score import Curve, Note, Score

# how to sing it, and what an OpenUtau project it came from says (its singer and phonemizer, the phoneme starts
# moved by hand: hinase_toki.openutau keeps them), and the voice's options
# the style it was performed in asked for (`style_options`: hinase_toki.styles.OPTIONS)
META: tuple[str, ...] = (
    "voice",
    "seed",
    "feel",
    "options",
    "rules",
    "lyrics",
    "time_signatures",
    "openutau_track",
    "openutau_offsets",
    styles.OPTIONS,
)

# the expression whose mark "the performance wrote this, not a person" is kept with the note (`auto`): what the
# warning of a score that leaves the trained range reads, so a performance saved and sung again is as quiet as it
# was from memory. A value changed by hand in the file is a person's once its key is taken out of the list.
AUTO = tuple(_limits.KEYS.values())
STYLED = ("vel",)  # a style's note (rev: 2) keeps the mark of these too: what a style wrote is held to a range


def _marked(note: Note) -> tuple[str, ...]:
    """The expression whose mark is kept with this note."""
    return (*AUTO, *STYLED) if note.expr.get("rev", 1) >= 2 else AUTO


def _note(row: Any, i: int) -> Note:
    if not isinstance(row, list) or len(row) < 3:
        raise ScoreError(f"notes[{i}]: [lyric, NOTE, beats, {{expression}}]")
    if len(row) > 3 and row[3] and not isinstance(row[3], dict):
        raise ScoreError(f"notes[{i}]: its expression is {row[3]!r} (a mapping: {{vib: 0.3}})")
    extra = dict(row[3]) if len(row) > 3 and row[3] else {}
    try:
        lyric, pitch, beats = str(row[0]), row[1], float(row[2])
        written = extra.pop(WRITTEN, None)
        if written is not None:
            written = written_beats(written)
        if lyric in ("-", "R"):
            return Note.rest(beats)._as_written(written)
        if lyric == "AP":
            return Note.breath(beats)._as_written(written)
        phonemes = extra.pop("phonemes", None)
        ph_len = extra.pop("ph_len", None)
        auto = extra.pop("auto", None) or []
        if not isinstance(auto, list) or not all(isinstance(k, str) for k in auto):
            raise ScoreError(f"auto: {auto!r} (the keys the performance wrote: [ten, voi])")
        note = Note(lyric, pitch, beats, phonemes=phonemes, ph_len=ph_len, **{k: float(v) for k, v in extra.items()})
        return note._by_engine(k for k in auto if k in _marked(note))._as_written(written)
    except (TypeError, ValueError) as e:  # a ScoreError is a ValueError: the note's own is named by its row too
        raise ScoreError(f"notes[{i}]: {e}") from None


# what each key that says how to sing it holds (a wrong one is said where the file is read, not where it is used)
_KINDS: dict[str, tuple[type, ...]] = {"voice": (str,), "lyrics": (str,), "seed": (int,), "options": (dict,)}
_KINDS.update(rules=(bool, dict), time_signatures=(list,), openutau_track=(dict,), openutau_offsets=(dict,))


def _checked(raw: Any) -> dict[str, Any]:
    """The file's mapping with its values shaped as this module's doc says, or a ScoreError that says which is
    not."""
    if not isinstance(raw, dict):
        raise ScoreError("not a project (a mapping: tempo, notes, ...)")
    unknown = {str(k) for k in raw} - {"tempo", "notes", "curves", "phrase_seeds", *META}
    if unknown:
        raise ScoreError(f"unknown keys {sorted(unknown)}")
    for key, kinds in _KINDS.items():
        value = raw.get(key)
        if value is not None and (not isinstance(value, kinds) or (isinstance(value, bool) and bool not in kinds)):
            raise ScoreError(f"{key}: {value!r} (expected {' or '.join(k.__name__ for k in kinds)})")
    for key, kind, what in (("notes", list, "a list of [lyric, NOTE, beats]"), ("curves", dict, "{lane: {points}}")):
        if raw.get(key) is not None and not isinstance(raw[key], kind):
            raise ScoreError(f"{key}: {raw[key]!r} ({what})")
    return raw


def _tempo(tempo: Any) -> Any:
    if tempo is None or (isinstance(tempo, (int, float)) and not isinstance(tempo, bool)):
        return tempo
    try:
        return [(float(b), float(bpm)) for b, bpm in tempo]
    except (TypeError, ValueError):
        raise ScoreError(f"tempo: {tempo!r} (beats per minute, or [[beat, bpm], ...])") from None


def _curve(lane: Any, c: Any) -> Curve:
    if not isinstance(c, dict) or "points" not in c:
        raise ScoreError(f"curve {lane!r} needs points: [[seconds, value], ...]")
    try:
        points = [(float(t), float(v)) for t, v in c["points"]]
    except (TypeError, ValueError):
        raise ScoreError(f"curve {lane!r}: points {c['points']!r} ([[seconds, value], ...])") from None
    return Curve(points, unit=c.get("unit", ""), mode=c.get("mode", "add"), interp=c.get("interp", "linear"))


def load(path: Path) -> Score:
    try:
        raw = _yaml.load(Path(path).read_text(encoding="utf-8")) or {}  # a key written `on` is the word
    except yaml.YAMLError as e:
        raise ScoreError(f"{path}: {e}") from None
    try:
        raw = _checked(raw)
        score = Score([_note(r, i) for i, r in enumerate(raw.get("notes") or [])], _tempo(raw.get("tempo")))
        for lane, c in (raw.get("curves") or {}).items():
            score.curves[str(lane)] = _curve(lane, c)
        try:
            score.phrase_seeds = {int(k): int(v) for k, v in (raw.get("phrase_seeds") or {}).items()}
        except (AttributeError, TypeError, ValueError):
            raise ScoreError(f"phrase_seeds: {raw['phrase_seeds']!r} ({{phrase: seed}})") from None
    except ScoreError as e:
        raise ScoreError(f"{path}: {e}") from None
    score.meta = {k: raw[k] for k in META if k in raw}
    if styles.OPTIONS in raw:
        try:
            score.meta[styles.OPTIONS] = styles.kept_options(raw[styles.OPTIONS])
        except ScoreError as e:
            raise ScoreError(f"{path}: {styles.OPTIONS}: {e}") from None
    return score


def save(score: Score, path: Path) -> None:
    notes: list[list[Any]] = []
    styled = any(n._styled for n in score)
    for n in score:
        moved = {WRITTEN: n._written} if styled and n._written is not None else {}
        if n.is_rest or (n.lyric == "AP" and n.midi is None):
            notes.append(["-" if n.is_rest else "AP", 0, n.beats, *([moved] if moved else [])])
            continue
        extra: dict[str, Any] = {**n.expr, **moved}
        if n.phonemes:
            extra["phonemes"] = list(n.phonemes)
        if n.ph_len:
            extra["ph_len"] = list(n.ph_len)
        auto = sorted(n._auto & set(_marked(n)))
        if auto:
            extra["auto"] = auto
        row: list[Any] = [n.lyric, midi_to_note(n.midi) if n.midi is not None else 0, n.beats]
        if extra:
            row.append(extra)
        notes.append(row)
    tempo: Any = score.tempo if not isinstance(score.tempo, list) else [list(x) for x in score.tempo]
    out: dict[str, Any] = {"tempo": tempo, **{k: v for k, v in score.meta.items() if k in META}, "notes": notes}
    if score.curves:
        out["curves"] = {
            k: {"points": [list(p) for p in c.points], "unit": c.unit, "mode": c.mode, "interp": c.interp}
            for k, c in score.curves.items()
        }
    if score.phrase_seeds:
        out["phrase_seeds"] = dict(score.phrase_seeds)
    Path(path).write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
