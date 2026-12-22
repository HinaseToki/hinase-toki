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
    curves:
      pitch: {points: [[12.0, 0], [12.4, 80]], unit: cents, mode: add, interp: linear}
    phrase_seeds: {3: 9}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ._audio import midi_to_note
from .errors import ScoreError
from .score import Curve, Note, Score

# how to sing it, and what an OpenUtau project it came from says (its singer and phonemizer, the phoneme starts
# moved by hand: hinase_toki.openutau keeps them)
META = ("voice", "seed", "feel", "options", "rules", "lyrics", "time_signatures", "openutau_track", "openutau_offsets")


def _note(row: Any, i: int) -> Note:
    if not isinstance(row, list) or len(row) < 3:
        raise ScoreError(f"notes[{i}]: [lyric, NOTE, beats, {{expression}}]")
    lyric, pitch, beats = str(row[0]), row[1], float(row[2])
    extra = dict(row[3]) if len(row) > 3 and row[3] else {}
    if True in extra:  # a bare `on:` is YAML's true: the soft onset is meant
        extra["on"] = extra.pop(True)
    if lyric in ("-", "R"):
        return Note.rest(beats)
    if lyric == "AP":
        return Note.breath(beats)
    phonemes = extra.pop("phonemes", None)
    ph_len = extra.pop("ph_len", None)
    try:
        return Note(lyric, pitch, beats, phonemes=phonemes, ph_len=ph_len, **{k: float(v) for k, v in extra.items()})
    except (TypeError, ValueError) as e:
        raise ScoreError(f"notes[{i}]: {e}") from None


def load(path: Path) -> Score:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ScoreError(f"{path}: {e}") from None
    unknown = set(raw) - {"tempo", "notes", "curves", "phrase_seeds", *META}
    if unknown:
        raise ScoreError(f"{path}: unknown keys {sorted(unknown)}")
    tempo = raw.get("tempo")
    if isinstance(tempo, list):
        tempo = [(float(b), float(bpm)) for b, bpm in tempo]
    score = Score([_note(r, i) for i, r in enumerate(raw.get("notes") or [])], tempo)
    for lane, c in (raw.get("curves") or {}).items():
        if not isinstance(c, dict) or "points" not in c:
            raise ScoreError(f"{path}: curve {lane!r} needs points: [[seconds, value], ...]")
        score.curves[str(lane)] = Curve(
            [tuple(p) for p in c["points"]],
            unit=c.get("unit", ""),
            mode=c.get("mode", "add"),
            interp=c.get("interp", "linear"),
        )
    score.phrase_seeds = {int(k): int(v) for k, v in (raw.get("phrase_seeds") or {}).items()}
    score.meta = {k: raw[k] for k in META if k in raw}
    return score


def save(score: Score, path: Path) -> None:
    notes: list[list[Any]] = []
    for n in score:
        if n.is_rest:
            notes.append(["-", 0, n.beats])
            continue
        if n.lyric == "AP" and n.midi is None:
            notes.append(["AP", 0, n.beats])
            continue
        extra: dict[str, Any] = dict(n.expr)
        if n.phonemes:
            extra["phonemes"] = list(n.phonemes)
        if n.ph_len:
            extra["ph_len"] = list(n.ph_len)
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
    Path(path).write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
