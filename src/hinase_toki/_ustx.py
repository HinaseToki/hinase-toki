"""OpenUtau projects (`.ustx`): read into a Score, written from one.

Read: every voice part of one track (the first that has notes, or the one asked for), notes (rests in the gaps;
a note ``AP`` is a breath), lyrics (kana, romaji; ``-`` and whatever starts with ``+`` hold the vowel; a phonetic hint,
``か[k o]``, is sung in the lyric's place), phoneme overrides (each replaces the phoneme at its index), tuning (cents),
vibrato (its drift added to the pitch curve; its shift, which Toki has no key for, left out with a warning), pitch
drawn on a note (its pitch points, where they leave the note's own pitch: added to the pitch curve in cents, over the
note before from that note's pitch; the plain glide OpenUtau gives every note is the voice's own to sing), the tempo
map, time signatures, and these curves:

    OpenUtau  Toki lane     conversion (as OpenUtau's DiffSinger renderer reads them)
    PITD      pitch         cents, added to the model's pitch
    DYN       dynamics      value / 10 dB; -240, the bottom, is silence (-96 dB)
    BREC      breathiness   value x 0.12 dB (100 is 12 dB)
    VOIC      voicing       (value - 100) x 0.12 dB
    GENC      gender        -value x 12 / 5 / 100 (100 is 12 semitones down; the voice's range is 5)
    VELC      velocity      2 ^ ((value - 100) / 100), scaling
    TENC      tension       value / 20 (logit), added to the model's tension (a voice that takes tension)

A curve means what it means in OpenUtau: outside a part's points it is at its default (a Toki curve holds its
last value), so one that ends off the default is brought back to it a tick after its last point, and each part's
curve keeps to its part (where parts overlap, the curve of the part whose note is sung counts). A project saved
before ustx 0.6 has its one tempo and time signature at the top (`bpm`, `beat_per_bar`, `beat_unit`).

Written: one track, one part, the same mapping back; every note at the tick of the beat it starts on; a curve in
whole numbers within its range (OpenUtau's are ints), no two points on a tick, and one that ends off its default
held by a last point at the part's end (read back as the curve it was).
The track sings with the newest OpenUtau voicebank (Toki 1.5's)
(DiffSinger renderer, Japanese phonemizer), or with the singer and phonemizer of the .ustx the score was read from.
Lyrics the voicebank's dictionary has no entry for (っ, ー, two morae on one note), and lyrics sung with another number
of phonemes than they have, are written as the phonemes Toki sings them with (`k a cl`), the way OpenUtau's DiffSinger
phonemizer takes them, and read back as phonemes.
A round trip keeps notes, the dictionary's lyrics, phonemes, the tempo map and
`add`/linear curves (velocity: `scale`). A pitch curve that replaces the pitch (MIDI) is written as PITD cents
from the notes and comes back as an `add` curve; any other mode OpenUtau's curve has no place for is an error.
Phrase seeds have no place in a .ustx (.toki.yaml keeps them).
PITD bends OpenUtau's own base pitch, not Toki's, so the same values do not sound the same in both.
A note that starts before the note before it in its part has ended is left out, as OpenUtau leaves it out (it
marks it red), with a warning. Notes of parts that overlap, which OpenUtau sings together, are all kept: a score
sings one at a time, so a note is cut short where the next starts (left out when both start on the same tick), with
a warning. A whole project, every track and wave part, is read and written by hinase_toki.openutau.Project.
"""

from __future__ import annotations

import bisect
import math
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import _lanes
from ._score_io import romaji_to_kana
from ._text import kana_phonemes, last_vowel, read_dictionary
from ._ust import syllable
from .errors import ScoreError
from .hub import VOICEBANK
from .score import Curve, Note, Score

RESOLUTION = 480
# The newest OpenUtau voicebank (HF toki-X.Y: openutau/HinaseToki_X.Y.zip unpacks to this folder). It is Toki 1.5's,
# not the default voice's: Toki 1.6 ships no voicebank.
SINGER = "HinaseToki_" + VOICEBANK.split("-", 1)[1]
PHONEMIZER = "OpenUtau.Core.DiffSinger.DiffSingerJapanesePhonemizer"
_DICTIONARY: dict[str, list[str]] = {}


def singer_for(name: str) -> str:
    """The OpenUtau voicebank that sings for the voice ``name``: its own (``toki-1.4`` -> ``HinaseToki_1.4``) up to
    the newest voice that has one, :data:`SINGER` for a newer voice (toki-1.6 has none) or any other."""
    m = re.fullmatch(r"toki-(\d+)\.(\d+)", name)
    if not m:
        return SINGER
    newest = tuple(int(x) for x in VOICEBANK.split("-", 1)[1].split("."))
    return f"HinaseToki_{m[1]}.{m[2]}" if (int(m[1]), int(m[2])) <= newest else SINGER


def own_bank(name: str) -> str:
    """The voicebank `toki voicebank` makes of the voice ``name`` (``toki-1.6`` -> ``HinaseToki_1.6``)."""
    return "HinaseToki_" + name.split("-", 1)[1] if name.startswith("toki-") else name


def _dictionary() -> dict[str, list[str]]:
    """The Japanese dictionary the voicebank's dsdict is made from: one mora (or a vowel) per entry."""
    if not _DICTIONARY:
        _DICTIONARY.update(read_dictionary(Path(__file__).parent / "data" / "dictionary-ja.txt"))
    return _DICTIONARY


def _phoneme_set() -> set[str]:
    return {p for ph in _dictionary().values() for p in ph} | {"cl", "SP", "AP", "N"}


def _as_phonemes(lyric: str) -> list[str] | None:
    """A lyric written as space-separated phonemes (how a .ustx carries what the dictionary has no entry for)."""
    parts = lyric.split()
    return parts if parts and lyric.isascii() and all(p in _phoneme_set() for p in parts) else None


def _ustx_lyric(n: Note, prev: str) -> tuple[str, list[str] | None, list[str]]:
    """(lyric, phoneme overrides, phonemes sung) for OpenUtau's DiffSinger phonemizer, which knows only the
    dictionary's entries: anything else (っ, ー, two morae on a note) goes in as the phonemes Toki sings."""
    d = _dictionary()
    if n.lyric in d and (not n.phonemes or len(n.phonemes) == len(d[n.lyric])):
        sung = list(n.phonemes or d[n.lyric])  # an override replaces the lyric's phoneme at its index: it takes none
        return n.lyric, list(n.phonemes) if n.phonemes else None, sung  # away and adds none
    if n.phonemes:
        return " ".join(n.phonemes), None, list(n.phonemes)
    if n.lyric in ("ー", "-", "+"):
        return prev, None, [prev]
    try:
        ph = kana_phonemes(d, n.lyric, prev)
    except ValueError:
        return n.lyric, None, []
    return " ".join(ph), None, ph


Conv = Callable[[float], float]
MUTE = -240  # DYN's lowest value: silence in OpenUtau (RenderPhrase), not -24 dB
SILENCE = -96.0  # dB of dynamics it is read as
MUTED = -40.0  # dB of dynamics (or less) written as MUTE; between it and DYN's -23.9 dB a value is clipped
LANES: dict[str, tuple[str, str, str, Conv, Conv]] = {  # abbr: (lane, unit, mode, to_toki, from_toki)
    "pitd": ("pitch", "cents", "add", lambda y: y, lambda v: v),
    "dyn": ("dynamics", "dB", "add", lambda y: SILENCE if y <= MUTE else y / 10, lambda v: v * 10),
    "brec": ("breathiness", "dB", "add", lambda y: y * 0.12, lambda v: v / 0.12),
    "voic": ("voicing", "dB", "add", lambda y: (y - 100) * 0.12, lambda v: v / 0.12 + 100),
    "genc": ("gender", "", "add", lambda y: -y * 12 / 5 / 100, lambda v: -v * 100 * 5 / 12),
    "velc": ("velocity", "", "scale", lambda y: 2 ** ((y - 100) / 100), lambda v: 100 + 100 * math.log2(max(v, 1e-3))),
    "tenc": ("tension", "logit", "add", lambda y: y / 20, lambda v: v * 20),  # DiffSingerUtils: x + y / 20
}
# what OpenUtau's curve gives where it has no points (UCurve.Sample: the default before the first point and after
# the last), and the range its values are kept in; both in OpenUtau's units, whole numbers (UCurve's xs and ys are
# lists of int: a project with 12.5 in them does not load)
DEFAULTS = {"pitd": 0, "dyn": 0, "brec": 0, "voic": 100, "genc": 0, "velc": 100, "tenc": 0}
LIMITS = {"pitd": (-1200, 1200), "dyn": (MUTE + 1, 120), "brec": (-100, 100), "voic": (0, 100), "genc": (-100, 100)}
LIMITS.update(velc=(0, 200), tenc=(-100, 100))
HOLD = ("+", "+~", "-", "+*")
_EASE: dict[str, Callable[[float], float]] = {  # OpenUtau's pitch point shapes (MusicMath.InterpolateShape)
    "io": lambda u: (1 - math.cos(u * math.pi)) / 2,
    "sp": lambda u: (1 - math.cos(u * math.pi)) / 2,
    "i": lambda u: 1 - math.cos(u * math.pi / 2),
    "o": lambda u: math.sin(u * math.pi / 2),
}


def _linear(u: float) -> float:
    return u


def in_range(abbr: str, y: float) -> float:
    """A value kept in its OpenUtau curve's range; dynamics of MUTED or less are DYN's silence."""
    low, high = LIMITS[abbr]
    return MUTE if abbr == "dyn" and y <= 10 * MUTED else min(max(y, low), high)


def _drawn_pitch(
    note: dict[str, Any], start: float, end: float, step: float = 0.0, free: float = 0.0
) -> list[tuple[float, float]]:
    """(seconds, cents) of the pitch drawn on a note: its pitch points (x ms from the note's start, y tenths of a
    semitone from its pitch), eased as OpenUtau eases them, the last held to the note's end. Empty when nothing is
    drawn: only the first point, which OpenUtau keeps on the note before (snap_first), may be off the note.

    step: how far the note before lies over this one (semitones) where the two touch, else 0. OpenUtau adds what is
    drawn before the note's start to the note before, so there it bends from that note's pitch. free: where the note
    before ends (s): over a rest no point reaches back past it."""
    pitch = note.get("pitch") or {}
    data = sorted(pitch.get("data") or [], key=lambda p: float(p["x"]))
    if len(data) < 2:
        return []
    ys = [float(p["y"]) for p in data]
    snapped = pitch.get("snap_first", True)
    if all(abs(y) < 0.05 for y in ys[1 if snapped else 0 :]):
        return []
    if snapped:
        ys[0] = 10 * step
    xs = [start + float(p["x"]) / 1000 for p in data]
    free = float("-inf") if step or free >= start - 1e-9 else free
    out: list[tuple[float, float]] = []

    def put(t: float, y: float) -> None:
        if t >= free:
            out.append((t, 10 * (y - (10 * step if t < start - 1e-9 else 0))))

    for i, (x0, x1, y0, y1) in enumerate(zip(xs, xs[1:], ys, ys[1:])):
        if x1 - x0 < 1e-6:  # two points on one moment: a step
            continue
        ease = _EASE.get(str(data[i].get("shape", "io")), _linear)
        steps = max(1, round((x1 - x0) / 0.005))
        times = {x0 + (x1 - x0) * k / steps for k in range(steps)}
        if step:  # the note before ends here: what is drawn is added to another pitch from here on
            times |= {t for t in (start - 0.0005, start) if x0 < t < x1}
        for t in sorted(times):
            put(t, y0 + (y1 - y0) * ease((t - x0) / (x1 - x0)))
    put(xs[-1], ys[-1])
    if not out or all(abs(v) < 0.5 for _, v in out):
        return []
    if end - 0.001 > xs[-1]:
        put(end - 0.001, ys[-1])
    return [(out[0][0] - 0.002, 0.0), *out, (max(end, xs[-1]) + 0.001, 0.0)]


def _add_cents(curve: Curve | None, drawn: list[tuple[float, float]]) -> Curve:
    """The pitch curve (PITD, held after its last point) with the drawn bends added to it."""
    if curve is None or not curve.points:
        return Curve(drawn, unit="cents", mode="add")
    have, bend = np.array(sorted(curve.points), float), np.array(drawn, float)
    times = np.unique(np.concatenate([have[:, 0], bend[:, 0]]))
    both = np.interp(times, have[:, 0], have[:, 1], left=0.0)
    both += np.interp(times, bend[:, 0], bend[:, 1], left=0.0, right=0.0)
    return Curve([(float(t), float(v)) for t, v in zip(times, both)], unit="cents", mode="add")


def _tuned(note: dict[str, Any]) -> float:
    """A note's pitch (MIDI) with its tuning (cents)."""
    return int(note["tone"]) + float(note.get("tuning") or 0) / 100


def _drift(note: dict[str, Any], start: float, end: float) -> list[tuple[float, float]]:
    """(seconds, cents) by which a vibrato's drift (% of its depth) moves it off the note, fading as that does."""
    vib = note.get("vibrato") or {}
    by = float(vib.get("depth", 0)) * float(vib.get("drift") or 0) / 100
    length = (end - start) * min(float(vib.get("length", 0)), 100) / 100
    if not by or length <= 0:
        return []
    rise, fall = (max(length * float(vib.get(k, 10)) / 100, 0.001) for k in ("in", "out"))
    top = max(end - length + rise, end - fall)
    return [(end - length, 0.0), (end - length + rise, by), (top, by), (max(end, top + 0.001), 0.0)]


def _summed(bends: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Bends [(seconds, cents), ...] as one, added where they lie over each other (each is 0 outside its points)."""
    if not bends:
        return []
    lines = [np.array(sorted(b), float) for b in bends]
    times = np.unique(np.concatenate([b[:, 0] for b in lines]))
    total = np.zeros(len(times))
    for b in lines:
        i, j = np.searchsorted(times, b[0, 0]), np.searchsorted(times, b[-1, 0], side="right")
        total[i:j] += np.interp(times[i:j], b[:, 0], b[:, 1])
    return [(float(t), float(v)) for t, v in zip(times, total)]


def _by_hand(
    events: list[tuple[int, dict[str, Any]]], score: Score, res: int
) -> tuple[list[tuple[float, float]], dict[str, dict[str, int]]]:
    """What was drawn or moved by hand in OpenUtau: the pitch on the notes and the drift of their vibrato (seconds,
    cents), and the phoneme starts moved (ticks, by note position and phoneme index)."""
    bends: list[list[tuple[float, float]]] = []
    offsets: dict[str, dict[str, int]] = {}
    for k, (at, n) in enumerate(events):
        start, end = score.time_at(at / res), score.time_at((at + int(n["duration"])) / res)
        was = events[k - 1] if k else None
        before = was[0] + int(was[1]["duration"]) if was else 0  # where the note before ends
        step = _tuned(was[1]) - _tuned(n) if was and before == at else 0.0
        bends += [
            b for b in (_drawn_pitch(n, start, end, step, score.time_at(before / res)), _drift(n, start, end)) if b
        ]
        moved = {str(o["index"]): int(o["offset"]) for o in n.get("phoneme_overrides") or [] if o.get("offset")}
        if moved:
            offsets[str(at)] = moved
    return _summed(bends), offsets


def read(path: Path) -> dict[str, Any]:
    """The project file as YAML holds it, shaped as OpenUtau writes one (anything else: a ScoreError that names
    the file and what is wrong, not a KeyError from the reader)."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as e:
        raise ScoreError(f"{path}: {e}") from None
    if not isinstance(raw, dict):
        raise ScoreError(f"{path}: not an OpenUtau project")
    try:
        _check(raw)
    except ScoreError as e:
        raise ScoreError(f"{path}: {e}") from None
    return raw


def _number(owner: dict[str, Any], key: str, what: str, low: float | None = None, need: bool = False) -> None:
    """owner[key] is a number (not below `low`); it may be missing unless `need`."""
    x = owner.get(key)
    if x is None and not need:
        return
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or (low is not None and x < low):
        least = "" if low is None else " above 0" if 0 < low < 1e-6 else f" of {low:g} or more"
        raise ScoreError(f"{what}: {key} is {x!r} (a number{least})")


def _rows(owner: dict[str, Any], key: str, what: str, empty: bool = False) -> list[dict[str, Any]]:
    """owner[key] as a list of mappings (missing: none; empty: a row may be empty, as a track is)."""
    got = owner.get(key)
    if got is None:
        return []
    if not isinstance(got, list) or not all(isinstance(r, dict) or (empty and r is None) for r in got):
        raise ScoreError(f"{what}: {key} is not a list of mappings")
    return [r or {} for r in got]


def _check_note(n: dict[str, Any], what: str) -> None:
    _number(n, "position", what, need=True)
    _number(n, "duration", what, 0, need=True)
    _number(n, "tone", what, 0, need=True)
    _number(n, "tuning", what)
    if n["tone"] > 127:
        raise ScoreError(f"{what}: tone is {n['tone']!r} (a MIDI number, 0 to 127)")
    for key in ("vibrato", "pitch"):
        if n.get(key) is not None and not isinstance(n[key], dict):
            raise ScoreError(f"{what}: {key} is not a mapping")
    for key in n.get("vibrato") or {}:
        _number(n["vibrato"], key, f"{what}: vibrato")
    for o in _rows(n, "phoneme_overrides", what):
        _number(o, "index", f"{what}: a phoneme override", 0, need=True)
        _number(o, "offset", f"{what}: a phoneme override")
    for point in _rows(n.get("pitch") or {}, "data", f"{what}: pitch"):
        _number(point, "x", f"{what}: a pitch point", need=True)
        _number(point, "y", f"{what}: a pitch point", need=True)


def _check(raw: dict[str, Any]) -> None:
    _number(raw, "resolution", "the project", 1)
    for key in ("bpm", "beat_per_bar", "beat_unit"):
        _number(raw, key, "the project", 1e-9)
    for t in _rows(raw, "tempos", "the project"):
        _number(t, "position", "a tempo", 0, need=True)
        _number(t, "bpm", "a tempo", 1e-9, need=True)
    for t in _rows(raw, "time_signatures", "the project"):
        _number(t, "bar_position", "a time signature", 0)
        _number(t, "beat_per_bar", "a time signature", 1)
        _number(t, "beat_unit", "a time signature", 1)
    _rows(raw, "tracks", "the project", empty=True)
    for k, part in enumerate(_rows(raw, "voice_parts", "the project")):
        what = f"voice part {k}"
        for key in ("track_no", "position", "duration"):
            _number(part, key, what, 0)
        for i, n in enumerate(_rows(part, "notes", what)):
            _check_note(n, f"{what}, note {i}")
        for c in _rows(part, "curves", what):
            for key in ("xs", "ys"):
                got = c.get(key, [] if key == "xs" or not c.get("xs") else None)
                if not isinstance(got, list) or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in got):
                    raise ScoreError(f"{what}: curve {c.get('abbr')!r}: {key} is not a list of numbers")
    for k, part in enumerate(_rows(raw, "wave_parts", "the project")):
        for key in ("track_no", "position", "file_duration_ms", "skip", "trim"):
            _number(part, key, f"wave part {k}", 0)


def tempos_of(raw: dict[str, Any]) -> list[tuple[int, float]]:
    """A project's tempo changes [(tick, bpm)], the first at tick 0. A project saved before ustx 0.6 has none: its
    one tempo is the top-level `bpm` (OpenUtau reads such a file the same way)."""
    tempos = sorted((int(t["position"]), t["bpm"]) for t in raw.get("tempos") or [])
    tempos = tempos or [(0, raw.get("bpm", 120))]
    return tempos if tempos[0][0] == 0 else [(0, tempos[0][1]), *tempos]


def signatures_of(raw: dict[str, Any]) -> list[tuple[int, int, int]]:
    """A project's time signatures [(bar, beats a bar, beat unit)]; before ustx 0.6 the one the top-level
    `beat_per_bar` and `beat_unit` name. Empty when the file names none."""
    sigs = [
        (int(t.get("bar_position", 0)), int(t.get("beat_per_bar", 4)), int(t.get("beat_unit", 4)))
        for t in raw.get("time_signatures") or []
    ]
    if not sigs and ("beat_per_bar" in raw or "beat_unit" in raw):
        sigs = [(0, int(raw.get("beat_per_bar", 4)), int(raw.get("beat_unit", 4)))]
    return sigs


def _sung(events: list[tuple[int, dict[str, Any]]], path: Path, track: int) -> list[tuple[int, dict[str, Any]]]:
    """The notes OpenUtau sings of one part (by position): one that starts before the note before it has ended is
    left out (UNote.Validate marks it as an error and the phonemizer skips it). Of two notes on the same tick, the
    one written first comes first (OpenUtau orders them its own way)."""
    keep: list[tuple[int, dict[str, Any]]] = []
    out: list[int] = []  # where the notes left out start (ticks)
    for k, (at, n) in enumerate(events):
        if k and events[k - 1][0] + int(events[k - 1][1]["duration"]) > at:
            out.append(at)
        else:
            keep.append((at, n))
    if out:
        many = len(out) > 1
        warnings.warn(
            f"{path}: track {track}: {len(out)} note{'s' if many else ''} starting before the note before "
            f"{'have' if many else 'has'} ended {'are' if many else 'is'} left out, as OpenUtau leaves "
            f"{'them' if many else 'it'} out (the first at tick {out[0]})",
            stacklevel=3,
        )
    return keep


def _one_at_a_time(
    events: list[tuple[int, dict[str, Any]]], path: Path, track: int
) -> list[tuple[int, dict[str, Any]]]:
    """The notes of a track's parts, which OpenUtau sings together where parts overlap, one at a time: a note is cut
    short where the next starts, and left out when both start on the same tick."""
    keep: list[tuple[int, dict[str, Any]]] = []
    cut: list[int] = []  # where the notes cut short start (ticks)
    for k, (at, n) in enumerate(events):
        nxt = events[k + 1][0] if k + 1 < len(events) else None
        if nxt is not None and at + int(n["duration"]) > nxt:
            cut.append(at)
            if nxt == at:
                continue
            n = {**n, "duration": nxt - at}
        keep.append((at, n))
    if cut:
        warnings.warn(
            f"{path}: track {track}: parts overlap, which OpenUtau sings together; a score sings one note at a time, "
            f"so {len(cut)} note{'s' if len(cut) > 1 else ''} cut short where the next starts (the first at tick "
            f"{cut[0]})",
            stacklevel=3,
        )
    return keep


def _track(raw: dict[str, Any], path: Path, track: int | None) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
    """(the track, its singer and phonemizer, its voice parts by position): `track`, or the first that has notes."""
    tracks = raw.get("tracks") or [{}]
    voiced = sorted({int(p.get("track_no", 0)) for p in raw.get("voice_parts") or [] if p.get("notes")})
    if track is None:
        track = voiced[0] if voiced else 0
    if not 0 <= track < len(tracks):
        raise ScoreError(f"{path}: no track {track} (the project has {len(tracks)})")
    singer = {k: tracks[track][k] for k in ("singer", "phonemizer") if (tracks[track] or {}).get(k)}
    parts = sorted(
        (p for p in raw.get("voice_parts") or [] if int(p.get("track_no", 0)) == track),
        key=lambda p: int(p.get("position", 0)),
    )
    return track, singer, parts


def _hinted(raw: str) -> tuple[str, list[str] | None]:
    """(lyric, the phonemes of its phonetic hint): OpenUtau sings か[k o] as k o. A hint with phonemes the voicebank
    does not have is another voice's: the lyric is what there is to sing."""
    m = re.search(r"\[(.*)\]", raw)
    if not m:
        return raw, None
    lyric, hint = (raw[: m.start()] + raw[m.end() :]).strip(), m[1].split()
    known = _as_phonemes(m[1])
    return (lyric if lyric and hint != ["AP"] else " ".join(hint)), known


def _phonemes(n: dict[str, Any], lyric: str, prev: str, hint: list[str] | None = None) -> list[str] | None:
    """The phonemes a note is sung with when they are not its lyric's reading: a phonetic hint, a lyric that is
    phonemes ("k a cl"), and the phonemes overridden in OpenUtau, each of which replaces the one at its index (か with
    {index: 1, phoneme: o} is `k o`, not `o`). One at an index the lyric has no phoneme at does nothing there, so it
    is left out, unless every phoneme is given: so Score.save wrote more phonemes than the lyric has, up to 17.5."""
    spelled = hint or _as_phonemes(lyric)
    overrides = sorted(
        (int(o["index"]), str(o["phoneme"])) for o in n.get("phoneme_overrides") or [] if o.get("phoneme")
    )
    if not overrides:
        return spelled
    out = list(spelled or [])
    if not out:  # the phonemes that are not overridden are the lyric's own
        try:
            out = [prev] if lyric in ("ー", "-", "+") else kana_phonemes(_dictionary(), lyric, prev)
        except ValueError:
            out = []
    more = not out or [i for i, _ in overrides] == list(range(len(overrides)))
    for i, ph in overrides:
        if i < len(out):
            out[i] = ph
        elif more:
            out.append(ph)
    return out


def _sample(points: list[tuple[int, float]], x: int, default: float, xs: list[int] | None = None) -> float:
    """A curve at tick x as OpenUtau samples it: straight between its points, the default outside them (xs: the
    points' ticks, for a caller that samples one curve many times)."""
    if not points or x < points[0][0] or x > points[-1][0]:
        return default
    i = bisect.bisect_right([p[0] for p in points] if xs is None else xs, x) - 1
    if i + 1 == len(points):
        return points[i][1]
    (x0, y0), (x1, y1) = points[i], points[i + 1]
    return y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1)


def _lane_points(
    parts: list[tuple[int, int, list[tuple[int, float]]]], default: float, track_end: int, owners: list[tuple[int, int]]
) -> list[tuple[int, float]]:
    """One lane's curve over the track (tick, value in OpenUtau's units), from its parts' curves [(part, the part's
    end tick, its points)], meaning what it means in OpenUtau: outside a part's points the default, where a Toki
    curve would hold its last value.  So a curve that ends off the default is brought back to it a tick later,
    except at the end of the track, where holding it changes nothing; a last point at the part's end that repeats
    the one before it is how Score.save writes a curve held to the end, and is read as that.  Where the curves of
    parts overlap, the one of the part whose note is sung counts (owners: [(tick a note starts at, its part)])."""
    spans = sorted(((k, end, sorted(pts, key=lambda p: p[0])) for k, end, pts in parts), key=lambda s: s[2][0][0])
    if any(b[2][0][0] <= a[2][-1][0] for a, b in zip(spans, spans[1:])):
        by_part = {k: (pts, [x for x, _ in pts]) for k, _, pts in spans}
        none: tuple[list[tuple[int, float]], list[int]] = ([], [])
        starts = [at for at, _ in owners]
        changes = {at for (at, k), (_, before) in zip(owners[1:], owners) if k != before}
        ticks = sorted({x for _, _, pts in spans for x, _ in pts} | changes | {at - 1 for at in changes})

        def owner(x: int) -> int:
            return owners[max(bisect.bisect_right(starts, x) - 1, 0)][1] if owners else spans[0][0]

        sampled = ((x, by_part.get(owner(x), none)) for x in ticks)
        return [(x, _sample(pts, x, default, xs)) for x, (pts, xs) in sampled]
    out: list[tuple[int, float]] = []
    for _, end, pts in spans:
        held = len(pts) > 1 and pts[-1][0] == end and pts[-1][1] == pts[-2][1] and pts[-2][0] < end
        if out and pts[0][1] != default:
            out.append((pts[0][0] - 1, default))
        if held and end >= track_end:
            pts = pts[:-1]  # Score.save's own hold: the curve as it was saved
        elif pts[-1][1] != default and min(pts[-1][0], end) < track_end:
            pts = [*pts, (pts[-1][0] + 1, default)]
        out += pts
    return out


def _to_silence(points: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """A DYN curve with the points that keep OpenUtau's ramps: into and out of silence the level moves as far as
    DYN's -239 (-23.9 dB) in a line, and only the last tick is the silence."""
    out: list[tuple[int, float]] = []
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        out.append((x0, y0))
        if (y0 <= MUTE) != (y1 <= MUTE) and x1 - x0 > 1:
            x = x0 + 1 if y0 <= MUTE else x1 - 1
            out.append((x, max(y0 + (y1 - y0) * (x - x0) / (x1 - x0), MUTE + 1)))
    return [*out, *points[-1:]]


def _read_curves(score: Score, parts: list[dict[str, Any]], res: int, owners: list[tuple[int, int]]) -> None:
    """The parts' curves into the score's lanes (see _lane_points)."""
    ends = []
    for part in parts:
        base = int(part.get("position", 0))
        last = max((int(n["position"]) + int(n["duration"]) for n in part.get("notes") or []), default=0)
        ends.append(base + max(int(part.get("duration", 0)), last))
    track_end = max(ends, default=0)
    lanes: dict[str, list[tuple[int, int, list[tuple[int, float]]]]] = {}
    for k, part in enumerate(parts):
        base = int(part.get("position", 0))
        for c in part.get("curves") or []:
            abbr = str(c.get("abbr", "")).lower()
            if abbr in LANES and c.get("xs"):
                pts = [(base + int(x), float(y)) for x, y in zip(c["xs"], c["ys"])]
                lanes.setdefault(abbr, []).append((k, ends[k], pts))
    for abbr, found in lanes.items():
        lane, unit, mode, to_toki, _ = LANES[abbr]
        points = _lane_points(found, DEFAULTS[abbr], track_end, owners)
        if abbr == "dyn":
            points = _to_silence(points)
        score.curves[lane] = Curve(
            [(score.time_at(x / res), float(to_toki(y))) for x, y in points], unit=unit, mode=mode
        )


def _lyric(raw: str) -> tuple[str | None, list[str] | None]:
    """(a note's lyric as Toki sings it, the phonemes of its hint): None is a rest, "AP" a breath, as DiffSinger writes
    one (and toki bake): not a note sung on its tone."""
    lyric, hint = _hinted(raw)
    if hint or _as_phonemes(lyric):
        return lyric, hint
    if " " in lyric.strip():  # a VCV or CVVC bank's alias: "a か", "a R"
        lyric = syllable(lyric)
        if not lyric:
            return None, None
    if lyric in HOLD or lyric.startswith("+"):  # OpenUtau holds the vowel on anything that starts with + ("+2")
        return "ー", None
    return romaji_to_kana(lyric), None  # "ka", as the voicebank's dictionary has it


def _expression(n: dict[str, Any], secs: float) -> dict[str, float]:
    """A note's tuning and vibrato (secs: its length)."""
    expr: dict[str, float] = {"cents": n["tuning"]} if n.get("tuning") else {}
    vib = n.get("vibrato") or {}
    if float(vib.get("length", 0)) > 0 and float(vib.get("depth", 0)) > 0:
        length = secs * float(vib["length"]) / 100
        expr.update(
            vib=float(vib["depth"]) / 100,
            vib_rate=1000 / max(float(vib.get("period", 175)), 1.0),
            vib_delay=secs - length,
            vib_in=max(length * float(vib.get("in", 10)) / 100, 0.01),
            vib_out=max(length * float(vib.get("out", 10)) / 100, 0.01),
        )
    return expr


def _say_shifts(events: list[tuple[int, dict[str, Any]]], path: Path, track: int) -> None:
    """Warns of the vibratos whose shift is left out."""
    vibs = [(at, n.get("vibrato") or {}) for at, n in events]
    got = [at for at, v in vibs if float(v.get("length", 0)) > 0 and float(v.get("shift") or 0) % 100]
    if got:
        warnings.warn(
            f"{path}: track {track}: the shift of a vibrato (where in its cycle it starts) is left out: Toki starts "
            f"every vibrato upward from the note ({len(got)} note{'s' if len(got) > 1 else ''}, the first at tick "
            f"{got[0]})",
            stacklevel=3,
        )


def load(path: Path, track: int | None = None) -> Score:
    """The score of one track: ``track`` (0, 1, ...), by default the first track that has notes."""
    raw = read(path)
    res = int(raw.get("resolution", RESOLUTION))
    tmap = [(at / res, float(bpm)) for at, bpm in tempos_of(raw)]
    track, singer, parts = _track(raw, path, track)
    events: list[tuple[int, dict[str, Any]]] = []
    owners: list[tuple[int, int]] = []  # (tick a sung note starts at, its part)
    for k, part in enumerate(parts):  # OpenUtau's overlap rule holds inside a part; overlapping parts are sung together
        base = int(part.get("position", 0))
        mine = sorted(((base + int(n["position"]), n) for n in part.get("notes") or []), key=lambda e: e[0])
        kept = _sung(mine, path, track)
        events += kept
        owners += [(at, k) for at, _ in kept]
    events = _one_at_a_time(sorted(events, key=lambda e: e[0]), path, track)
    owners.sort()
    score = Score([], tmap if len(tmap) > 1 else tmap[0][1])
    notes: list[Note] = []
    drawn, offsets = _by_hand(events, score, res)
    _say_shifts(events, path, track)
    pos, prev = 0, "a"
    for at, n in events:
        if at > pos:
            notes.append(Note.rest((at - pos) / res))
        dur = int(n["duration"])
        pos = at + dur
        lyric, hint = _lyric(str(n.get("lyric", "a")))
        if lyric is None or lyric == "AP":
            notes.append(Note.breath(dur / res) if lyric else Note.rest(dur / res))
            continue
        expr = _expression(n, score.time_at(pos / res) - score.time_at(at / res))
        phonemes = _phonemes(n, lyric, prev, hint)
        try:
            sung = phonemes or kana_phonemes(_dictionary(), lyric, prev)
        except ValueError:
            sung = []
        prev = last_vowel(list(sung)) or prev
        notes.append(Note(lyric, int(n["tone"]), dur / res, phonemes=phonemes, **expr))  # type: ignore[arg-type]
    score = score._with(notes)
    _read_curves(score, parts, res, owners)
    if drawn:
        score.curves["pitch"] = _add_cents(score.curves.get("pitch"), drawn)
    if offsets:  # phoneme starts moved by hand in OpenUtau (ticks, by note position): hinase_toki.openutau keeps them
        score.meta["openutau_offsets"] = offsets
    sigs = signatures_of(raw)
    if sigs:
        score.meta["time_signatures"] = [list(sig) for sig in sigs]
    if singer:
        score.meta["openutau_track"] = singer
    return score


def _ticks_at(score: Score, seconds: float) -> int:
    """The tick at this time (the tempo map run backwards)."""
    return ticks_in(score.tempo_map, seconds)


def ticks_in(tmap: list[tuple[float, float]], seconds: float) -> int:
    """The tick at this time in a tempo map [(beat, bpm), ...]."""
    t, (b0, bpm) = 0.0, tmap[0]
    for b1, nxt in tmap[1:]:
        seg = (b1 - b0) * 60 / bpm
        if seconds <= t + seg:
            break
        t += seg
        b0, bpm = b1, nxt
    return round((b0 + (seconds - t) * bpm / 60) * RESOLUTION)


_BACK = {spec[0]: (abbr, spec) for abbr, spec in LANES.items()}  # Toki lane -> its OpenUtau curve


def _sung_at(score: Score) -> tuple[Callable[[float], float], list[float]]:
    """The pitch (MIDI) of the note sung at a time (in a rest, the note before it; before any, the first), and the
    times it changes: a tick before each sung note after the first starts, and its start."""
    starts: list[float] = []
    pitches: list[float] = []
    edges: list[float] = []
    beat = 0.0
    for n in score:
        if n.midi is not None:
            if starts:
                edges += [score.time_at(beat - 1 / RESOLUTION), score.time_at(beat)]
            starts.append(score.time_at(beat))
            pitches.append(n.midi + round(n.expr.get("cents", 0)) / 100)  # with the tuning it is written with
        beat += n.beats
    if not pitches:
        raise ScoreError("a pitch curve that replaces the pitch needs a sung note to be written as PITD")
    return lambda t: pitches[max(bisect.bisect_right(starts, t) - 1, 0)], edges


def _as_written(score: Score, lane: str, c: Curve) -> list[tuple[float, float]]:
    """A curve's points in the mode its OpenUtau curve takes: a pitch curve that replaces the pitch (MIDI) becomes
    cents from the notes (PITD), with points where a note starts inside it so that the curve between keeps its
    shape; any other mode an OpenUtau curve has no place for is an error, not a wrong curve."""
    mode = _BACK[lane][1][2]
    if c.mode == mode:
        return list(c.points)
    if lane == "pitch" and c.mode == "replace":
        sung, edges = _sung_at(score)
        first, last = c.points[0][0], c.points[-1][0]
        times = sorted({t for t, _ in c.points} | {t for t in edges if first < t < last})
        values, _ = _lanes.Lane(tuple(c.points), c.mode, c.interp).values(np.array(times))
        return [(t, (float(v) - sung(t)) * 100) for t, v in zip(times, values)]
    raise ScoreError(
        f"curve {lane!r} ({c.mode}): {_BACK[lane][0].upper()} in a .ustx can only {mode} "
        f"(save a .toki.yaml to keep it, or turn it into a {mode} curve)"
    )


def _on_ticks(xs: list[int], ys: list[int]) -> tuple[list[int], list[int]]:
    """A curve's points with no two on one tick (OpenUtau finds a point by its x): of points on the same tick the
    first stays, and the last, where it differs, goes on the next tick if that is free (a step stays a step)."""
    groups: list[tuple[int, int, int]] = []  # (tick, the first value on it, the last)
    for x, y in zip(xs, ys):
        if groups and groups[-1][0] == x:
            groups[-1] = (x, groups[-1][1], y)
        else:
            groups.append((x, y, y))
    out: list[tuple[int, int]] = []
    for i, (x, first, last) in enumerate(groups):
        out.append((x, first))
        if last != first and (i + 1 == len(groups) or groups[i + 1][0] > x + 1):
            out.append((x + 1, last))
    return [x for x, _ in out], [y for _, y in out]


def _written_curve(score: Score, lane: str, c: Curve, end: int, path: Path) -> dict[str, Any]:
    """A lane as OpenUtau's curve: ticks and whole values in its range (clipped with a warning), no two points on a
    tick, and a curve that ends off the default held to the part's end by a last point there, because OpenUtau
    goes back to the default after a curve's last point where Toki holds it."""
    abbr, (_, _, _, _, from_toki) = _BACK[lane]
    points = _as_written(score, lane, c)
    low, high = LIMITS[abbr]
    raw = [round(float(from_toki(v))) for _, v in points]
    ys = [int(in_range(abbr, y)) for y in raw]
    if any(not low <= y <= high and kept != MUTE for y, kept in zip(raw, ys)):
        warnings.warn(
            f"{path}: curve {lane!r}: values beyond {abbr.upper()}'s range ({low} to {high}) are clipped", stacklevel=4
        )
    xs, ys = _on_ticks([_ticks_at(score, t) for t, _ in points], ys)
    if ys[-1] != DEFAULTS[abbr] and xs[-1] < end:
        xs, ys = [*xs, end], [*ys, ys[-1]]
    return {"xs": xs, "ys": ys, "abbr": abbr}


def _vibrato(score: Score, e: Any, pos: int, dur: int, told: set[str]) -> dict[str, float]:
    """A note's vibrato as OpenUtau's: its length as a share of the note (from vib_delay on), the fades as shares
    of the vibrato (Toki's own 0.35 s in and 0.12 s out where the note names none; together no more than all), its
    depth and period in the ranges OpenUtau keeps them in. told: what had to give."""
    rate, depth = float(e.get("vib_rate", 5.3)), abs(float(e["vib"])) * 100
    if rate <= 0 or depth < 0.5:
        told.add("vib_rate of 0 or less (the vibrato is left out)" if rate <= 0 else "vib too small (left out)")
        return {}
    if not 5 <= round(depth, 1) <= 200:
        told.add("vib outside 0.05 to 2 semitones (clipped)")
    if not 5 <= round(1000 / rate, 1) <= 500:
        told.add("vib_rate outside 2 to 200 Hz (clipped)")
    if e["vib"] < 0:
        told.add("vib below 0 (written half a cycle on, read back above 0)")
    secs = score.time_at((pos + dur) / RESOLUTION) - score.time_at(pos / RESOLUTION)
    length = max(secs - e.get("vib_delay", min(0.28, secs * 0.3)), 0.0)
    fade_in = min(100 * e.get("vib_in", 0.35) / max(length, 1e-6), 100.0)
    fade_out = min(100 * e.get("vib_out", 0.12) / max(length, 1e-6), 100.0 - fade_in)
    return {
        "length": round(100 * length / max(secs, 1e-6), 1),
        "depth": min(max(round(depth, 1), 5), 200),
        "period": min(max(round(1000 / rate, 1), 5), 500),
        "shift": 50 if e["vib"] < 0 else 0,
        "in": round(fade_in, 1),
        "out": round(fade_out, 1),
    }


def save(score: Score, path: Path) -> None:
    notes, pos, prev, beat = [], 0, "a", 0.0
    told: set[str] = set()
    for n in score:
        beat += n.beats  # every note is placed by the beat it starts at, as the tempo map and the curves are:
        dur = round(beat * RESOLUTION) - pos  # lengths rounded one by one would drift away from them
        if n.midi is not None and n.lyric not in ("", "AP"):
            lyric, overrides, sung = _ustx_lyric(n, prev)
            prev = last_vowel(sung) or prev
            note: dict[str, Any] = {
                "position": pos,
                "duration": dur,
                "tone": int(n.midi),
                "lyric": lyric,
                "pitch": {
                    "data": [{"x": -25, "y": 0, "shape": "io"}, {"x": 25, "y": 0, "shape": "io"}],
                    "snap_first": True,
                },
                "vibrato": {
                    "length": 0,
                    "period": 175,
                    "depth": 25,
                    "in": 10,
                    "out": 10,
                    "shift": 0,
                    "drift": 0,
                    "vol_link": 0,
                },
                "phoneme_expressions": [],
                "phoneme_overrides": [],
            }
            if n.expr.get("vib"):
                note["vibrato"].update(_vibrato(score, n.expr, pos, dur, told))
            if round(n.expr.get("cents", 0)):
                note["tuning"] = round(n.expr["cents"])
            if overrides:
                note["phoneme_overrides"] = [{"index": i, "phoneme": p} for i, p in enumerate(overrides)]
            notes.append(note)
        pos += dur
    if told:
        warnings.warn(f"{path}: {'; '.join(sorted(told))}", stacklevel=3)
    curves = [_written_curve(score, lane, c, pos, path) for lane, c in score.curves.items() if lane in _BACK]
    tmap = score.tempo_map
    sigs = score.meta.get("time_signatures") or [[0, 4, 4]]
    track = score.meta.get("openutau_track") or {}
    out = {
        "name": Path(path).stem,
        "comment": "",
        "output_dir": "Vocal",
        "cache_dir": "UCache",
        "ustx_version": "0.6",
        "resolution": RESOLUTION,
        "bpm": tmap[0][1],
        "beat_per_bar": sigs[0][1],
        "beat_unit": sigs[0][2],
        "time_signatures": [{"bar_position": b, "beat_per_bar": n, "beat_unit": u} for b, n, u in sigs],
        "tempos": [{"position": round(b * RESOLUTION), "bpm": bpm} for b, bpm in tmap],
        "tracks": [
            {
                "singer": track.get("singer", SINGER),
                "phonemizer": track.get("phonemizer", PHONEMIZER),
                "renderer_settings": {"renderer": "DIFFSINGER"},
                "track_name": "Toki",
                "mute": False,
                "solo": False,
                "volume": 0,
                "pan": 0,
            }
        ],
        "voice_parts": [
            {
                "duration": pos,
                "name": "Toki",
                "comment": "",
                "track_no": 0,
                "position": 0,
                "notes": notes,
                "curves": curves,
            }
        ],
        "wave_parts": [],
    }
    Path(path).write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
