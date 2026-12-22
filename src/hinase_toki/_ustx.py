"""OpenUtau projects (`.ustx`): read into a Score, written from one.

Read: every voice part of one track (the first that has notes, or the one asked for), notes (rests in the gaps),
lyrics (``+``, ``+~`` and ``-`` hold the vowel), phoneme overrides, vibrato, pitch drawn on a note (its pitch
points, where they leave the note's own pitch: added to the pitch curve in cents; the plain glide OpenUtau gives
every note is the voice's own to sing), the tempo map, time signatures, and these curves:

    OpenUtau  Toki lane     conversion (as OpenUtau's DiffSinger renderer reads them)
    PITD      pitch         cents, added to the model's pitch
    DYN       dynamics      value / 10 dB
    BREC      breathiness   value x 0.12 dB (100 is 12 dB)
    VOIC      voicing       (value - 100) x 0.12 dB
    GENC      gender        -value x 12 / 5 / 100 (100 is 12 semitones down; the voice's range is 5)
    VELC      velocity      2 ^ ((value - 100) / 100), scaling
    TENC      tension       value / 20 (logit), added to the model's tension (a voice that takes tension)

Written: one track, one part, the same mapping back. The track sings with the newest OpenUtau voicebank (Toki 1.5's)
(DiffSinger renderer, Japanese phonemizer), or with the singer and phonemizer of the .ustx the score was read from.
Lyrics the voicebank's dictionary has no entry for (っ, ー, two morae on one note) are written as the phonemes Toki
sings them with (`k a cl`), the way OpenUtau's DiffSinger phonemizer takes them, and read back as phonemes.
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
from ._text import kana_phonemes, last_vowel, read_dictionary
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
    if n.lyric in d:
        sung = list(n.phonemes or d[n.lyric])
        return n.lyric, list(n.phonemes) if n.phonemes else None, sung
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
LANES: dict[str, tuple[str, str, str, Conv, Conv]] = {  # abbr: (lane, unit, mode, to_toki, from_toki)
    "pitd": ("pitch", "cents", "add", lambda y: y, lambda v: v),
    "dyn": ("dynamics", "dB", "add", lambda y: y / 10, lambda v: v * 10),
    "brec": ("breathiness", "dB", "add", lambda y: y * 0.12, lambda v: v / 0.12),
    "voic": ("voicing", "dB", "add", lambda y: (y - 100) * 0.12, lambda v: v / 0.12 + 100),
    "genc": ("gender", "", "add", lambda y: -y * 12 / 5 / 100, lambda v: -v * 100 * 5 / 12),
    "velc": ("velocity", "", "scale", lambda y: 2 ** ((y - 100) / 100), lambda v: 100 + 100 * math.log2(max(v, 1e-3))),
    "tenc": ("tension", "logit", "add", lambda y: y / 20, lambda v: v * 20),  # DiffSingerUtils: x + y / 20
}
HOLD = ("+", "+~", "-", "+*")
_EASE: dict[str, Callable[[float], float]] = {  # OpenUtau's pitch point shapes (MusicMath.InterpolateShape)
    "io": lambda u: (1 - math.cos(u * math.pi)) / 2,
    "sp": lambda u: (1 - math.cos(u * math.pi)) / 2,
    "i": lambda u: 1 - math.cos(u * math.pi / 2),
    "o": lambda u: math.sin(u * math.pi / 2),
}


def _linear(u: float) -> float:
    return u


def _drawn_pitch(note: dict[str, Any], start: float, end: float) -> list[tuple[float, float]]:
    """(seconds, cents) of the pitch drawn on a note: its pitch points (x ms from the note's start, y tenths of a
    semitone from its pitch), eased as OpenUtau eases them, the last held to the note's end. Empty when nothing
    is drawn: only the first point, which OpenUtau keeps on the note before (snap_first), may be off the note."""
    pitch = note.get("pitch") or {}
    data = sorted(pitch.get("data") or [], key=lambda p: float(p["x"]))
    if len(data) < 2:
        return []
    ys = [float(p["y"]) for p in data]
    if pitch.get("snap_first", True):
        ys[0] = 0.0  # where the note before left off: no bend of this note's own
    if all(abs(y) < 0.05 for y in ys):
        return []
    xs = [start + float(p["x"]) / 1000 for p in data]
    out: list[tuple[float, float]] = [(xs[0] - 0.002, 0.0)]
    for i in range(len(data) - 1):
        ease = _EASE.get(str(data[i].get("shape", "io")), _linear)
        steps = max(1, round((xs[i + 1] - xs[i]) / 0.005))
        for k in range(steps):
            out.append((xs[i] + (xs[i + 1] - xs[i]) * k / steps, 10 * (ys[i] + (ys[i + 1] - ys[i]) * ease(k / steps))))
    out.append((xs[-1], 10 * ys[-1]))
    if end > xs[-1]:
        out.append((end - 0.001, 10 * ys[-1]))
    out.append((max(end, xs[-1]) + 0.001, 0.0))
    return out


def _add_cents(curve: Curve | None, drawn: list[tuple[float, float]]) -> Curve:
    """The pitch curve (PITD) with the drawn bends added to it."""
    drawn = sorted(drawn)
    if curve is None or not curve.points:
        return Curve(drawn, unit="cents", mode="add")
    have = sorted(curve.points)
    times = sorted({t for t, _ in have} | {t for t, _ in drawn})

    def at(points: list[tuple[float, float]], t: float, after: float) -> float:
        if t < points[0][0]:
            return 0.0
        if t >= points[-1][0]:
            return after
        i = bisect.bisect_right([p[0] for p in points], t) - 1
        (t0, v0), (t1, v1) = points[i], points[i + 1]
        return v0 + (v1 - v0) * (t - t0) / max(t1 - t0, 1e-9)

    return Curve([(t, at(have, t, have[-1][1]) + at(drawn, t, 0.0)) for t in times], unit="cents", mode="add")


def _by_hand(
    events: list[tuple[int, dict[str, Any]]], score: Score, res: int
) -> tuple[list[tuple[float, float]], dict[str, dict[str, int]]]:
    """What was drawn or moved by hand in OpenUtau: the pitch on the notes (seconds, cents), and the phoneme
    starts moved (ticks, by note position and phoneme index)."""
    drawn: list[tuple[float, float]] = []
    offsets: dict[str, dict[str, int]] = {}
    for at, n in events:
        end = at + int(n["duration"])
        drawn += _drawn_pitch(n, score.time_at(at / res), score.time_at(end / res))
        moved = {str(o["index"]): int(o["offset"]) for o in n.get("phoneme_overrides") or [] if o.get("offset")}
        if moved:
            offsets[str(at)] = moved
    return drawn, offsets


def read(path: Path) -> dict[str, Any]:
    """The project file as YAML holds it."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ScoreError(f"{path}: {e}") from None
    if not isinstance(raw, dict):
        raise ScoreError(f"{path}: not an OpenUtau project")
    return raw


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


def load(path: Path, track: int | None = None) -> Score:
    """The score of one track: ``track`` (0, 1, ...), by default the first track that has notes."""
    raw = read(path)
    res = int(raw.get("resolution", RESOLUTION))
    tempos = raw.get("tempos") or [{"position": 0, "bpm": raw.get("bpm", 120)}]
    tmap = sorted((int(t["position"]) / res, float(t["bpm"])) for t in tempos)
    if tmap[0][0] != 0:
        tmap.insert(0, (0.0, tmap[0][1]))
    track, singer, parts = _track(raw, path, track)
    events: list[tuple[int, dict[str, Any]]] = []
    for part in parts:  # OpenUtau's overlap rule holds inside a part; overlapping parts are sung together
        base = int(part.get("position", 0))
        mine = sorted(((base + int(n["position"]), n) for n in part.get("notes") or []), key=lambda e: e[0])
        events += _sung(mine, path, track)
    events = _one_at_a_time(sorted(events, key=lambda e: e[0]), path, track)
    score = Score([], tmap if len(tmap) > 1 else tmap[0][1])
    notes: list[Note] = []
    drawn, offsets = _by_hand(events, score, res)
    pos = 0
    for at, n in events:
        if at > pos:
            notes.append(Note.rest((at - pos) / res))
        dur = int(n["duration"])
        lyric = str(n.get("lyric", "a"))
        lyric = "ー" if lyric in HOLD else lyric
        expr: dict[str, float] = {}
        vib = n.get("vibrato") or {}
        if float(vib.get("length", 0)) > 0 and float(vib.get("depth", 0)) > 0:
            secs = score.time_at((at + dur) / res) - score.time_at(at / res)
            length = secs * float(vib["length"]) / 100
            expr.update(
                vib=float(vib["depth"]) / 100,
                vib_rate=1000 / max(float(vib.get("period", 175)), 1.0),
                vib_delay=secs - length,
                vib_in=max(length * float(vib.get("in", 10)) / 100, 0.01),
                vib_out=max(length * float(vib.get("out", 10)) / 100, 0.01),
            )
        overrides = sorted((o for o in n.get("phoneme_overrides") or [] if o.get("phoneme")), key=lambda o: o["index"])
        phonemes = [str(o["phoneme"]) for o in overrides] or _as_phonemes(lyric)
        notes.append(Note(lyric, int(n["tone"]), dur / res, phonemes=phonemes, **expr))  # type: ignore[arg-type]
        pos = at + dur
    score = score._with(notes)
    for part in parts:
        base = int(part.get("position", 0))
        for c in part.get("curves") or []:
            spec = LANES.get(str(c.get("abbr", "")).lower())
            if spec is None or not c.get("xs"):
                continue
            lane, unit, mode, to_toki, _ = spec
            pts = [(score.time_at((base + int(x)) / res), float(to_toki(float(y)))) for x, y in zip(c["xs"], c["ys"])]
            if lane in score.curves:
                pts = list(score.curves[lane].points) + pts
            score.curves[lane] = Curve(pts, unit=unit, mode=mode)
    if drawn:
        score.curves["pitch"] = _add_cents(score.curves.get("pitch"), drawn)
    if offsets:  # phoneme starts moved by hand in OpenUtau (ticks, by note position): hinase_toki.openutau keeps them
        score.meta["openutau_offsets"] = offsets
    if raw.get("time_signatures"):
        score.meta["time_signatures"] = [
            [int(t.get("bar_position", 0)), int(t.get("beat_per_bar", 4)), int(t.get("beat_unit", 4))]
            for t in raw["time_signatures"]
        ]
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
            pitches.append(float(n.midi))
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


def save(score: Score, path: Path) -> None:
    notes, pos, prev = [], 0, "a"
    for n in score:
        dur = round(n.beats * RESOLUTION)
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
            e = n.expr
            if e.get("vib"):
                start = score.time_at(pos / RESOLUTION)
                secs = score.time_at((pos + dur) / RESOLUTION) - start
                length = max(secs - e.get("vib_delay", min(0.28, secs * 0.3)), 0.0)
                note["vibrato"].update(
                    length=round(100 * length / max(secs, 1e-6), 1),
                    depth=round(e["vib"] * 100, 1),
                    period=round(1000 / e.get("vib_rate", 5.3), 1),
                )
            if overrides:
                note["phoneme_overrides"] = [{"index": i, "phoneme": p} for i, p in enumerate(overrides)]
            notes.append(note)
        pos += dur
    curves = []
    for lane, c in score.curves.items():
        if lane not in _BACK:
            continue
        abbr, (_, _, _, _, from_toki) = _BACK[lane]
        points = _as_written(score, lane, c)
        curves.append(
            {
                "xs": [_ticks_at(score, t) for t, _ in points],
                "ys": [round(float(from_toki(v)), 3) for _, v in points],
                "abbr": abbr,
            }
        )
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
    Path(path).write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
