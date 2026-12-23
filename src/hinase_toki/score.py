"""Scores: :class:`Note` and :class:`Score`, and the ``.txt`` score format.

Score lines: ``lyric NOTE beats [key=value ...]``; rests ``- 0 beats``; breaths ``AP 0 beats``;
an optional ``tempo: 120`` line (later changes: ``tempo: 140 at 32``). A lyric with spaces in it is written in
double quotes (``"k a cl" A4 1 ph=k,a,cl``).
"""

from __future__ import annotations

import copy
import logging
import math
import numbers
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from . import _lanes, _rough, _score
from ._audio import midi_to_note, note_to_midi
from .errors import ScoreError

__all__ = ["EXPRESSION", "LANES", "Curve", "Note", "Score"]

LANES: tuple[str, ...] = _lanes.LANES

EXPRESSION: tuple[str, ...] = _score.EXPRESSION

log = logging.getLogger("hinase_toki")
_NOT_SAVED = (".mid", ".midi", ".wav", ".flac", ".mp3", ".ogg")  # Score.save would write text into them
PLACED_META = ("openutau_offsets", "time_signatures")  # meta placed by tick or bar: a slice moves it (_placed_meta)


def _is_midi(pitch: object) -> bool:
    """Whether this is a MIDI note number (0..127; True and False are not numbers here)."""
    return isinstance(pitch, numbers.Real) and not isinstance(pitch, bool) and 0 <= float(pitch) <= 127


def _is_tempo(bpm: float) -> bool:
    """Whether this is a tempo: positive and finite (NaN is neither above nor below 0)."""
    return 0 < bpm < math.inf


class Note:
    """One note: a lyric (kana, katakana or Korean spelling), a pitch and a length in beats, with expression.

    >>> Note("か", "A4", 1, vib=0.3)
    Note('か', 'A4', 1.0, vib=0.3)
    >>> Note.rest(0.5).is_rest
    True
    """

    __slots__ = ("_auto", "_expr", "_written", "beats", "lyric", "midi", "ph_len", "phonemes")
    lyric: str
    midi: int | None
    beats: float
    phonemes: tuple[str, ...] | None
    ph_len: tuple[float | None, ...] | None
    _expr: Mapping[str, float]
    _auto: frozenset[str]  # the expression the engine wrote (the performance, a score rule), not a person
    _written: float | None  # the beats the score gave it, where a performance has moved its start (None: beats)

    def __init__(
        self,
        lyric: str,
        pitch: str | int | None,
        beats: float,
        *,
        phonemes: Sequence[str] | None = None,
        ph_len: Sequence[float | None] | None = None,
        **expr: float,
    ) -> None:
        """phonemes: sung instead of the lyric's reading (the voice's phoneme names, e.g. ``["k", "a"]``).
        ph_len: seconds for each of the note's phonemes (None: as the model says)."""
        if beats < 0:
            raise ScoreError(f"note {lyric!r}: negative length {beats}")
        if not math.isfinite(beats):
            raise ScoreError(f"note {lyric!r}: length {beats} (a number of beats)")
        bad = set(expr) - set(EXPRESSION)
        if bad:
            raise ScoreError(f"note {lyric!r}: unknown expression {sorted(bad)} (one of {', '.join(EXPRESSION)})")
        if isinstance(pitch, str):
            try:
                pitch = note_to_midi(pitch)
            except ValueError as e:
                raise ScoreError(f"note {lyric!r}: {e}") from None
        if pitch is not None and not _is_midi(pitch):  # the models have 128 pitches: said here, not by a graph
            raise ScoreError(f"note {lyric!r}: pitch {pitch!r} (a note name or a MIDI number, C-1 = 0 to G9 = 127)")
        object.__setattr__(self, "lyric", lyric)
        object.__setattr__(self, "midi", pitch)
        object.__setattr__(self, "beats", float(beats))
        object.__setattr__(self, "_written", None)
        if ph_len is not None and phonemes is None and not lyric:
            raise ScoreError(f"note {lyric!r}: ph_len on a rest")
        if "rough_type" in expr:  # a kind of rough voice: its name ("growl") or its number
            try:
                expr["rough_type"] = _rough.code(expr["rough_type"])
            except ValueError as e:
                raise ScoreError(f"note {lyric!r}: {e}") from None
        object.__setattr__(self, "_expr", MappingProxyType({k: float(v) for k, v in expr.items()}))
        object.__setattr__(self, "phonemes", tuple(phonemes) if phonemes else None)
        object.__setattr__(self, "ph_len", tuple(ph_len) if ph_len else None)
        object.__setattr__(self, "_auto", frozenset())

    @classmethod
    def rest(cls, beats: float) -> Note:
        """A rest."""
        return cls("", None, beats)

    @classmethod
    def breath(cls, beats: float) -> Note:
        """A breath (sung as a breath sound)."""
        return cls("AP", None, beats)

    @property
    def expr(self) -> Mapping[str, float]:
        """The note's expression (read-only; see :data:`EXPRESSION`)."""
        return self._expr

    @property
    def is_rest(self) -> bool:
        return self.midi is None and self.lyric == ""

    @property
    def _styled(self) -> bool:
        """Whether a style (revision 2 of the performance) wrote on it."""
        return self._expr.get("rev", 1) >= 2

    def replace(self, **changes: Any) -> Note:
        """A copy with lyric, pitch, beats or expression values changed (``None`` removes an expression)."""
        expr = dict(self._expr)
        mine = self._auto - set(changes)  # what is changed here is the caller's
        for k in list(changes):
            if k in EXPRESSION:
                v = changes.pop(k)
                if v is None:
                    expr.pop(k, None)
                else:
                    expr[k] = v
        lyric = changes.pop("lyric", self.lyric)
        pitch = changes.pop("pitch", self.midi)
        beats = changes.pop("beats", self.beats)
        phonemes = changes.pop("phonemes", self.phonemes)
        ph_len = changes.pop("ph_len", self.ph_len)
        if changes:
            raise TypeError(f"unknown fields {sorted(changes)}")
        new = Note(lyric, pitch, beats, phonemes=phonemes, ph_len=ph_len, **expr)._by_engine(mine)
        return new._as_written(self._written) if new.beats == self.beats else new

    def _by_engine(self, keys: Iterable[str]) -> Note:
        """The note with these keys of its expression also marked as written by the engine (the performance, a
        score rule) and not by a person (in place: for a note just made). Nothing sung reads the mark: a score that
        leaves the range the voices were trained on is warned of only for what a person wrote. A `.toki.yaml`
        keeps the mark of br, voi and ten (`auto`, hinase_toki._project); no other file does."""
        object.__setattr__(self, "_auto", frozenset(k for k in {*self._auto, *keys} if k in self._expr))
        return self

    def _as_written(self, beats: float | None) -> Note:
        """This note, known to be written `beats` long (a performance has moved its start; None: as long as it
        is). Not part of what the note is: two notes that differ in this alone are equal."""
        if beats == self._written:
            return self
        new = Note(self.lyric, self.midi, self.beats, phonemes=self.phonemes, ph_len=self.ph_len, **self._expr)
        object.__setattr__(new, "_auto", self._auto)
        object.__setattr__(new, "_written", None if beats is None else float(beats))
        return new

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Note is immutable; use .replace()")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Note):
            return NotImplemented
        return (self.lyric, self.midi, self.beats, dict(self._expr), self.phonemes, self.ph_len) == (
            other.lyric,
            other.midi,
            other.beats,
            dict(other._expr),
            other.phonemes,
            other.ph_len,
        )

    def __hash__(self) -> int:
        return hash((self.lyric, self.midi, self.beats, tuple(sorted(self._expr.items())), self.phonemes, self.ph_len))

    def __repr__(self) -> str:
        pitch = repr(midi_to_note(self.midi)) if self.midi is not None else "None"
        kv = "".join(f", {k}={v:g}" for k, v in self._expr.items())
        if self.phonemes:
            kv += f", phonemes={list(self.phonemes)!r}"
        if self.ph_len:
            kv += f", ph_len={list(self.ph_len)!r}"
        return f"Note({self.lyric!r}, {pitch}, {self.beats!r}{kv})"

    def _engine(self) -> _score.Note:
        return _score.Note(
            self.lyric,
            self.midi,
            self.beats,
            dict(self._expr),
            list(self.phonemes) if self.phonemes else None,
            list(self.ph_len) if self.ph_len else None,
            self._auto,
            self._written,
        )

    @classmethod
    def _from_engine(cls, n: _score.Note) -> Note:
        note = cls(n.lyric, n.midi, n.beats, phonemes=n.phonemes, ph_len=n.ph_len, **n.expr)
        return note._by_engine(n.auto)._as_written(n.written)


class Curve:
    """A lane of automation over the whole song: points (seconds, value), how to join them, how to apply them.

    unit: ``"cents"`` (pitch, mode add), ``"midi"`` (pitch, mode replace), ``"dB"`` (dynamics, breathiness,
    voicing), ``"logit"`` (tension, a voice that takes it), or ``""`` (gender -1..1, velocity, expr; roughness
    0..1, on the vowels). mode: ``add`` to what the
    voice sings, ``scale`` it (pitch: the movement around the notes), or ``replace`` it. interp: ``linear``,
    ``step`` or ``smooth``. Before the first point the curve does nothing; after the last it holds the last value.

    >>> Curve([(12.0, 0), (12.4, 80), (12.8, 0)], unit="cents").mode
    'add'
    """

    __slots__ = ("interp", "mode", "points", "unit")

    def __init__(
        self, points: Iterable[tuple[float, float]], *, unit: str = "", mode: str = "add", interp: str = "linear"
    ) -> None:
        pts = tuple(sorted((float(t), float(v)) for t, v in points))
        if not pts:
            raise ScoreError("a curve needs at least one point")
        if mode not in _lanes.MODES:
            raise ScoreError(f"curve mode {mode!r}: one of {', '.join(_lanes.MODES)}")
        if interp not in _lanes.INTERPS:
            raise ScoreError(f"curve interp {interp!r}: one of {', '.join(_lanes.INTERPS)}")
        self.points, self.unit, self.mode, self.interp = pts, unit, mode, interp

    def _lane(self) -> _lanes.Lane:
        return _lanes.Lane(self.points, self.mode, self.interp)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Curve):
            return NotImplemented
        return (self.points, self.unit, self.mode, self.interp) == (other.points, other.unit, other.mode, other.interp)

    def __hash__(self) -> int:
        return hash((self.points, self.unit, self.mode, self.interp))

    def __repr__(self) -> str:
        return f"Curve({list(self.points)!r}, unit={self.unit!r}, mode={self.mode!r}, interp={self.interp!r})"


class Score(Sequence[Note]):
    """Notes and a tempo: beats per minute, or a tempo map ``[(beat, bpm), ...]`` (the first at beat 0).

    >>> s = Score([Note("か", "A4", 1), Note.rest(1)], tempo=120)
    >>> len(s), s.seconds
    (2, 1.0)
    >>> Score([Note("か", "A4", 2)], tempo=[(0, 60), (1, 120)]).seconds
    1.5
    """

    def __init__(self, notes: Iterable[Note], tempo: float | Sequence[tuple[float, float]] | None = None) -> None:
        self._notes = tuple(notes)
        if isinstance(tempo, (int, float)):
            if not _is_tempo(tempo):
                raise ScoreError(f"tempo must be positive, not {tempo}")
            tempo = float(tempo)
        elif tempo is not None:
            tempo = [(float(b), float(bpm)) for b, bpm in sorted(tempo)]
            if not tempo or tempo[0][0] != 0 or not all(_is_tempo(bpm) and math.isfinite(b) for b, bpm in tempo):
                raise ScoreError("a tempo map starts at beat 0 and every tempo is positive")
            if len(tempo) == 1:
                tempo = tempo[0][1]
        self.tempo: float | list[tuple[float, float]] | None = tempo
        self.meta: dict[str, Any] = {}  # what a project file says besides the notes (voice, seed, options, ...)
        self.curves: dict[
            str, Curve
        ] = {}  # lane -> Curve: pitch, dynamics, breathiness, voicing, gender, velocity, expr, roughness, tension
        self.phrase_seeds: dict[int, int] = {}  # phrase (0, 1, ...) -> its own seed

    @classmethod
    def load(cls, path: str | Path, *, lyrics: str | None = None, track: int | None = None) -> Score:
        """Reads a score: ``.txt``, ``.toki.yaml`` (a whole project), ``.ustx`` (OpenUtau: one track, ``track``
        0, 1, ..., by default the first that has notes), ``.ust`` (UTAU, see :meth:`from_ust`) or ``.mid`` (see
        :meth:`from_midi` for ``lyrics`` and ``track``)."""
        p = Path(path)
        name = p.name.lower()
        if track is not None and not name.endswith((".ustx", ".mid", ".midi")):  # not sung from another track
            raise ScoreError(f"{p}: track {track} asked for, but only a .mid and a .ustx have tracks (--track)")
        if name.endswith(".toki.yaml") or name.endswith(".toki.yml"):
            from . import _project

            return _project.load(p)
        if name.endswith(".ustx"):
            from . import _ustx

            return _ustx.load(p, track)
        if name.endswith(".ust"):
            return cls.from_ust(p)
        if name.endswith((".mid", ".midi")):
            return cls.from_midi(p, track=track, lyrics=lyrics)
        from ._score_io import tempo_lines

        try:
            notes = _score.read_score(p)
            text = _score.read_text(p)
            return cls([Note._from_engine(n) for n in notes], tempo_lines(text))
        except (ValueError, UnicodeDecodeError) as e:  # a ScoreError is a ValueError: the file is named
            raise ScoreError(f"{p}: {e}") from None

    @classmethod
    def from_midi(cls, path: str | Path, *, track: int | None = None, lyrics: str | None = None) -> Score:
        """A MIDI melody as a score.

        track: the melody's track index; by default the one most likely to be the sung tune (one voice, in a
        singer's range, the one the file's words are on: see :meth:`midi_tracks`).  Chords in it are sung by
        their top note.  lyrics: kana or Korean spelling, one syllable per note (っ and ゃゅょ joined to the
        syllable before; extra notes hold the vowel); without them the file's own lyric events are sung (kana,
        Korean or romaji), and a file with no words is sung on la."""
        from ._score_io import from_midi

        out: Score = from_midi(cls, Note, path, track, lyrics)
        return out

    @classmethod
    def from_ust(
        cls,
        path: str | Path,
        *,
        shortest: float = 0.125,
        through: float = 0.0,
        breath: float = 0.0,
        expression: bool = False,
    ) -> Score:
        """A UTAU score (.ust) as Toki sings it.

        Its lyric field holds a voicebank's sample names; they are read as what they mean: a VCV alias ("a か")
        and a pitch suffix ("か D4") as the syllable, romaji as kana, a breath sample (息, br2) as a breath, a
        lone t or k as a っ on the syllable before it, a vowel's release ("a R") as a rest.  Tempo changes are kept.

        Lengths in beats.  shortest: a syllable shorter than this takes the difference from the note before it.
        through: gaps up to this inside a line are sung through (0: every rest is kept, as a song with cuts
        wants; about 0.3 for a bank-style score whose small stops would chop Toki's line).  breath: breaths
        shorter than this grow into the rest before them, or are left out.

        expression: also read each note's Intensity, Velocity, VBR, pitch points (PBS/PBW/PBY) and g and B flags
        as dyn, vel, vibrato, scoop/fall/port, gen and br (as :meth:`save` writes them: docs/formats.md).  Off by
        default: a UST made for a UTAU voicebank carries that bank's vibrato and bends, and Toki's own performance
        leaves a note's expression alone."""
        from . import _ust

        out: Score = _ust.load(
            cls, Note, path, shortest=shortest, through=through, breath=breath, expression=expression
        )
        return out

    @staticmethod
    def midi_tracks(path: str | Path) -> list[dict[str, Any]]:
        """The tracks of a MIDI file that have notes, each with its name, note count, range, how much of it is one
        voice, how many words it carries and a score: the highest is the track :meth:`from_midi` sings."""
        from ._score_io import midi_tracks

        return midi_tracks(path)

    def save(self, path: str | Path) -> None:
        """Writes the score: ``.txt`` (notes and tempo), ``.toki.yaml`` (everything), ``.ustx`` (OpenUtau) or
        ``.ust`` (UTAU). A ``.ust`` and a ``.ustx`` carry less than a ``.toki.yaml``: docs/formats.md says what each
        keeps, and saving a ``.ust`` warns of what it left out. Audio and MIDI are not scores to save
        (``voice.sing(score).save("vocal.wav")`` sings one)."""
        p = Path(path)
        name = p.name.lower()
        if name.endswith(_NOT_SAVED):
            what = "MIDI" if name.endswith((".mid", ".midi")) else "audio"
            raise ScoreError(
                f"{p.name}: Score.save writes no {what} (.txt, .toki.yaml, .ustx or .ust); "
                + ("sing it with voice.sing(score).save(path)" if what == "audio" else "save a .ust or .ustx")
            )
        kept = self.meta.get("style_options") or {}  # (hinase_toki.styles.OPTIONS)
        if kept and not name.endswith((".toki.yaml", ".toki.yml")):
            log.warning(
                "%s has no place for the options the style was sung with (%s): a .toki.yaml keeps them",
                p.name,
                ", ".join(f"{k} {v:g}" for k, v in kept.items()),
            )
        if name.endswith(".ust"):
            from . import _ust

            _ust.save(self, p)
            return None
        if name.endswith(".toki.yaml") or name.endswith(".toki.yml"):
            from . import _project

            return _project.save(self, p)
        if name.endswith(".ustx"):
            from . import _ustx

            return _ustx.save(self, p)
        first = self.tempo if isinstance(self.tempo, float) or self.tempo is None else self.tempo[0][1]
        _score.write_score(p, self._engine_notes(), first)
        if isinstance(self.tempo, list):
            extra = "".join(f"tempo: {bpm:g} at {b:g}\n" for b, bpm in self.tempo[1:])
            text = p.read_text(encoding="utf-8").splitlines(keepends=True)
            p.write_text(text[0] + extra + "".join(text[1:]), encoding="utf-8", newline="\n")

    @property
    def tempo_map(self) -> list[tuple[float, float]]:
        """[(beat, bpm), ...] from beat 0."""
        if self.tempo is None:
            raise ScoreError("the score has no tempo")
        return [(0.0, self.tempo)] if isinstance(self.tempo, float) else list(self.tempo)

    def time_at(self, beat: float) -> float:
        """Seconds at this beat."""
        out, (b0, bpm) = 0.0, self.tempo_map[0]
        for b1, nxt in self.tempo_map[1:]:
            if beat <= b1:
                break
            out += (b1 - b0) * 60 / bpm
            b0, bpm = b1, nxt
        return out + (beat - b0) * 60 / bpm

    @property
    def seconds(self) -> float:
        """The score's length at its tempo."""
        return self.time_at(sum(n.beats for n in self._notes))

    def _for_engine(self, tempo: float | None = None) -> tuple[float, list[_score.Note]]:
        """(bpm, notes) to sing: a tempo map becomes one tempo with every length measured in its beats."""
        if tempo:
            if not _is_tempo(tempo):
                raise ScoreError(f"tempo must be positive, not {tempo}")
            return float(tempo), self._engine_notes()
        tmap = self.tempo_map
        bpm0 = tmap[0][1]
        if len(tmap) == 1:
            return bpm0, self._engine_notes()
        notes, pos, at = [], 0.0, 0.0  # at: where the note is written, whatever a performance has moved
        for n in self._notes:
            e = n._engine()
            secs = self.time_at(pos + n.beats) - self.time_at(pos)
            pos += n.beats
            long = n.beats if n._written is None else n._written
            if n._styled and e.written is not None:  # as long as it is where it is written, not where it is sung
                e.written = (self.time_at(at + long) - self.time_at(at)) * bpm0 / 60
            elif e.written is not None and n.beats > 0:  # measured in the same beats
                e.written *= secs * bpm0 / 60 / n.beats
            at += long
            e.beats = secs * bpm0 / 60
            notes.append(e)
        return bpm0, notes

    def transpose(self, semitones: int) -> Score:
        """Every sung note moved by this many semitones, and with them a pitch curve that replaces the pitch (MIDI
        note numbers); a curve added to the pitch (cents) bends the moved notes as it bent these."""
        out = self._with([n.replace(pitch=n.midi + semitones) if n.midi is not None else n for n in self._notes])
        c = out.curves.get("pitch")
        if c is not None and c.mode == "replace":
            moved = [(t, v + semitones) for t, v in c.points]
            out.curves["pitch"] = Curve(moved, unit=c.unit, mode=c.mode, interp=c.interp)
        return out

    def _with(self, notes: Iterable[Note]) -> Score:
        """These notes with this score's tempo, curves and phrase seeds."""
        out = Score(notes, self.tempo)
        out.curves, out.phrase_seeds, out.meta = dict(self.curves), dict(self.phrase_seeds), copy.deepcopy(self.meta)
        return out

    def _written_starts(self) -> list[float]:
        """The beat each sung note is written on, whatever a performance has moved."""
        out, t = [], 0.0
        for n in self._notes:
            if n.midi is not None and n.lyric not in ("", "AP"):
                out.append(t)
            t += n.beats if n._written is None else n._written
        return out

    def _engine_notes(self) -> list[_score.Note]:
        return [n._engine() for n in self._notes]

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return self._slice(i)
        return self._notes[i]

    def _slice(self, i: slice) -> Score:
        """Notes i with the meta, and the tempo and curves as they are under those notes, moved to start where the
        first of them starts (a score without a tempo cannot place its curves: they are kept as they are). The meta
        placed by tick or bar moves too (`_placed_meta`). Phrase seeds stay with a slice from the first note: phrases
        are counted from there. A slice with a step keeps the meta only, without what is placed in time: its notes no
        longer follow each other."""
        start, _, step = i.indices(len(self._notes))
        if step == 1 and start == 0:
            return self._with(self._notes[i])
        out = Score(self._notes[i], self.tempo)
        out.meta = {k: v for k, v in copy.deepcopy(self.meta).items() if k not in PLACED_META}
        if step != 1:
            return out
        beat = sum(n.beats for n in self._notes[:start])
        out.meta.update(_placed_meta(self.meta, beat, beat + sum(n.beats for n in out._notes)))
        if self.tempo is None:
            out.curves = dict(self.curves)
            return out
        t0 = self.time_at(beat)
        tmap = self.tempo_map
        bpm = [b for at, b in tmap if at <= beat][-1]
        later = [(at - beat, b) for at, b in tmap if at > beat]
        out.tempo = [(0.0, bpm), *later] if later else bpm
        for lane, c in self.curves.items():
            before = [p for p in c.points if p[0] < t0][-1:]  # the point the curve comes into the slice from
            points = [(t - t0, v) for t, v in before + [p for p in c.points if p[0] >= t0]]
            out.curves[lane] = Curve(points, unit=c.unit, mode=c.mode, interp=c.interp)
        return out

    def same(self, other: Score) -> bool:
        """Whether both hold the same notes, tempo, curves, phrase seeds and meta (``==`` compares the notes and the
        tempo only).

        >>> a = Score([Note("か", "A4", 1)], tempo=120)
        >>> b = Score([Note("か", "A4", 1)], tempo=120)
        >>> b.curves["pitch"] = Curve([(0.0, 30)], unit="cents")
        >>> a == b, a.same(b)
        (True, False)
        """
        return (
            self == other
            and self.curves == other.curves
            and self.phrase_seeds == other.phrase_seeds
            and self.meta == other.meta
        )

    def __len__(self) -> int:
        return len(self._notes)

    def __iter__(self) -> Iterator[Note]:
        return iter(self._notes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Score):
            return NotImplemented
        return self._notes == other._notes and self.tempo == other.tempo

    def __hash__(self) -> int:
        tempo = tuple(self.tempo) if isinstance(self.tempo, list) else self.tempo  # a tempo map is a list
        return hash((self._notes, tempo))

    def __repr__(self) -> str:
        return f"Score({len(self._notes)} notes, tempo={self.tempo})"


def _placed_meta(meta: Mapping[str, Any], start: float, end: float) -> dict[str, Any]:
    """The meta placed in time for the notes from beat start to beat end, moved to start at 0: the phonemes moved
    by hand in OpenUtau (keyed by their note's tick) of the notes in there, and the time signatures from the bar the
    notes start in (only the one in force there when they start inside a bar: the bars after it would no longer be
    whole)."""
    from ._ustx import RESOLUTION

    out: dict[str, Any] = {}
    a, b = round(start * RESOLUTION), round(end * RESOLUTION)
    moved = {str(int(t) - a): dict(by) for t, by in (meta.get("openutau_offsets") or {}).items() if a <= int(t) < b}
    if moved:
        out["openutau_offsets"] = moved
    sigs = sorted([int(x) for x in sig] for sig in meta.get("time_signatures") or [])
    if sigs:
        at = 0.0  # the beat the signature in force starts at
        for k, (bar, per_bar, unit) in enumerate(sigs):
            length = per_bar * 4 / unit  # beats a bar
            if k + 1 == len(sigs) or start < at + (sigs[k + 1][0] - bar) * length:
                break
            at += (sigs[k + 1][0] - bar) * length
        into = (start - at) / length  # bars into this signature
        out["time_signatures"] = [[0, per_bar, unit]]
        if abs(into - round(into)) < 1e-9:
            first = bar + round(into)
            out["time_signatures"] += [[b - first, n, u] for b, n, u in sigs[k + 1 :]]
    return out
