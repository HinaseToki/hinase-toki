"""Scores: :class:`Note` and :class:`Score`, and the ``.txt`` score format.

Score lines: ``lyric NOTE beats [key=value ...]``; rests ``- 0 beats``; breaths ``AP 0 beats``;
an optional ``tempo: 120`` line.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from . import _score
from ._audio import midi_to_note, note_to_midi
from .errors import ScoreError

__all__ = ["EXPRESSION", "Note", "Score"]

EXPRESSION: tuple[str, ...] = _score.EXPRESSION


class Note:
    """One note: a lyric (kana, katakana or Korean spelling), a pitch and a length in beats, with expression.

    >>> Note("か", "A4", 1, vib=0.3)
    Note('か', 'A4', 1.0, vib=0.3)
    >>> Note.rest(0.5).is_rest
    True
    """

    __slots__ = ("_expr", "beats", "lyric", "midi")
    lyric: str
    midi: int | None
    beats: float
    _expr: Mapping[str, float]

    def __init__(self, lyric: str, pitch: str | int | None, beats: float, **expr: float) -> None:
        if beats < 0:
            raise ScoreError(f"note {lyric!r}: negative length {beats}")
        bad = set(expr) - set(EXPRESSION)
        if bad:
            raise ScoreError(f"note {lyric!r}: unknown expression {sorted(bad)} (one of {', '.join(EXPRESSION)})")
        if isinstance(pitch, str):
            try:
                pitch = note_to_midi(pitch)
            except ValueError as e:
                raise ScoreError(f"note {lyric!r}: {e}") from None
        object.__setattr__(self, "lyric", lyric)
        object.__setattr__(self, "midi", pitch)
        object.__setattr__(self, "beats", float(beats))
        object.__setattr__(self, "_expr", MappingProxyType({k: float(v) for k, v in expr.items()}))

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

    def replace(self, **changes: Any) -> Note:
        """A copy with lyric, pitch, beats or expression values changed (``None`` removes an expression)."""
        expr = dict(self._expr)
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
        if changes:
            raise TypeError(f"unknown fields {sorted(changes)}")
        return Note(lyric, pitch, beats, **expr)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Note is immutable; use .replace()")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Note):
            return NotImplemented
        return (self.lyric, self.midi, self.beats, dict(self._expr)) == (
            other.lyric,
            other.midi,
            other.beats,
            dict(other._expr),
        )

    def __hash__(self) -> int:
        return hash((self.lyric, self.midi, self.beats, tuple(sorted(self._expr.items()))))

    def __repr__(self) -> str:
        pitch = repr(midi_to_note(self.midi)) if self.midi is not None else "None"
        kv = "".join(f", {k}={v:g}" for k, v in self._expr.items())
        return f"Note({self.lyric!r}, {pitch}, {self.beats!r}{kv})"

    def _engine(self) -> _score.Note:
        return _score.Note(self.lyric, self.midi, self.beats, dict(self._expr))

    @classmethod
    def _from_engine(cls, n: _score.Note) -> Note:
        return cls(n.lyric, n.midi, n.beats, **n.expr)


class Score(Sequence[Note]):
    """Notes and a tempo (beats per minute).

    >>> s = Score([Note("か", "A4", 1), Note.rest(1)], tempo=120)
    >>> len(s), s.seconds
    (2, 1.0)
    """

    def __init__(self, notes: Iterable[Note], tempo: float | None = None) -> None:
        self._notes = tuple(notes)
        if tempo is not None and tempo <= 0:
            raise ScoreError(f"tempo must be positive, not {tempo}")
        self.tempo = tempo

    @classmethod
    def load(cls, path: str | Path) -> Score:
        """Reads a ``.txt`` score."""
        p = Path(path)
        try:
            notes = _score.read_score(p)
            tempo = _score.score_tempo(p)
        except (ValueError, UnicodeDecodeError) as e:
            raise ScoreError(f"{p}: {e}") from None
        return cls([Note._from_engine(n) for n in notes], tempo)

    def save(self, path: str | Path) -> None:
        """Writes a ``.txt`` score."""
        _score.write_score(Path(path), self._engine_notes(), self.tempo)

    @property
    def seconds(self) -> float:
        """The score's length at its tempo."""
        if self.tempo is None:
            raise ScoreError("the score has no tempo")
        return sum(n.beats for n in self._notes) * 60 / self.tempo

    def transpose(self, semitones: int) -> Score:
        """Every sung note moved by this many semitones."""
        return Score(
            [n.replace(pitch=n.midi + semitones) if n.midi is not None else n for n in self._notes], self.tempo
        )

    def _engine_notes(self) -> list[_score.Note]:
        return [n._engine() for n in self._notes]

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return Score(self._notes[i], self.tempo)
        return self._notes[i]

    def __len__(self) -> int:
        return len(self._notes)

    def __iter__(self) -> Iterator[Note]:
        return iter(self._notes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Score):
            return NotImplemented
        return self._notes == other._notes and self.tempo == other.tempo

    def __hash__(self) -> int:
        return hash((self._notes, self.tempo))

    def __repr__(self) -> str:
        return f"Score({len(self._notes)} notes, tempo={self.tempo})"
