"""A voice ready to sing: :func:`load`, :class:`Voice` and :class:`Song`."""

from __future__ import annotations

import json
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import _render, _voice
from . import rules as _rules
from ._audio import SR, Array, write_wav
from .errors import LyricError, ScoreError, UnsupportedControl, VoiceNotFound
from .options import SingOptions
from .score import LANES, Note, Score

__all__ = ["DEFAULT_SEED", "Song", "Voice", "VoiceInfo", "load"]

DEFAULT_SEED = 1
Progress = Callable[[int, int], None]
RuleSwitch = bool | Mapping[str, bool]


@dataclass(frozen=True)
class VoiceInfo:
    """What ``toki.json`` says about a voice (empty values for a folder without one)."""

    name: str
    sample_rate: int = SR
    license: str = ""
    release: str = ""
    defaults: Mapping[str, Any] = field(default_factory=dict)
    rules: Mapping[str, Any] = field(default_factory=dict)
    controls: frozenset[str] = frozenset()
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Song:
    """A sung score: mono audio at :attr:`sample_rate` and the phrases it was sung in."""

    audio: Array
    sample_rate: int
    phrases: list[_voice.Phrase]
    seed: int

    @property
    def seconds(self) -> float:
        return len(self.audio) / self.sample_rate

    def save(self, path: str | Path) -> Path:
        """Writes a 16-bit WAV file."""
        return write_wav(path, self.audio, self.sample_rate)


def _controls(flags: Mapping[str, bool]) -> frozenset[str]:
    """The note expressions and curve lanes this voice takes."""
    have = {
        "dyn",
        "br",
        "voi",
        "vib",
        "cents",
        "scoop",
        "fall",
        "high",
        "center",
        "vs",
        "flat",
        "port",
        "vib_rate",
        "vib_delay",
        "vib_in",
        "vib_out",
        "phonemes",
        "ph_len",
        "pitch",
        "dynamics",
        "breathiness",
        "voicing",
    }
    if flags.get("use_key_shift_embed"):
        have |= {"gen", "gender"}
    if flags.get("use_tension_embed"):
        have.add("ten")
    if flags.get("use_speed_embed"):
        have |= {"vel", "velocity"}
    if flags.get("use_expr"):
        have.add("expr")
    return frozenset(have)


class Voice:
    """An exported voice. Make one with :func:`load`."""

    def __init__(
        self,
        folder: Path,
        *,
        seed: int | None = None,
        providers: Sequence[str] | None = None,
        threads: int | None = None,
        _session: _voice.SessionFactory | None = None,
    ) -> None:
        self.folder = Path(folder)
        self._engine = _voice.Voice(self.folder, _session or _voice.ort_sessions(providers, threads))
        self._lock = threading.Lock()
        self.seed = seed
        meta = self.folder / "toki.json"
        if meta.exists():
            raw = json.loads(meta.read_text(encoding="utf-8"))
        else:
            warnings.warn(
                f"{self.folder} has no toki.json: singing with the engine's defaults and no score rules",
                UserWarning,
                stacklevel=3,
            )
            raw = {}
        self.info = VoiceInfo(
            name=raw.get("name", self.folder.name),
            sample_rate=int(raw.get("sample_rate", SR)),
            license=raw.get("license", ""),
            release=raw.get("release", ""),
            defaults=dict(raw.get("defaults", {})),
            rules=dict(raw.get("rules", {})),
            controls=_controls(self._engine.flags),
            raw=raw,
        )

    @property
    def defaults(self) -> _voice.Options:
        """The options this voice sings with when none are given."""
        return SingOptions().resolve(self.info.defaults)

    def _rule_settings(self, rules: RuleSwitch) -> dict[str, Any]:
        if rules is False:
            return {}
        settings = dict(self.info.rules)
        if isinstance(rules, Mapping):
            unknown = set(rules) - {"sokuon", "devoice", "center_long", "flat_long"}
            if unknown:
                raise ScoreError(f"unknown rules {sorted(unknown)} (sokuon, devoice, center_long, flat_long)")
            for name, on in rules.items():
                if not on:
                    settings[name] = False if name == "sokuon" else None
        return settings

    def _check_controls(self, score: Score) -> None:
        """Every expression and curve the score uses is one this voice takes; phonemes it knows."""
        have = self.info.controls
        for i, n in enumerate(score):
            missing = (set(n.expr) - {"high", "center", "vs"}) - have
            if missing:
                raise UnsupportedControl(f"note {i}: {self.info.name} has no control for {sorted(missing)}")
            unknown = [x for x in n.phonemes or () if x not in self._engine.ids]
            if unknown:
                raise LyricError(f'note {i} ("{n.lyric}"): unknown phonemes {unknown}')
            if n.ph_len and len(n.ph_len) > len(n.phonemes or self._engine.kana_phonemes(n.lyric) if n.lyric else []):
                raise ScoreError(f'note {i} ("{n.lyric}"): more ph_len values than phonemes')
        for lane in score.curves:
            if lane not in LANES:
                raise ScoreError(f"unknown curve {lane!r} (one of {', '.join(LANES)})")
            if lane not in have:
                raise UnsupportedControl(f"{self.info.name} has no control for the {lane} curve")

    def _check_lyrics(self, notes: Sequence[Note]) -> None:
        for i, n in enumerate(notes):
            if n.phonemes:
                continue
            if n.midi is not None and n.lyric not in ("", "AP"):
                try:
                    self._engine.kana_phonemes(n.lyric)
                except ValueError as e:
                    raise LyricError(f'note {i} ("{n.lyric}"): {e}; use other kana') from None

    def apply_rules(self, score: Score, *, lyrics: str | None = None, rules: RuleSwitch = True) -> Score:
        """The score with this voice's score rules applied (what :meth:`sing` sings)."""
        notes = score._engine_notes()
        tempo = self._tempo(score, None)
        _rules.apply(notes, 60 / tempo, self._engine.kana_phonemes, self._rule_settings(rules), lyrics)
        return Score([Note._from_engine(n) for n in notes], score.tempo)

    @staticmethod
    def _tempo(score: Score, tempo: float | None) -> float:
        t = tempo or score.tempo
        if not t or t <= 0:
            raise ScoreError("no tempo: give Score(tempo=...) or sing(tempo=...)")
        return float(t)

    def sing(
        self,
        score: Score,
        *,
        tempo: float | None = None,
        lyrics: str | None = None,
        rules: RuleSwitch = True,
        options: SingOptions | None = None,
        seed: int | None = None,
        progress: Progress | None = None,
        _experimental: Mapping[str, Any] | None = None,
    ) -> Song:
        """Sings a score with this voice's recommended settings and score rules.

        lyrics: the song's lyrics in kana (the っ rule reads them). rules: False sings the score as written; a mapping
        turns single rules off (``{"devoice": False}``). options: settings over the recommended ones. seed: the
        take (default: the voice's seed, else 1).
        """
        beat_tempo = self._tempo(score, tempo)
        if not any(n.midi is not None and n.lyric not in ("", "AP") for n in score):
            raise ScoreError("the score has no notes to sing")
        self._check_lyrics(score)
        self._check_controls(score)
        notes = score._engine_notes()
        _rules.apply(notes, 60 / beat_tempo, self._engine.kana_phonemes, self._rule_settings(rules), lyrics)
        opts = (options or SingOptions()).resolve(self.info.defaults, _experimental)
        use = seed if seed is not None else self.seed if self.seed is not None else DEFAULT_SEED

        def report(done: int, total: int, *_: object) -> None:
            if progress is not None:
                progress(done, total)

        with self._lock:
            out = _render.render(
                self._engine.with_seed(use),
                notes,
                beat_tempo,
                opts,
                report,
                per_phrase={k + 1: {"seed": s} for k, s in score.phrase_seeds.items()} or None,
                lanes={k: c._lane() for k, c in score.curves.items()},
            )
        return Song(np.asarray(out.audio, np.float32), SR, out.phrases, use)

    def __repr__(self) -> str:
        return f"Voice({self.info.name!r})"


def load(
    name_or_path: str | Path,
    *,
    seed: int | None = None,
    providers: Sequence[str] | None = None,
    threads: int | None = None,
    revision: str | None = None,
    offline: bool = False,
) -> Voice:
    """A voice from a local export folder, or by name from Hugging Face (``"toki-1.4"``, ``"latest"``,
    ``"HinaseToki/toki-1.4"``), downloaded once into the cache (``$TOKI_HOME``, else ``~/.cache/hinase_toki``)."""
    path = Path(name_or_path)
    if path.is_dir():
        return Voice(path, seed=seed, providers=providers, threads=threads)
    from .hub import fetch

    folder = fetch(str(name_or_path), revision=revision, offline=offline)
    if not folder.is_dir():
        raise VoiceNotFound(f"no voice at {folder}")
    return Voice(folder, seed=seed, providers=providers, threads=threads)
