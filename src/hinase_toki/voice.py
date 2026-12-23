"""A voice ready to sing: :func:`load`, :class:`Voice` and :class:`Song`."""

from __future__ import annotations

import dataclasses
import json
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import _limits, _voice, styles
from . import perform as _perform
from . import plan as _plan
from . import rules as _rules
from ._audio import SR, Array, write_wav
from .errors import LyricError, NotAVoice, ScoreError, UnsupportedControl, VoiceNotFound
from .options import OFF, SingOptions
from .plan import PhrasePlan, Plan
from .score import LANES, Note, Score

__all__ = ["DEFAULT_SEED", "Song", "Voice", "VoiceInfo", "load"]

DEFAULT_SEED = 1
Progress = Callable[[int, int], None]
RuleSwitch = bool | Mapping[str, Any]
FeelLike = str | Path | Mapping[str, Any] | _perform.Feel | None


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
    plan: Plan | None = None  # what was sung, for Voice.retake
    gain: float = 1.0  # how far the song was turned down to stay under the ceiling
    reused: int = 0  # phrases taken from render's cache instead of being sung

    @property
    def seconds(self) -> float:
        return len(self.audio) / self.sample_rate

    def save(self, path: str | Path) -> Path:
        """Writes a 16-bit WAV file."""
        return write_wav(path, self.audio, self.sample_rate)

    def _repr_html_(self) -> str:
        import base64
        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes((np.clip(self.audio, -1, 1) * 32767).astype("<i2").tobytes())
        data = base64.b64encode(buf.getvalue()).decode()
        return f'<audio controls src="data:audio/wav;base64,{data}"></audio> {self.seconds:.1f} s, seed {self.seed}'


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
        "vib_grow",
        "vib_ramp",
        "vib_at",
        "kobushi",
        "kobushi_n",
        "flip",
        "ovs",
        "drop",
        "drop_ms",
        "scoop_ms",
        "lvib",
        "on",
        "rough_len",
        "phonemes",
        "ph_len",
        "pitch",
        "dynamics",
        "breathiness",
        "voicing",
        "rough",
        "rough_type",
        "roughness",
        "fit",
        "tilt",
        "art",
        "pres",
        "pres_hz",
        "press",
        "asp",
        "sib",
        "keep",
        "rev",
        "exact",
    }
    if flags.get("use_key_shift_embed"):
        have |= {"gen", "gender"}
    if flags.get("use_tension_embed"):
        have |= {"ten", "tension"}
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
        feel: FeelLike = None,
        _session: _voice.SessionFactory | None = None,
    ) -> None:
        self.folder = Path(folder)
        self.feel: FeelLike = feel  # how this voice sings when :meth:`sing` is given no feel (None: exact)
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
        if int(raw.get("sample_rate", SR)) != SR:
            raise NotAVoice(
                f"{self.folder}: a {raw['sample_rate']} Hz voice; this version of hinase-toki sings {SR} Hz voices"
            )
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
            unknown = set(rules) - {"sokuon", "devoice", "devoice_top", "center_long", "flat_long"}
            if unknown:
                raise ScoreError(
                    f"unknown rules {sorted(unknown)} (sokuon, devoice, devoice_top, center_long, flat_long)"
                )
            for name, on in rules.items():
                if name == "devoice_top":  # a MIDI number; None or False: whispered at any pitch
                    if on is True or (on is not None and not isinstance(on, (int, float))):
                        raise ScoreError(f"rules devoice_top is a MIDI number (72 = C5) or None, not {on!r}")
                    settings[name] = None if on is None or on is False else int(on)
                elif not on:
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
        tempo, notes = score._for_engine()
        _rules.apply(notes, 60 / tempo, self._engine.kana_phonemes, self._rule_settings(rules), lyrics)
        return score._with(
            [Note._from_engine(n).replace(beats=o.beats)._as_written(o._written) for n, o in zip(notes, score)]
        )

    def plan(
        self,
        score: Score,
        *,
        tempo: float | None = None,
        lyrics: str | None = None,
        rules: RuleSwitch = True,
        options: SingOptions | None = None,
        seed: int | None = None,
        feel: FeelLike = None,
        _experimental: Mapping[str, Any] | None = None,
    ) -> Plan:
        """The cheap part of singing: phoneme lengths, pitch and voice curves per phrase, to look at and edit
        before :meth:`render` sings them (same arguments as :meth:`sing`). ``plan.performance`` says what the
        performance engine decided."""
        if score.tempo is None and not tempo:
            raise ScoreError("no tempo: give Score(tempo=...) or sing(tempo=...)")
        if not any(n.midi is not None and n.lyric not in ("", "AP") for n in score):
            raise ScoreError("the score has no notes to sing")
        self._check_lyrics(score)
        self._check_controls(score)
        high = _limits.too_high(self.info.name, [n.midi for n in score if n.lyric not in ("", "AP")])
        if high:
            _voice.log.warning(
                "%d notes at %s or above (the highest %s): %s loses its pitch there",
                high["notes"],
                high["from"],
                high["highest"],
                self.info.name,
            )
        done = self.perform(score, feel, tempo=tempo, seed=seed, options=options)
        score = done.score
        beat_tempo, notes = score._for_engine(tempo)
        _rules.apply(notes, 60 / beat_tempo, self._engine.kana_phonemes, self._rule_settings(rules), lyrics)
        opts = (done.sing_options(options) or SingOptions()).resolve(self.info.defaults, _experimental)
        use = seed if seed is not None else self.seed if self.seed is not None else DEFAULT_SEED
        seeds = [use, *score.phrase_seeds.values()]
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in seeds):
            raise ScoreError(
                f"a seed is a whole number, 0 or more (got {[x for x in seeds if not isinstance(x, int) or x < 0]})"
            )
        lanes = {k: c._lane() for k, c in score.curves.items()}
        with self._lock:
            made = _plan.make(self._engine, notes, beat_tempo, opts, use, dict(score.phrase_seeds), lanes)
        made.performance, made._given = done, options
        return made

    def perform(
        self,
        score: Score,
        feel: FeelLike = None,
        *,
        tempo: float | None = None,
        seed: int | None = None,
        options: SingOptions | None = None,
        _openutau: bool = False,
    ) -> _perform.Performance:
        """The score as this voice will sing it (``.score``) and what the performance engine decided
        (:mod:`hinase_toki.perform`): what :meth:`sing` does first. feel: as :meth:`sing` takes it. options: as
        :meth:`sing` takes them (where the voice breathes decides which breaths the performance shapes)."""
        opts = (options or SingOptions()).resolve(self.info.defaults)
        if tempo and score.tempo != float(tempo):  # sung at this tempo: its seconds are counted at it
            score = score._with(list(score))
            score.tempo = float(tempo)
        use = seed if seed is not None else self.seed if self.seed is not None else DEFAULT_SEED
        return _perform.perform(
            score,
            feel if feel is not None else self.feel,
            seed=use,
            controls=self.info.controls,
            tension=self._engine.ten_map,
            breaths=opts.breaths,
            singer=styles.Singer(self.info.name, opts.vowel_share, _openutau),
        )

    def replan(
        self, plan: Plan, *, keep: str | None = "pitch", seed: int | None = None, phrases: Sequence[int] | None = None
    ) -> Plan:
        """The plan predicted again around what you kept: keep="pitch" (lengths and pitch stay, the voice curves are
        predicted again), "durations" (lengths stay, pitch and curves again), None (everything again). Edited phoneme
        lengths stretch the pitch and curves with them. phrases: only these (0, 1, ...)."""
        with self._lock:
            return _plan.replan(self._engine, plan, keep, seed, set(phrases) if phrases is not None else None)

    def render(
        self, plan: Plan, *, progress: Progress | None = None, workers: int = 1, cache: str | Path | None = None
    ) -> Song:
        """Sings a plan (acoustic model and vocoder), every phrase at its place in the song. workers: phrases sung
        side by side; the song is the same sample for sample (worth it on machines with more than four cores).
        cache: a folder that keeps the phrases sung; a phrase planned exactly as one in it (notes, pitch, curves,
        options, seed, voice) is taken from it, so a song sung again after an edit sings only what changed
        (``song.reused`` counts them; a voice whose graphs take their noise as an input only)."""
        with self._lock:
            audio, phrases, gain, reused = _plan.sing(
                self._engine, plan, progress, workers, Path(cache) if cache is not None else None
            )
        seed = plan.phrases[0].seed if plan.phrases else DEFAULT_SEED
        return Song(np.asarray(audio, np.float32), SR, phrases, seed, plan, gain, reused)

    def acoustic(self, phrase: PhrasePlan, plan: Plan) -> tuple[Array, Array]:
        """One phrase's mel spectrogram and f0 (Hz per frame), before the vocoder."""
        with self._lock:
            v = _plan._voice_for(self._engine, phrase, plan)
            mel, f0, _ = v.acoustic(phrase._plan, _plan._options(phrase, plan))
        return mel, f0

    def vocode(self, mel: Array, f0: Array) -> Array:
        """The waveform of a mel spectrogram and its f0 (Hz per frame)."""
        with self._lock:
            return self._engine.vocode(mel, np.asarray(f0, np.float32).reshape(1, -1))

    def retake(
        self,
        song: Song,
        *,
        phrase: int | None = None,
        at: tuple[float, float] | None = None,
        seed: int | None = None,
        score: Score | None = None,
        lyrics: str | None = None,
        rules: RuleSwitch = True,
        feel: FeelLike = None,
    ) -> Song:
        """The song with one phrase sung again with another seed (phrase=3), or the pitch and voice curves of a
        stretch predicted again around what is kept (at=(32.0, 34.5), seconds). Every other sample and the song's
        level stay. seed: default the phrase's seed + 1000.

        score: the song's score with expression changed (a detune, less breathiness on a note); the phrase is
        sung from it, with its own seed unless another is given. lyrics, rules: as the song was sung. feel: how
        the score is performed (default: as the song was: a score as written is performed again the same way;
        "plain" for a score that is already the performed one, ``song.plan.performance.score``)."""
        target = phrase
        notes = opts = written = lanes = None
        if score is not None:
            if phrase is None or song.plan is None:
                raise ScoreError("retake: score= goes with phrase= and a song that has its plan")
            self._check_lyrics(score)
            self._check_controls(score)
            was = song.plan.performance
            if feel is None and was is not None:  # the same choices again, on the score as changed
                feel = "plain" if was.plain else was.feel
            sung_at = None if isinstance(score.tempo, list) else song.plan.tempo
            sung = song.plan.options  # what the song was performed for: its breaths, the vowels' least share
            as_sung = SingOptions(
                breaths=sung.breaths, vowel_share=OFF if sung.vowel_share is None else sung.vowel_share
            )
            done = self.perform(score, feel, tempo=sung_at, seed=song.seed, options=as_sung)
            score = done.score
            if was is not None:
                written = (was.score._written_starts(), score._written_starts())
            # the options a style asks for are its phrase's: this one's in, the ones of the style before out
            given, own = song.plan._given or SingOptions(), self.defaults
            styled = {**(was.options if was is not None else {}), **done.options}
            mine: dict[str, Any] = {
                k: done.options.get(k, getattr(own, k)) for k in styled if getattr(given, k) is None
            }
            opts = dataclasses.replace(sung, **mine)
            if done.rev > 1 or (was is not None and was.rev > 1):  # a style's fades and swells are its phrase's too
                lanes = {k: c._lane() for k, c in score.curves.items()}
            notes = score._for_engine()[1] if isinstance(score.tempo, list) else score._engine_notes()
            beat = 60 / song.plan.tempo
            _rules.apply(notes, beat, self._engine.kana_phonemes, self._rule_settings(rules), lyrics)
            if seed is None and 0 <= phrase < len(song.plan):
                seed = song.plan.phrases[phrase].seed
        if seed is None and song.plan is not None:
            base = song.plan.phrases[phrase].seed if phrase is not None and 0 <= phrase < len(song.plan) else song.seed
            seed = base + 1000
        with self._lock:
            use = seed if seed is not None else DEFAULT_SEED + 1000
            return _plan.retake(self._engine, song, target, at, use, notes, opts, written, lanes)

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
        workers: int = 1,
        feel: FeelLike = None,
        _experimental: Mapping[str, Any] | None = None,
    ) -> Song:
        """Sings a score with this voice's recommended settings and score rules: :meth:`plan` then :meth:`render`.

        feel: how it is performed (:mod:`hinase_toki.perform`). None: as the voice was loaded (``load(...,
        feel=...)``), else ``"exact"`` (a score with expression of its own: as written); ``"auto"``: chosen from the
        song; a manner by name (``"lead"``, ``"husky:0.5"``); a ``.feel.yaml``
        file, a mapping or a :class:`hinase_toki.perform.Feel` for the details; ``"plain"``: the voice alone,
        nothing added (the sound before 17.0). ``song.plan.performance`` says what was decided.

        lyrics: the song's lyrics in kana (the っ rule reads them). rules: False sings the score as written; a mapping
        turns single rules off (``{"devoice": False}``) or sets the pitch from which short syllables stay voiced
        (``{"devoice_top": 76}``; None: whispered at any pitch, as before 16.0). options: settings over the
        recommended ones. seed: the take (default: the voice's seed, else 1); ``score.phrase_seeds`` gives single
        phrases their own. workers: phrases sung side by side, the same song sample for sample (see :meth:`render`).
        """
        plan = self.plan(
            score,
            tempo=tempo,
            lyrics=lyrics,
            rules=rules,
            options=options,
            seed=seed,
            feel=feel,
            _experimental=_experimental,
        )
        song = self.render(plan, progress=progress, workers=workers)
        song.seed = seed if seed is not None else self.seed if self.seed is not None else DEFAULT_SEED
        return song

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
    feel: FeelLike = None,
) -> Voice:
    """A voice from a local export folder, or by name from Hugging Face (``"toki-1.6"``, ``"latest"``,
    ``"HinaseToki/toki-1.6"``), downloaded once into the cache (``$TOKI_HOME``, else ``~/.cache/hinase_toki``).
    feel: how the voice sings when :meth:`Voice.sing` is given none (``"plain"``: the voice alone, as before
    17.0; default: a manner chosen for each song)."""
    path = Path(name_or_path)
    if path.is_dir():
        return Voice(path, seed=seed, providers=providers, threads=threads, feel=feel)
    from .hub import fetch

    folder = fetch(str(name_or_path), revision=revision, offline=offline)
    if not folder.is_dir():
        raise VoiceNotFound(f"no voice at {folder}")
    return Voice(folder, seed=seed, providers=providers, threads=threads, feel=feel)
