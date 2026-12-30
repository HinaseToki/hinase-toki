"""Singing in steps you can edit: :class:`Plan` (what the model predicted, phrase by phrase) and the functions
behind ``Voice.plan`` / ``replan`` / ``render`` / ``retake``.

Steps: phoneme lengths -> pitch -> voice curves (breathiness, voicing) -> mel -> waveform. A plan holds the
first three as numpy arrays you may change in place; ``Voice.replan`` predicts some of them again around what you
kept; ``Voice.render`` sings the plan.
"""

from __future__ import annotations

import copy
import hashlib
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _render, _score, _voice
from ._audio import FT, SR, Array
from .errors import ScoreError

if TYPE_CHECKING:
    from .voice import Song

__all__ = ["Plan", "PhrasePlan"]


@dataclass
class PhrasePlan:
    """One phrase's prediction. ``durations`` (frames per phoneme), ``pitch`` (MIDI per frame) and ``curves`` (dB per
    frame, by name) may be edited in place; frames are FT = 512 / 44100 s and include 0.3 s of margin each side."""

    index: int
    start: float  # seconds from the start of the song
    next_start: float | None
    seed: int
    _plan: _voice.Plan = field(repr=False)
    _durs: list[int] = field(default_factory=list, repr=False)  # the phoneme lengths the arrays were made with
    _options: _voice.Options | None = field(default=None, repr=False)  # sung with these, not the plan's (retake)
    _lanes: dict[str, Any] | None = field(default=None, repr=False)  # and under these curves (retake in a style)

    def __post_init__(self) -> None:
        if self._plan is not None and not self._durs:
            self._durs = list(self._plan.durs)

    @property
    def phonemes(self) -> list[str]:
        return self._plan.ph

    @property
    def durations(self) -> list[int]:
        return self._plan.durs

    @property
    def pitch(self) -> Array:
        """MIDI per frame (a view: edit in place)."""
        row: Array = self._plan.pitch[0]
        return row

    @property
    def raw_pitch(self) -> Array:
        """The pitch model's own line, before the engine kept notes on pitch and added vibrato."""
        raw = self._plan.raw_pitch
        row: Array = (raw if raw is not None else self._plan.pitch)[0]
        return row

    @property
    def curves(self) -> dict[str, Array]:
        """breathiness, voicing (and energy, tension where predicted), dB per frame (views: edit in place)."""
        return {k: v[0] for k, v in self._plan.curves.items()}

    @property
    def f0(self) -> Array:
        """Hz per frame."""
        hz: Array = (440 * np.power(2.0, (self.pitch - 69) / 12)).astype(np.float32)
        return hz

    @property
    def seconds(self) -> float:
        return len(self.pitch) * FT


@dataclass
class Plan:
    """A score planned by ``Voice.plan``: one :class:`PhrasePlan` per phrase (0, 1, ...)."""

    phrases: list[PhrasePlan]
    tempo: float
    options: _voice.Options
    lanes: dict[str, Any]
    length: float  # seconds of the song
    performance: Any = None  # hinase_toki.perform.Performance: what the performance engine decided (Voice.plan)
    _given: Any = field(default=None, repr=False)  # the SingOptions a person gave (Voice.plan): None, none given

    def __iter__(self) -> Iterator[PhrasePlan]:
        return iter(self.phrases)

    def __len__(self) -> int:
        return len(self.phrases)

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><td>{p.index}</td><td>{p.start:.2f}</td><td>{p.seconds:.2f}</td><td>{p.seed}</td>"
            f"<td>{' '.join(p.phonemes[1:-1])}</td></tr>"
            for p in self.phrases
        )
        return f"<table><tr><th>phrase</th><th>start s</th><th>s</th><th>seed</th><th>phonemes</th></tr>{rows}</table>"


def _restretch(arr: Array, old: list[int], new: list[int]) -> Array:
    """A per-frame row [1, n] following phoneme lengths that changed: each phoneme's frames stretched to its new
    length."""
    out, pos = [], 0
    for a, b in zip(old, new):
        seg = arr[0, pos : pos + a]
        pos += a
        if b <= 0:
            continue
        x = np.linspace(0, max(len(seg) - 1, 0), b)
        out.append(np.interp(x, np.arange(len(seg)), seg) if len(seg) else np.zeros(b))
    return np.concatenate(out).astype(arr.dtype)[None]


def _voice_for(engine: _voice.Voice, p: PhrasePlan, plan: Plan) -> _voice.Voice:
    """The engine as this phrase sings with it: its seed, its place in the song, the song's lanes. A copy of its
    own (the graphs are shared), so phrases sung side by side never see each other's place."""
    v = copy.copy(engine.with_seed(p.seed))
    v.phrase = p.index + 1
    v.lanes = dict(_lanes(p, plan))
    v.t0 = p.start - _voice.PAD
    return v


def make(
    engine: _voice.Voice,
    notes: list[_score.Note],
    tempo: float,
    o: _voice.Options,
    seed: int,
    seeds: dict[int, int],
    lanes: dict[str, Any],
) -> Plan:
    beat = 60 / tempo
    segs, beats = _score.phrases(notes, beat, o.split, o.max_seconds, o.breaths)
    if not segs:
        raise ScoreError("the score has no notes to sing")
    plan = Plan([], tempo, o, lanes, beats * beat)
    for i, (start, ns) in enumerate(segs):
        nxt = segs[i + 1][0] * beat if i + 1 < len(segs) else None
        pp = PhrasePlan(i, start * beat, nxt, seeds.get(i, seed), None)  # type: ignore[arg-type]
        v = _voice_for(engine, pp, plan)
        pp._plan = v.plan_phrase(ns, beat, o)
        pp._durs = list(pp._plan.durs)
        plan.phrases.append(pp)
    return plan


def replan(engine: _voice.Voice, plan: Plan, keep: str | None, seed: int | None, only: set[int] | None) -> Plan:
    """keep: "pitch" (durations and pitch as they are; the curves again), "durations" (the pitch and curves again
    around the phonemes' lengths), None (everything again, new phoneme lengths too)."""
    if keep not in ("pitch", "durations", None):
        raise ScoreError(f"keep: 'pitch', 'durations' or None, not {keep!r}")
    beat = 60 / plan.tempo
    out = Plan([], plan.tempo, plan.options, plan.lanes, plan.length, plan.performance, plan._given)
    for p in plan.phrases:
        if only is not None and p.index not in only:
            out.phrases.append(p)
            continue
        q = PhrasePlan(p.index, p.start, p.next_start, seed if seed is not None else p.seed, p._plan)
        q._options, q._lanes, o = p._options, p._lanes, _options(p, plan)
        v = _voice_for(engine, q, out)
        pl = p._plan
        n = len(pl.pitch[0])
        if list(pl.durs) != p._durs or sum(pl.durs) != n:  # phoneme lengths edited: the arrays follow them
            old = p._durs
            pl = _voice.Plan(
                pl.notes,
                _word_frames(pl.words, pl.durs),
                pl.ph,
                list(pl.durs),
                pl.ph_note,
                pl.words,
                _restretch(pl.pitch, old, pl.durs),
                {k: _restretch(c, old, pl.durs) for k, c in pl.curves.items()},
                None,
                beat=pl.beat,
                vib=None if pl.vib is None else _restretch(pl.vib, old, pl.durs),
            )
        frames = int(sum(pl.durs))
        everywhere = np.ones(frames, bool)
        if keep is None:
            notes = [x for x in pl.notes[1:-1]]
            q._plan = v.plan_phrase(notes, beat, o)
        elif keep == "durations":
            q._plan = v.repredict(pl, o, everywhere, everywhere)
        else:
            q._plan = v.repredict(pl, o, None, everywhere)
        q._durs = list(q._plan.durs)
        out.phrases.append(q)
    return out


def _word_frames(words: list[list[str]], durs: list[int]) -> list[int]:
    """Frames per word (the linguistic graph's word_dur) from the phoneme lengths."""
    out, k = [], 0
    for w in words:
        out.append(int(sum(durs[k : k + len(w)])))
        k += len(w)
    return out


def _options(p: PhrasePlan, plan: Plan) -> _voice.Options:
    """What this phrase is sung with: the plan's options, but for a phrase sung again in another style."""
    return plan.options if p._options is None else p._options


def _lanes(p: PhrasePlan, plan: Plan) -> dict[str, Any]:
    """The song's curves as this phrase is sung under them: the plan's, but for one sung again in another style."""
    return plan.lanes if p._lanes is None else p._lanes


KEPT = 600  # phrases a cache folder holds at most (the oldest go first)
_CODE: list[str] = []  # the engine's own code, hashed once: another version sings again
# the options read only where a phrase is put into the song (_render.place), after the cache: a phrase's audio is
# the same whatever they say, so they are no part of its name
PLACED: dict[str, Any] = {"tail": False}


def phrase_key(engine: _voice.Voice, p: PhrasePlan, plan: Plan) -> str:
    """What a planned phrase sounds like, as a name: its notes, lengths, pitch and curves, the options it is sung
    with (not `PLACED`), its seed and place, the song's curves, the voice's files and the engine's code. The same
    key is the same audio (with an export that takes its noise as an input)."""
    if not _CODE:
        here = Path(__file__).parent
        _CODE.append(hashlib.sha256(b"".join(f.read_bytes() for f in sorted(here.glob("_*.py")))).hexdigest())
    pl = p._plan
    h = hashlib.sha256()
    files = sorted(f for f in Path(engine.dir).rglob("*") if f.is_file())
    said = [
        _CODE[0],
        [(str(f.relative_to(engine.dir)), f.stat().st_size, f.stat().st_mtime_ns) for f in files],
        repr(replace(_options(p, plan), **PLACED)),
        (p.seed, p.index, round(p.start, 6), p.next_start),
        [
            (n.lyric, n.midi, n.beats, sorted(n.expr.items()), n.phonemes, n.ph_len)
            + (() if n.written is None else (n.written,))
            + (("engine's ten",) if "ten" in n.auto else ())  # kept inside the voice's range; a person's is not
            + _voice.held_keys(n)  # and so is what a style wrote
            for n in pl.notes
        ],
        pl.ph,
        pl.durs,
        sorted((k, repr(v)) for k, v in _lanes(p, plan).items()),
    ]
    h.update(repr(said).encode())
    h.update(np.ascontiguousarray(pl.pitch, np.float32).tobytes())
    for k in sorted(pl.curves):
        h.update(k.encode() + np.ascontiguousarray(pl.curves[k], np.float32).tobytes())
    if pl.vib is not None:  # what a level that follows the vibrato moves with (only where a note asks: lvib)
        h.update(b"vib" + np.ascontiguousarray(pl.vib, np.float32).tobytes())
    return h.hexdigest()[:32]


def _edges(ph: _voice.Phrase, plan: Plan) -> dict[str, Any]:
    """Where a sung phrase begins and ends in its audio, for `_render.place`."""
    return {"tail": _render.tail_of(ph, plan.options), "lead": _render.lead_of(ph.ph, ph.durs)}


def _trim(folder: Path) -> None:
    files = sorted(folder.glob("*.npy"), key=lambda f: f.stat().st_mtime)
    for f in files[: max(0, len(files) - KEPT)]:
        f.unlink(missing_ok=True)


def sing(
    engine: _voice.Voice, plan: Plan, progress: Any = None, workers: int = 1, cache: Path | None = None
) -> tuple[Array, list[_voice.Phrase], float, int]:
    """The plan sung and placed: (audio, phrases, gain, phrases taken from the cache). workers: phrases sung side
    by side (threads; the graphs are shared and their noise is each phrase's own, so the song is the same sample
    for sample). Only an export that takes its noise as an input can: an older one draws from one process-wide
    stream, in order. cache: a folder that keeps every phrase sung; a phrase planned the same as one in it is not
    sung again (the same export condition)."""
    mix = np.zeros(int((plan.length + 2) * SR), np.float32)
    done = []
    reused = [0]
    if cache is not None and engine.noise_inputs:
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache = None

    def one(p: PhrasePlan) -> _voice.Phrase:
        f = cache / f"{phrase_key(engine, p, plan)}.npy" if cache is not None else None
        if f is not None and f.exists():
            try:
                wav = np.load(f)
            except (OSError, ValueError):  # a file cut short: sung again
                wav = None
            if wav is not None:
                os.utime(f)
                reused[0] += 1
                _voice_for(engine, p, plan).ranges(p._plan, _options(p, plan))  # the same take: the same warning
                return _voice.Phrase(p.start, wav, p._plan.ph, p._plan.durs, p._plan.pitch[0])
        ph = _voice_for(engine, p, plan).voice_phrase(p._plan, _options(p, plan))
        ph.start = p.start
        if f is not None:
            tmp = f.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(tmp, np.asarray(ph.wav, np.float32))
            os.replace(tmp, f)
        return ph

    workers = min(max(1, int(workers)), len(plan.phrases)) if engine.noise_inputs else 1
    # a curve outside the trained range is said once per render: side by side, when all are sung (_voice._Ranged)
    engine._ranged.clear(hold=workers > 1)
    if workers > 1:
        engine.warm(("acoustic", "vocoder"))  # loaded once, before the threads ask for them together
        try:
            with ThreadPoolExecutor(workers) as pool:
                sung = pool.map(one, plan.phrases)  # in the song's order, whichever is ready first
                for i, (p, ph) in enumerate(zip(plan.phrases, sung)):
                    _render.place(mix, ph.wav, p.start, p.next_start, **_edges(ph, plan))
                    done.append(ph)
                    if progress is not None:
                        progress(i + 1, len(plan.phrases))
        finally:
            engine._ranged.flush()
    for i, p in enumerate(plan.phrases if workers == 1 else []):
        ph = one(p)
        _render.place(mix, ph.wav, p.start, p.next_start, **_edges(ph, plan))
        done.append(ph)
        if progress is not None:
            progress(i + 1, len(plan.phrases))
    if done:
        _render.warn_cut_start(done[0].ph, done[0].durs, done[0].start)
    gain = _score.ceiling_gain(mix, any(_voice._styled(p._plan.notes) for p in plan.phrases))
    if cache is not None:
        _trim(cache)
    return mix * gain, done, gain, reused[0]


def retake(
    engine: _voice.Voice,
    song: Song,
    phrase: int | None,
    at: tuple[float, float] | None,
    seed: int,
    notes: list[_score.Note] | None = None,
    options: _voice.Options | None = None,
    written: tuple[list[float], list[float]] | None = None,
    lanes: dict[str, Any] | None = None,
) -> Song:
    """The song with one phrase sung again (phrase), or with the pitch and curves of a stretch predicted again around
    the rest (at, seconds); every other sample stays, and so does the song's level. notes: the whole score again
    with expression changed (the phrase is sung from them; its phrases must be the song's). options: what the
    phrase is sung with from here on (None: as it was). written: where each sung note is written, in the song's score
    and in the one given: a phrase that another way of singing starts later or earlier is still the song's, and
    starts where that way has it. lanes: with notes, the curves the phrase is sung under (None: the song's)."""
    from .voice import Song

    if song.plan is None:
        raise ScoreError("this song has no plan to retake (sing it with this version of hinase_toki)")
    plan = song.plan
    if (phrase is None) == (at is None):
        raise ScoreError("retake: give phrase= or at=, one of them")
    if phrase is None:
        a, b = at  # type: ignore[misc]
        hit = [p for p in plan.phrases if p.start - _voice.PAD <= a and b <= p.start - _voice.PAD + p.seconds]
        if not hit:
            raise ScoreError(f"retake at {a:g}-{b:g} s: not inside one phrase")
        target = hit[0]
    else:
        if not 0 <= phrase < len(plan.phrases):
            raise ScoreError(f"retake: phrase {phrase} (0..{len(plan.phrases) - 1})")
        target = plan.phrases[phrase]
    engine._ranged.clear()  # a curve outside the trained range is said once per retake, as per render
    after = plan.phrases[target.index + 1].start if target.index + 1 < len(plan.phrases) else None
    q = PhrasePlan(target.index, target.start, after, seed, target._plan, _options=target._options)
    q._lanes = target._lanes if notes is None else lanes
    if options is not None:
        q._options = None if options == plan.options else options
    o = _options(q, plan)
    if at is None:
        beat = 60 / plan.tempo
        mine = target._plan.notes[1:-1]
        if notes is not None:
            segs, _ = _score.phrases(notes, beat, plan.options.split, plan.options.max_seconds, plan.options.breaths)
            same = len(segs) == len(plan.phrases)
            first = 0  # the phrase's first sung note, counted from the song's
            for (s, ns), p in zip(segs, plan.phrases):
                there = abs(s * beat - p.start) < 1e-6 or (
                    written is not None and all(first < len(w) for w in written)
                    and abs(written[0][first] - written[1][first]) < 1e-6
                )  # fmt: skip
                same = same and there and len(ns) == len(p._plan.notes) - 2
                first += sum(n.sung for n in ns)
            if not same:
                raise ScoreError("retake: the score's phrases are not the song's (only expression may change)")
            mine = segs[target.index][1]
            start = segs[target.index][0] * beat
            if abs(start - target.start) >= 1e-6:  # else the song's to the last bit: it says which sample is the first
                q.start = start
        v = _voice_for(engine, q, plan)
        q._plan = v.plan_phrase(mine, beat, o)
    else:
        n = len(target.pitch)
        t = target.start - _voice.PAD + np.arange(n) * FT
        mask = (t >= at[0]) & (t <= at[1])
        v = _voice_for(engine, q, plan)
        q._plan = v.repredict(target._plan, o, mask, mask)
    q._durs = list(q._plan.durs)
    new = v.voice_phrase(q._plan, o)
    new.start = q.start
    old = song.phrases[target.index]
    audio = np.array(song.audio, copy=True)
    tmp = np.zeros_like(audio)
    _render.place(tmp, old.wav, target.start, target.next_start, **_edges(old, plan))
    _render.place(tmp, new.wav, q.start, q.next_start, sign=-1.0, **_edges(new, plan))
    audio -= tmp * song.gain
    phrases = list(song.phrases)
    phrases[target.index] = new
    plans = list(plan.phrases)
    plans[target.index] = q
    return Song(
        audio,
        song.sample_rate,
        phrases,
        song.seed,
        Plan(plans, plan.tempo, plan.options, plan.lanes, plan.length, plan.performance, plan._given),
        song.gain,
    )
