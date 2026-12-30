"""A whole song: every phrase sung on its own and placed at its time in the score."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ._audio import HOP, SR
from ._score import Note, ceiling_gain, phrases
from ._text import VOWELS
from ._voice import PAD, Options, Phrase, Voice, _styled, log
from .errors import LyricError, ScoreError


@dataclass
class Song:
    audio: np.ndarray
    phrases: list[Phrase]
    breaths: int
    gain: float = 1.0  # what the ceiling turned the song down by (a retake keeps it)


def end_cut(y: np.ndarray, at: int, fade: int = int(0.03 * SR)) -> None:
    """y silent from sample `at` on, faded out over the `fade` samples before it (in place)."""
    if at >= len(y):
        return
    at = max(0, at)
    f = min(fade, at)
    if f:
        y[at - f : at] *= np.linspace(1, 0, f)
    y[at:] = 0


TAIL = 0.03  # s a phrase takes to fall silent after its last sung frame (Options.tail)


def sung_end(ph: list[str], durs: list[int]) -> int:
    """The sample of a phrase's audio where its last sound that is no rest ends (its length when it ends on one)."""
    last = max((k for k, p in enumerate(ph) if p != "SP"), default=len(ph) - 1)
    return int(sum(durs[: last + 1])) * HOP


def lead_of(ph: list[str], durs: list[int]) -> int:
    """The samples of a phrase's audio before its first note that are the note's own: its leading consonants, which
    are sung before the beat (0 for a phrase that starts with a breath or a vowel)."""
    first = next((k for k, p in enumerate(ph) if k and p in VOWELS), 1)
    return int(sum(durs[1:first])) * HOP


def warn_cut_start(ph: list[str], durs: list[int], start: float) -> None:
    """Says so when a phrase's first consonants fall before the song's start (s; the first note stands on it): a
    file has no place for them."""
    v = next((k for k, p in enumerate(ph) if p in VOWELS and p not in ("SP", "AP")), 0)
    c = max((k + 1 for k, p in enumerate(ph[:v]) if p in VOWELS), default=0)  # its consonants: from the breath or rest
    cut = PAD - start - float(sum(durs[:c])) * HOP / SR
    if c < v and cut > 0.02:
        log.warning(
            "the first note's consonant (%r) is sung before its beat, and that is before the song starts: "
            "%.2f s of it are cut (put a rest before the first note to hear it)",
            " ".join(ph[c:v]),
            cut,
        )


def tail_of(p: Phrase, o: Options) -> int | None:
    """Where `place` starts a phrase's fade when the options ask for one (Options.tail), else None."""
    return sung_end(p.ph, p.durs) if o.tail else None


PHRASE_KEYS = (
    "steps",
    "vsteps",
    "clamp",
    "center",
    "vibrato",
    "floor",
    "depth",
    "vowel_share",
    "attack",
    "hold",
    "natural",
    "speed",
    "high",
    "high_br",
    "high_floor",
    "vowel_br",
    "seed",
)  # what a part can set; split / max_seconds make the phrases


def phrase_options(o: Options, over: dict[str, Any] | None) -> tuple[Options, int | None]:
    """The song's options with a part's settings (seed apart); unknown keys are an error."""
    over = dict(over or {})
    bad = set(over) - set(PHRASE_KEYS)
    if bad:
        raise ScoreError(f"unknown phrase settings {sorted(bad)} (one of {', '.join(PHRASE_KEYS)})")
    seed = over.pop("seed", None)
    return (replace(o, **over) if over else o), (int(seed) if seed is not None else None)


def render(
    voice: Voice,
    notes: list[Note],
    tempo: float,
    options: Options | None = None,
    progress: Callable[..., None] | None = None,
    only: set[int] | None = None,
    per_phrase: dict[int, dict[str, Any]] | None = None,
    cache: Any = None,
    ceiling: bool = True,
    lanes: dict[str, Any] | None = None,
) -> Song:
    """The whole song: every phrase sung on its own and placed at its time in the score. only: just these
    phrases (1, 2, ...), each exactly as the whole song has it (its breath and the rests around it); the rest
    of the song is silence."""
    o = options or Options()
    beat = 60 / tempo
    segs, beats = phrases(notes, beat, o.split, o.max_seconds, o.breaths)
    if not segs:
        raise ScoreError("no notes to sing")
    for i, n in enumerate(notes, 1):  # every lyric read before the first graph runs
        if n.sung:
            try:
                voice.kana_phonemes(n.lyric)
            except ValueError as e:
                raise LyricError(f"note {i} ({n.lyric!r}): {e}") from None
    after = {
        k: (segs[k][0] if k < len(segs) else None) for k in range(1, len(segs) + 1)
    }  # where the next phrase begins
    todo = [(k, sg) for k, sg in enumerate(segs, 1) if not only or k in only]
    mix = np.zeros(int((beats * beat + 2) * SR), np.float32)
    done: list[Phrase] = []
    voice._ranged.clear()  # a curve outside the trained range is said once per render
    for i, (k, (start, ns)) in enumerate(todo):
        ok, seed = phrase_options(o, (per_phrase or {}).get(k))
        v = voice.with_seed(seed)
        v.phrase = k
        v.lanes = dict(lanes or {})
        v.t0 = start * beat - PAD
        p = cache.sing(v, ns, beat, ok, k) if cache is not None else v.sing_phrase(ns, beat, ok)
        p.settings = {**(per_phrase or {}).get(k, {})}
        p.start = start * beat
        if k == 1:
            warn_cut_start(p.ph, p.durs, p.start)
        nxt = after[k]
        place(
            mix, p.wav, p.start, nxt * beat if nxt is not None else None, tail=tail_of(p, o), lead=lead_of(p.ph, p.durs)
        )
        done.append(p)
        if progress:
            progress(i + 1, len(todo), p, ns)
    gain = ceiling_gain(mix, _styled(notes)) if ceiling else 1.0  # the model's own level, kept; only clipping is
    if gain != 1.0:
        mix *= gain  # turned down (whole songs and retakes alike)
    return Song(mix, done, sum(1 for _, (_, ns) in todo for n in ns if n.lyric == "AP"), gain)


def place(
    mix: np.ndarray,
    wav: np.ndarray,
    start: float,
    next_start: float | None,
    sign: float = 1.0,
    tail: int | None = None,
    lead: int = 0,
) -> None:
    """A phrase's audio (sung with PAD s of margin) added into the song at `start` s, faded in 0.04 s before and
    out over 0.28 s of release, cut where the next phrase begins (in place; sign -1 takes it out again). lead: the
    samples its first consonants take before `start` (`lead_of`): it is faded in before them, so that they are heard
    whole. tail: the
    sample of `wav` where its last sung frame ends (`sung_end`): from there it fades over TAIL s and is silent
    after, so a voice that hums on into the rest is not heard there; None: the release as the voice sang it."""
    head, rel = max(0, int((PAD - 0.04) * SR) - lead), int((PAD - 0.28) * SR)  # 0.04 s before, 0.28 s of release
    f1, f2 = int(0.02 * SR), int(0.05 * SR)
    y = wav.copy()
    y[:head] = 0
    y[len(y) - rel :] = 0
    y[head : head + f1] *= np.linspace(0, 1, f1)
    y[len(y) - rel - f2 : len(y) - rel] *= np.linspace(1, 0, f2)
    if tail is not None:
        end_cut(y, tail + int(TAIL * SR), int(TAIL * SR))
    if next_start is not None:  # the release ends where the next phrase begins
        end_cut(y, int((next_start - (start - PAD)) * SR))
    at = int((start - PAD) * SR)
    a = max(at, 0)
    y = y[a - at :][: len(mix) - a]
    mix[a : a + len(y)] += sign * y
