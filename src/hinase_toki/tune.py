"""Pitch correction ("autotune") of a sung recording: Toki's own take or a person's, one voice at a time.

>>> import numpy as np
>>> from hinase_toki import tune
>>> t = np.arange(44100) / 44100
>>> flat = sum(np.sin(2 * np.pi * 431 * k * t) / k for k in range(1, 9)) / 4      # an A4 sung 36 cents flat
>>> done = tune.tune(flat, 44100, key="A major", mode="hard")
>>> done.report["cents_before"], done.report["cents_after"] < 3
(35.8, True)

Four steps, numpy only:

1. **track**: the pitch every 5.8 ms (YIN's difference function, the path through its dips chosen for the whole
   recording at once, so that an octave slip costs more than staying).  Breath, s, t and silence have no pitch.
2. **the notes meant**: from a score (each note's start moved to where the voice changes, up to 0.12 s), or from a
   key (`key="D minor"`, `"chromatic"`, or `"auto"`: the key the recording fits best).  In a key the notes are
   chosen as a path too, so a wide vibrato or a slide does not flip between two of them.
3. **the correction**: each note's middle is moved onto the pitch meant, and what the voice does inside the note is
   kept or ironed out:

     amount   0..1   how far a note is moved (1: all the way)
     speed    ms     how long the voice keeps its own way into and out of a note; after it, slow drift is ironed
                     out.  0: every note is there at once and the way between two notes is a step (the effect)
     vibrato  0..1   how much of the vibrato stays

4. **resynthesis**: the periods of the voice are laid closer together or further apart (TD-PSOLA), each one as it
   was sung, so the vowel and the voice's colour stay.  What has no pitch, and every stretch that needs no
   correction, is the same samples.

`MODES` names three settings: natural (moves notes, keeps slides and vibrato), pop (quicker, half the vibrato) and
hard (the robotic effect).
"""

from __future__ import annotations

import math
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._audio import NOTE_NAMES, Array, midi_to_hz
from .errors import ScoreError

if TYPE_CHECKING:
    from .score import Score

MODES: dict[str, dict[str, float]] = {
    "natural": {"amount": 1.0, "speed": 100.0, "vibrato": 1.0},
    "pop": {"amount": 1.0, "speed": 35.0, "vibrato": 0.5},
    "hard": {"amount": 1.0, "speed": 0.0, "vibrato": 0.0},
}
STEP = 256 / 44100  # s between two values of the pitch
RANGE = (60.0, 1400.0)  # Hz: the lowest and the highest pitch looked for
FAR = 3.5  # semitones: a note sung further than this from the one meant is another note, and is left alone
MOST = 6.0  # semitones a moment is moved at most
REACH = 0.12  # s either way a score's note may start where the voice changes
TAIL = 0.3  # s: a voice that sounds on after a note (or before it) still belongs to it
SWITCH = 0.045  # semitone seconds one change of note costs in a key (a turn of a semitone under 0.09 s is no note)
TURN = 0.13  # s: a note this short between two of the same pitch is that pitch's own vibrato or turn
VIBRATO = 0.4  # s: the mean that drift is read with; a vibrato of 5 Hz or more is not in it at all, one of 4 Hz hardly
UNTOUCHED = 0.01  # semitones: a stretch whose correction stays under this is left as sung
_CANDIDATES = 5
_TAPS = 16

MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
# Krumhansl-Kessler key profiles
_PROFILE = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}
_KEY = re.compile(r"^([A-Ga-g])([#b♯♭]?)\s*(major|minor|maj|min|M|m)?$")
_LETTER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Tuned:
    """A corrected recording: `audio` (as long and as many channels as what was given), the pitch sung and the pitch
    made (MIDI numbers every `STEP` s, NaN where there is none), the notes and a report."""

    audio: Array
    sample_rate: int
    before: Array
    after: Array
    notes: list[dict[str, float]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path, width: int = 3) -> Path:
        """Writes a WAV of `width` bytes a sample (2, 3 or 4)."""
        return write(path, self.audio, self.sample_rate, width)


def write(path: str | Path, y: Array, sr: int, width: int = 3) -> Path:
    """PCM WAV of 2, 3 or 4 bytes a sample, any number of channels, clipped to [-1, 1]."""
    if width not in (2, 3, 4):
        raise ValueError(f"a sample of {width} bytes (2, 3 or 4)")
    x = np.asarray(y, float)
    x = x[:, None] if x.ndim == 1 else x
    top = 2 ** (8 * width - 1)
    ints = np.clip(np.round(x * top), -top, top - 1).astype("<i4")
    raw = ints.astype("<i2").tobytes() if width == 2 else ints.tobytes()
    if width == 3:
        raw = np.frombuffer(raw, np.uint8).reshape(-1, 4)[:, :3].tobytes()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(raw)
    return out


# ---------------------------------------------------------------- 1. the pitch
def track(y: Array, sr: int, guide: Array | None = None) -> Array:
    """The pitch of one voice every `STEP` s as MIDI numbers (440 Hz is 69), NaN where nothing is sung on a pitch.

    guide: the pitch expected at each value (NaN: none), to settle which octave is meant where the sound leaves it
    open; it does not pull the pitch toward it."""
    return _Heard(y, sr).pitch(guide)


class _Heard:
    """What a recording's pitch may be at each value, read once and asked with one guide or another."""

    def __init__(self, y: Array, sr: int) -> None:
        x = np.asarray(y, float)
        self.sr, self.count = sr, max(1, math.ceil(len(x) / (STEP * sr)))
        self.silent = not len(x) or not np.any(x)
        if not self.silent:
            self.lags, self.costs, self.loud = _candidates(x, sr, self.count)

    def pitch(self, guide: Array | None = None) -> Array:
        count, sr = self.count, self.sr
        if self.silent:
            return np.full(count, np.nan)
        midi, costs = 69 + 12 * np.log2(sr / np.maximum(self.lags, 1.0) / 440.0), self.costs
        if guide is not None:
            off = np.abs(midi - np.asarray(guide, float)[:count, None])
            costs = costs + 0.25 * np.clip(np.nan_to_num(off, nan=0.0) - 6.0, 0.0, 2.0)
        path = _best_path(midi, costs, self.loud)
        row, pick = np.arange(count), np.minimum(path, _CANDIDATES - 1)
        out = np.where(path < _CANDIDATES, midi[row, pick], np.nan)
        # what was compared lies around half a lag after the window's own middle: read at the time it was asked for
        size, high = _window(sr)
        when = row + (size + self.lags[row, pick] - 2 * ((size + high + 2) // 2)) / 2 / (STEP * sr)
        for a, b in _runs(~np.isnan(out)):
            out[a:b] = np.interp(np.arange(a, b), np.maximum.accumulate(when[a:b]), out[a:b])
        return _drop_short(out, 4)


def _window(sr: int) -> tuple[int, int]:
    """(how many samples are compared with those a lag later, the longest lag)."""
    return int(0.026 * sr), math.ceil(sr / RANGE[0])


def _candidates(x: Array, sr: int, count: int) -> tuple[Array, Array, Array]:
    """For each value the lags (samples) of the deepest dips of YIN's normalised difference function, how deep
    each is (0: a perfect period; 9: no dip) and the level in dB under the recording's loudest moment."""
    low = max(2, int(sr / RANGE[1]))
    size, high = _window(sr)
    span = size + high + 2
    fft = 1 << math.ceil(math.log2(span + size))
    pad = np.pad(x, (span // 2, span + 1))
    starts = np.minimum(np.round(np.arange(count) * STEP * sr).astype(int), len(x))
    power = np.concatenate([[0.0], np.cumsum(pad**2)])
    lags, costs = np.ones((count, _CANDIDATES)), np.full((count, _CANDIDATES), 9.0)
    level = np.zeros(count)
    windows = np.lib.stride_tricks.sliding_window_view(pad, span)
    taus = np.arange(high + 2)
    for a in range(0, count, 512):
        at = starts[a : a + 512]
        seg = windows[at]
        spec = np.fft.rfft(seg, fft, axis=1)
        head = np.fft.rfft(seg[:, :size], fft, axis=1)
        same = np.fft.irfft(spec * np.conj(head), fft, axis=1)[:, : high + 2]
        own = power[at + size] - power[at]
        later = power[at[:, None] + taus + size] - power[at[:, None] + taus]
        diff = np.maximum(own[:, None] + later - 2 * same, 0.0)
        diff[:, 0] = 0.0
        mean = np.cumsum(diff, axis=1) / np.maximum(taus, 1)
        norm = np.where(mean > 1e-12, diff / np.maximum(mean, 1e-12), 1.0)
        level[a : a + 512] = own / size
        mid = norm[:, low:-1]
        dip = (mid < norm[:, low - 1 : -2]) & (mid <= norm[:, low + 1 :]) & (mid < 0.7)
        rank = np.where(dip, mid + 0.02 * np.log2(taus[low:-1] / low), 9.0)
        pick = np.argpartition(rank, _CANDIDATES, axis=1)[:, :_CANDIDATES]
        rows = np.arange(len(at))[:, None]
        tau = pick + low
        # the bottom of the dip lies between the samples: a parabola through the plain difference (not normalised)
        p, c, n = diff[rows, tau - 1], diff[rows, tau], diff[rows, tau + 1]
        curve = p - 2 * c + n
        shift = np.where(curve > 1e-15, 0.5 * (p - n) / np.maximum(curve, 1e-15), 0.0)
        lags[a : a + 512] = tau + np.clip(shift, -0.5, 0.5)
        costs[a : a + 512] = rank[rows, pick]
    return lags, costs, 10 * np.log10(level / max(float(np.max(level)), 1e-20) + 1e-12)


def _best_path(midi: Array, costs: Array, level: Array) -> Array:
    """The candidate at each value (`_CANDIDATES`: none, unvoiced) of the cheapest way through all of them."""
    none = np.where(level < -50, 0.0, 0.32)  # a dip shallower than this is noise
    n = len(costs)
    came = np.zeros((n, _CANDIDATES + 1), int)
    total = np.append(costs[0], none[0])
    step = np.zeros((_CANDIDATES + 1, _CANDIDATES + 1))
    step[-1, :-1] = step[:-1, -1] = 0.15  # the voice starts or stops
    for i in range(1, n):
        step[:-1, :-1] = np.minimum(np.abs(midi[i - 1][:, None] - midi[i][None, :]) * 0.12, 0.8)
        way = total[:, None] + step
        came[i] = np.argmin(way, axis=0)
        total = way[came[i], np.arange(_CANDIDATES + 1)] + np.append(costs[i], none[i])
    path = np.zeros(n, int)
    path[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        path[i - 1] = came[i, path[i]]
    path[(path < _CANDIDATES) & (costs[np.arange(n), np.minimum(path, _CANDIDATES - 1)] > 1)] = _CANDIDATES
    return path


def _runs(on: Array) -> list[tuple[int, int]]:
    """The stretches (from, to) where `on` holds."""
    edge = np.flatnonzero(np.diff(np.concatenate([[False], np.asarray(on, bool), [False]]).astype(int)))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2])]


def _drop_short(midi: Array, least: int) -> Array:
    for a, b in _runs(~np.isnan(midi)):
        if b - a < least:
            midi[a:b] = np.nan
    return midi


# ---------------------------------------------------------------- 2. the notes meant
def scale(key: str) -> tuple[int, ...]:
    """The pitch classes (0-11, C is 0) of a key: ``"D minor"``, ``"Dm"``, ``"F#"``, ``"Bb major"``, ``"chromatic"``.

    >>> scale("D minor")
    (0, 2, 4, 5, 7, 9, 10)
    """
    if key.strip().lower() == "chromatic":
        return tuple(range(12))
    got = _KEY.match(key.strip())
    if not got:
        raise ScoreError(f"key: {key!r} is not one (D minor, Dm, F# major, Bb, chromatic or auto)")
    tonic = _LETTER[got[1].upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(got[2], 0)
    steps = MINOR if got[3] in ("m", "min", "minor") else MAJOR
    return tuple(sorted((tonic + s) % 12 for s in steps))


def find_key(midi: Array) -> str:
    """The key whose notes the sung pitch (MIDI numbers, NaN: none) fits best."""
    sung = midi[~np.isnan(midi)]
    if not len(sung):
        return "chromatic"
    low = np.floor(sung).astype(int)
    part = sung - low  # shared between the two notes it lies between: a flat singer still counts for the right one
    time = np.bincount(low % 12, (1 - part) ** 2, 12) + np.bincount((low + 1) % 12, part**2, 12)
    if time.std() < 1e-9:
        return "chromatic"
    fits = [(float(np.corrcoef(np.roll(p, t), time)[0, 1]), t, m) for m, p in _PROFILE.items() for t in range(12)]
    _, tonic, mode = max(fits)
    return f"{NOTE_NAMES[tonic]} {mode}"


def _in_key(midi: Array, classes: tuple[int, ...]) -> tuple[Array, Array]:
    """(which note each value belongs to, -1: none; the notes' pitches): the path through the notes of the key that
    lies closest to the voice, a change costing `SWITCH`."""
    ids = np.full(len(midi), -1)
    pitches: list[float] = []
    for a, b in _runs(~np.isnan(midi)):
        x = midi[a:b]
        notes = np.array([m for m in range(int(x.min()) - 3, int(x.max()) + 5) if m % 12 in classes])
        cost = np.minimum(np.abs(x[:, None] - notes[None, :]), 3.0) * STEP
        total, stay = cost[0].copy(), np.zeros((b - a, len(notes)), int)
        for i in range(1, b - a):
            best = int(np.argmin(total))
            move = total[best] + SWITCH < total
            stay[i] = np.where(move, best, np.arange(len(notes)))
            total = np.where(move, total[best] + SWITCH, total) + cost[i]
        path = np.zeros(b - a, int)
        path[-1] = int(np.argmin(total))
        for i in range(b - a - 1, 0, -1):
            path[i - 1] = stay[i, path[i]]
        cuts = [0, *(np.flatnonzero(np.diff(path)) + 1).tolist(), b - a]
        parts = [(c, e, float(notes[path[c]])) for c, e in zip(cuts, cuts[1:])]
        for c, e, pitch in _without_turns(parts, x):
            ids[a + c : a + e] = len(pitches)
            pitches.append(pitch)
    return ids, np.array(pitches)


def _without_turns(parts: list[tuple[int, int, float]], x: Array) -> list[tuple[int, int, float]]:
    """The notes of a stretch (from, to, pitch) with every quick to and fro between two pitches made one note, on the
    one its middle lies closer to.  A way from one held note to another is one change,
    however it trembles."""
    short = TURN / STEP
    out, i = [], 0
    while i < len(parts):
        j = i
        while j + 2 < len(parts) and parts[j + 2][2] == parts[j][2] and parts[j + 1][1] - parts[j + 1][0] < short:
            j += 1
        end = j + 1 if j > i else i  # parts i .. end go to and fro
        held = [k for k in (i, end) if parts[k][1] - parts[k][0] >= short]
        if end > i and len({parts[k][2] for k in held}) < 2:
            a, b = parts[i][0], parts[end][1]
            mean = float(np.mean(x[a:b]))
            out.append((a, b, min((parts[i][2], parts[i + 1][2]), key=lambda m: abs(m - mean))))
            i = end + 1
        else:
            out.append(parts[i])
            i += 1
    return out


def _written(score: Score, offset: float) -> list[tuple[float, float, float]]:
    """(start s, end s, MIDI) of every note of a score that is sung."""
    out, beat = [], 0.0
    for n in score:
        if n.midi is not None and n.beats > 0 and n.lyric not in ("", "AP"):
            out.append((score.time_at(beat) + offset, score.time_at(beat + n.beats) + offset, float(n.midi)))
        beat += n.beats
    return out


def _wanted(rows: list[tuple[float, float, float]], count: int) -> Array:
    """The score's pitch at each value (NaN in a rest)."""
    out = np.full(count, np.nan)
    for s, e, m in rows:
        out[max(0, round(s / STEP)) : max(0, round(e / STEP))] = m
    return out


def _from_score(midi: Array, rows: list[tuple[float, float, float]]) -> tuple[Array, Array]:
    """As `_in_key`, from a score: a note starts where the voice leaves the one before it, within `REACH`, and takes
    the sound that runs on into a rest (or comes in early) within `TAIL`."""
    n = len(midi)
    ids = np.full(n, -1)
    starts = [r[0] / STEP for r in rows]
    ends = [r[1] / STEP for r in rows]
    for i in range(1, len(rows)):
        if starts[i] - ends[i - 1] < 1.5:  # one note runs into the next
            starts[i] = ends[i - 1] = _change(midi, rows[i - 1], rows[i])
    tail = TAIL / STEP
    for i in range(len(rows)):
        a, b = starts[i], ends[i]
        if i == 0 or starts[i] - ends[i - 1] >= 1.5:  # after a rest
            a -= tail if i == 0 else min(tail, (starts[i] - ends[i - 1]) / 2)
        if i + 1 == len(rows) or starts[i + 1] - ends[i] >= 1.5:
            b += tail if i + 1 == len(rows) else min(tail, (starts[i + 1] - ends[i]) / 2)
        ids[max(0, round(a)) : max(0, round(b))] = i
    ids[np.isnan(midi)] = -1
    return ids, np.array([r[2] for r in rows])


def _change(midi: Array, one: tuple[float, float, float], two: tuple[float, float, float]) -> float:
    """The value at which the voice goes from the first note to the second."""
    at = two[0] / STEP
    if one[2] == two[2]:
        return at
    back = min(REACH, 0.5 * (one[1] - one[0])) / STEP
    on = min(REACH, 0.5 * (two[1] - two[0])) / STEP
    a, b = max(0, round(at - back)), min(len(midi), round(at + on))
    if b - a < 2:
        return at
    x = midi[a:b]
    first, second = (np.nan_to_num(np.minimum(np.abs(x - m), 4.0), nan=0.0) for m in (one[2], two[2]))
    cuts = np.arange(b - a + 1)
    cost = np.r_[0.0, np.cumsum(first)] + second.sum() - np.r_[0.0, np.cumsum(second)]
    return float(a + np.argmin(cost + 0.02 * np.abs(cuts + a - at)))


def find_offset(midi: Array, score: Score, most: float = 60.0) -> float:
    """Where (s) in a recording the score starts: the place where most of the sung pitch lies on its notes, in any
    octave.  Looked for up to `most` s either way."""
    want = _wanted(_written(score, 0.0), max(1, math.ceil(score.seconds / STEP)))
    hop = 4  # 23 ms first, then every value around the best
    best, reach = 0, round(most / STEP)
    for step, around in ((hop, reach), (1, hop)):
        fits = [(_agree(midi, want, lag), -abs(lag), lag) for lag in range(best - around, best + around + 1, step)]
        top = max(fits)
        if top[0] <= 0:
            raise ScoreError("the recording and the score do not line up: give --offset")
        # the middle of the lags that fit as well
        same = [lag for fit, _, lag in fits if fit >= top[0] - 1e-9 and abs(lag - top[2]) <= hop]
        best = round(float(np.mean(same)))
    return best * STEP


def _agree(midi: Array, want: Array, lag: int) -> float:
    a, b = max(0, lag), min(len(midi), lag + len(want))
    if b - a < 40:
        return 0.0
    off = midi[a:b] - want[a - lag : b - lag]
    off = off[~np.isnan(off)]
    return float(np.sum(np.clip(1 - np.abs((off + 6) % 12 - 6), 0, None))) / max(1, int((~np.isnan(want)).sum()))


# ---------------------------------------------------------------- 3. the correction
def correction(
    midi: Array, ids: Array, pitches: Array, amount: float, speed: float, vibrato: float
) -> tuple[Array, list[dict[str, float]]]:
    """(semitones to move the voice by at each value, the notes): see the module's notes."""
    move, inside = np.full(len(midi), np.nan), np.zeros(len(midi))
    notes = []
    tau = speed / 1000 / STEP
    for i in np.unique(ids[ids >= 0]):
        where = np.flatnonzero(ids == i)
        x = midi[where]
        edge = min(len(x) // 4, round(0.08 / STEP))
        centre = float(np.median(x[edge : len(x) - edge]))
        off = pitches[i] - centre
        left = abs(off) > FAR
        notes.append(
            {
                "start": round(where[0] * STEP, 3),
                "end": round((where[-1] + 1) * STEP, 3),
                "pitch": float(pitches[i]),
                "sung": round(centre, 3),
                "left": float(left),
            }
        )
        move[where] = 0.0 if left else off
        if left:
            continue
        for a, b in _pieces(where):
            part = midi[a:b]
            quick = part - _slow(part)
            held = _held(b - a, tau)
            inside[a:b] = held * (part - centre - vibrato * quick)
        # ironing one side of a note more than the other moves its middle: that is put back
        rest = (x - centre - inside[where])[edge : len(x) - edge]
        move[where] = off - float(np.median(rest))
    out = np.zeros(len(midi))
    for a, b in _runs(~np.isnan(midi)):
        m = move[a:b]
        known = np.flatnonzero(~np.isnan(m))
        if not len(known):
            continue
        m = np.where(np.isnan(m), 0.0, m)  # sound that belongs to no note is left where it is
        out[a:b] = _eased(m, tau) - inside[a:b]
    return amount * np.clip(out, -MOST, MOST), notes


def _pieces(where: Array) -> list[tuple[int, int]]:
    cuts = np.flatnonzero(np.diff(where) > 1) + 1
    return [(int(p[0]), int(p[-1]) + 1) for p in np.split(where, cuts)]


def _held(n: int, tau: float) -> Array:
    """0..1 over a note: 0 where the voice keeps its own way (its first and last `tau` values), then 1."""
    if tau <= 0:
        return np.ones(n)
    k = np.arange(n) + 0.5
    out: Array = (1 - np.exp(-((k / tau) ** 2))) * (1 - np.exp(-((k[::-1] / tau) ** 2)))
    return out


def _slow(x: Array) -> Array:
    """The movement slower than a vibrato: a mean over `VIBRATO` s, the ends mirrored through their own value."""
    k = min(round(VIBRATO / STEP) | 1, 2 * len(x) - 1)
    h = k // 2
    if h < 1:
        return np.array(x)
    wide = np.pad(x, h, mode="reflect", reflect_type="odd") if len(x) > h else np.pad(x, h, mode="edge")
    w = np.hanning(k + 2)[1:-1]
    out: Array = np.convolve(wide, w / w.sum(), "valid")
    return out


def _eased(m: Array, tau: float) -> Array:
    """The notes' own corrections, each running into the next over `tau` values either side, and over a quarter of
    the shorter note at most: a short note between two others has its own correction too."""
    out: Array = np.array(m)
    cuts = [0, *(np.flatnonzero(np.diff(m)) + 1).tolist(), len(m)]
    for a, b, c in zip(cuts, cuts[1:], cuts[2:]):
        h = int(min(tau, (b - a) / 4, (c - b) / 4))
        if h > 0:
            up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * h) + 0.5) / (2 * h))
            out[b - h : b + h] = m[b - 1] + (m[b] - m[b - 1]) * up
    return out


# ---------------------------------------------------------------- 4. the voice laid out anew
def shift(y: Array, sr: int, midi: Array, move: Array) -> Array:
    """The recording (samples, or samples x channels) with its pitch `midi` moved by `move` semitones (both every
    `STEP` s)."""
    x = np.asarray(y, float)
    chan = x[:, None] if x.ndim == 1 else x
    out = chan.copy()
    mono = chan.mean(axis=1)
    for a, b in _runs(~np.isnan(midi)):
        if np.abs(move[a:b]).max() < UNTOUCHED:
            continue
        lo, hi = max(0, round((a - 0.5) * STEP * sr)), min(len(mono), round((b - 0.5) * STEP * sr))
        if hi - lo < 4:
            continue
        at = (np.arange(lo, hi) / sr) / STEP
        frames = np.arange(a, b)
        hz = midi_to_hz(np.interp(at, frames, midi[a:b]))
        ratio = 2.0 ** (np.interp(at, frames, move[a:b]) / 12)
        _lay(chan, out, mono, lo, hz / sr, ratio)
    done: Array = out[:, 0] if x.ndim == 1 else out
    return done


def _phase(x: Array, turns: Array) -> Array:
    """The phase (in turns, growing) of the voice's first harmonic: what is left of the voice after it is turned back
    by the pitch tracked is slow, and says where in its period the voice stands."""
    size = min(len(x), int(2.5 / max(turns.min(), 1e-6))) | 1
    plain = np.cumsum(turns)
    back = x * np.exp(-2j * np.pi * plain)
    w = np.hanning(size + 2)[1:-1]
    fft = 1 << math.ceil(math.log2(len(x) + size))
    low = np.fft.ifft(np.fft.fft(back, fft) * np.fft.fft(w, fft))[size // 2 : size // 2 + len(x)]
    rest = np.unwrap(np.angle(low)) / (2 * np.pi)
    out: Array = np.maximum.accumulate(plain + rest)
    return out


def _marks(phase: Array, start: float) -> Array:
    """The places (samples, between them too) where the phase passes a whole number of turns past `start`."""
    whole = np.arange(math.ceil(phase[0] - start), math.floor(phase[-1] - start) + 1) + start
    rising = np.r_[True, np.diff(phase) > 0]
    out: Array = np.interp(whole, phase[rising], np.flatnonzero(rising))
    return out


def _lay(chan: Array, out: Array, mono: Array, lo: int, turns: Array, ratio: Array) -> None:
    """One voiced stretch, from sample `lo`: each period put at its new place, into `out`."""
    n = len(turns)
    x = mono[lo : lo + n]
    phase = _phase(x, turns)
    start = float(np.angle(np.sum(x**2 * np.exp(2j * np.pi * phase)))) / (2 * np.pi)  # where a period is loudest
    old = _marks(phase, start)
    new = _marks(phase + np.cumsum(turns * (ratio - 1)), start)
    if len(old) < 3 or len(new) < 3:
        return
    near = np.clip(np.searchsorted(old, new), 1, len(old) - 1)
    near -= new - old[near - 1] < old[near] - new
    gap = np.diff(new)
    before, after = np.r_[gap[0], gap], np.r_[gap, gap[-1]]
    first = np.maximum(np.ceil(new - before).astype(int), -lo)
    last = np.minimum(np.floor(new + after).astype(int), len(chan) - 1 - lo)
    size = np.maximum(last - first + 1, 0)
    which = np.repeat(np.arange(len(new)), size)
    at = np.arange(len(which)) - np.repeat(np.cumsum(size) - size, size) + first[which]
    far = at - new[which]
    w = 0.5 + 0.5 * np.cos(np.pi * np.clip(far / np.where(far < 0, before[which], after[which]), -1, 1))
    span = (lo, lo + int(at.max()) + 1) if at.min() >= 0 else (lo + int(at.min()), lo + int(at.max()) + 1)
    put, length = at + lo - span[0], span[1] - span[0]
    cover = np.bincount(put, w, length)
    move = old[near] - new
    whole = np.floor(move).astype(int)
    taps = np.arange(_TAPS) - _TAPS // 2 + 1
    d = (move - whole)[:, None] - taps
    kernel = np.sinc(d) * np.cos(np.pi * np.clip(d / _TAPS, -0.5, 0.5)) ** 2
    kernel /= kernel.sum(axis=1, keepdims=True)
    read = at + whole[which] + lo + _TAPS
    for c in range(chan.shape[1]):
        wide = np.pad(chan[:, c], _TAPS + 1)
        got = np.zeros(len(at))
        for k, tap in enumerate(taps):
            got += kernel[which, k] * wide[np.clip(read + tap + 1, 0, len(wide) - 1)]
        out[span[0] : span[1], c] = chan[span[0] : span[1], c] * (1 - cover) + np.bincount(put, w * got, length)


# ---------------------------------------------------------------- all of it
def settings(
    mode: str = "natural", amount: float | None = None, speed: float | None = None, vibrato: float | None = None
) -> dict[str, float]:
    """A mode's settings with your own over them, checked."""
    if mode not in MODES:
        raise ScoreError(f"tune: {mode!r} is not a mode ({', '.join(MODES)})")
    got = dict(MODES[mode])
    got.update({k: float(v) for k, v in (("amount", amount), ("speed", speed), ("vibrato", vibrato)) if v is not None})
    for k, top in (("amount", 1.0), ("speed", 1000.0), ("vibrato", 1.0)):
        if not 0 <= got[k] <= top:  # NaN is not either
            raise ScoreError(f"tune: {k} {got[k]:g} (0 to {top:g})")
    return got


def tune(
    audio: Any,
    sr: int,
    *,
    score: Score | None = None,
    key: str | None = None,
    mode: str = "natural",
    amount: float | None = None,
    speed: float | None = None,
    vibrato: float | None = None,
    offset: float | str = 0.0,
    a4: float = 440.0,
) -> Tuned:
    """A sung recording with its notes put right.

    audio: samples, or samples x channels (one voice; the channels are moved together).  score: the notes meant;
    without one, `key` (default "auto").  A voice an octave or more from the score is corrected in its own octave.
    offset: the recording's time (s) of the score's start, or "auto".  a4: the pitch of A4 it is tuned to (Hz)."""
    use = settings(mode, amount, speed, vibrato)
    x = np.asarray(audio, float)
    if x.ndim not in (1, 2) or not np.all(np.isfinite(x)):
        raise ValueError("audio: samples (or samples x channels), every one a number")
    if score is not None and key is not None:
        raise ScoreError("tune: a score or a key, not both")
    if not (sr >= 8000 and 380 <= a4 <= 500):
        raise ScoreError(f"tune: a sample rate of 8000 or more and an A4 of 380 to 500 Hz, not {sr} and {a4:g}")
    ref = 12 * math.log2(a4 / 440.0)
    mono = x if x.ndim == 1 else x.mean(axis=1)
    heard = _Heard(mono, sr)
    midi = heard.pitch() - ref
    report: dict[str, Any] = {"mode": mode, **use}
    if score is not None:
        midi, ids, pitches, more = _score_notes(heard, midi, ref, score, offset)
        report.update(more)
    else:
        key = find_key(midi) if key is None or key.strip().lower() == "auto" else key
        report["key"] = key
        ids, pitches = _in_key(midi, scale(key))
    move, notes = correction(midi, ids, pitches, **use)
    out = shift(x, sr, midi + ref, move)
    after = track(out if x.ndim == 1 else out.mean(axis=1), sr, midi + ref + move) - ref
    report.update(_said(notes, ids, midi, after, pitches))
    return Tuned(out, sr, midi + ref, after + ref, notes, report)


def _score_notes(
    heard: _Heard, midi: Array, ref: float, score: Score, offset: float | str
) -> tuple[Array, Array, Array, dict[str, Any]]:
    if offset == "auto":
        at = find_offset(midi, score)
    elif isinstance(offset, str) or not math.isfinite(offset):
        raise ScoreError(f"offset: {offset!r} (seconds, or auto)")
    else:
        at = float(offset)
    rows = _written(score, at)
    if not rows:
        raise ScoreError("tune: the score has no notes")
    off = midi - _wanted(rows, len(midi))
    off = off[~np.isnan(off)]
    octaves = 12 * round(float(np.median(off)) / 12) if len(off) else 0
    rows = [(s, e, m + octaves) for s, e, m in rows]
    midi = heard.pitch(_wanted(rows, len(midi)) + ref) - ref  # again, now that the octave is known
    ids, pitches = _from_score(midi, rows)
    return midi, ids, pitches, {"offset": round(at, 3), "octaves": octaves // 12}


def _said(notes: list[dict[str, float]], ids: Array, before: Array, after: Array, pitches: Array) -> dict[str, Any]:
    """The report: how far the notes' middles lay from what was meant, and lie now (read from the new sound)."""
    was, now = [], []
    for i, note in zip(np.unique(ids[ids >= 0]), notes):
        if note["left"]:
            continue
        where = np.flatnonzero(ids == i)
        edge = min(len(where) // 4, round(0.08 / STEP))
        made = after[where[edge : len(where) - edge]]
        made = made[~np.isnan(made)]
        if len(made):
            note["made"] = round(float(np.median(made)), 3)
            was.append(100 * abs(note["sung"] - pitches[i]))
            now.append(100 * abs(float(np.median(made)) - pitches[i]))
    return {
        "notes": len(notes),
        "left": int(sum(n["left"] for n in notes)),
        "cents_before": _mean(was),
        "cents_after": _mean(now),
    }


def _mean(v: list[float]) -> float | None:
    return round(float(np.mean(v)), 1) if v else None
