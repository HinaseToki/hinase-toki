"""The melody: the model's pitch curve kept on the score, vibrato, and the notes' own shapes (MIDI units per frame)."""

from __future__ import annotations

import numpy as np

from ._audio import FT, Array
from ._score import Note


# ---------------------------------------------------------------- pitch
def center_notes(
    pitch: Array,
    frames: list[int],
    notes: list[int | None],
    limit: float | None = 0.35,
    edge: int = 4,
    limits: list[float | None] | None = None,
    shortest: int = 6,
) -> Array:
    """Pitch curve [1, n] in MIDI units, frames per note, note numbers (None = rest). A note whose
    steady part sits more than `limit` semitones off moves by that offset, eased in and out over
    `edge` frames so the joins stay smooth."""
    pitch = np.array(pitch, dtype="float32", copy=True)
    pos = 0
    for k, (n, m) in enumerate(zip(frames, notes)):
        a, b = pos, pos + n
        pos = b
        lim = limits[k] if limits is not None and limits[k] is not None else limit
        if m is None or n < shortest or lim is None or lim <= 0:
            continue
        off = float(np.median(pitch[0, a + n // 4 : b - n // 6])) - m
        if abs(off) <= lim:
            continue
        shift = np.full(n, off, "float32")
        k = min(edge, n // 3)
        if k:
            shift[:k] *= np.linspace(0.3, 1, k)
            shift[-k:] *= np.linspace(1, 0.3, k)
        pitch[0, a:b] -= shift
    return pitch


def steady_notes(
    pitch: Array, frames: list[int], notes: list[Note], attack: float | None, hold: float | None, near: float = 0.3
) -> Array:
    """Pitch curve [1, n] (MIDI). attack (s): a note reached from the note before it is within `near` semitones of
    its steady pitch by then (the glide starts where the model starts it and is only made shorter). hold
    (semitones): a phrase's last note falls at most this far into the rest after it, plus a quarter of the rest of
    the fall. Notes are measured against their own steady part (25-85 %), so detune and vibrato stay."""
    p = np.array(pitch, dtype="float32", copy=True)
    if attack is None and hold is None:
        return p
    starts = np.cumsum([0] + list(frames))
    for i, (n, note) in enumerate(zip(frames, notes)):
        a, b = int(starts[i]), int(starts[i + 1])
        if note.midi is None or n < 6:
            continue
        steady = float(np.median(pitch[0, a + n // 4 : b - n // 6]))
        prev = notes[i - 1] if i else None
        if attack and prev is not None and prev.midi is not None:
            k = int(n * 0.45)
            dev = pitch[0, a : a + k] - steady
            ramp = np.clip(1 - np.arange(k) * FT / attack, 0, 1)
            far = np.abs(dev) > near
            p[0, a : a + k] = np.where(
                far, steady + np.sign(dev) * (near + (np.abs(dev) - near) * ramp), p[0, a : a + k]
            )
        nxt = notes[i + 1] if i + 1 < len(notes) else None
        if hold is not None and (nxt is None or nxt.midi is None):
            rest = frames[i + 1] if nxt is not None else 0
            lo, hi = a + int(n * 0.55), min(p.shape[1], b + min(rest, int(0.3 / FT)))
            drop = steady - p[0, lo:hi]
            p[0, lo:hi] = np.where(drop > hold, steady - (hold + (drop - hold) * 0.25), p[0, lo:hi])
    return p


def _wobble(x: Array, a: int, rate: float, jitter: bool) -> tuple[Array, Array]:
    """A vibrato's phase (radians) and depth factor over x (s, evenly spaced): a steady `rate`, or with jitter a
    rate drifting +-0.3 Hz and a depth +-15 %, slowly, as a singer's does; `a` (the note's first frame) sets
    where in that drift the note starts, so the same note always sings the same."""
    x = np.asarray(x, float)
    if not jitter:
        return 2 * np.pi * rate * x, np.ones_like(x)
    r = rate + 0.3 * np.sin(2 * np.pi * 0.7 * x + a)
    step = np.diff(x, prepend=x[0] if len(x) else 0.0)
    phase = 2 * np.pi * ((x[0] * rate if len(x) else 0.0) + np.cumsum(r * step))
    return phase, 1 + 0.15 * np.sin(2 * np.pi * 0.45 * x + 2 * a)


def flatten_notes(
    pitch: Array, frames: list[int], notes: list[Note], window: float = 0.4, lead: float = 0.15, tail: float = 0.08
) -> Array:
    """Pitch curve [1, n] (MIDI): on notes marked flat (0..1), the slow drift of the held part (a moving average over
    `window` s, longer than a vibrato's cycle) taken out by that share, around the held part's median: a long high note
    the model lets sag a semitone or two halfway stays level, its vibrato and its way in and out kept."""
    p = np.array(pitch, dtype="float32", copy=True)
    pos, k = 0, max(3, int(window / FT) | 1)
    for n, note in zip(frames, notes):
        a = pos
        pos += n
        amt = float(note.expr.get("flat", 0) or 0)
        lo, hi = a + int(lead / FT), a + n - int(tail / FT)
        if note.midi is None or amt <= 0 or hi - lo < k:
            continue
        x = p[0, lo:hi].astype(float)
        slow = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(x)]
        p[0, lo:hi] = (x - amt * (slow - np.median(x))).astype("float32")
    return p


def add_vibrato(
    pitch: Array, frames: list[int], notes: list[Note], depth: float = 0.13, min_len: float = 0.62, jitter: bool = False
) -> Array:
    """A long note held dead straight gets a late, gentle vibrato; one the model already sings with
    vibrato is left alone. A note's own `vib` sets the depth (0: none) whatever its length."""
    p = np.array(pitch, dtype="float32", copy=True)
    pos = 0
    for n, note in zip(frames, notes):
        a = pos
        pos += n
        want = note.expr.get("vib")
        if note.midi is None or want == 0 or (want is None and n * FT < min_len):
            continue
        t = np.arange(n) * FT
        if want is None:
            core = p[0, a + int(0.25 / FT) : a + n - 6]
            if len(core) < 20:
                continue
            k = min(41, len(core) // 2 * 2 - 1)
            slow = np.convolve(np.pad(core, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(core)]
            if (core - slow).std() >= 0.09:
                continue
        e = note.expr
        late = e["vib_delay"] if "vib_delay" in e else min(0.28, n * FT * 0.3)
        grow, fade = max(e.get("vib_in", 0.35), 1e-3), max(e.get("vib_out", 0.12), 1e-3)
        env = np.clip((t - late) / grow, 0, 1) * np.clip((n * FT - t) / fade, 0, 1)
        rate = e["vib_rate"] if "vib_rate" in e else 5.3 + 0.25 * np.sin(a)
        phase, scale = _wobble(t - late, a, rate, jitter)
        p[0, a : a + n] += ((depth if want is None else want) * env * scale * np.sin(phase)).astype("float32")
    return p


def lift_attacks(pitch: Array, frames: list[int], mids: list[int | None], under: float = 0.3, edge: int = 4) -> Array:
    """The first 60 % of each note no lower than `under` semitones below it (a note the model starts flat),
    back to the model's own curve over the last `edge` frames of that stretch."""
    p = np.array(pitch, dtype="float32", copy=True)
    pos = 0
    for n, m in zip(frames, mids):
        a, b = pos, pos + int(n * 0.6)
        pos += n
        if m is None or n < 6:
            continue
        lift = np.maximum(0.0, (m - under) - p[0, a:b])
        k = min(edge, len(lift) // 2)
        if k:
            lift[-k:] *= np.linspace(1, 0, k)
        p[0, a:b] += lift
    return p


def sing_long(
    pitch: Array,
    frames: list[int],
    notes: list[Note],
    every: float = 0.7,
    last: float = 0.6,
    rate: float = 5.5,
    depth: float = 0.25,
    onset: float = 0.3,
    fall: float = 0.5,
    tail: float = 0.15,
    jitter: bool = False,
) -> Array:
    """Long notes as a singer holds them (as tuned by ear, 2026-11-27): from `every` s (the phrase's
    last note from `last` s) a vibrato of `rate` Hz, +-`depth` semitones, growing in over .4 s after `onset` s;
    the phrase's last note also falls up to `fall` semitones over its last `tail`, eased. A note's own vib or
    fall is left to shape_pitch / add_vibrato."""
    p = np.array(pitch, dtype="float32", copy=True)
    end = max((i for i, n in enumerate(notes) if n.midi is not None), default=-1)
    pos = 0
    for i, (n, note) in enumerate(zip(frames, notes)):
        a = pos
        pos += n
        if note.midi is None or n * FT < (last if i == end else every):
            continue
        t = np.arange(n) * FT
        y = np.zeros(n)
        if "vib" not in note.expr:
            if jitter:
                phase, scale = _wobble(t - onset, a, rate, True)  # before the onset the envelope is 0
            else:
                phase, scale = 2 * np.pi * rate * np.maximum(t - onset, 0), np.float64(1.0)
            y += depth * np.clip((t - onset) / 0.4, 0, 1) * scale * np.sin(phase)
        k = int(n * tail) if i == end and "fall" not in note.expr else 0
        if k:
            y[-k:] -= fall * (1 - np.cos(np.linspace(0, np.pi / 2, k)))
        p[0, a : a + n] += y.astype("float32")
    return p


def _ease(x: Array) -> Array:
    eased: Array = np.square(1 - np.clip(x, 0, 1))
    return eased


def shape_pitch(pitch: Array, frames: list[int], notes: list[Note]) -> Array:
    """The notes' own detune (cents), scoop and fall (semitones), and portamento: `port` seconds gliding in from
    the sung note before (eased)."""
    p = np.array(pitch, dtype="float32", copy=True)
    pos, prev = 0, None
    for n, note in zip(frames, notes):
        a = pos
        pos += n
        e = note.expr
        if note.midi is not None and e.get("port") and prev is not None and n > 1:
            k = min(n, max(1, round(e["port"] / FT)))
            x = np.linspace(0, 1, k)
            p[0, a : a + k] += ((prev - note.midi) * (1 - (3 * x**2 - 2 * x**3))).astype("float32")
        if note.midi is not None:
            prev = note.midi
        if note.midi is None or not e.keys() & {"cents", "scoop", "fall"}:
            continue
        t = np.arange(n) * FT
        p[0, a : a + n] += (
            e.get("cents", 0) / 100
            - e.get("scoop", 0) * _ease(t / min(0.16, n * FT / 2))
            - e.get("fall", 0) * _ease((n * FT - FT - t) / min(0.2, n * FT / 2))
        ).astype("float32")
    return p
