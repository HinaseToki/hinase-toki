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


SWINGS = 0.12  # s: a dip that is over within this long is a vibrato's lower half (4.2 Hz or faster), and no fall


def _undipped(x: Array, k: int) -> Array:
    """x with every dip shorter than k frames filled up to its edges; all else (a fall, a step) as it is."""
    wide = np.pad(x, k, mode="edge")
    tops = np.lib.stride_tricks.sliding_window_view(wide, k).max(axis=1)
    out: Array = np.lib.stride_tricks.sliding_window_view(tops, k).min(axis=1)[1 : len(x) + 1]
    return out


def steady_notes(
    pitch: Array, frames: list[int], notes: list[Note], attack: float | None, hold: float | None, near: float = 0.3
) -> Array:
    """Pitch curve [1, n] (MIDI). attack (s): a note reached from the note before it is within `near` semitones of
    its steady pitch by then (the glide starts where the model starts it and is only made shorter). hold
    (semitones): a phrase's last note falls at most this far into the rest after it, plus a quarter of the rest of
    the fall. Notes are measured against their own steady part (25-85 %), so detune and vibrato stay: a dip that
    is over within `SWINGS` s is the lower half of a vibrato, and no fall."""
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
            k = round(SWINGS / FT)
            way = _undipped(p[0, max(0, lo - k) : hi + k], k)[lo - max(0, lo - k) :][: hi - lo]
            p[0, lo:hi] += 0.75 * np.maximum(steady - way - hold, 0.0).astype("float32")
    return p


def _wobble(x: Array, a: int, rate: float, jitter: bool, ramp: Array | None = None) -> tuple[Array, Array]:
    """A vibrato's phase (radians) and depth factor over x (s, evenly spaced): a steady `rate`, or with jitter a
    rate drifting +-0.3 Hz and a depth +-15 %, slowly, as a singer's does; `a` (the note's first frame) sets
    where in that drift the note starts, so the same note always sings the same. ramp: the rate times this, frame
    by frame (a note's `vib_ramp`)."""
    x = np.asarray(x, float)
    if ramp is not None:
        r = (rate + (0.3 * np.sin(2 * np.pi * 0.7 * x + a) if jitter else 0.0)) * ramp
        step = np.diff(x, prepend=x[0] if len(x) else 0.0)
        cycles = np.cumsum((r + np.concatenate([r[:1], r[:-1]])) / 2 * step)  # the rate between two frames: their mean
        depth = 1 + 0.15 * np.sin(2 * np.pi * 0.45 * x + 2 * a) if jitter else np.ones_like(x)
        return 2 * np.pi * ((x[0] * rate if len(x) else 0.0) + cycles), depth
    if not jitter:
        return 2 * np.pi * rate * x, np.ones_like(x)
    r = rate + 0.3 * np.sin(2 * np.pi * 0.7 * x + a)
    step = np.diff(x, prepend=x[0] if len(x) else 0.0)
    phase = 2 * np.pi * ((x[0] * rate if len(x) else 0.0) + np.cumsum(r * step))
    return phase, 1 + 0.15 * np.sin(2 * np.pi * 0.45 * x + 2 * a)


JOIN = 6  # frames (70 ms) over which a levelled middle is joined to the note's own start and end


def flatten_notes(
    pitch: Array, frames: list[int], notes: list[Note], window: float = 0.4, lead: float = 0.15, tail: float = 0.08
) -> Array:
    """Pitch curve [1, n] (MIDI): on notes marked flat (0..1), the slow drift of the held part (a moving average over
    `window` s, longer than a vibrato's cycle) taken out by that share, around the held part's median: a long high note
    the model lets sag a semitone or two halfway stays level, its vibrato and its way in and out kept (the
    correction grows in and goes over `JOIN` frames, so that there is no step at its ends)."""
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
        at = np.minimum(np.arange(len(x)), np.arange(len(x))[::-1])
        join = _half((at + 1) / (min(JOIN, len(x) // 3) + 1))
        p[0, lo:hi] = (x - amt * join * (slow - np.median(x))).astype("float32")
    return p


def _vib_late(e: dict[str, float], n: int, late: float) -> float:
    """Where a note of n frames starts its vibrato (s): at the share `vib_at` of the note where it says so."""
    return float(np.clip(e["vib_at"], 0.0, 1.0)) * n * FT if "vib_at" in e else late


def _vib_shape(e: dict[str, float], t: Array, late: float) -> tuple[Array | None, Array | None]:
    """A note's `vib_ramp` and `vib_grow` as factors on its vibrato's rate and depth over t (s from the note's
    start, the note's frames): 1 where the vibrato starts (`late`), the value at the note's end, a straight line
    between. None: the note does not ask."""
    if "vib_ramp" not in e and "vib_grow" not in e:
        return None, None
    x = np.clip((t - late) / max(len(t) * FT - late, FT), 0.0, 1.0)
    return (
        1 + (max(float(e["vib_ramp"]), 0.0) - 1) * x if "vib_ramp" in e else None,
        1 + (max(float(e["vib_grow"]), 0.0) - 1) * x if "vib_grow" in e else None,
    )


def _note_vibrato(e: dict[str, float], n: int, a: int, depth: float, jitter: bool) -> Array:
    """The vibrato (semitones) over a note of n frames that starts at frame a: `depth` at its fullest, the note's
    own delay, fades, rate and shape (vib_delay or vib_at, vib_in, vib_out, vib_rate, vib_grow, vib_ramp)."""
    t = np.arange(n) * FT
    late = _vib_late(e, n, e["vib_delay"] if "vib_delay" in e else min(0.28, n * FT * 0.3))
    grow, fade = max(e.get("vib_in", 0.35), 1e-3), max(e.get("vib_out", 0.12), 1e-3)
    env = np.clip((t - late) / grow, 0, 1) * np.clip((n * FT - t) / fade, 0, 1)
    rate = e["vib_rate"] if "vib_rate" in e else 5.3 + 0.25 * np.sin(a)
    faster, deeper = _vib_shape(e, t, late)
    phase, scale = _wobble(t - late, a, rate, jitter, faster)
    if deeper is not None:
        scale = scale * deeper
    out: Array = depth * env * scale * np.sin(phase)
    return out


def own_vibrato(frames: list[int], notes: list[Note], jitter: bool = False) -> Array:
    """The vibratos the notes ask for themselves (`vib`), per frame, each as a share of its note's `vib`: +-1
    where it is fully grown, more where `vib_grow` deepens it, 0 on every other frame. What add_vibrato adds for
    those notes, so a level that follows it (`lvib`, hinase_toki._curves.level_shape) moves with the pitch."""
    out = np.zeros(sum(frames))
    pos = 0
    for n, note in zip(frames, notes):
        a = pos
        pos += n
        want = note.expr.get("vib")
        if note.midi is not None and want:
            out[a : a + n] = _note_vibrato(note.expr, n, a, want, jitter) / abs(want)
    return out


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
        if want is None:
            core = p[0, a + int(0.25 / FT) : a + n - 6]
            if len(core) < 20:
                continue
            k = min(41, len(core) // 2 * 2 - 1)
            slow = np.convolve(np.pad(core, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(core)]
            if (core - slow).std() >= 0.09:
                continue
        p[0, a : a + n] += _note_vibrato(note.expr, n, a, depth if want is None else want, jitter).astype("float32")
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
    fall is left to shape_pitch / add_vibrato; its vib_at, vib_grow and vib_ramp shape this vibrato too."""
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
            late = _vib_late(note.expr, n, onset)
            faster, deeper = _vib_shape(note.expr, t, late)
            if jitter or faster is not None:
                phase, scale = _wobble(t - late, a, rate, jitter, faster)  # before the onset the envelope is 0
            else:
                phase, scale = 2 * np.pi * rate * np.maximum(t - late, 0), np.float64(1.0)
            if deeper is not None:
                scale = scale * deeper
            y += depth * np.clip((t - late) / 0.4, 0, 1) * scale * np.sin(phase)
        k = int(n * tail) if i == end and "fall" not in note.expr else 0
        if k:
            y[-k:] -= fall * (1 - np.cos(np.linspace(0, np.pi / 2, k)))
        p[0, a : a + n] += y.astype("float32")
    return p


STEP_FRAMES = 4  # frames (46 ms) over which the pitch goes to the next note, there when that note's vowel starts
OWN = 0.1  # how much of the voice's own movement on a note stays when it is sung exactly, and that at most
OWN_MOST = 0.5  # semitones of it that are looked at


def exact_notes(pitch: Array, frames: list[int], notes: list[Note]) -> Array:
    """Pitch curve [1, n] (MIDI) of notes marked exact (0..1): straight on the note from its first frame, the way
    from the note before in its last `STEP_FRAMES`; out of a rest the pitch is there before the note is. A scoop, a
    vibrato or another gesture the note has is laid over it afterwards."""
    p = np.array(pitch, dtype="float32", copy=True)
    line = p[0].astype(float)
    pos = 0
    for i, (n, note) in enumerate(zip(frames, notes)):
        a = pos
        pos += n
        share = float(np.clip(note.expr.get("exact", 0) or 0, 0, 1))
        if note.midi is None or share <= 0:
            continue
        own = OWN * np.clip(p[0, a : a + n] - note.midi, -OWN_MOST, OWN_MOST)
        line[a : a + n] += share * (note.midi + own - p[0, a : a + n])
        if not i:
            continue
        k = min(STEP_FRAMES if notes[i - 1].midi is not None else 2 * STEP_FRAMES, frames[i - 1] // 2)
        x = (np.arange(k) + 0.5) / max(k, 1)
        up = share * (3 * x**2 - 2 * x**3 if notes[i - 1].midi is not None else np.minimum(1.0, 2 * x))
        line[a - k : a] += up * (note.midi - line[a - k : a])
    p[0] = line.astype("float32")
    return p


def _ease(x: Array) -> Array:
    eased: Array = np.square(1 - np.clip(x, 0, 1))
    return eased


SCOOP_MS = 160.0  # a scoop's length where the note has no scoop_ms


def shape_pitch(pitch: Array, frames: list[int], notes: list[Note]) -> Array:
    """The notes' own detune (cents), scoop (over `scoop_ms`) and fall (semitones), and portamento: `port` seconds
    gliding in from the sung note before (eased): the voice's own way in gives way to it, so that the slide starts on
    the note before."""
    p = np.array(pitch, dtype="float32", copy=True)
    pos, prev = 0, None
    for n, note in zip(frames, notes):
        a = pos
        pos += n
        e = note.expr
        if note.midi is not None and e.get("port") and prev is not None and n > 1:
            k = min(n, max(1, round(e["port"] / FT)))
            x = np.linspace(0, 1, k)
            w = 3 * x**2 - 2 * x**3
            p[0, a : a + k] = (prev + (p[0, a : a + k] - prev) * w).astype("float32")
        if note.midi is not None:
            prev = note.midi
        if note.midi is None or not e.keys() & {"cents", "scoop", "fall"}:
            continue
        t = np.arange(n) * FT
        p[0, a : a + n] += (
            e.get("cents", 0) / 100
            - e.get("scoop", 0) * _ease(t / min(max(e.get("scoop_ms", SCOOP_MS) / 1000, FT), n * FT / 2))
            - e.get("fall", 0) * _ease((n * FT - FT - t) / min(0.2, n * FT / 2))
        ).astype("float32")
    return p


# ---------------------------------------------------------------- gestures
GESTURES = frozenset({"kobushi", "flip", "ovs", "drop"})  # the note keys gesture_pitch reads (and kobushi_n, drop_ms)
KOBUSHI_MIN = 0.45  # s: a shorter note has no room for a turn
KOBUSHI_LEN, KOBUSHI_GAP, KOBUSHI_AT = 0.09, 0.03, 0.35  # s a turn, s between two, the share of the note before
FLIP_UP, FLIP_IN = 0.04, 0.03  # s: the break upward at a note's end, the way in from above at its start
OVS_RISE, OVS_FALL = 0.06, 0.12  # s: to the overshoot's top (the glide into the note is over by then), and back
DROP_MS = 130.0  # a drop's length where the note has no drop_ms


def _half(x: Array) -> Array:
    """Half a raised cosine: 0 up to x = 0, 1 from x = 1."""
    out: Array = 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))
    return out


def _turns(count: float) -> int:
    """A note's `kobushi_n` as a number of turns: 1..3, and 1 where it is not a number."""
    return 1 if np.isnan(count) else int(round(float(np.clip(count, 1, 3))))


def _written(note: Note, n: int, beat: float | None) -> float:
    """How long a note of n frames is (s): its written length (`beat` s a beat) where its frames are its own
    length's, so that notes written alike are treated alike whichever way their frames were rounded (a note of
    0.45 s is 38 or 39 frames) and wherever a performance has moved their starts (`written`: the timing makes a
    row of such notes 0.43 to 0.48 s long); else, and without `beat`, its frames (phoneme lengths changed by hand:
    the note as it is sung)."""
    if beat is not None and abs(note.beats * beat / FT - n) <= 1:
        return (note.beats if note.written is None else note.written) * beat
    return n * FT


def consonant_tails(words: list[list[str]], durs: list[int], ph_note: list[int]) -> list[int]:
    """The frames at each note's end that are not its own: the consonants of the note after it, which are sung
    before that note starts (words: each note's phonemes as they lie in its frames)."""
    out, k = [], 0
    for i, word in enumerate(words):
        own = [ph_note[j] == i for j in range(k, k + len(word))]
        last = max((j for j, mine in enumerate(own) if mine), default=-1)
        out.append(int(sum(durs[k + last + 1 : k + len(word)])))
        k += len(word)
    return out


def gesture_pitch(
    pitch: Array, frames: list[int], notes: list[Note], beat: float | None = None, tails: list[int] | None = None
) -> Array:
    """The pitch gestures notes ask for, added to the pitch curve [1, n] (MIDI). All in cents, upward above 0:

    kobushi   `kobushi_n` (1..3, 1 where left out) quick turns of 90 ms each, 30 ms apart, the first from 35 % of
              the note (earlier where they would not fit); not on notes under 0.45 s (as written, where `beat`,
              the seconds of a beat, is given: see _written). Where a note written that long is sung shorter
              (its start or end moved by hand), only the turns that fit are sung: none is cut off
    flip      above 0: a break upward over the last 40 ms the note itself sounds; below 0: the note enters
              from |flip| cents above over its first 30 ms
    ovs       after a leap from the note just before: past the note in the leap's direction, at its most after
              60 ms, back on the note over the next 120 ms
    drop      a fall over the last `drop_ms` (130) the note itself sounds, at most half of that stretch, a
              cosine's shape

    tails: the frames at each note's end that hold the next note's consonants (consonant_tails; None: none). A
    note sounds up to them: a break upward and a drop end where they start and stay through them, and the turns
    are laid out before them where they fit there. Each turn's and overshoot's top sits on a frame, so its size is
    the size asked; the ones at a note's edge are measured from that edge. Every gesture is over inside its note:
    the notes around it are not touched."""
    p = np.array(pitch, dtype="float32", copy=True)
    pos, prev = 0, None
    for i, (n, note) in enumerate(zip(frames, notes)):
        a = pos
        pos += n
        e, before, prev = note.expr, prev, note.midi  # before: the note just before, where it is sung
        if note.midi is None or n < 2 or not e.keys() & GESTURES:
            continue
        t, y = np.arange(n) * FT, np.zeros(n)
        secs = max(n - (tails[i] if tails else 0), 2) * FT  # what the note itself sounds
        end = secs - FT  # its last frame
        if e.get("kobushi") and _written(note, n, beat) >= KOBUSHI_MIN - 1e-9:  # 0.75 x 0.6 is not quite 0.45
            count = _turns(e.get("kobushi_n", 1))
            room = count * KOBUSHI_LEN + (count - 1) * KOBUSHI_GAP
            space = secs if room <= secs - 2 * FT else n * FT  # before the next note's consonants, where they fit
            while count and room > space - 2 * FT:  # sung shorter than written: the turns there is room for
                count -= 1
                room = count * KOBUSHI_LEN + (count - 1) * KOBUSHI_GAP
            first = min(KOBUSHI_AT * n * FT, space - room - 2 * FT)
            for j in range(count):
                top = round((first + j * (KOBUSHI_LEN + KOBUSHI_GAP) + KOBUSHI_LEN / 2) / FT) * FT
                y += e["kobushi"] / 100 * (1 - _half(np.abs(t - top) / (KOBUSHI_LEN / 2)))
        flip = e.get("flip", 0)
        if flip > 0:
            k = min(FLIP_UP, secs / 2)
            y += flip / 100 * _half((t - (end - k)) / k)
        elif flip < 0:
            y -= flip / 100 * (1 - _half(t / min(FLIP_IN, secs / 2)))
        if e.get("ovs") and before is not None and before != note.midi and n >= 6:
            up = max(1, min(round(OVS_RISE / FT), n // 3)) * FT
            back = min(OVS_FALL, (n - 1) * FT - up)
            way = 1.0 if note.midi > before else -1.0
            y += way * e["ovs"] / 100 * np.where(t < up, _half(t / up), 1 - _half((t - up) / back))
        if e.get("drop"):
            k = min(max(float(e.get("drop_ms", DROP_MS)) / 1000, FT), secs / 2)
            y -= e["drop"] / 100 * _half((t - (end - k)) / k)
        p[0, a : a + n] += y.astype("float32")
    return p
