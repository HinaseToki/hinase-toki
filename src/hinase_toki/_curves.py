"""Phoneme lengths, the voice curves (breathiness, voicing, dynamics) and the gate (dB per frame)."""

from __future__ import annotations

import numpy as np

from ._audio import FT, HOP, SR, Array
from ._score import Note, phrases
from ._text import SUNG, VOWELS

MIN_DUR = {
    "N": 0.07,
    "cl": 0.05,
    "n": 0.045,
    "m": 0.045,
    "k": 0.035,
    "g": 0.035,
    "t": 0.035,
    "d": 0.035,
    "p": 0.035,
    "b": 0.035,
    "ch": 0.04,
    "ts": 0.04,
    "s": 0.05,
    "sh": 0.05,
    "h": 0.05,
    "f": 0.05,
    "z": 0.05,
    "j": 0.05,
    "r": 0.03,
}
MIN_CONS, MAX_CONS, MIN_VOWEL = 0.025, 0.16, 0.04
LEAD = 0.18  # s before a note that are its first consonant's (one is MAX_CONS long at the most): sound there is no leak


FAST_NOTE = 0.2


def fast_velocity(nf: list[int], speed: float) -> np.ndarray:
    """The acoustic model's speed input per frame [1, n]: 1 on notes of FAST_NOTE s or more, FAST_NOTE / length on
    shorter ones (at most `speed`) - what time-compressed training phrases were labelled with."""
    return np.concatenate([np.full(f, min(speed, max(1.0, FAST_NOTE / max(f * FT, 1e-3))), np.float32) for f in nf])[
        None
    ]


def scale_durations(pred: Array, frames: int) -> list[int]:
    """Predicted phoneme durations of one word scaled to its frames; every phoneme keeps at least one
    frame while there are enough."""
    p = np.maximum(np.asarray(pred, float), 1e-3)
    c = np.round(np.cumsum(p) / p.sum() * frames).astype(int)
    d = np.diff(np.concatenate([[0], c]))
    while frames >= len(d) and d.min() < 1:
        d[int(np.argmin(d))] += 1
        d[int(np.argmax(d))] -= 1
    return [int(x) for x in d]


def _frames(sec: float) -> int:
    return max(1, round(sec / FT))


def clamp_durations(
    ph: list[str],
    durs: list[int],
    words: list[list[str]],
    vowel_share: float | None = None,
    shares: list[float | None] | None = None,
) -> list[int]:
    """Consonants, ん and っ get an audible length; a word keeps its frames (its vowel gives or takes).
    vowel_share: the vowel keeps at least this share of its word, taken back from the longest of the next
    consonants (never below their own minimum): on a 0.18 s note a long next consonant left the vowel
    20-40 ms and it was heard as a whisper. None: off."""
    durs, i = list(durs), 0
    for wi, w in enumerate(words):
        share = shares[wi] if shares is not None and shares[wi] is not None else vowel_share
        head = i if ph[i] in VOWELS else None
        for j in range(i, i + len(w)):
            if j == head or (ph[j] in VOWELS and ph[j] not in MIN_DUR):
                continue
            lo = _frames(max(MIN_CONS, MIN_DUR.get(ph[j], 0)))
            hi = float("inf") if ph[j] in VOWELS else _frames(MAX_CONS)
            want = int(min(hi, max(lo, durs[j])))  # an int: hi is only infinite for a vowel
            if head is None:
                durs[j] = want
                continue
            delta = min(want - durs[j], max(0, durs[head] - _frames(MIN_VOWEL)))
            durs[j] += delta
            durs[head] -= delta
        if head is not None and ph[head] == "N":
            need, j = _frames(MIN_DUR["N"]) - durs[head], i + len(w) - 1
            while need > 0 and j > head:
                take = min(need, max(0, durs[j] - 1))
                durs[j] -= take
                durs[head] += take
                need -= take
                j -= 1
        if share and head is not None and len(w) > 1:
            floor = {j: _frames(max(MIN_CONS, MIN_DUR.get(ph[j], 0))) for j in range(i, i + len(w)) if j != head}
            while durs[head] < share * sum(durs[i : i + len(w)]):
                give = [j for j in floor if durs[j] > floor[j]]
                if not give:
                    break
                j = max(give, key=lambda q: durs[q])
                durs[j] -= 1
                durs[head] += 1
        i += len(w)
    return durs


# ---------------------------------------------------------------- voice curves
def set_lengths(
    ph: list[str], durs: list[int], words: list[list[str]], ph_note: list[int], notes: list[Note]
) -> list[int]:
    """Each note's ph_len (seconds, None: keep) on its phonemes; the word's vowel (for the vowel itself, its
    longest other phoneme) gives or takes the difference, so the word always keeps its frames (none falls below one
    frame)."""
    durs = list(durs)
    word_of: list[int] = []
    for wi, w in enumerate(words):
        word_of += [wi] * len(w)
    starts = np.cumsum([0] + [len(w) for w in words])
    for i, n in enumerate(notes):
        if not n.ph_len:
            continue
        mine = [j for j, x in enumerate(ph_note) if x == i]
        for j, sec in zip(mine, n.ph_len):
            if sec is None:
                continue
            want = max(1, round(sec / FT))
            wi = word_of[j]
            others = [q for q in range(starts[wi], starts[wi + 1]) if q != j]
            head = next((q for q in others if ph[q] in VOWELS), None)
            if head is None and others:  # the vowel's own length: the word's longest other phoneme gives or takes
                head = max(others, key=lambda q: durs[q])
            if head is None:  # the word is this phoneme alone: its length is the note's
                continue
            delta = min(want - durs[j], durs[head] - 1)
            durs[head] -= delta
            durs[j] += delta
    return durs


def vowel_breath(ph: list[str], durs: list[int], breath: Array, db: float) -> Array:
    """Breathiness [1, n] (dB) with every sung vowel (and ん) `db` dB changed; consonants keep theirs (a global
    cut weakens s/h/f). The exports sing vowels breathier than the recordings they learned from (H1-H2 on A3
    14.5 dB against 6.7 dB, measured 2026-11-30): heard as a voice that leaks air."""
    breath, pos = np.array(breath, copy=True), 0
    for p, n in zip(ph, durs):
        if p in SUNG:
            breath[0, pos : pos + n] += db
        pos += n
    return breath


def floor_vowels(
    ph: list[str], durs: list[int], voicing: Array, below: float = 4.0, release: float | None = None
) -> Array:
    """Voicing curve [1, n] (dB): frames of sung vowels (and ん) are raised to at least the phrase's
    median vowel level minus `below` dB, so the model cannot whisper or drop a note. (The energy the
    variance model predicts is not an input of the acoustic model: it has nothing to raise.)
    release: the last share of a vowel before a rest (or the phrase's end) goes back to the model's own curve,
    gradually, so the voice can fade there instead of being held up until the gate cuts it."""
    voicing = np.array(voicing, copy=True)
    spans, pos = [], 0
    for k, (p, n) in enumerate(zip(ph, durs)):
        if p in SUNG:
            spans.append((pos, pos + n, k + 1 >= len(ph) or ph[k + 1] == "SP"))
        pos += n
    if not spans:
        return voicing
    low = float(np.median(np.concatenate([voicing[0, a:b] for a, b, _ in spans]))) - below
    for a, b, ends in spans:
        own = voicing[0, a:b].copy()
        voicing[0, a:b] = np.maximum(own, low)
        m = int(round((release or 0) * (b - a))) if ends else 0
        if m > 0:
            w = np.linspace(1, 0, m)
            voicing[0, b - m : b] = own[-m:] + w * (voicing[0, b - m : b] - own[-m:])
    return voicing


def phoneme_curve(
    ph: list[str],
    durs: list[int],
    ph_note: list[int],
    notes: list[Note],
    key: str,
    vowels_only: bool = False,
    ramp: int = 4,
) -> np.ndarray:
    """One value per frame of a per-note expression, following the note each phoneme belongs to (a note's
    leading consonants sit in the frames of the note before it, but carry this note's value). vowels_only: only
    sung vowels get it, consonants and breaths stay at 0 (breathiness: a cut must not weaken s/h/f/k). The value
    moves over a few frames between phonemes."""
    v = (
        np.concatenate(
            [
                np.full(d, 0.0 if vowels_only and p not in SUNG else float(notes[k].expr.get(key, 0)), "float32")
                for p, d, k in zip(ph, durs, ph_note)
            ]
        )
        if ph
        else np.zeros(0, "float32")
    )
    if v.any() and ramp:
        v = np.convolve(np.pad(v, ramp, mode="edge"), np.ones(2 * ramp + 1) / (2 * ramp + 1), "valid")
        if vowels_only:  # the ramp stays inside the vowels
            v *= np.concatenate([np.full(d, float(p in SUNG)) for p, d in zip(ph, durs)])
    return v.astype("float32")


LEVEL_KEYS = frozenset({"on", "lvib"})  # the note keys level_shape reads
ON_DB = -6.0  # where a soft onset starts (deeper sounds like a fader)
ON_MAX = 60.0  # ms: the longest soft onset
PAUSES = frozenset({"SP", "AP"})  # a rest, a breath: where a soft onset that is still rising ends


def _first_sung(ph: list[str], ph_note: list[int], i: int) -> int | None:
    """The index of note i's first sung phoneme (None: it has none)."""
    return next((k for k, (p, own) in enumerate(zip(ph, ph_note)) if own == i and p in SUNG), None)


def level_shape(
    ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note], f0_shape: Array | None = None
) -> Array:
    """The level (dB per frame, added to the dynamics) of what notes ask for beside their `dyn`:

    on    ms (at most 60): a soft onset. From the start of the note's first vowel the level rises from -6 dB to 0
          over `on` ms, a raised cosine. Only where a line starts (the first note, or one after a rest or a
          breath): inside a line it is not read. The consonants before the vowel are not touched. A vowel shorter
          than `on` does not cut the rise: it goes on through what is sung next (the note's N, the next note),
          and ends only where a rest or a breath begins.
    lvib  dB: the level moves with the note's own vibrato (`vib`), louder as the pitch goes up, by `lvib` dB where
          the vibrato is fully grown. f0_shape is that vibrato per frame as a share of its depth
          (hinase_toki._pitch.own_vibrato), so the level has its start, growth and rate. On the note's vowels
          only; a note without `vib` has none.
    """
    out = np.zeros(int(sum(durs)))
    starts = np.cumsum([0, *durs])
    for i, note in enumerate(notes):
        ms = min(float(note.expr.get("on", 0)), ON_MAX)
        if not ms > 0 or not note.sung or (i and notes[i - 1].sung):  # (not a number: no onset)
            continue
        k = _first_sung(ph, ph_note, i)
        if k is not None:
            a = int(starts[k])
            stop = next((int(starts[j]) for j in range(k + 1, len(ph)) if ph[j] in PAUSES), len(out))
            x = np.arange(min(int(np.ceil(ms / 1000 / FT)), stop - a)) * FT / (ms / 1000)  # the frames under 0 dB
            out[a : a + len(x)] += ON_DB * (0.5 + 0.5 * np.cos(np.pi * x))
    if f0_shape is not None and any(n.expr.get("lvib") for n in notes):
        out += phoneme_curve(ph, durs, ph_note, notes, "lvib", True) * np.asarray(f0_shape, float)[: len(out)]
    return out.astype("float32")


def head_window(ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note], key: str) -> Array:
    """1 per frame, and on the notes that carry `key` (seconds) 1 only over that long from the start of their
    first vowel, eased to 0 over its last 40 ms, 0 on the rest of the note (`rough_len`: a note rough at its
    start alone)."""
    out = np.ones(int(sum(durs)), "float32")
    starts = np.cumsum([0, *durs])
    for i, note in enumerate(notes):
        k = _first_sung(ph, ph_note, i)
        if key not in note.expr or k is None:
            continue
        secs = max(float(note.expr[key]), 0.0)
        ease = min(0.04, secs)
        for j in range(k, len(ph)):
            if ph_note[j] != i:
                continue
            t = (np.arange(starts[j], starts[j + 1]) - starts[k]) * FT
            x = np.clip((t - (secs - ease)) / ease, 0.0, 1.0) if ease > 0 else np.ones(len(t))
            out[starts[j] : starts[j + 1]] = 0.5 + 0.5 * np.cos(np.pi * x)
    return out


HIGH_HOLD = 0.3


def high_notes(
    ph: list[str],
    durs: list[int],
    ph_note: list[int],
    notes: list[Note],
    nf: list[int],
    breath: Array,
    voicing: Array,
    high: int | None,
    br: float = -6.0,
    floor: float = 2.0,
) -> tuple[Array, Array]:
    """Breathiness and voicing [1, n] (dB) with the vowels of high held notes (MIDI >= high, HIGH_HOLD s or more)
    `br` dB less breathy and voiced at least the phrase's median vowel level minus `floor` dB: on high long notes
    every voice tested turned rough or devoiced (eval_high, 2026-11-30). Consonants keep their breath (a global
    cut weakens s/h/f)."""
    breath, voicing = np.array(breath, copy=True), np.array(voicing, copy=True)

    def chosen(n: Note, f: int) -> bool:  # a note's own high=1 / high=0 decides; else the rule
        if n.midi is None:
            return False
        if "high" in n.expr:
            return bool(n.expr["high"])
        return high is not None and n.midi >= high and f * FT >= HIGH_HOLD

    hit = [chosen(n, f) for n, f in zip(notes, nf)]
    spans: list[tuple[int, int]] = []
    sung: list[tuple[int, int]] = []
    pos = 0
    for p, d, k in zip(ph, durs, ph_note):
        if p in SUNG:
            sung.append((pos, pos + d))
            if hit[k]:
                spans.append((pos, pos + d))
        pos += d
    if not spans:
        return breath, voicing
    level = float(np.median(np.concatenate([voicing[0, a:b] for a, b in sung]))) - floor
    for a, b in spans:
        breath[0, a:b] += br
        voicing[0, a:b] = np.maximum(voicing[0, a:b], level)
    return breath, voicing


def mark_high(
    notes: list[Note],
    beat: float,
    which: set[int],
    split: float = 1.0,
    max_seconds: float = 12.0,
    breaths: str = "auto",
) -> list[Note]:
    """The notes with high=1 on every sung note of these phrases (1, 2, ... as phrases() counts them with the
    same breaths policy)."""
    segs, _ = phrases(notes, beat, split, max_seconds, breaths)
    spans = [(s, s + sum(x.beats for x in ns)) for s, ns in segs]
    out, t = [], 0.0
    for n in notes:
        k = next((i for i, (a, b) in enumerate(spans, 1) if a - 1e-6 <= t < b - 1e-6), None)
        m = n.copy()
        if k in which and m.midi is not None:
            m.expr["high"] = 1.0
        out.append(m)
        t += n.beats
    return out


def dynamics_gain(db: np.ndarray) -> np.ndarray:
    """Sample-wise gain of a frame curve in dB (the notes' `dyn`, see phoneme_curve)."""
    db = np.asarray(db, "float32")
    x = np.arange(len(db) * HOP) / HOP - 0.5
    gain: Array = (10 ** (np.interp(x, np.arange(len(db)), db) / 20)).astype("float32")
    return gain


FALL = 100.0  # dB a second a line's last release falls by at the least, from where the voice breathes out again
OVER = 0.15  # s after a line's last vowel by which its release is over
OVER_DB = (26.0, 40.0)  # dB under the vowel: a release less far down by then goes on, and is brought this far down
AGAIN = 2.0  # dB a release has to rise again by to be such a breath, and not its own unevenness


def let_go(wav: np.ndarray, ph: list[str], durs: list[int]) -> np.ndarray:
    """A phrase whose last release only falls. After a line's last vowel the voice often breathes out once more: the
    vowel's release drops, and 0.1 s later a puff of breath stands in the rest, as loud after a soft line as after a
    loud one (14 dB under a soft one's singing). From the lowest point before it the level is held to a fall of
    `FALL` dB a second. And on a long, high last note the voice sings on into the rest at full level until the phrase
    ends: where the release is not over by `OVER` s, it is brought down from the vowel's end so that it is
    (`OVER_DB`). A release that falls by itself is returned as it is."""
    if len(ph) < 2 or ph[-1] != "SP":
        return wav
    hop, win = int(0.005 * SR), int(0.02 * SR)
    a = max(0, int(sum(durs[:-1])) * HOP - win // 2)  # the first level is read around the vowel's end
    y = np.asarray(wav[a:], np.float64)
    if len(y) < 2 * win:
        return wav
    power = np.concatenate([[0.0], np.cumsum(y**2)])
    at = np.arange(0, len(y) - win + 1, hop)
    level = 10 * np.log10((power[at + win] - power[at]) / win + 1e-14)
    lowest = np.minimum.accumulate(level)
    up = np.flatnonzero((level > lowest + AGAIN) & (level > -70.0))
    before = np.asarray(wav[max(0, a + win // 2 - int(0.2 * SR)) : a + win // 2], np.float64)
    loud, since = 10 * np.log10(np.mean(before**2) + 1e-14), at / SR  # s from the vowel's end to each level's middle
    on = bool((level[since >= OVER] > max(loud - OVER_DB[0], -70.0)).any())
    if not len(up) and not on:
        return wav
    down = np.zeros(len(level))
    if len(up):
        dip = int(np.argmin(level[: up[0]]))
        line = level[dip] - FALL * (at - at[dip]) / SR
        down = np.where(at >= at[dip], np.minimum(line - level, 0.0), 0.0)
    if on:
        down = np.minimum(down, np.minimum(max(loud, level[0]) - OVER_DB[1] / OVER * since - level, 0.0))
    out: np.ndarray = wav.copy()
    gain = 10 ** (np.interp(np.arange(len(y)), at + win / 2, down) / 20)
    out[a:] = (y * gain).astype(wav.dtype)
    return out


def gate(wav: np.ndarray, ph: list[str], durs: list[int], soft: bool = False) -> np.ndarray:
    """Silent margins (the model may hum a stray note there), rests inside a phrase at 8 % keeping the
    vowel's release, breaths about 7 dB down. soft: the inner rests eased down over up to 0.12 s and back up
    (cosine) instead of 40 ms straight lines."""
    wav, pos = wav.copy(), 0
    for k, (p, d) in enumerate(zip(ph, durs)):
        a, b = pos * HOP, min(len(wav), (pos + d) * HOP)
        pos += d
        if p == "SP" and k == 0:  # silence, opening 30 ms early
            f = min(int(0.03 * SR), b)
            wav[: b - f] = 0
            wav[b - f : b] *= np.linspace(0, 1, f)
        elif p == "SP" and k == len(ph) - 1:  # keep 0.18 s of release, then fade
            s, f = a + int(0.18 * SR), int(0.08 * SR)
            wav[s : s + f] *= np.linspace(1, 0, len(wav[s : s + f]))
            wav[s + f :] = 0
        elif p == "SP":
            s, e, f = a + int(0.15 * SR), b - int(0.06 * SR), int(0.04 * SR)
            if e - s > int(0.1 * SR):
                if soft:
                    f = max(f, min(int(0.12 * SR), (e - s) // 2))
                    down = 0.08 + 0.92 * 0.5 * (1 + np.cos(np.linspace(0, np.pi, f)))
                else:
                    down = np.linspace(1, 0.08, f)
                wav[s : s + f] *= down
                wav[e - f : e] *= down[::-1]
                wav[s + f : e - f] *= 0.08
        elif p == "AP":
            f = min(int(0.03 * SR), (b - a) // 3)
            env = np.full(b - a, 0.45)
            if f > 0:
                env[-f:] = np.linspace(0.45, 1, f)
            wav[a:b] *= env
    return wav
