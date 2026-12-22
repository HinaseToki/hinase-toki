"""A sung phrase finished as its score says: each note's level, its tone, and the consonants a fast line blurs.

The voice sings what it is told (lengths, pitch, breathiness, voicing), but three things it cannot be told: how
loud a note comes out (its level wanders about 2 dB from note to note by itself), a louder note's brighter tone
(its spectrum is the same at any `dyn`), and the dip in level that makes a nasal, a flap or a vowel sung again
heard as a new syllable (1-3 dB in a fast line, where speech has 5 or more).  They are made here, from the sung
audio and the phonemes' own times, when a note asks:

  fit   0..1: how far the note's level is brought to its phrase's usual level (the median of its sung notes), so
        that what `dyn` then adds or takes is what is heard.  1 takes all of the voice's own wandering out.
  tilt  dB: the note brighter (+) or darker (-): the voice above about 1.5 kHz turned up or down, the rest left.
  art   0..1: the note's first consonant articulated: a nasal (n, m), a flap (r), a voiced stop (b, d, g, z, j)
        or the same vowel sung again brought down toward the dip it has when spoken clearly (`WANT`, dB under the
        vowel that follows), by at most `MOST` dB, eased over a few ms.  Never to silence, never a gate: an
        unvoiced stop's own closure and every burst are left as sung.

At revision 2 of the engine (hinase_toki.styles) the steps come in another order (`apply_styled`): the consonants
first, then the level, measured on the audio as it is after the tone and the consonants were made and measured again
after it was moved, so that a note is as loud as asked in the end and not before the other steps.

The performance engine (hinase_toki.perform) writes the three; a phrase none of whose notes has one is not
touched (the same samples).  numpy only.
"""

from __future__ import annotations

import numpy as np

from ._audio import HOP, SR, Array
from ._score import Note
from ._text import SUNG

KEYS = ("fit", "tilt", "art")
WHISPER = -10.0  # a note whose voi is at or under this is whispered on purpose: its level is not fitted
FIT_MOST = 6.0  # dB a note's level is moved at most
TILT_MOST = 6.0  # dB
SHELF = (700.0, 2500.0)  # the tilt's shelf rises between these (Hz)
# the dip (dB under the vowel after it) a clearly spoken consonant has, by phoneme; "" is a vowel sung again
WANT = {"n": 6.0, "m": 6.0, "r": 6.0, "b": 9.0, "d": 9.0, "g": 9.0, "z": 8.0, "j": 8.0, "": 4.0}
MOST = 6.0  # dB a consonant is brought down at most
CLOSED = 3  # times the level is measured and corrected at revision 2
EDGE = 0.008  # s over which a dip eases in and out
PLAIN_VOWELS = ("a", "i", "u", "e", "o")


def wanted(notes: list[Note]) -> bool:
    """Whether any note of a phrase asks for something made here."""
    return any(n.expr.get(k) for n in notes for k in KEYS)


def _level(x: Array) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12)) if len(x) else -120.0


def _smooth(v: Array, ramp: int = 4) -> Array:
    out: Array = np.convolve(np.pad(v, ramp, mode="edge"), np.ones(2 * ramp + 1) / (2 * ramp + 1), "valid")
    return out


def _per_sample(db: Array, n: int) -> Array:
    """A dB-per-frame curve as a gain per sample."""
    x = np.arange(n) / HOP - 0.5
    gain: Array = 10 ** (np.interp(x, np.arange(len(db)), db) / 20)
    return gain


def _levels(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> dict[int, float]:
    """The level (dB) of every note's vowel (its loudest one's middle), but of a note whispered on purpose."""
    starts = np.concatenate([[0], np.cumsum(durs)])
    level: dict[int, float] = {}
    for j, (p, k) in enumerate(zip(ph, ph_note)):
        if p not in SUNG or durs[j] < 3 or notes[k].expr.get("voi", 0.0) <= WHISPER:
            continue
        a, b = int(starts[j]), int(starts[j + 1])
        trim = (b - a) // 6  # the vowel's middle: its edges belong to the consonants around it
        seg = wav[(a + trim) * HOP : (b - trim) * HOP]
        if len(seg):
            level[k] = max(level.get(k, -120.0), _level(seg))
    return level


def fit_curve(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """dB per frame: each note that asks (`fit`) moved toward the median level of the phrase's sung notes, by its
    `fit` share of the difference (at most `FIT_MOST` dB), its consonants with it."""
    starts = np.concatenate([[0], np.cumsum(durs)])
    level = _levels(wav, ph, durs, ph_note, notes)
    out = np.zeros(int(starts[-1]), np.float32)
    if len(level) < 3:  # too few notes to say what the phrase's level is
        return out
    usual = float(np.median(list(level.values())))
    for j, k in enumerate(ph_note):
        share = float(notes[k].expr.get("fit", 0.0))
        if share and k in level and level[k] > usual - 20.0:
            move = float(np.clip(usual - level[k], -FIT_MOST, FIT_MOST))
            out[int(starts[j]) : int(starts[j + 1])] = np.clip(share, 0.0, 1.0) * move
    return _smooth(out).astype(np.float32) if out.any() else out


def fit_closed(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """`fit_curve` with the result measured: each note's level is asked at its phrase's usual level by its `fit`
    share, the curve is laid on the audio, the notes are measured again and what is still missing (a short note's
    gain runs into its neighbours') is added, `CLOSED` times in all, `FIT_MOST` dB at most a
    note. The curve that came nearest is the one returned."""
    n = int(sum(durs))
    level = _levels(wav, ph, durs, ph_note, notes)
    curve = np.zeros(n)
    if len(level) < 3:  # too few notes to say what the phrase's level is
        return curve.astype(np.float32)
    usual = float(np.median(list(level.values())))
    asked: dict[int, float] = {}
    for k, now in level.items():
        share = float(np.clip(np.nan_to_num(notes[k].expr.get("fit", 0.0), nan=0.0), 0.0, 1.0))
        if share and now > usual - 20.0:
            asked[k] = now + share * (usual - now)
    if not asked:
        return curve.astype(np.float32)
    move, best, least = dict.fromkeys(asked, 0.0), curve, np.inf
    for turn in range(CLOSED + 1):
        if turn:
            level = _levels(wav[: n * HOP] * _per_sample(curve, len(wav[: n * HOP])), ph, durs, ph_note, notes)
        off = {k: want - level[k] for k, want in asked.items()}
        missing = float(np.mean(np.square(list(off.values()))))
        if missing < least:  # notes shorter than the easing between them can pull each other away again
            best, least = curve, missing
        for k, by in off.items():
            move[k] = float(np.clip(move[k] + by, -FIT_MOST, FIT_MOST))
        curve = _smooth(np.concatenate([np.full(d, move.get(k, 0.0)) for d, k in zip(durs, ph_note)]))
    return best.astype(np.float32)


def note_curve(ph_note: list[int], durs: list[int], notes: list[Note], key: str, most: float) -> Array:
    """dB per frame of a note's expression over all its phonemes, eased between notes."""
    v = np.concatenate([np.full(d, float(notes[k].expr.get(key, 0.0)), np.float32) for d, k in zip(durs, ph_note)])
    out: Array = np.clip(_smooth(v), -most, most).astype(np.float32) if v.any() else v
    return out


def shelf(wav: Array) -> Array:
    """The voice above the shelf (nothing under SHELF[0], all of it over SHELF[1]; no phase shift)."""
    spec = np.fft.rfft(wav.astype(np.float64))
    f = np.fft.rfftfreq(len(wav), 1 / SR)
    x = np.clip(np.log(np.maximum(f, 1.0) / SHELF[0]) / np.log(SHELF[1] / SHELF[0]), 0.0, 1.0)
    out: Array = np.fft.irfft(spec * (0.5 - 0.5 * np.cos(np.pi * x)), len(wav))
    return out


def _dip(gain: Array, a: int, b: int, depth: float) -> None:
    """`depth` dB taken off gain[a:b] (dB per sample), eased in and out over EDGE s (a short one: a smooth bowl)."""
    a, b = max(0, a), min(len(gain), b)
    n = b - a
    if n < 8 or depth <= 0:
        return
    edge = min(int(EDGE * SR), n // 2)
    env = np.ones(n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(edge) + 0.5) / edge)
    env[:edge], env[n - edge :] = ramp, ramp[::-1]
    gain[a:b] = np.minimum(gain[a:b], -depth * env)


def articulation(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """dB per sample (0 or under): the dips that articulate the consonants and repeated vowels of the notes that
    ask (`art`).  Each is as deep as its consonant falls short of `WANT` under the vowel after it, times the
    note's `art`, at most `MOST` dB."""
    starts = np.concatenate([[0], np.cumsum(durs)]) * HOP
    gain = np.zeros(len(wav), np.float64)
    pad = int(0.004 * SR)
    for j in range(1, len(ph)):
        k = ph_note[j]
        art = float(np.clip(notes[k].expr.get("art", 0.0), 0.0, 1.0))
        if not art:
            continue
        a, b = int(starts[j]), int(starts[j + 1])
        if ph[j] in PLAIN_VOWELS and ph[j - 1] == ph[j] and ph_note[j - 1] != k:  # the same vowel, a new note
            half = int(min(0.03 * SR, 0.3 * (b - a), 0.3 * (a - int(starts[j - 1]))))
            if half < int(0.012 * SR):
                continue
            after = _level(wav[a + half : min(b, a + half + int(0.06 * SR))])
            now = after - _level(wav[a - half // 2 : a + half // 2])
            _dip(gain, a - half, a + half, art * float(np.clip(WANT[""] - now, 0.0, MOST)))
            continue
        if ph[j] not in WANT or j + 1 >= len(ph) or ph[j + 1] not in SUNG or ph_note[j + 1] != k:
            continue  # only the consonant right before its note's vowel
        if notes[k].expr.get("voi", 0.0) <= WHISPER:
            continue
        after = _level(wav[b + pad : min(int(starts[j + 2]), b + int(0.08 * SR))])
        mid = (a + b) // 2
        core = max(pad, (b - a) // 4)
        now = after - _level(wav[mid - core : mid + core])
        _dip(gain, a - pad, b + pad, art * float(np.clip(WANT[ph[j]] - now, 0.0, MOST)))
    return gain


def apply(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """The phrase's audio with its notes' fit, tilt and art made (see the module's notes)."""
    out = np.asarray(wav, np.float64).copy()
    n = min(len(out), int(sum(durs)) * HOP)
    if any(x.expr.get("fit") for x in notes):
        out[:n] *= _per_sample(fit_curve(wav, ph, durs, ph_note, notes), n)
    if any(x.expr.get("tilt") for x in notes):
        tilt = _per_sample(note_curve(ph_note, durs, notes, "tilt", TILT_MOST), n)
        out[:n] += (tilt - 1.0) * shelf(out)[:n]
    if any(x.expr.get("art") for x in notes):
        out[:n] *= 10 ** (articulation(out[:n], ph, durs, ph_note, notes) / 20)
    done: Array = out.astype(np.float32)
    return done


def apply_styled(wav: Array, ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> Array:
    """`apply` in the order of revision 2: a tilt a person wrote, the consonants (`art`), then the level (`fit`)
    against what is there by then (`fit_closed`)."""
    out = np.asarray(wav, np.float64).copy()
    n = min(len(out), int(sum(durs)) * HOP)
    if any(x.expr.get("tilt") for x in notes):
        tilt = _per_sample(note_curve(ph_note, durs, notes, "tilt", TILT_MOST), n)
        out[:n] += (tilt - 1.0) * shelf(out)[:n]
    if any(x.expr.get("art") for x in notes):
        out[:n] *= 10 ** (articulation(out[:n], ph, durs, ph_note, notes) / 20)
    if any(x.expr.get("fit") for x in notes):
        out[:n] *= _per_sample(fit_closed(out, ph, durs, ph_note, notes), n)
    done: Array = out.astype(np.float32)
    return done
