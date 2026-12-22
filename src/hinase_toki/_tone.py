"""The tone of a sung phrase, changed after the vocoder (numpy only): what the voice cannot be told.

The voice sings one tone at any `dyn`: its harmonics have the same balance whether a note is asked soft or sung
out. Four note expressions change that balance on the sung audio, split into its harmonics and the noise between
them with the pitch it was sung at (hinase_toki._hn). Each bin is shared between the two: what `_hn.noise_mask`
calls noise is noise, the rest is a harmonic's own lobe. A frame whose pitch moves (a vibrato's flank) is read so
that its pitch stands still (`_hn._stft_following`), or its harmonics would lie smeared over the bins between them.
Where the pitch moves faster than is followed (a semitone a frame: the step to the next note) they do lie so, and
there a harmonic's lobe is as wide as it lies (`_hn.Follow.spread`): `pres` and `press` reach all of it, and the
noise is only what is left between such lobes, from a few harmonics up nothing:

  pres    dB: presence. The harmonics around 3 kHz up (+) or down (-): a bell from 1.8 kHz over 3.2 kHz to
          5.5 kHz (a raised cosine in log frequency). `pres_hz` moves its top within 2.6-3.8 kHz.
  press   dB: a pressed (+) or a slack (-) voice. The first harmonic moves by -0.6 x press and the harmonics over
          it by +0.4 x press (fading out from 4 to 7 kHz), so the first harmonic stands `press` dB lower against
          the second. Over 600 Hz the amount fades (none from 900 Hz): there the first harmonic carries most of
          the level, and the change would only be a change of volume.
          (`pres` and `press` leave the noise between the harmonics where it was, so `asp` beside them moves it
          by what `asp` says. Not in the few frames of a note change too fast to follow: see above.)
  asp     dB: the breath in the vowels: the noise between the harmonics (the bins clear of every harmonic's
          lobe, `_hn.noise_mask`; the noise under a harmonic cannot be told from it and stays). Under 0: down, by
          12 dB at most. Over 0: the voice's own noise up from 2 to 8 kHz, by 6 dB at most; no noise is added
          here (more air than that is sung: `br`, `voi`). Either way times the steadiness of the pitch
          (`_hn.stability`): all of it under 0.3 semitones a frame, which every vibrato but the widest is, and
          nothing from 1 (a glide: from there a frame's pitch is not followed, its harmonics lie smeared over
          the bins between them, and what is done to the noise there would be done to them).
  sib     dB: the hiss of s, sh, ts, ch, z, j, f and h up or down, by 6 dB at most: everything from 5 to 10 kHz
          on their frames. A consonant has its note's value from its first frame.

`pres`, `press` and `asp` act on voiced vowels only (not on a note whispered on purpose, `voi` of -10 or under),
eased over 8 ms inside the vowel, so consonants, breaths and rests are the samples that came in; `sib` acts on
the hissing consonants only, eased over 5 ms. The harmonics move by 6 dB at most in any bin. A note stays as loud
as it was sung: the level of its vowel's middle is measured before and after, and the difference is taken back
(all of it at `keep` 0, none at 1). A key that is not a number asks nothing (nan) or the most that is made (inf).

A phrase none of whose notes has one of the four is not touched (`wanted` is false and nothing here runs).
`KEYS_B` names the second stage's keys; nothing is made of them yet.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._audio import HOP, SR, Array
from ._finish import WHISPER
from ._hn import NFFT, _gain, _istft, _istft_following, _per_sample, _stft, _stft_following, noise_mask, stability
from ._score import Note
from ._text import SUNG

KEYS_A = ("pres", "press", "asp", "sib")
KEYS_B = ("body", "shine", "fmt", "drive", "atk")
SIBILANTS = ("s", "sh", "ts", "ch", "z", "j", "f", "h")
PRES = (1800.0, 3200.0, 5500.0)  # Hz: where the presence bell starts, where it is full, where it ends
PRES_HZ = (2600.0, 3800.0)  # Hz: how far `pres_hz` moves the bell's top (the whole bell moves with it)
PRESS = (-0.6, 0.4)  # of `press`: on the first harmonic, on the harmonics over it
PRESS_FADE = (4000.0, 7000.0)  # Hz: the upper harmonics' share of `press` falls to nothing between these
PRESS_HIGH = (600.0, 900.0)  # Hz of f0: `press` fades out between these
HARMONIC_MOST = 6.0  # dB the harmonics move at most in a bin, all keys together
ASKED = (-1e6, 1e6)  # what a key is read within, so that one written as inf stays a number
ASP_BAND = (1500.0, 2000.0, 8000.0, 10000.0)  # Hz: the band `asp` over 0 raises (in, full, full, out)
ASP_MOST = (-12.0, 6.0)  # dB
SIB_BAND = (4000.0, 5000.0, 10000.0, 12000.0)  # Hz: the band `sib` moves (in, full, full, out)
SIB_MOST = 6.0  # dB either way
LOUD_MOST = 6.0  # dB a note's level is brought back at most
MIDDLE = (0.3, 0.9)  # the part of a note's vowel whose level is kept
EASE_VOWEL, EASE_SIB = 0.008, 0.005  # s over which the change comes in inside a vowel, inside a sibilant
RAMP = 2  # frames either side: a value changes over 4 frames (46 ms) between two notes
_F = np.arange(NFFT // 2 + 1) * SR / NFFT
_LOG_F = np.log(np.maximum(_F, 1.0))


def wanted(notes: list[Note]) -> bool:
    """Whether any note of a phrase asks for something made here."""
    return any(n.expr.get(k) for n in notes for k in KEYS_A)


def _ease(v: Array, ramp: int = RAMP) -> Array:
    """A per-frame row with its steps spread over 2 * ramp frames (a moving mean, the ends held)."""
    if not v.any() or len(v) < 2:
        return v
    out: Array = np.convolve(np.pad(v, ramp, mode="edge"), np.ones(2 * ramp + 1) / (2 * ramp + 1), "valid")
    return out


def _row(durs: list[int], ph_note: list[int], notes: list[Note], key: str, most: tuple[float, float] = ASKED) -> Array:
    """A note expression at every frame of all the note's phonemes, within `most` (not a number: nothing asked)."""
    if not durs:
        return np.zeros(0)
    out: Array = np.concatenate([np.full(d, float(notes[k].expr.get(key, 0.0))) for d, k in zip(durs, ph_note)])
    return np.clip(np.nan_to_num(out, nan=0.0), *most)


def _flags(ph: list[str], durs: list[int], names: frozenset[str] | set[str] | tuple[str, ...]) -> Array:
    """1 at the frames of the phonemes named, 0 elsewhere."""
    if not durs:
        return np.zeros(0)
    out: Array = np.concatenate([np.full(d, float(p in names)) for p, d in zip(ph, durs)])
    return out


def _asked(durs: list[int], ph_note: list[int], notes: list[Note]) -> dict[str, Array]:
    """Each vowel key at every frame as its note asks, eased between notes, within what is made (not yet kept
    to the vowels)."""
    centre = _row(durs, ph_note, notes, "pres_hz")
    centre = np.clip(np.where(centre > 0, centre, PRES[1]), *PRES_HZ)
    return {
        "pres": _ease(_row(durs, ph_note, notes, "pres")),
        "press": _ease(_row(durs, ph_note, notes, "press")),
        "asp": _ease(_row(durs, ph_note, notes, "asp", ASP_MOST)),
        "pres_hz": _ease(centre - PRES[1]) + PRES[1],
    }


def _hiss(ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> tuple[Array, Array]:
    """Per frame: 1 on the hissing consonants, and `sib` as the nearest of them asks.

    A consonant belongs to the note it leads, so its first frame is the first of a note: eased between notes as
    the vowel keys are, a sibilant after a rest or a plain note would begin with a part of its value. Its own
    value at the frames around it as well gives every window that reaches into it the same gain; `apply` keeps
    the change to the consonant's own samples."""
    flag = _flags(ph, durs, SIBILANTS)
    at = np.flatnonzero(flag)
    if not len(at):
        return flag, np.zeros(len(flag))
    asked = _row(durs, ph_note, notes, "sib", (-SIB_MOST, SIB_MOST))
    t = np.arange(len(flag))
    after = at[np.minimum(np.searchsorted(at, t), len(at) - 1)]
    before = at[np.maximum(np.searchsorted(at, t, side="right") - 1, 0)]
    out: Array = asked[np.where(np.abs(t - before) <= np.abs(after - t), before, after)]
    return flag, out


def curves(ph: list[str], durs: list[int], ph_note: list[int], notes: list[Note]) -> dict[str, Array]:
    """What is asked of every frame of a phrase: `pres`, `press` and `asp` (dB) on the sung vowels and 0 off them,
    `sib` (dB) on the hissing consonants and 0 off them, and `pres_hz` (the top of the presence bell, Hz). A
    vowel's value moves over 4 frames between two notes; a consonant has its note's `sib` from its first frame.
    (`apply` also leaves unvoiced frames alone, which only the sung pitch tells.)"""
    rows = _asked(durs, ph_note, notes)
    vowel = _flags(ph, durs, SUNG)
    hiss, sib = _hiss(ph, durs, ph_note, notes)
    return {
        "pres": rows["pres"] * vowel,
        "press": rows["press"] * vowel,
        "asp": rows["asp"] * vowel,
        "sib": sib * hiss,
        "pres_hz": rows["pres_hz"],
    }


def _band(lo0: float, lo1: float, hi1: float, hi0: float) -> Array:
    """Per bin: 0 under lo0 Hz, 1 from lo1 to hi1, 0 over hi0, raised cosines in log frequency between."""
    up = np.clip((_LOG_F - np.log(lo0)) / (np.log(lo1) - np.log(lo0)), 0.0, 1.0)
    down = np.clip((np.log(hi0) - _LOG_F) / (np.log(hi0) - np.log(hi1)), 0.0, 1.0)
    out: Array = 0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down))
    return out


def presence_bell(centre: Array | float) -> Array:
    """[frames, bins] 0..1: the presence bell with its top at `centre` Hz (per frame)."""
    lc = np.log(np.atleast_1d(np.asarray(centre, float)))[:, None]
    lo, top, hi = PRES
    up = (_LOG_F[None, :] - (lc + np.log(lo / top))) / np.log(top / lo)
    down = ((lc + np.log(hi / top)) - _LOG_F[None, :]) / np.log(hi / top)
    out: Array = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.minimum(up, down), 0.0, 1.0))
    return out


def press_shape(f0: Array) -> Array:
    """[frames, bins]: the share of `press` (dB per dB) each bin's harmonic gets at this pitch (Hz per frame)."""
    hz = np.maximum(np.asarray(f0, float), 1.0)[:, None]
    number = np.maximum(1.0, np.round(_F[None, :] / hz))
    fade = np.clip((PRESS_FADE[1] - _F) / (PRESS_FADE[1] - PRESS_FADE[0]), 0.0, 1.0)[None, :]
    high = np.clip((PRESS_HIGH[1] - hz) / (PRESS_HIGH[1] - PRESS_HIGH[0]), 0.0, 1.0)
    out: Array = high * np.where(number == 1, PRESS[0], PRESS[1] * fade)
    return out


def _weight(flag: Array, ease: float, n: int) -> Array:
    """Per sample, 0..1: 1 inside the frames flagged and 0 outside them, rising over `ease` s inside their edges
    (a raised cosine), so that no sample outside them is touched."""
    on = np.zeros(n)
    k = min(n, len(flag) * HOP)
    on[:k] = np.repeat(flag, HOP)[:k]
    half = max(1, int(ease * SR))
    c = np.cumsum(np.pad(on, (half + 1, half)))
    mean = (c[2 * half + 1 :] - c[: -(2 * half + 1)]) / (2 * half + 1)
    out: Array = (0.5 - 0.5 * np.cos(np.pi * np.clip(2.0 * mean - 1.0, 0.0, 1.0))) * on
    return out


def _on(amount: Array, n: int) -> Array:
    """Per sample, 0..1: in by an amount of 0.04 (dB); 0 where nothing is asked."""
    out: Array = np.clip(_per_sample(amount, n) * 25.0, 0.0, 1.0)
    return out


def _vowel_gains(rows: dict[str, Array], hz: Array) -> tuple[Array, Array]:
    """[frames, bins] each: the gain on the harmonic part and the gain on the noise part (the two parts are
    `1 - noise_mask` and `noise_mask` of every bin, so neither gain acts on the other's part)."""
    harm = rows["pres"][:, None] * presence_bell(rows["pres_hz"]) + rows["press"][:, None] * press_shape(hz)
    asp = rows["asp"] * stability(hz)  # less where the pitch moves fast: nothing from where it is not followed
    noise = np.minimum(asp, 0.0)[:, None] + np.maximum(asp, 0.0)[:, None] * _band(*ASP_BAND)[None, :]
    return _gain(np.clip(harm, -HARMONIC_MOST, HARMONIC_MOST)), _gain(noise)


def _level_back(
    before: Array,
    after: Array,
    vowel: Array,
    durs: list[int],
    ph_note: list[int],
    keep: float | Sequence[float],
    n: int,
) -> Array:
    """Per sample: the gain that brings each note's vowel middle back to the level it had (`keep` of the change,
    its own where there is one a note, stays), one gain for a note, eased between notes, `LOUD_MOST` dB at most."""
    frames = len(vowel)
    note = np.concatenate([np.full(d, k) for d, k in zip(durs, ph_note)])[:frames]
    db = np.zeros(frames)
    for k in np.unique(note[vowel > 0]):
        mine = np.flatnonzero((note == k) & (vowel > 0))
        a, span = int(mine[0]), int(mine[-1]) + 1 - int(mine[0])
        lo, hi = (a + MIDDLE[0] * span) * HOP, (a + MIDDLE[1] * span) * HOP
        seg = slice(int(lo), max(int(hi), int(lo) + 1))
        was, now = float(np.mean(before[seg] ** 2)), float(np.mean(after[seg] ** 2))
        if was > 1e-12 and now > 1e-12:
            change = 10.0 * np.log10(now / was)
            stays = keep if isinstance(keep, (int, float)) else keep[k]
            db[note == k] = np.clip(-(1.0 - stays) * change, -LOUD_MOST, LOUD_MOST)
    return _gain(_per_sample(_ease(db), n))


def apply(
    wav: Array,
    f0: Array,
    ph: list[str],
    durs: list[int],
    ph_note: list[int],
    notes: list[Note],
    keep: float | Sequence[float] = 0.0,
    seed: int = 0,
) -> Array:
    """The phrase with its notes' `pres`, `press`, `asp` and `sib` made (see the module's notes).

    wav: the sung phrase (44.1 kHz). f0: Hz per frame (HOP samples), the pitch it was sung at (0: unvoiced). ph,
    durs, ph_note, notes: the plan's phonemes, their frames, the note each belongs to, and the notes. keep: the
    share of the loudness change that stays (0: every note as loud as it was sung), or one share a note.
    seed: nothing made here is drawn at random; the same phrase always comes out the same. Returns the type and
    length that came in; where nothing is asked, and off the vowels and sibilants, the samples that came in."""
    del seed
    frames = min(len(f0), len(wav) // HOP, int(sum(durs)))
    if frames < 4 or not wanted(notes):
        return wav
    rows = {k: v[:frames] for k, v in _asked(durs, ph_note, notes).items()}
    hiss, sib = (v[:frames] for v in _hiss(ph, durs, ph_note, notes))
    shares = np.broadcast_to(np.clip(np.nan_to_num(np.asarray(keep, float), nan=0.0), 0.0, 1.0), len(notes)).tolist()
    hz = np.where(np.isfinite(np.asarray(f0, float)[:frames]), np.asarray(f0, float)[:frames], 0.0)
    y = np.asarray(wav, np.float64)
    n = len(y)
    sung = _row(durs, ph_note, notes, "voi")[:frames] > WHISPER  # a whispered note has no harmonics to move
    vowel = _flags(ph, durs, SUNG)[:frames] * (hz > 0) * sung
    some = np.max(np.abs(np.stack([rows["pres"], rows["press"], rows["asp"]])), axis=0)
    w_vowel = _weight(vowel, EASE_VOWEL, n) * _on(some, n)
    w_sib = _weight(hiss, EASE_SIB, n) * _on(np.abs(sib), n)
    if not (w_vowel.any() or w_sib.any()):
        return wav
    out = y.copy()
    if w_vowel.any():
        g_h, g_n = _vowel_gains(rows, hz)
        spec, follow = _stft_following(y, hz, frames)
        noise = noise_mask(hz, follow.spread)  # a frame that is not followed has its harmonics as wide as they lie
        toned = y + w_vowel * _istft_following(spec * ((1.0 - noise) * (g_h - 1.0) + noise * (g_n - 1.0)), n, follow)
        back = _level_back(y, toned, vowel, durs, ph_note, shares, n)
        out += w_vowel * (toned * back - y)
    if w_sib.any():
        band = _gain(sib[:, None] * _band(*SIB_BAND)[None, :]) - 1.0
        out += w_sib * _istft(_stft(y, frames) * band, n)
    done: Array = np.where(np.maximum(w_vowel, w_sib) > 0, out, y).astype(wav.dtype)
    return done
