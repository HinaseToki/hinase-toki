"""Rough voices made from a sung phrase (numpy only): the audio is split into its harmonic and noise parts with
the pitch it was sung at, and each part is changed by the kind of roughness asked for.

Only sung vowels are touched (the amount is 0 on consonants, breaths and rests, and where it is 0 the samples are
the ones that came in), so the words stay as clear as they were.

The kinds (`TYPES`), each 0..1:
  breathy  a breathy hoarseness: more of the voice's own noise, noise between the harmonics that follows the
           pitch (pulsed once a cycle), the upper harmonics a little down
  hoarse   a rough hoarseness: cycle-to-cycle jitter (the period) and shimmer (the level)
  fry      irregular pulses far under the pitch, at a note's start and end (the caller places them)
  growl    a rough amplitude modulation at 30-80 Hz and sub-harmonics (f0/2, f0/3)
  shout    the harmonic part alone saturated, brighter, the formants a little up, less breath
  scream   an approximation: the harmonics down, noise shaped like the voice's formants, strong sub-harmonics.
           A real scream is another way of making sound (the false folds and the aryepiglottic folds); this
           only moves the sung tone toward it.

What 1.0 aims at (first guesses, set against measures, not by ear; hinase_toki.song.human measures them):
  hoarse   jitter about 3 %, shimmer about 12 %: past the thresholds a clinic calls pathological (1.04 % and
           3.81 %, MDVP; Teixeira, Oliveira & Lopes 2013, "Vocal acoustic analysis: jitter, shimmer and HNR
           parameters", Procedia Technology 9), as a rough singing voice is
  breathy  harmonics-to-noise ratio 10 dB or more under the clean note (a healthy sustained vowel is near 20 dB,
           Boersma 1993; hoarse voices fall under about 7 dB, Yumoto, Gould & Baer 1982, JASA 71)
  fry      pulses at 30-70 Hz (vocal fry: about 20-70 Hz, Hollien & Michel 1968, JSHR 11)
  growl    modulation near 70 Hz, where roughness is felt most (Fastl & Zwicker, Psychoacoustics, ch. 11), with
           the sub-harmonics a growl's second vibrator gives (Sakakibara, Fuks, Imagawa & Tayama 2004, "Growl
           voice in ethnic and pop styles", ISMA)
"""

from __future__ import annotations

import numpy as np

from ._audio import HOP, SR, Array

TYPES = ("breathy", "hoarse", "fry", "growl", "shout", "scream")
DEFAULT = "hoarse"  # a note with `rough` and no `rough_type`
NFFT = 2048
_WIN = np.hanning(NFFT + 1)[:-1]
_NORM = 1.5  # sum of hann^2 at a quarter-window hop
FRY_HEAD, FRY_TAIL = 0.09, 0.14  # seconds of a note's start and end that fry takes


def code(name: str | float) -> float:
    """A kind's number as a note holds it (`rough_type`): 1 breathy .. 6 scream. Takes the name or the number."""
    if isinstance(name, str):
        if name not in TYPES:
            raise ValueError(f"rough_type: one of {', '.join(TYPES)}, not {name!r}")
        return float(TYPES.index(name) + 1)
    k = int(name)
    if k != name or not 1 <= k <= len(TYPES):
        raise ValueError(f"rough_type: 1..{len(TYPES)} ({', '.join(TYPES)}), not {name!r}")
    return float(k)


def name(value: float) -> str:
    """The kind a note's `rough_type` number stands for."""
    return TYPES[int(code(value)) - 1]


def _stft(y: Array, frames: int) -> Array:
    pad = (NFFT - HOP) // 2
    x = np.pad(y, (pad, max(0, (frames - 1) * HOP + NFFT - pad - len(y))))
    seg = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:frames]
    out: Array = np.fft.rfft(seg * _WIN, axis=1)
    return out


def _istft(s: Array, n: int) -> Array:
    pad = (NFFT - HOP) // 2
    seg = np.fft.irfft(s, NFFT, axis=1) * _WIN
    out = np.zeros((len(s) - 1) * HOP + NFFT)
    for k in range(NFFT // HOP):  # overlap-add, a quarter of the frames at a time
        part = seg[k :: NFFT // HOP]
        a = k * HOP
        out[a : a + part.size] += part.reshape(-1)
    y: Array = out[pad : pad + n] / _NORM
    return np.pad(y, (0, n - len(y))) if len(y) < n else y


def harmonic_mask(f0: Array) -> Array:
    """[frames, bins] 0..1: how much of each bin belongs to the harmonics of f0 (Hz per frame; 0: none)."""
    f = np.arange(NFFT // 2 + 1) * SR / NFFT
    hz = np.maximum(np.asarray(f0, float), 1.0)[:, None]
    off = np.abs(f[None, :] - hz * np.maximum(1.0, np.round(f[None, :] / hz)))
    width = np.minimum(2.0 * SR / NFFT + 0.03 * f[None, :], 0.4 * hz)  # a hann lobe, wider where vibrato smears
    mask = np.clip(1.5 - off / width, 0.0, 1.0)
    mask[np.asarray(f0) <= 0] = 0.0
    out: Array = mask
    return out


def _smooth(x: Array, k: int) -> Array:
    """A moving mean over k bins along the last axis (edges held)."""
    c = np.cumsum(np.pad(x, ((0, 0), (k // 2 + 1, k // 2)), mode="edge"), axis=1)
    out: Array = (c[:, k:] - c[:, :-k]) / k
    return out


def _warp(env: Array, alpha: float) -> Array:
    """The envelope moved up in frequency by the factor alpha."""
    idx = np.arange(env.shape[1]) / alpha
    i0 = np.minimum(idx.astype(int), env.shape[1] - 1)
    i1 = np.minimum(i0 + 1, env.shape[1] - 1)
    fr = idx - i0
    out: Array = env[:, i0] * (1 - fr) + env[:, i1] * fr
    return out


def _shelf(lo: float, hi: float) -> Array:
    """0 below lo Hz .. 1 above hi Hz, per bin."""
    f = np.arange(NFFT // 2 + 1) * SR / NFFT
    out: Array = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    return out


def _gain(db: Array | float) -> Array:
    out: Array = np.power(10.0, np.asarray(db, float) / 20.0)
    return out


def _per_sample(v: Array, n: int) -> Array:
    """A per-frame row at every sample (frame j is centred at j * HOP + HOP / 2)."""
    out: Array = np.interp(np.arange(n), np.arange(len(v)) * HOP + HOP / 2, v)
    return out


def _fry(a: Array, rng: np.random.Generator) -> Array:
    """The gain of fry where a (per sample) is over 0: decaying pulses at 30-70 Hz, irregular."""
    gain = np.ones(len(a))
    on = np.flatnonzero(a > 1e-4)
    if not len(on):
        return gain
    cuts = np.flatnonzero(np.diff(on) > 1)
    tau = 0.004 * SR
    kernel = np.exp(-np.arange(int(5 * tau)) / tau)
    for lo, hi in zip(np.r_[on[0], on[cuts + 1]], np.r_[on[cuts], on[-1]]):
        n = int(hi - lo + 1)
        gaps = SR / 48.0 * np.exp(0.28 * rng.standard_normal(int(n / (SR / 48.0)) + 4))
        at = np.cumsum(gaps).astype(int)
        hits = np.zeros(n)
        hits[at[at < n]] = 1.0 + 0.3 * rng.standard_normal(int((at < n).sum()))
        env = np.clip(np.convolve(hits, kernel)[:n], 0.0, 1.6)
        w = a[lo : hi + 1]
        gain[lo : hi + 1] = (1 - w) + w * 1.5 * env
    return gain


def apply(wav: Array, f0: Array, amounts: dict[str, Array], seed: int = 0) -> Array:
    """The phrase with its vowels made rough.

    wav: the sung phrase (44.1 kHz). f0: Hz per frame (HOP samples), the pitch it was sung at. amounts: for each
    kind in TYPES, 0..1 per frame (0 off the vowels). seed: the noise and the irregularities are drawn from it,
    so the same phrase comes out the same. Where every amount is 0 the samples are returned as they came."""
    frames = min(len(f0), len(wav) // HOP)
    amt = {k: np.clip(np.asarray(amounts.get(k, np.zeros(frames)), float)[:frames], 0.0, 1.0) for k in TYPES}
    total = np.max(np.stack(list(amt.values())), axis=0) if frames else np.zeros(0)
    if frames < 4 or not total.any():
        return wav
    y = np.asarray(wav, np.float64)
    n = len(y)
    rng = np.random.default_rng([int(seed), 7919])
    hz = np.asarray(f0, float)[:frames]
    spec = _stft(y, frames)
    mask = harmonic_mask(hz)
    harm, noise = spec * mask, spec * (1 - mask)
    env = _smooth(np.abs(spec), 15) + 1e-9  # the voice's formants: the level over about 300 Hz
    col = {k: v[:, None] for k, v in amt.items()}
    db = _gain

    # ---- in the spectrum: levels, tilt, formants, noise shaped like the voice
    up_shout, up_scream = _warp(env, 1.06) / env, _warp(env, 1.10) / env
    g_h = (
        db(-6.0 * col["breathy"] * _shelf(2000, 4000)[None])
        * db(5.0 * col["shout"] * _shelf(1500, 3500)[None])
        * np.clip(up_shout, 0.25, 4.0) ** col["shout"]
        * db(-9.0 * col["scream"])
        * np.clip(up_scream, 0.25, 4.0) ** col["scream"]
    )
    g_n = db(14.0 * col["breathy"] + 10.0 * col["hoarse"] - 8.0 * col["shout"] + 6.0 * col["scream"])
    white = _stft(rng.standard_normal(n), frames) / np.sqrt(np.sum(_WIN**2))
    air = white * env * (1 - mask) * (1.0 * col["breathy"] * _shelf(1200, 3000)[None])
    grit = white * _warp(env, 1.10) * (1.1 * col["scream"] * _shelf(600, 1500)[None] * (1 - _shelf(8000, 11000)[None]))
    h, nz = _istft(harm * g_h, n), _istft(noise * g_n, n)
    air_t, grit_t = _istft(air, n), _istft(grit, n)

    # ---- in time, on the harmonic part
    a = {k: _per_sample(v, n) for k, v in amt.items()}
    per = _per_sample(np.where(hz > 0, hz, 0.0), n)
    cyc = np.cumsum(per) / SR  # cycles since the phrase began
    phase = 2 * np.pi * cyc
    rms = np.sqrt(_per_sample(_frame_power(h, frames), n)) + 1e-7
    if amt["hoarse"].any():
        count = int(cyc[-1]) + 3
        mids = np.arange(count) + 0.5
        jit = np.interp(cyc, mids, np.clip(rng.standard_normal(count), -2.5, 2.5))
        shim = np.interp(cyc, mids, np.clip(rng.standard_normal(count), -2.5, 2.5))
        period = SR / np.maximum(per, 60.0)
        t = np.arange(n) + 0.022 * a["hoarse"] * period * jit
        h = np.interp(t, np.arange(n), h) * (1 + 0.18 * a["hoarse"] * shim)
    sub = a["growl"] + a["scream"]
    if sub.any():
        th2, th3 = rng.uniform(0, 2 * np.pi, 2)
        rate = 62.0 + 14.0 * _per_sample(rng.standard_normal(frames), n)  # a modulation that wanders 30-80 Hz
        beat = 0.5 + 0.5 * np.cos(2 * np.pi * np.cumsum(np.clip(rate, 30.0, 80.0)) / SR)
        depth2 = 0.55 * a["growl"] + 0.7 * a["scream"]
        depth3 = 0.25 * a["growl"] + 0.35 * a["scream"]
        h = h * (1 + depth2 * np.cos(phase / 2 + th2) + depth3 * np.cos(phase / 3 + th3))
        h = h * (1 - (0.45 * a["growl"] + 0.3 * a["scream"]) * beat**2)
        grit_t = grit_t * (0.6 + 0.8 * beat)
    drive = np.clip(a["shout"] + 0.5 * a["growl"] + 0.8 * a["scream"], 0.0, 1.0)
    if drive.any():  # the harmonic part alone into a soft clip, level-free: driven against its own loudness
        x = h / (2.5 * rms)
        h = (1 - drive) * h + drive * 2.5 * rms * np.tanh(3.0 * x) / np.tanh(3.0)
    out = h + nz + air_t * (1 + 0.6 * np.cos(phase)) + grit_t
    if amt["fry"].any():
        out = out * _fry(a["fry"], rng)

    # ---- as loud as it was sung (a shout a little over, fry as its pulses leave it), and only where asked
    want = np.sqrt(_per_sample(_frame_power(y, frames), n)) * db(2.5 * a["shout"] + 1.5 * a["scream"])
    want = want * (1.0 - 0.45 * a["fry"])
    got = np.sqrt(_per_sample(_frame_power(out, frames), n))
    out = out * np.clip(want / np.maximum(got, 1e-7), db(-9.0), db(9.0))
    w = np.clip(_per_sample(total, n) * 25.0, 0.0, 1.0)  # in by an amount of 0.04: the samples as sung under it
    mixed: Array = np.where(w > 0, y + w * (out - y), y).astype(wav.dtype)
    return mixed


def _frame_power(y: Array, frames: int) -> Array:
    seg = np.asarray(y[: frames * HOP], float).reshape(frames, HOP)
    k = np.ones(3) / 3
    out: Array = np.convolve(np.pad(np.mean(seg**2, axis=1), 1, mode="edge"), k, "valid")
    return out


def fry_edges(amount: Array, note_frames: list[tuple[int, int]]) -> Array:
    """A per-frame fry amount kept only at each note's start and end (FRY_HEAD, FRY_TAIL s), eased; a note too
    short for both keeps it all through. note_frames: (first frame, frames) of each note."""
    out = np.zeros(len(amount))
    head, tail = round(FRY_HEAD * SR / HOP), round(FRY_TAIL * SR / HOP)
    for a, n in note_frames:
        if n <= 0:
            continue
        shape = np.ones(n)
        if n > head + tail + 2:
            shape[:] = 0.0
            shape[:head] = np.linspace(1.0, 0.3, head)
            shape[n - tail :] = np.linspace(0.3, 1.0, tail)
        out[a : a + n] = np.asarray(amount[a : a + n], float) * shape[: len(amount[a : a + n])]
    return out
