"""A sung phrase split into its harmonics and the noise between them (numpy only), with the pitch it was sung at.

What the rough voices (hinase_toki._rough) and the tone keys (hinase_toki._tone) share: the short-time spectrum
and its way back, the mask that says which bins belong to the harmonics of f0, the voice's envelope read at the
harmonics themselves, and how steady the pitch is.
"""

from __future__ import annotations

import numpy as np

from ._audio import HOP, SR, Array

NFFT = 2048
_WIN = np.hanning(NFFT + 1)[:-1]
_NORM = 1.5  # sum of hann^2 at a quarter-window hop
ENVELOPE_TOP = 16000.0  # Hz: harmonic_envelope reads no harmonic at or over this
STEADY, MOVING = 0.3, 1.0  # semitones per frame: stability is 1 under the first, 0 from the second
LOBE = (1.0, 2.0)  # bins either side of a harmonic that are the harmonic (noise_mask): at the least, as a rule
_LOBE = 1.5  # the energy of a steady harmonic's lobe over the square of its top (a hann window)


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


def _frame_power(y: Array, frames: int) -> Array:
    seg = np.asarray(y[: frames * HOP], float).reshape(frames, HOP)
    k = np.ones(3) / 3
    out: Array = np.convolve(np.pad(np.mean(seg**2, axis=1), 1, mode="edge"), k, "valid")
    return out


def _moves(hz: Array) -> Array:
    """[frames] Hz: the most a pitch moves from a frame to one beside it (a step to an unvoiced frame: none)."""
    if len(hz) < 2:
        return np.zeros(len(hz))
    voiced = hz > 0
    step = np.where(voiced[1:] & voiced[:-1], np.abs(np.diff(hz)), 0.0)
    out: Array = np.maximum(np.r_[0.0, step], np.r_[step, 0.0])
    return out


def harmonic_envelope(spec_abs: Array, f0: Array) -> Array:
    """[frames, bins]: the voice's envelope (its formants) read at the harmonics of f0 alone.

    spec_abs: [frames, bins], the magnitude of the short-time spectrum (`np.abs(_stft(...))`). f0: Hz per frame
    (0: unvoiced). A voiced frame is the level of each harmonic k * f0 under `ENVELOPE_TOP`, joined by straight
    lines in log magnitude and held flat under the first and over the last. A harmonic's level is all the energy
    of its lobe (two bins either side of its own, and as many more as its pitch moves by from this frame to its
    neighbours, up to half way to the next harmonic), given as the magnitude a steady harmonic of that energy
    has at its top. So a harmonic between two bins is not read low, and neither is one that vibrato smears over
    several bins: its top falls, its energy does not. An unvoiced frame is the spectrum smoothed over 15 bins,
    as the rough voices take it.

    Why not the smoothed spectrum everywhere: a mean over 15 bins (320 Hz) follows the single harmonics once f0
    passes about 350 Hz, so what it gives a high note is the harmonics again, not the formants."""
    mag = np.asarray(spec_abs, float)
    hz = np.asarray(f0, float)[: len(mag)]
    hz = np.where(np.isfinite(hz), hz, 0.0)
    out: Array = _smooth(mag, 15)
    bins = mag.shape[1]
    step = SR / NFFT
    x = np.arange(bins)
    energy = np.cumsum(np.pad(mag**2, ((0, 0), (1, 0))), axis=1)
    moves = _moves(hz)
    for t in np.flatnonzero(hz > 0):
        pitch = max(float(hz[t]), 1.0)  # as the masks: a pitch under 1 Hz is read as 1 Hz
        number = np.arange(1, int(min(ENVELOPE_TOP, SR / 2 - step) / pitch - 1e-9) + 1)
        at, first = np.unique(np.rint(number * pitch / step).astype(int), return_index=True)
        inside = (at >= 1) & (at < bins - 1)
        at, number = at[inside], number[first][inside]
        if not len(at):
            continue
        room = max(1, int((pitch / step - 1.0) // 2))  # bins either side that no other harmonic's lobe takes
        half = np.clip(np.ceil(2.0 + number * moves[t] / step), 1, room).astype(int)
        lobe = energy[t, np.minimum(at + half, bins - 1) + 1] - energy[t, np.maximum(at - half, 0)]
        out[t] = np.exp(np.interp(x, at, 0.5 * np.log(np.maximum(lobe, 0.0) / _LOBE + 1e-24)))
    return out


def stability(f0: Array) -> Array:
    """[frames] 0..1: how steady the pitch is. 1 where f0 moves less than `STEADY` semitones from a frame to the
    next, falling to 0 at `MOVING` (a glide, a wide vibrato's flank); 0 on unvoiced frames. A frame is as steady
    as the larger of its two steps (to the frame before it and to the one after it; a step to an unvoiced frame
    does not count)."""
    hz = np.asarray(f0, float)
    out: Array = np.zeros(len(hz))
    if not len(hz):
        return out
    voiced = hz > 0
    semis = 12.0 * np.log2(np.maximum(hz, 1e-6))
    step = np.where(voiced[1:] & voiced[:-1], np.abs(np.diff(semis)), 0.0)
    most = np.maximum(np.r_[0.0, step], np.r_[step, 0.0])
    out = np.where(voiced, np.clip((MOVING - most) / (MOVING - STEADY), 0.0, 1.0), 0.0)
    return out


def noise_mask(f0: Array) -> Array:
    """[frames, bins] 0..1: how much of each bin lies clear of every harmonic of f0 (Hz per frame; 0: all of it).

    `1 - harmonic_mask` is not that: the harmonic mask is wide on purpose (it must hold a harmonic that vibrato
    smears), so from about six times f0 up it leaves no bin that is noise alone. Here a harmonic takes the
    window's own lobe, `LOBE[1]` bins either side, and a bin is noise from one bin past that. Where the harmonics
    stand closer than ten bins (under about 220 Hz) the lobe is taken narrower, down to `LOBE[0]` bins, so that
    the bins further than 0.35 f0 from every harmonic are noise in full down to about 150 Hz. (The narrowest
    lobe leaves a fiftieth of a steady harmonic's energy in the mask at most: 6 dB on the noise moves such a
    harmonic by under 0.2 dB.)

    The mask does not widen where the pitch moves. On the flank of a vibrato a high harmonic is smeared past its
    lobe, and what is done to the noise there is done to that part of it as well; who uses the mask scales what
    is done by `stability`, which is how far the pitch may move before nothing should be done."""
    hz = np.asarray(f0, float)
    step = SR / NFFT
    f = np.arange(NFFT // 2 + 1) * step
    voiced = hz > 0
    safe = np.maximum(hz, 1.0)[:, None]
    off = np.abs(f[None, :] - safe * np.maximum(1.0, np.round(f[None, :] / safe)))
    lobe = np.clip(0.35 * safe / step - 1.57, *LOBE)
    out: Array = np.clip(off / step - lobe, 0.0, 1.0)
    out[~voiced] = 1.0
    return out
