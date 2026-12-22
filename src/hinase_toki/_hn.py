"""A sung phrase split into its harmonics and the noise between them (numpy only), with the pitch it was sung at.

What the rough voices (hinase_toki._rough) and the tone keys (hinase_toki._tone) share: the short-time spectrum
and its way back, the mask that says which bins belong to the harmonics of f0, the voice's envelope read at the
harmonics themselves, and how steady the pitch is. For the tone keys also: the bins that are noise alone, and a
spectrum whose frames follow a pitch that moves, so that a vibrato's harmonics stay apart from the noise.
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


def noise_mask(f0: Array, spread: Array | None = None) -> Array:
    """[frames, bins] 0..1: how much of each bin lies clear of every harmonic of f0 (Hz per frame; 0: all of it).

    `1 - harmonic_mask` is not that: the harmonic mask is wide on purpose (it must hold a harmonic that vibrato
    smears), so from about six times f0 up it leaves no bin that is noise alone. Here a harmonic takes the
    window's own lobe, `LOBE[1]` bins either side, and a bin is noise from one bin past that. Where the harmonics
    stand closer than ten bins (under about 220 Hz) the lobe is taken narrower, down to `LOBE[0]` bins, so that
    the bins further than 0.35 f0 from every harmonic are noise in full down to about 150 Hz. (The narrowest
    lobe leaves a fiftieth of a steady harmonic's energy in the mask at most: 6 dB on the noise moves such a
    harmonic by under 0.2 dB.)

    The mask does not widen where the pitch moves: it is that of the frame's own pitch. In a plain spectrum
    (`_stft`) a high harmonic on the flank of a vibrato is smeared past its lobe, into what the mask calls noise;
    in one whose frames follow their pitch (`_stft_following`) it is not, and the mask holds. Past what is
    followed (a glide) who uses the mask scales what is done by `stability`, or gives `spread`: the semitones
    per frame that a frame's pitch moves through under its window while it is not followed (`Follow.spread`).
    Each harmonic's lobe is then wider either side by its number times that, as far as it is smeared, and from
    where the lobes meet no bin of the frame is noise."""
    hz = np.asarray(f0, float)
    step = SR / NFFT
    f = np.arange(NFFT // 2 + 1) * step
    voiced = hz > 0
    safe = np.maximum(hz, 1.0)[:, None]
    off = np.abs(f[None, :] - safe * np.maximum(1.0, np.round(f[None, :] / safe)))
    lobe = np.clip(0.35 * safe / step - 1.57, *LOBE)
    if spread is not None:
        number = np.maximum(1.0, np.round(f[None, :] / safe))
        wide = np.asarray(spread, float)[: len(hz), None]
        lobe = lobe + np.minimum(number * safe * (np.exp2(wide / 12.0) - 1.0), SR) / step
    out: Array = np.clip(off / step - lobe, 0.0, 1.0)
    out[~voiced] = 1.0
    return out


# ---------------------------------------------------------------- the spectrum of a pitch that moves
FOLLOW = (0.02, 1.0)  # semitones a frame: a frame's pitch is followed from the first, and not from the second
_SPREAD = 1.0  # of a frame's larger step: how far its pitch moves under its window, either side of its middle
_TAPS, _FINE = 16, 1024  # reading between samples: a sinc of 16 samples under a hann window, at 1/1024 sample
_KERNEL = (lambda x: np.sinc(x) * (0.5 + 0.5 * np.cos(np.pi * x / (_TAPS // 2))))(
    np.arange(1 - _TAPS // 2, _TAPS // 2 + 1)[None, :] - np.arange(_FINE + 1)[:, None] / _FINE
)


def _read(rows: Array, at: Array) -> Array:
    """[m, k]: each row of `rows` ([m, n]) read at the places `at` ([m, k], in samples, between them too); what
    lies outside a row is 0. What is read is the row's own sound up to 16 kHz (50 dB under it or better; over
    18 kHz it is not)."""
    m, n = rows.shape
    half = _TAPS // 2
    flat = np.pad(rows, ((0, 0), (_TAPS, _TAPS))).reshape(-1)
    pos = np.clip(at, -float(half), n - 1.0 + half)
    whole = np.floor(pos)
    fine = np.rint((pos - whole) * _FINE).astype(int)
    base = whole.astype(int) + (np.arange(m) * (n + 2 * _TAPS))[:, None] + half + 1
    out: Array = np.zeros(at.shape)
    for k in range(_TAPS):
        out += flat[base + k] * _KERNEL[fine, k]
    return out


class Follow:
    """Which frames of a phrase follow their pitch, and how (see `_stft_following`)."""

    def __init__(self, f0: Array, frames: int, n: int) -> None:
        hz = np.asarray(f0, float)[:frames]
        hz = np.where(np.isfinite(hz) & (hz > 0), hz, 0.0)
        voiced = (hz > 0) & (hz < SR / 2)  # a pitch over all that can sound has no harmonic to follow
        self.frames: Array = np.zeros(0, int)
        self.spread: Array = np.zeros(len(hz))  # semitones: how far a frame's harmonics are smeared, see below
        if frames < 2 or not voiced.any():
            return
        semis = 12.0 * np.log2(np.maximum(hz, 1e-6))
        step = np.where(voiced[1:] & voiced[:-1], np.abs(np.diff(semis)), 0.0)
        self.spread = _SPREAD * np.maximum(np.r_[0.0, step], np.r_[step, 0.0])
        reach = NFFT // HOP // 2  # frames either side that a window sees
        seen = np.lib.stride_tricks.sliding_window_view(np.pad(step, (reach, reach)), 2 * reach)  # steps in a window
        whole = np.lib.stride_tricks.sliding_window_view(np.pad(voiced, (reach, reach)), 2 * reach + 1).all(axis=1)
        most = seen.max(axis=1)
        self.frames = np.flatnonzero(whole & (most >= FOLLOW[0]) & (most < FOLLOW[1]))
        self.spread[most < FOLLOW[0]] = 0.0  # a held pitch, and one that is followed, is not smeared
        self.spread[self.frames] = 0.0
        if not len(self.frames):
            return
        at = np.flatnonzero(voiced)
        held = np.interp(np.arange(frames), at, hz[at])  # the pitch held through what is unvoiced
        pad = (NFFT - HOP) // 2
        size = max((frames - 1) * HOP + NFFT, n + pad)
        per = np.interp(np.arange(size) - pad, np.arange(frames) * HOP + HOP / 2, held)
        self.turns: Array = np.cumsum(per) / SR  # how many periods have passed at each sample (of the padded phrase)
        self.pitch: Array = hz[self.frames]


def _places(follow: Follow, part: slice) -> tuple[Array, Array]:
    """For some of the frames that follow: where in the (padded) phrase each one's window is read so that its
    pitch stands still, and where in that window each of the phrase's samples under it then is."""
    start = follow.frames[part] * HOP
    middle = follow.turns[start + NFFT // 2][:, None]
    pitch = follow.pitch[part][:, None]
    there = np.interp(
        (middle + (np.arange(NFFT) - NFFT // 2)[None, :] * pitch / SR).reshape(-1),
        follow.turns,
        np.arange(len(follow.turns)),
    ).reshape(len(start), NFFT)
    back = NFFT // 2 + (follow.turns[start[:, None] + np.arange(NFFT)[None, :]] - middle) * SR / pitch
    return there, back


def _stft_following(y: Array, f0: Array, frames: int) -> tuple[Array, Follow]:
    """The short-time spectrum, with every frame whose pitch moves read so that it stands still.

    A window is 46 ms. A pitch that moves in that time (a vibrato's flank) smears each harmonic over its number
    times the movement: from a few kHz up the harmonics of such a frame fill the bins between them, and nothing
    there can be told from them. Such a frame is read at the places where its pitch has turned by equal parts
    (a little faster where the pitch is under that of the frame's middle, slower where over), which is the same
    sound with the middle's pitch all through: its harmonics stand as narrow as a held note's, and at the
    frequencies they have at the frame's middle. `_istft_following` puts what is made of such a frame back at
    the places it was read from.

    Followed are the voiced frames whose window sees only voiced frames and a step of `FOLLOW[0]` to `FOLLOW[1]`
    semitones between two of them; every other frame is the one `_stft` gives, bit for bit."""
    spec = _stft(y, frames)
    follow = Follow(f0, frames, len(y))
    if len(follow.frames):
        pad = (NFFT - HOP) // 2
        x = np.pad(np.asarray(y, float), (pad, max(0, len(follow.turns) - pad - len(y))))[None, :]
        for a in range(0, len(follow.frames), 256):
            part = slice(a, a + 256)
            there, _ = _places(follow, part)
            spec[follow.frames[part]] = np.fft.rfft(_read(x, there.reshape(1, -1)).reshape(there.shape) * _WIN, axis=1)
    return spec, follow


def _istft_following(s: Array, n: int, follow: Follow) -> Array:
    """The sound of a spectrum from `_stft_following` (what `_istft` gives where no frame follows its pitch)."""
    if not len(follow.frames):
        return _istft(s, n)
    pad = (NFFT - HOP) // 2
    seg = np.fft.irfft(s, NFFT, axis=1) * _WIN
    more = np.zeros((len(follow.frames), NFFT))  # each followed frame's share of the sum of the windows, less hann^2
    for a in range(0, len(follow.frames), 256):
        part = slice(a, a + 256)
        _, back = _places(follow, part)
        seg[follow.frames[part]] = _read(seg[follow.frames[part]], back)
        inside = (back >= 0) & (back <= NFFT)
        more[part] = np.where(inside, (0.5 - 0.5 * np.cos(2 * np.pi * back / NFFT)) ** 2, 0.0) - _WIN**2
    out = np.zeros((len(s) - 1) * HOP + NFFT)
    for k in range(NFFT // HOP):  # overlap-add, a quarter of the frames at a time
        part_s = seg[k :: NFFT // HOP]
        a = k * HOP
        out[a : a + part_s.size] += part_s.reshape(-1)
    norm = np.full(len(out), _NORM)  # the sum of the windows' squares: a followed frame's is not hann^2 in place
    np.add.at(norm, (follow.frames * HOP)[:, None] + np.arange(NFFT)[None, :], more)
    y: Array = out[pad : pad + n] / np.maximum(norm[pad : pad + n], 0.5 * _NORM)
    return np.pad(y, (0, n - len(y))) if len(y) < n else y
