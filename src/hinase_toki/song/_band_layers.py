"""The band's layers: guitars, stops and hits synthesised under the voice."""

from __future__ import annotations

from typing import Any
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
from .._audio import SR
from . import backing_mix as bm
from . import mix as mx
from ._band_reading import chords, clear_of, energy, follow_bass, midi_notes, midi_parts, section_starts, segments  # noqa: E402,F401  (moved; the names stay)
from ._band_reading import CHORD_SHAPES


def saw(f: float, n: int, top: float = 5000.0, detune: float = 0.0, seed: int = 0) -> np.ndarray:
    """A band-limited sawtooth (harmonics up to `top` Hz), random start phase."""
    t = np.arange(n) / SR
    ph = np.random.default_rng(seed).uniform(0, 6.28)
    y = np.zeros(n, np.float32)
    k = 1
    while k * f < min(top, SR / 2 - 500) and k < 40:
        y += np.sin(2 * np.pi * k * f * (1 + detune) * t + k * ph) / k
        k += 1
    return y


def noise_hit(dur: float, hp: float, decay: float, rng, vel: float) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = sosfilt(butter(2, hp, "high", fs=SR, output="sos"), rng.standard_normal(n)) * np.exp(-t * decay)
    return (vel * y).astype(np.float32)


def place(buf: np.ndarray, y: np.ndarray, at: float, gain_l: float = 1.0, gain_r: float = 1.0) -> None:
    a = int(at * SR)
    if a >= buf.shape[1] or a < 0:
        return
    y = y[: buf.shape[1] - a]
    buf[0, a : a + len(y)] += gain_l * y
    buf[1, a : a + len(y)] += gain_r * y


def band_layers(
    midi: Path,
    melody_track: int,
    total: int,
    L: np.ndarray,
    R: np.ndarray,
    amount: float = 1.0,
    pad_level: float = 0.012,
    under: float = 3.0,
) -> np.ndarray:
    """The band's weight (2, total): see _layers."""
    out: np.ndarray = _layers(midi, melody_track, total, L, R, amount, pad_level, under, False)
    return out


def band_layer_parts(
    midi: Path,
    melody_track: int,
    total: int,
    L: np.ndarray,
    R: np.ndarray,
    amount: float = 1.0,
    pad_level: float = 0.012,
    under: float = 3.0,
) -> dict[str, np.ndarray]:
    """band_layers() by player, each (2, total): guitar_l, guitar_r (each on its own side), bass (the sub), drums,
    other (the strings); they sum to band_layers()."""
    out: dict[str, np.ndarray] = _layers(midi, melody_track, total, L, R, amount, pad_level, under, True)
    return out


def _layers(
    midi: Path,
    melody_track: int,
    total: int,
    L: np.ndarray,
    R: np.ndarray,
    amount: float,
    pad_level: float,
    under: float,
    parts: bool,
) -> Any:
    """The band's weight (2, total): guitars, strings, sub, kick, snare, crashes and fills (see the module doc).
    The guitars, kick, snare, crashes and fills play only in bars where the MIDI's own drums play (a verse or a
    break without drums stays without them); the guitars and the sub follow the bass where it walks off the
    chord's root; a strings tone a semitone from a sung note is left out; and in every bar the layers stay
    `under` dB below the band they are laid under. parts: by player (band_layer_parts)."""
    notes, tempo = midi_notes(midi, {melody_track})
    beat = 60 / tempo
    n_beats = int(total / SR / beat) + 1
    drums, bass, melody = midi_parts(midi, melody_track, n_beats)
    ch = follow_bass(chords(notes, n_beats), bass)
    en = energy(L, R, beat, n_beats)
    rng = np.random.default_rng(11)
    gtr = np.zeros((2, total), np.float32)
    pad = np.zeros((2, total), np.float32)
    sub = np.zeros(total, np.float32)
    drm = np.zeros((2, total), np.float32)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)  # noqa: E731
    beat_n = int(beat * SR)
    with_drums = np.repeat(drums.astype(np.float32), beat_n)
    with_drums = np.convolve(  # type: ignore[assignment]  # moved code: the value is set on this path
        np.pad(with_drums, (0, max(0, total - len(with_drums))))[:total], np.ones(441) / 441, "same"
    )
    for b0, nb, (r, q, low) in segments(ch):
        root = 40 + (low - 4) % 12  # E2..D#3, on the bass's note
        a, n = int(b0 * beat * SR), int(nb * beat * SR)
        if a >= total:
            continue
        n = min(n, total - a)
        e = float(en[b0 : b0 + nb].mean())
        t = np.arange(n) / SR
        # guitars: power chord, two players panned apart; held when loud, muted eighths when quiet
        if drums[b0 : b0 + nb].any():
            for side, (det, pan) in enumerate(((0.0, 0.75), (0.004, -0.75))):
                y = sum(saw(hz(m), n, 4000, det, seed=side + k) for k, m in enumerate((root, root + 7, root + 12)))
                y = np.tanh(3.5 * y / 3).astype(np.float32)
                if e > 0.55:
                    env = np.minimum(1, t / 0.01) * np.minimum(1, (n / SR - t) / 0.05)
                else:
                    ph = (t % (beat / 2)) / (beat / 2)
                    env = np.exp(-ph * 9) * np.minimum(1, (n / SR - t) / 0.05)
                env = env * with_drums[a : a + n]
                g = 0.35 + 0.65 * e
                gtr[0, a : a + n] += (g * (1 - pan) / 2 * y * env).astype(np.float32)
                gtr[1, a : a + n] += (g * (1 + pan) / 2 * y * env).astype(np.float32)
        # strings: the chord an octave above middle C, slow bow, wide; no tone a semitone from the melody
        tones = clear_of([60 + (r + i) % 12 for i in CHORD_SHAPES[q]] + [72 + r % 12], melody, b0, b0 + nb)
        env = np.minimum(1, t / 0.35) * np.minimum(1, (n / SR - t) / 0.4)
        for k, m in enumerate(tones):
            for c, det in enumerate((-0.003, 0.003)):
                pad[c, a : a + n] += (0.25 * (0.3 + 0.7 * e) * saw(hz(m), n, 3000, det, seed=10 + k) * env).astype(
                    np.float32
                )
        # sub: the bass's note an octave down, louder with the band
        sub[a : a + n] += (
            0.6
            * e
            * np.sin(2 * np.pi * hz(root - 12) * t)
            * np.minimum(1, t / 0.02)
            * np.minimum(1, (n / SR - t) / 0.05)
        ).astype(np.float32)
    # drums under the band's own: kick (every beat when loud, 1 and 3 when not), snare on 2 and 4
    kn, sn = int(0.3 * SR), int(0.22 * SR)
    tk, ts = np.arange(kn) / SR, np.arange(sn) / SR
    kick = (np.sin(2 * np.pi * (45 * tk + 75 / 18 * (1 - np.exp(-18 * tk)))) * np.exp(-tk * 9)).astype(np.float32)
    snare = (
        0.6 * sosfilt(butter(2, [1500, 7000], "band", fs=SR, output="sos"), rng.standard_normal(sn)) * np.exp(-ts * 20)
        + 0.5 * np.sin(2 * np.pi * 190 * ts) * np.exp(-ts * 30)
    ).astype(np.float32)
    for b in range(n_beats):
        if ch[b] is None or not drums[b]:
            continue
        loud = en[b] > 0.55
        if loud or b % 2 == 0:
            place(drm, (0.8 if b % 4 == 0 else 0.6) * kick, b * beat)
        if b % 2 == 1:
            place(drm, (0.45 + 0.4 * en[b]) * snare, b * beat)
    # a crash on each louder section the MIDI's drums play, and a tom fill over the beat before it
    for s in section_starts(L, R, 4 * beat):
        b = int(round(s / beat))
        if b >= n_beats or not drums[b] or (b >= 4 and not drums[b - 1]):
            continue
        place(drm, 0.7 * noise_hit(2.4, 4500, 1.6, rng, 1.0), s, 1.1, 0.9)
        for k, (f, off) in enumerate(((180, 1.0), (140, 0.75), (110, 0.5), (85, 0.25))):
            tn = np.arange(int(0.25 * SR)) / SR
            tom = (np.sin(2 * np.pi * f * tn * (1 - 0.15 * tn)) * np.exp(-tn * 14)).astype(np.float32)
            place(drm, 0.5 * tom, s - off * beat, 1 - 0.3 * (k - 1.5) / 1.5, 1 + 0.3 * (k - 1.5) / 1.5)
    # shape: guitars 100 Hz..5 kHz, pad above 200 Hz, both out of the voice's band; sub under 110 Hz
    hp_g, lp_g = butter(2, 100, "high", fs=SR, output="sos"), butter(2, 5000, "low", fs=SR, output="sos")
    hp_p = butter(2, 200, "high", fs=SR, output="sos")
    for c in range(2):
        gtr[c] = mx.eq(sosfilt(lp_g, sosfilt(hp_g, gtr[c])), [("peak", 2800, -5.0, 0.7)]).astype(np.float32)
        pad[c] = mx.eq(sosfilt(hp_p, pad[c]), [("peak", 2800, -5.0, 0.7)]).astype(np.float32)
    sub = sosfilt(butter(2, 110, "low", fs=SR, output="sos"), sub).astype(np.float32)
    # a large hall on guitars and strings
    hall = bm.reverb_ir(sec=2.8, decay=2.2, seed=5)
    from scipy.signal import fftconvolve

    wet = np.stack([fftconvolve(gtr[c] + pad[c], hall[c])[:total] for c in range(2)])
    out = amount * (0.05 * gtr + pad_level * pad + 0.06 * wet * 0.35 + 0.07 * drm + 0.05 * sub)
    gain = under_band(out, L, R, 4 * beat, under) * follow_stops(L, R, total)
    if not parts:
        return (out * gain).astype(np.float32)
    wet_g = np.stack([fftconvolve(gtr[c], hall[c])[:total] for c in range(2)])
    guitar = amount * (0.05 * gtr + 0.06 * 0.35 * wet_g) * gain
    by = {
        "guitar_l": np.stack([guitar[0], np.zeros(total)]),
        "guitar_r": np.stack([np.zeros(total), guitar[1]]),
        "bass": amount * 0.05 * np.stack([sub, sub]) * gain,
        "drums": amount * 0.07 * drm * gain,
        "other": amount * (pad_level * pad + 0.06 * 0.35 * (wet - wet_g)) * gain,
    }
    return {k: v.astype(np.float32) for k, v in by.items()}


def under_band(layers: np.ndarray, L: np.ndarray, R: np.ndarray, bar: float, under: float = 3.0) -> np.ndarray:
    """A gain per sample that keeps the layers `under` dB below the band in every bar (eased over 50 ms)."""
    total, n = layers.shape[1], int(bar * SR)
    g = np.ones(total, np.float32)
    rms = lambda x: float(np.sqrt(np.mean(x**2))) + 1e-9  # noqa: E731
    for a in range(0, total, n):
        lay, band = rms(layers[:, a : a + n]), rms(np.stack([L[a : a + n], R[a : a + n]]))
        g[a : a + n] = min(1.0, band * 10 ** (-under / 20) / lay)
    return np.convolve(np.pad(g, 1102, mode="edge"), np.ones(2205) / 2205, "valid")[:total].astype(np.float32)


def follow_stops(
    L: np.ndarray, R: np.ndarray, total: int, drop: float = 15.0, hop: float = 0.02, around: float = 1.0
) -> np.ndarray:
    """A gain per sample that takes the layers down through the band's stops: where the band falls more than `drop`
    dB under its own level around it (the median over `around` s each side, in `hop` s frames), the layers fall by
    as much, from two frames before (a held pad and a hall rang on through override's breaks; under_band, per bar,
    leaves them). Eased over 10 ms."""
    m = np.zeros(total)
    k = min(total, len(L), len(R))
    m[:k] = (np.asarray(L[:k], np.float64) + np.asarray(R[:k], np.float64)) / 2
    h = int(hop * SR)
    n = total // h
    g = np.ones(total)
    if n:
        e = 20 * np.log10(np.sqrt(np.mean(m[: n * h].reshape(n, h) ** 2, 1)) + 1e-7)
        w = int(round(around / hop))
        med = np.array([np.median(e[max(0, i - w) : i + w + 1]) for i in range(n)])
        f = 10 ** (np.minimum(0, e - (med - drop)) / 20)
        f = np.minimum(f, np.minimum(np.r_[f[1:], 1], np.r_[f[2:], 1, 1]))
        g[: n * h] = np.repeat(f, h)
    return np.convolve(np.pad(g, 220, mode="edge"), np.ones(441) / 441, "valid").astype(np.float32)
