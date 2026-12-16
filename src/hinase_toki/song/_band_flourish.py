"""A band's flourishes: the intro hook, risers, a wider instrumental, the flourished band."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
from .._audio import SR
from ._band_reading import chords, clear_of, energy, follow_bass, midi_notes, midi_parts, section_starts, segments  # noqa: E402,F401  (moved; the names stay)
from ._band_layers import band_layers, follow_stops, noise_hit, place, saw, under_band  # noqa: E402,F401  (moved; the names stay)
from ._band_reading import CHORD_SHAPES
from ._midi import beat_clock


def _bm():  # noqa: ANN202 (the module this was moved from, imported when first used: no import cycle)
    from . import band_mix

    return band_mix


def intro_hook(midi: Path, end: float) -> list[tuple[float, float, int]]:
    """(start beat, beats, note) of the hook the toy tracks played before beat `end` (the highest copy of each
    onset): left out with them, it comes back on a band's instruments."""
    import mido

    mf = mido.MidiFile(str(midi))
    beat, _ = beat_clock(mf)
    hook: dict[float, tuple[float, int]] = {}
    for tr in mf.tracks:
        if not any(k in (tr.name or "").lower() for k in _bm().TOYS):
            continue
        t, on = 0, {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note] = t
            elif m.type in ("note_off", "note_on") and m.note in on:
                s0 = beat(on.pop(m.note))
                if s0 < end - 1e-6 and (round(s0, 3) not in hook or m.note > hook[round(s0, 3)][1]):
                    hook[round(s0, 3)] = (min(beat(t), end) - s0, m.note)
    return sorted((s0, d, n) for s0, (d, n) in hook.items())


def ping_pong(x: np.ndarray, step: float, feedback: float = 0.35, repeats: int = 5) -> np.ndarray:
    """(2, n): echoes every `step` s, alternating right and left, each `feedback` softer."""
    out = np.zeros((2, len(x)), np.float32)
    for k in range(1, repeats + 1):
        d = int(k * step * SR)
        if d >= len(x):
            break
        out[k % 2, d:] += (feedback**k) * x[: len(x) - d]
    return out


def instrumental(vocal: np.ndarray, beat: float, total: int, min_beats: int = 8) -> list[tuple[int, int]]:
    """(first beat, end beat) of each stretch of `min_beats` or more where the voice does not sing (the end
    after the voice's last note counts too)."""
    n_beats = int(total / SR / beat)
    e = np.array(
        [
            np.sqrt(np.mean(vocal[int(b * beat * SR) : int((b + 1) * beat * SR)] ** 2))
            if (b + 1) * beat * SR <= len(vocal)
            else 0.0
            for b in range(n_beats)
        ]
    )
    sing = e > 0.05 * e.max()
    out, b = [], 0
    while b < n_beats:
        if sing[b]:
            b += 1
            continue
        s0 = b
        while b < n_beats and not sing[b]:
            b += 1
        if b - s0 >= min_beats:
            out.append((s0, b))
    return out


def riser(n: int, rng) -> np.ndarray:
    """A noise sweep from 400 Hz to 8 kHz growing over n samples, ending in a reversed cymbal."""
    x = rng.standard_normal(n).astype(np.float32)
    y = np.zeros(n, np.float32)
    blk = int(0.05 * SR)
    for i in range(0, n, blk):
        f = 400 * (8000 / 400) ** (i / n)
        y[i : i + blk] = sosfilt(
            butter(2, [f / 1.5, min(f * 1.5, SR / 2 - 100)], "band", fs=SR, output="sos"), x[i : i + blk]
        )
    y *= (np.arange(n) / n) ** 2
    cym = noise_hit(min(n / SR, 1.4), 5000, 2.5, rng, 1.0)[::-1]
    r = lambda z: float(np.sqrt(np.mean(z**2))) + 1e-9  # noqa: E731
    y[-len(cym) :] += 0.6 * cym / r(cym) * r(y)
    return y


def flourish_band(
    midi: Path,
    melody_track: int,
    vocal: np.ndarray,
    L: np.ndarray,
    R: np.ndarray,
    sf: Path | None,
    work: Path,
    amount: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The band made more dazzling. Wherever the voice rests (the intro, interludes, the solo, the outro): the
    hook the toy tracks played there, back on an overdriven lead guitar with strings an octave under it and a
    dotted-eighth ping-pong echo, and a harp arpeggio in sixteenths over the chords (kept well under the band), panned from side to side and
    swelling through the stretch (nothing is added under the voice: a harp there, even 9 dB under the band, cost
    the words' clarity 0.03). Into each louder section the MIDI's drums play: a noise riser and a
    reversed cymbal over two bars. In the intro the band's top opens from 1 kHz up to the drums' entry."""
    import mido

    mf = mido.MidiFile(str(midi))
    tempo_us = next((m.tempo for t in mf.tracks for m in t if m.type == "set_tempo"), 500000)
    beat = tempo_us / 1e6
    total = len(L)
    n_beats = int(total / SR / beat) + 1
    drums, _, _ = midi_parts(midi, melody_track, n_beats)
    rest = instrumental(vocal, beat, total)
    ch = chords(midi_notes(midi, {melody_track})[0], n_beats)
    rms = lambda x: float(np.sqrt(np.mean(x**2))) + 1e-9  # noqa: E731
    L, R = L.copy(), R.copy()
    out = np.zeros((2, total), np.float32)
    span = lambda b0, b1: slice(int(b0 * beat * SR), min(total, int(b1 * beat * SR)))  # noqa: E731
    pad = lambda x: np.stack([np.pad(c, (0, max(0, total - len(c))))[:total] for c in x])  # noqa: E731
    # the intro's top opens up to the drums' entry (none to open when the drums play from the first beats)
    k = 0
    if rest and rest[0][0] == 0:
        k = int(next((b for b in range(rest[0][1]) if drums[b]), rest[0][1] // 2 // 4 * 4) * beat * SR)
    if k > SR:
        lp = butter(2, 1000, "low", fs=SR, output="sos")
        w = np.clip(np.arange(k) / max(1, k * 0.85), 0, 1) ** 1.5
        for x in (L, R):
            x[:k] = w * x[:k] + (1 - w) * sosfilt(lp, x[:k])
    if sf:
        hook = [h for h in intro_hook(midi, n_beats) if any(b0 <= h[0] < b1 for b0, b1 in rest)]
        if hook:
            lead = pad(
                _bm()._sf_render(
                    [
                        (0, 29, [(s0, d, n, 100, 64) for s0, d, n in hook]),
                        (1, 48, [(s0, d, n - 12, 70, 64) for s0, d, n in hook]),
                    ],
                    tempo_us,
                    sf,
                    work,
                    "flourish_lead",
                )
            )
            lead = lead + ping_pong(lead.mean(0), 0.75 * beat)
            for b0, b1 in rest:
                sl = span(b0, b1 + 4)
                if rms(lead[:, span(b0, b1)]) > 1e-4:
                    lead[:, sl] *= (
                        rms(np.stack([L[span(b0, b1)], R[span(b0, b1)]])) * 10 ** (-3 / 20) / rms(lead[:, span(b0, b1)])
                    )
            out += lead
        loose = []
        for j in range(n_beats * 4):
            b, s0 = j // 4, j / 4
            c = ch[b] if b < len(ch) else None
            if c is None:
                continue
            here = next(((b0, b1) for b0, b1 in rest if b0 <= b < b1), None)
            base = 72 if here else 84
            tones = sorted(
                {base + (c[0] + i) % 12 for i in CHORD_SHAPES[c[1]]}
                | {base + 12 + (c[0] + i) % 12 for i in CHORD_SHAPES[c[1]]}
            )
            cyc = tones + tones[-2:0:-1]
            pan = 20 if j % 2 else 107
            if here:
                b0, b1 = here
                v = (
                    50
                    + 45 * (s0 - b0) / max(1, b1 - b0)
                    - (40 * (s0 - (b1 - 2)) / 2 if s0 > b1 - 2 and b1 < n_beats - 1 else 0)
                )
                loose.append((s0, 0.5, cyc[j % len(cyc)], max(20, v), pan))
        if loose:
            harp = pad(_bm()._sf_render([(2, 46, loose)], tempo_us, sf, work, "flourish_harp"))
            harp = harp + 0.6 * ping_pong(harp.mean(0), 0.5 * beat, 0.3, 3)
            for b0, b1 in rest:
                if rms(harp[:, span(b0, b1)]) > 1e-4:
                    harp[:, span(b0, b1 + 4)] *= (
                        rms(np.stack([L[span(b0, b1)], R[span(b0, b1)]]))
                        * 10 ** (-14 / 20)
                        / rms(harp[:, span(b0, b1)])
                    )
            out += harp
    # risers into the louder sections the drums play, and into the intro's drum entry
    rng = np.random.default_rng(3)
    starts = [s0 for s0 in section_starts(L, R, 4 * beat) if drums[min(n_beats - 1, int(round(s0 / beat)))]]
    if rest and rest[0][0] == 0:
        e0 = next((b for b in range(rest[0][1]) if drums[b]), None)
        if e0:
            starts.append(e0 * beat)
    last = -1e9
    for t in sorted(starts):
        if t - last < 16 * beat:
            continue
        last = t
        n = int(8 * beat * SR)
        a = int(t * SR) - n
        if a < 0:
            continue
        y = riser(n, rng)
        ref = rms(np.stack([L[a + n : a + 2 * n], R[a + n : a + 2 * n]]))
        y *= ref * 10 ** (-6 / 20) / rms(y[-n // 4 :])
        out[0, a : a + n] += 1.05 * y
        out[1, a : a + n] += 0.95 * y
    out *= amount
    return L + out[0], R + out[1]
