"""The cover's band as a band: the MIDI's own instruments without the toy-like tracks, played by a sampled
soundfont and the synth together, with a live band's weight on top, kept out of the voice's way.

- band: the MIDI without its chiptune / music box / vibraphone tracks (they make a band sound like a toy), played
  by FluidSynth on a General MIDI soundfont (`real` share) and by backing_mix's synth (the rest), matched in level
- layers (`layers` level): two distorted power-chord guitars panned apart (muted eighths where the song is quiet,
  held chords where it is loud), a soft string bed, a sub bass on the root, kick and snare under the band's own
  drums, a crash and a tom fill into each louder section, a large hall on guitars and strings. They follow the
  chords read from the MIDI (a triad whose third is unclear is played without it), sit 5 dB under the voice's
  2-4 kHz band and duck while the voice sings. Guitars, drums, crashes and fills play only in bars where the
  MIDI's own drums play; guitars and sub follow the bass where it walks off the root; a strings tone a semitone
  from a sung note is left out; every bar stays 3 dB under the band, and the layers stop where the band stops
- then the usual cover mix (hinase_toki.song.mix) with the song's settings; `level`, `reverb` and `wide` override them

A flourish (`--flourish`, 0: none): wherever the voice rests, the hook the toy tracks played back on an overdriven
lead guitar and strings with a ping-pong echo and a harp arpeggio; a riser with a reversed cymbal into each louder section; the intro's top opening into the drums.


The defaults were tuned by ear (2026-11-27: 40 % sampled, layers 2.5, band level 0.72, hall 0.08, width 3 dB):

    toki song band-mix songs/mysong/song_final.yaml vocal.wav mix.wav
    toki song band-mix song.yaml vocal.wav mix.wav --real 0 --layers 0      # the synth band alone, as before

The soundfont: --soundfont, $HINASE_SOUNDFONT, or the places hinase_toki.song.band looks (e.g. brew install fluid-synth and
a .sf2 such as MuseScore_General in /opt/homebrew/share/soundfonts/).
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, sosfilt

from .._audio import SR, read_wav
from . import backing_mix as bm
from . import band as cb
from . import mix as mx

CHORD_SHAPES = {"maj": (0, 4, 7), "min": (0, 3, 7), "pow": (0, 7)}  # pow: major or minor unclear, no third


def midi_notes(midi: Path, skip: set[int]) -> tuple[list[tuple[float, float, int, int]], float]:
    """(start beat, beats, note, velocity) of every track not in `skip`, not a drum track (name or channel 10);
    tempo (BPM)."""
    import mido

    mf = mido.MidiFile(str(midi))
    tempo = next((mido.tempo2bpm(m.tempo) for t in mf.tracks for m in t if m.type == "set_tempo"), 120.0)
    out = []
    for i, tr in enumerate(mf.tracks):
        if i in skip or "drum" in (tr.name or "").lower():
            continue
        t, on = 0, {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0 and m.channel != 9:
                on[m.note] = (t, m.velocity)
            elif m.type in ("note_off", "note_on") and m.note in on:
                s, v = on.pop(m.note)
                out.append((s / mf.ticks_per_beat, (t - s) / mf.ticks_per_beat, m.note, v))
    return out, tempo


def chords(notes, n_beats: int) -> list[tuple[int, str] | None]:
    """Per beat: (root pitch class, maj/min) of the triad that fits the sounding notes best (bass counts double),
    "pow" when the major and the minor triad on that root fit about as well, or None where nothing sounds."""
    w = np.zeros((n_beats, 12))
    low = np.full(n_beats, 200)
    for s, d, n, v in notes:
        for b in range(int(s), min(n_beats, int(np.ceil(s + d)))):
            over = min(b + 1, s + d) - max(b, s)
            if over > 0:
                w[b, n % 12] += over * v
                low[b] = min(low[b], n)
    out = []
    for b in range(n_beats):
        if w[b].sum() == 0:
            out.append(None)
            continue
        wb = w[b].copy()
        if low[b] < 200:
            wb[low[b] % 12] *= 2
        fit = lambda r, shape: (
            sum(wb[(r + i) % 12] for i in shape)  # noqa: E731
            - 0.5 * sum(wb[(r + i) % 12] for i in range(12) if i not in shape)
        )
        best = max((fit(r, CHORD_SHAPES[q]), r, q) for r in range(12) for q in ("maj", "min"))
        other = fit(best[1], CHORD_SHAPES["min" if best[2] == "maj" else "maj"])
        third = wb[(best[1] + (4 if best[2] == "maj" else 3)) % 12]
        sure = best[0] - other > 0.25 * max(1e-9, wb.sum()) and third > 0.1 * wb.sum()
        out.append((best[1], best[2] if sure else "pow"))
    # hold a chord over a beat that is too thin to name (a single sustained note)
    for b in range(1, n_beats):
        if out[b] is None and out[b - 1] is not None and w[b].sum() > 0:
            out[b] = out[b - 1]
    return out


def midi_parts(midi: Path, melody_track: int, n_beats: int) -> tuple[np.ndarray, list, list]:
    """Per beat: whether the MIDI's own drums play in that bar (4 beats); per beat the bass's lowest pitch class
    (None where it rests): a track named bass or on a bass program, or where there is none, the tracks that sit
    low (their median note under C3, e.g. a muted guitar playing the bass line); the melody's (start, beats, note)."""
    import mido

    mf = mido.MidiFile(str(midi))
    drums, bass, melody = np.zeros(n_beats, bool), [None] * n_beats, []
    named, low_ones = [], []
    for i, tr in enumerate(mf.tracks):
        prog = next((m.program for m in tr if m.type == "program_change"), -1)
        is_drum = "drum" in (tr.name or "").lower() or any(m.type == "note_on" and m.channel == 9 for m in tr)
        t, on, low, pitches = 0, {}, {}, []
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note] = t
                pitches.append(m.note)
                if is_drum and int(t / mf.ticks_per_beat) < n_beats:
                    b = int(t / mf.ticks_per_beat) // 4 * 4
                    drums[b : b + 4] = True
            elif m.type in ("note_off", "note_on") and m.note in on:
                s0 = on.pop(m.note) / mf.ticks_per_beat
                d = t / mf.ticks_per_beat - s0
                if i == melody_track:
                    melody.append((s0, d, m.note))
                elif not is_drum:
                    for b in range(int(s0), min(n_beats, int(np.ceil(s0 + d)))):
                        if min(b + 1, s0 + d) - max(b, s0) >= 0.25:
                            low[b] = min(low.get(b, 200), m.note)
        if is_drum or i == melody_track or not pitches:
            continue
        if "bass" in (tr.name or "").lower() or 32 <= prog <= 39:
            named.append(low)
        elif np.median(pitches) < 48:
            low_ones.append(low)
    for low in named or low_ones:
        for b, n in low.items():
            bass[b] = n % 12 if bass[b] is None else bass[b]
    return drums, bass, melody


def follow_bass(ch: list, bass: list) -> list:
    """Per beat (root, quality, low): the chord, played over the bass's own note where the bass is not on the
    root (a walk or an inversion): the guitars and the sub then follow the bass, the strings keep the chord."""
    return [None if c is None else (c[0], c[1], c[0] if bass[b] is None else bass[b]) for b, c in enumerate(ch)]


def clear_of(tones: list[int], melody: list, b0: float, b1: float) -> list[int]:
    """The chord tones no sung note (half a beat or longer, inside beats b0..b1) sits a semitone from."""
    sung = {n % 12 for s, d, n in melody if d >= 0.5 and s < b1 and s + d > b0}
    keep = [m for m in tones if not any((m - x) % 12 in (1, 11) for x in sung)]
    return keep or tones[:1]


def segments(ch: list) -> list[tuple[int, int, tuple]]:
    """(first beat, beats, chord) of each run of beats on one chord."""
    out, b = [], 0
    while b < len(ch):
        if ch[b] is None:
            b += 1
            continue
        e = b
        while e + 1 < len(ch) and ch[e + 1] == ch[b]:
            e += 1
        out.append((b, e - b + 1, ch[b]))
        b = e + 1
    return out


def energy(L: np.ndarray, R: np.ndarray, beat: float, n_beats: int) -> np.ndarray:
    """0..1 per beat: how loud the band is over the surrounding bar (quiet verse 0, full chorus 1)."""
    n = int(beat * SR)
    m = (L + R)[: n_beats * n]
    m = np.pad(m, (0, n_beats * n - len(m)))
    db = 20 * np.log10(np.sqrt(np.mean(m.reshape(n_beats, n) ** 2, 1)) + 1e-6)
    db = np.convolve(db, np.ones(4) / 4, "same")
    lo, hi = np.percentile(db[db > -60], [20, 85]) if (db > -60).any() else (-60, 0)
    return np.clip((db - lo) / max(1e-6, hi - lo), 0, 1)


def section_starts(L: np.ndarray, R: np.ndarray, bar: float, rise_db: float = 3.0, gap_bars: int = 8) -> list[float]:
    """Bar starts (seconds) where the band gets louder by `rise_db` than over the bars before (a new section)."""
    n = int(bar * SR)
    m = (L[: len(L) // n * n] + R[: len(R) // n * n]).reshape(-1, n)
    db = 20 * np.log10(np.sqrt(np.mean(m**2, 1)) + 1e-6)
    out, last = [], -gap_bars
    for i in range(4, len(db)):
        if db[i] > np.median(db[i - 4 : i]) + rise_db and db[i] > np.percentile(db, 40) and i - last >= gap_bars:
            out.append(i * bar)
            last = i
    return out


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
    """The band's weight (2, total): guitars, strings, sub, kick, snare, crashes and fills (see the module doc).
    The guitars, kick, snare, crashes and fills play only in bars where the MIDI's own drums play (a verse or a
    break without drums stays without them); the guitars and the sub follow the bass where it walks off the
    chord's root; a strings tone a semitone from a sung note is left out; and in every bar the layers stay
    `under` dB below the band they are laid under."""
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
    with_drums = np.convolve(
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
    return (out * under_band(out, L, R, 4 * beat, under) * follow_stops(L, R, total)).astype(np.float32)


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


TOYS = ("8-bit", "music box", "vibraphone", "celesta", "glockenspiel")  # tracks that make a band sound like a toy


def without_toys(midi: Path, out: Path) -> tuple[Path, list[str]]:
    """A copy of the MIDI whose toy-like tracks (chiptune waves, music box, vibraphone) play nothing."""
    import mido

    mf = mido.MidiFile(str(midi))
    dropped = []
    for tr in mf.tracks:
        if any(k in (tr.name or "").lower() for k in TOYS):
            dropped.append(tr.name)
            keep, carry = [], 0
            for m in tr:
                if m.type in ("note_on", "note_off"):
                    carry += m.time
                    continue
                keep.append(m.copy(time=m.time + carry))
                carry = 0
            tr[:] = keep
    out.parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(out))
    return out, dropped


def solo(midi: Path, keep: int, out: Path) -> Path:
    """The MIDI with only track `keep`'s notes (every track's tempo, program and controller messages stay).
    Written only when it changed, so the renders cached by its time stay valid."""
    import io
    import mido

    mf = mido.MidiFile(str(midi))
    for i, tr in enumerate(mf.tracks):
        if i == keep:
            continue
        new, t = mido.MidiTrack(), 0
        for m in tr:
            t += m.time
            if m.type in ("note_on", "note_off"):
                continue
            new.append(m.copy(time=t))
            t = 0
        mf.tracks[i] = new
    buf = io.BytesIO()
    mf.save(file=buf)
    if not out.exists() or out.read_bytes() != buf.getvalue():
        out.write_bytes(buf.getvalue())
    return out


def matched_synth(midi: Path, melody_track: int, sf: Path, work: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """The synth band with each instrument track at the soundfont's level for it: the synth follows velocity
    less than a sampled instrument does, so a softly played part (a verse's piano at velocity 56) came out
    18 dB over the soundfont's and covered the voice. Returns L, R and each track's gain (linear)."""
    import mido

    mf = mido.MidiFile(str(midi))
    rms = lambda x: float(np.sqrt(np.mean(x**2))) + 1e-9  # noqa: E731
    L = R = None
    gains = {}
    for i, tr in enumerate(mf.tracks):
        if i == melody_track or not any(m.type == "note_on" and m.velocity for m in tr):
            continue
        part = solo(midi, i, work / f"solo_{i}.mid")
        sl, sr = mx.band(part, melody_track, work / f"solo_{i}_synth.npy")
        fl, fr = cb.render_soundfont(part, melody_track, sf, work)
        g = min(4.0, max(0.05, (rms(fl) + rms(fr)) / (rms(sl) + rms(sr))))
        gains[tr.name or str(i)] = g
        if L is None:
            L, R = g * sl, g * sr
        else:
            n = max(len(L), len(sl))
            L, R = (
                np.pad(L, (0, n - len(L))) + g * np.pad(sl, (0, n - len(sl))),
                np.pad(R, (0, n - len(R))) + g * np.pad(sr, (0, n - len(sr))),
            )
    return L.astype(np.float32), R.astype(np.float32), gains


def band(
    midi: Path, melody_track: int, work: Path, real: float = 0.4, soundfont: Path | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """(L, R, what was used): the toy-free MIDI by the soundfont (`real` share) and by the synth (the rest)."""
    clean, dropped = without_toys(midi, work / "band_no_toys.mid")
    sL, sR = mx.band(clean, melody_track, work / "band_no_toys.npy")
    sf = soundfont or cb.soundfont(None)
    info = {"left_out": dropped, "real": 0.0}
    if real <= 0 or not sf or not cb.fluidsynth():
        if real > 0:
            info["note"] = "no FluidSynth or soundfont: the synth band alone"
        return sL, sR, info
    L, R = cb.render_soundfont(clean, melody_track, Path(sf), work)
    sL, sR, gains = matched_synth(clean, melody_track, Path(sf), work)
    info["synth_gain_db"] = {k: round(20 * np.log10(g), 1) for k, g in gains.items()}
    n = max(len(L), len(sL))
    L, R, sL, sR = (np.pad(x, (0, n - len(x))) for x in (L, R, sL, sR))
    rms = lambda x: float(np.sqrt(np.mean(x**2))) + 1e-9  # noqa: E731
    k = (rms(L) + rms(R)) / (rms(sL) + rms(sR))
    info.update(real=real, soundfont=Path(sf).name)
    return real * L + (1 - real) * k * sL, real * R + (1 - real) * k * sR, info


# ---------------------------------------------------------------- the intro
def intro_hook(midi: Path, end: float) -> list[tuple[float, float, int]]:
    """(start beat, beats, note) of the hook the toy tracks played before beat `end` (the highest copy of each
    onset): left out with them, it comes back on a band's instruments."""
    import mido

    mf = mido.MidiFile(str(midi))
    hook: dict[float, tuple[float, int]] = {}
    for tr in mf.tracks:
        if not any(k in (tr.name or "").lower() for k in TOYS):
            continue
        t, on = 0, {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note] = t
            elif m.type in ("note_off", "note_on") and m.note in on:
                s0 = on.pop(m.note) / mf.ticks_per_beat
                if s0 < end - 1e-6 and (round(s0, 3) not in hook or m.note > hook[round(s0, 3)][1]):
                    hook[round(s0, 3)] = (min(t / mf.ticks_per_beat, end) - s0, m.note)
    return sorted((s0, d, n) for s0, (d, n) in hook.items())


def _sf_render(tracks: list[list], tempo_us: int, sf: Path, work: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """tracks: [(channel, program, [(start beat, beats, note, velocity, pan or None)])] by the soundfont."""
    import mido

    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=tempo_us, time=0)]))
    for ch, prog, notes in tracks:
        ev = [(0, mido.Message("program_change", channel=ch, program=prog))]
        for s0, d, n, v, pan in notes:
            a, b = int(round(s0 * 480)), int(round((s0 + d) * 480))
            if pan is not None:
                ev.append((a, mido.Message("control_change", channel=ch, control=10, value=int(pan))))
            ev += [
                (a, mido.Message("note_on", channel=ch, note=int(n), velocity=int(v))),
                (b, mido.Message("note_off", channel=ch, note=int(n))),
            ]
        tr, last = mido.MidiTrack(), 0
        for tick, m in sorted(ev, key=lambda e: (e[0], e[1].type == "note_on")):
            tr.append(m.copy(time=tick - last))
            last = tick
        mf.tracks.append(tr)
    path = work / f"{name}.mid"
    import io

    buf = io.BytesIO()
    mf.save(file=buf)
    if not path.exists() or path.read_bytes() != buf.getvalue():
        path.write_bytes(buf.getvalue())
    return cb.render_soundfont(path, -1, sf, work)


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
                _sf_render(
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
            harp = pad(_sf_render([(2, 46, loose)], tempo_us, sf, work, "flourish_harp"))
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


def by_track(midi: Path, out: Path) -> Path:
    """The MIDI with its tracks numbered as ai.core.midi numbers them (song.yaml's melody_track): a file with every
    instrument on one track is split by channel there, and this module reads tracks with mido as they are. Written
    only when such a split happens (the file itself otherwise), and only when it changed."""
    import io
    import mido

    from ._midi import MidiFile

    raw, mf = mido.MidiFile(str(midi)), MidiFile(midi)
    if len(mf.tracks) == len(raw.tracks):
        return midi
    new = mido.MidiFile(type=1, ticks_per_beat=mf.tpb)
    for i, (name, ev) in enumerate(mf.tracks):
        tr, last = mido.MidiTrack(), 0
        if name:
            tr.append(mido.MetaMessage("track_name", name=name, time=0))
        msgs = list(ev) + ([(t, mido.MetaMessage("set_tempo", tempo=us)) for t, us in mf.tempos] if i == 0 else [])
        for tick, m in sorted(msgs, key=lambda e: e[0]):
            tr.append(m.copy(time=tick - last))
            last = tick
        new.tracks.append(tr)
    buf = io.BytesIO()
    new.save(file=buf)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_bytes() != buf.getvalue():
        out.write_bytes(buf.getvalue())
    return out


def render(
    spec_path: Path,
    vocal_path: Path,
    out: Path,
    real: float = 0.4,
    layers: float = 2.5,
    level: float | None = 0.72,
    reverb: float | None = 0.08,
    wide: float | None = 3.0,
    soundfont: Path | None = None,
    flourish: float = 1.0,
) -> dict:
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    d = spec_path.parent
    midi, track = by_track(d / spec["midi"], d / "cover" / "band_tracks.mid"), int(spec["melody_track"])
    s = {
        **{
            "level": 0.9,
            "reverb": 0.10,
            "dip": 3.0,
            "wide": 2.5,
            "duck": 2.0,
            "band_tone": False,
            "quiet": [],
            "loudness": -15.0,
            "ceiling": -1.0,
            "presence": 0.0,
        },
        **(spec.get("mix") or {}),
    }
    for k, v in (("level", level), ("reverb", reverb), ("wide", wide)):
        if v is not None:
            s[k] = v
    L, R, info = band(midi, track, d / "cover", real, soundfont)
    vocal, sr = read_wav(vocal_path)
    assert sr == SR
    total = max(len(L), len(vocal))
    L, R = np.pad(L, (0, total - len(L))), np.pad(R, (0, total - len(R)))
    if flourish:
        L, R = flourish_band(midi, track, vocal, L, R, soundfont or cb.soundfont(None), d / "cover", flourish)
    if layers:
        extra = band_layers(midi, track, total, L, R, layers)
        duck = bm.ducking(np.pad(vocal, (0, total - len(vocal))).astype(np.float32), 3.0)[:total]
        duck = np.pad(duck, (0, total - len(duck)), constant_values=1.0)
        L, R = L + extra[0] * duck, R + extra[1] * duck
    fir = np.load(d / s["band_eq"]) if s.get("band_eq") else None
    st = mx.mix(vocal, L, R, s, fir)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(st, -1, 1) * 32767).astype("<i2").tobytes())
    return {**info, "seconds": round(len(st) / SR, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path, help="song.yaml (midi, melody_track, mix)")
    ap.add_argument("vocal", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--real", type=float, default=0.4, help="share of the soundfont band (0: the synth alone)")
    ap.add_argument("--layers", type=float, default=2.5, help="level of the band layers (0: none)")
    ap.add_argument("--level", type=float, default=0.72, help="band against the voice (song.yaml mix.level)")
    ap.add_argument("--reverb", type=float, default=0.08, help="hall on voice and band (song.yaml mix.reverb)")
    ap.add_argument("--wide", type=float, default=3.0, help="band width in dB (song.yaml mix.wide)")
    ap.add_argument("--soundfont", type=Path, help="the .sf2 (default: $HINASE_SOUNDFONT or a known place)")
    ap.add_argument(
        "--flourish", type=float, default=1.0, help="level of the intro's lead hook, harp and riser (0: none)"
    )
    a = ap.parse_args()
    info = render(a.spec, a.vocal, a.out, a.real, a.layers, a.level, a.reverb, a.wide, a.soundfont, a.flourish)
    print(f"wrote {a.out}: {info}")


if __name__ == "__main__":
    main()
