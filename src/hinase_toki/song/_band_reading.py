"""Reading a MIDI for the band: notes, chords, parts, sections."""

from __future__ import annotations

from typing import Any
from pathlib import Path
import numpy as np
from .._audio import SR
from ._midi import beat_clock


CHORD_SHAPES = {"maj": (0, 4, 7), "min": (0, 3, 7), "pow": (0, 7)}  # pow: major or minor unclear, no third


def midi_notes(midi: Path, skip: set[int]) -> tuple[list[tuple[float, float, int, int]], float]:
    """(start beat, beats, note, velocity) of every track not in `skip`, not a drum track (name or channel 10);
    tempo (BPM)."""
    import mido

    mf = mido.MidiFile(str(midi))
    tempo = next((mido.tempo2bpm(m.tempo) for t in mf.tracks for m in t if m.type == "set_tempo"), 120.0)
    beat, span = beat_clock(mf)
    out: list[Any] = []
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
                out.append((beat(s), span(s, t), m.note, v))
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
    out = []  # type: ignore[var-annotated]  # moved code: the value is set on this path
    for b in range(n_beats):
        if w[b].sum() == 0:
            out.append(None)  # type: ignore[arg-type]  # moved code: the value is set on this path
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
    return out  # type: ignore[return-value]  # moved code: the value is set on this path


def midi_parts(midi: Path, melody_track: int, n_beats: int) -> tuple[np.ndarray, list, list]:
    """Per beat: whether the MIDI's own drums play in that bar (4 beats); per beat the bass's lowest pitch class
    (None where it rests): a track named bass or on a bass program, or where there is none, the tracks that sit
    low (their median note under C3, e.g. a muted guitar playing the bass line); the melody's (start, beats, note)."""
    import mido

    mf = mido.MidiFile(str(midi))
    beat, _ = beat_clock(mf)
    drums, bass, melody = np.zeros(n_beats, bool), [None] * n_beats, []
    named, low_ones = [], []
    for i, tr in enumerate(mf.tracks):
        prog = next((m.program for m in tr if m.type == "program_change"), -1)
        is_drum = "drum" in (tr.name or "").lower() or any(m.type == "note_on" and m.channel == 9 for m in tr)
        t, on, pitches = 0, {}, []
        low: dict[Any, Any] = {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note] = t
                pitches.append(m.note)
                if is_drum and int(beat(t)) < n_beats:
                    b = int(beat(t)) // 4 * 4
                    drums[b : b + 4] = True
            elif m.type in ("note_off", "note_on") and m.note in on:
                s0 = beat(on.pop(m.note))
                d = beat(t) - s0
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
