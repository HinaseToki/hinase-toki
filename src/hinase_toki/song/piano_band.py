"""A backing from a piano arrangement (MIDI) and the song's UTAU score (.ust): nothing guessed from audio.

    toki song piano-band piano  arrangement.mid song.ust piano.mid --tempo 137 --shift 12 --offset 139:5
    toki song piano-band band   piano.mid song.ust band.mid [--wav band.wav]

piano: the arrangement moved onto the UST's beats piece by piece (--offset FROM:BEATS, from that arrangement
beat on), an octave or any shift, a light human touch (velocity by register and beat, ~6 ms timing, the notes
the voice sings 12 under the rest) and the sustain pedal changed every half bar.

band: follows the piano's own accompaniment - its notes that are not the sung tune (chords guessed from a part
that doubles the melody come out wrong):
- strings: the 3 strongest accompaniment pitch classes of each half bar, G3-F#4, held while they stay and
  started 80 ms early (a slow patch takes ~200 ms to reach full level);
- bass: the lowest accompaniment tone on each half bar, eighths where the piano is dense, else held;
- glockenspiel: the top accompaniment notes (D5 and up) an octave up, dense bars only;
- drums: a backbeat only where the piano is dense (4 bars or more), a crash and a snare lead-in at each start;
- nothing a semitone from a sung note; with --wav, a noise riser (and a reversed --crash sample) into each run.
"""

from __future__ import annotations

from typing import Any

import argparse
import subprocess
from pathlib import Path

import numpy as np

from . import ust_score as us
from ._midi import beat_clock

TPB = 480
DRUM_CH = 9


def midi_tracks(path: Path) -> tuple[list[tuple[int | None, list[tuple[float, float, int, int]]]], int]:
    """Per track: (channel, [(start beat, beats, note, velocity)]); ticks per beat."""
    import mido

    mf = mido.MidiFile(str(path))
    beat, span = beat_clock(mf)
    out = []
    for tr in mf.tracks:
        t, on, ns, ch = 0, {}, [], None
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity:
                on[(m.channel, m.note)] = (t, m.velocity)
                ch = m.channel
            elif m.type in ("note_off", "note_on") and (m.channel, m.note) in on:
                s, v = on.pop((m.channel, m.note))
                ns.append((beat(s), span(s, t), m.note, v))
        out.append((ch, sorted(ns)))
    return out, mf.ticks_per_beat


def melody(ust: Path) -> list[tuple[float, float, int]]:
    """(start beat, beats, MIDI) of the UST's sung notes."""
    return [(t, n, m) for t, ly, n, m in us.read_ust(ust) if ly.strip() not in us.RESTS]


def melody_keys(mel) -> set[tuple[int, int]]:
    return {(round(s * 4), n) for s, d, n in mel}


def accompaniment(notes, mel) -> list:
    """The notes that are not the sung tune (same 1/4-beat onset and pitch)."""
    keys = melody_keys(mel)
    return [x for x in notes if (round(x[0] * 4), x[2]) not in keys]


def write_midi(path: Path, tracks: list[dict], tempo: float) -> Path:
    """tracks: {channel, program, events: [(beat, kind, a, b)] kind 1 on (note, vel), 0 off (note), 2 cc (ctl, val),
    pan, volume, reverb}."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=TPB)
    for i, t in enumerate(tracks):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        ch = t["channel"]
        if i == 0:
            tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo)))
        tr.append(mido.Message("program_change", channel=ch, program=t.get("program", 0)))
        for ctl, key in ((10, "pan"), (7, "volume"), (91, "reverb")):
            if key in t:
                tr.append(mido.Message("control_change", channel=ch, control=ctl, value=int(t[key])))
        last = 0
        for b, kind, a, v in sorted(t["events"], key=lambda e: (e[0], e[1] != 0)):
            tk = int(round(b * TPB))
            dt, last = max(0, tk - last), max(last, tk)
            if kind == 1:
                tr.append(mido.Message("note_on", channel=ch, note=int(a), velocity=int(np.clip(v, 1, 127)), time=dt))
            elif kind == 0:
                tr.append(mido.Message("note_off", channel=ch, note=int(a), velocity=0, time=dt))
            else:
                tr.append(mido.Message("control_change", channel=ch, control=int(a), value=int(v), time=dt))
    mid.save(str(path))
    return path


def notes_to_events(notes) -> list:
    return [e for s, d, n, v in notes for e in ((s, 1, n, v), (s + d, 0, n, 0))]


# ---------------------------------------------------------------- piano
def place_piano(
    notes,
    mel,
    offsets: list[tuple[float, float]],
    shift: int = 0,
    tempo: float = 120.0,
    seed: int = 5,
    jitter_ms: float = 6.0,
    under: int = 12,
) -> list[tuple[float, int, int, int]]:
    """Events of the arrangement on the UST's grid. offsets: (from arrangement beat, beats added) - the last one
    whose start is at or before a note's applies."""
    offsets = sorted(offsets or [(0.0, 0.0)])
    keys = melody_keys(mel)
    rng = np.random.default_rng(seed)
    ev = []
    for s, d, n, _ in notes:
        s = s + max((o for f, o in offsets if s >= f - 1e-9), default=0.0)
        n += shift
        pos = s % 1
        v = 58 + (n - 60) * 0.6 + (8 if pos < 0.01 else 3 if abs(pos - 0.5) < 0.01 else 0) + rng.normal(0, 4)
        if (round(s * 4), n) in keys:
            v -= under
        a = max(0.0, s + rng.normal(0, jitter_ms / 1000) * tempo / 60)
        ev += [(a, 1, n, int(np.clip(v, 28, 92))), (a + max(0.05, d * 0.97), 0, n, 0)]
    return ev + pedal(max((e[0] for e in ev), default=0.0))


def pedal(end: float, every: float = 2.0) -> list:
    """Sustain up just before each half bar, down just after."""
    return [e for b in np.arange(0, end, every) for e in ((max(0.0, b - 0.03), 2, 64, 0), (b + 0.06, 2, 64, 100))]


# ---------------------------------------------------------------- band
def dense_runs(notes, end: float, per_bar: int = 16, min_bars: int = 4) -> list[tuple[int, int]]:
    """(first bar, end bar) of the stretches where the piano plays more than per_bar notes a bar."""
    nbar = int(np.ceil(end / 4))
    dens = np.array([sum(1 for s, *_ in notes if b * 4 <= s < b * 4 + 4) for b in range(nbar)])
    loud = np.convolve(dens > per_bar, np.ones(3) / 3, "same") > 0.5
    runs, b = [], 0
    while b < nbar:
        if loud[b]:
            e = b
            while e < nbar and loud[e]:
                e += 1
            if e - b >= min_bars:
                runs.append((b, e))
            b = e
        else:
            b += 1
    return runs


def follow(piano, mel, tempo: float, early_s: float = 0.08, seed: int = 21) -> tuple[dict[str, list], list]:
    """The band's notes per part, [(beat, beats, note, vel)], and the dense runs."""
    rng = np.random.default_rng(seed)
    acc = accompaniment(piano, mel)
    end = max((s + d for s, d, *_ in piano), default=0.0)
    runs = dense_runs(piano, end)
    loud = lambda bar: any(a <= bar < e for a, e in runs)  # noqa: E731

    def clash(n, a, b):
        return any((n - m) % 12 in (1, 11) for s, d, m in mel if s < b and s + d > a)

    def pcs(a, b, k=3):
        w = np.zeros(12)
        for s0, d, n, v in acc:
            o = min(b, s0 + d) - max(a, s0)
            if o > 0:
                w[n % 12] += o * v
        return [int(i) for i in np.argsort(-w)[:k] if w[i] > 0.15 * max(1e-9, w.max())]  # type: ignore[call-overload]  # moved code: the value is set on this path

    ev: dict[str, list[Any]] = {k: [] for k in ("strings", "bass", "glock", "drums")}
    add = lambda k, s, d, n, v: ev[k].append((s, d, int(n), int(np.clip(v, 1, 127))))  # noqa: E731
    early = early_s * tempo / 60
    held: dict[Any, Any] = {}
    for h in list(np.arange(0, end, 2.0)) + [None]:
        want = set()
        if h is not None:
            for pc in pcs(h, h + 2):
                m = 55 + (pc - 7) % 12
                if not clash(m, h, h + 2):
                    want.add(m)
        for m in list(held):
            if m not in want:
                a = held.pop(m)
                stop = h if h is not None else end
                add(
                    "strings",
                    max(0.0, a - early),
                    stop - max(0.0, a - early) - 0.05,
                    m,
                    50 if loud(int(a // 4)) else 42,
                )
        for m in want:
            held.setdefault(m, h)
    for h in np.arange(0, end, 2.0):
        snd = [n for s, d, n, v in acc if s < h + 0.26 and s + d > h + 0.01]
        if not snd:
            continue
        bn = 28 + (min(snd) - 4) % 12
        if loud(int(h // 4)):
            for k in range(4):
                if not clash(bn, h + k * 0.5, h + k * 0.5 + 0.5):
                    add("bass", h + k * 0.5, 0.45, bn, 80 if k == 0 else 70)
        elif not clash(bn, h, h + 2):
            add("bass", h, 1.9, bn, 66)
    for s, d, n, v in acc:
        if loud(int(s // 4)) and n >= 74 and not clash(n + 12, s, s + 0.3):
            add("glock", s, 0.3, n + 12, 42 + rng.integers(0, 8))
    K, S, H, CR = 36, 38, 42, 49
    for a, e in runs:
        for bar in range(a, e):
            b0 = bar * 4
            for x in (0, 2):
                add("drums", b0 + x, 0.2, K, 88)
            for x in (1, 3):
                add("drums", b0 + x, 0.2, S, 84)
            for k in range(8):
                add("drums", b0 + k * 0.5, 0.1, H, (60 if k % 2 == 0 else 44) + rng.integers(0, 6))
        add("drums", a * 4, 1, CR, 100)
        for k in range(4):
            if a * 4 - 1 + k * 0.25 >= 0:
                add("drums", a * 4 - 1 + k * 0.25, 0.1, S, 60 + k * 8)
    return ev, runs


PARTS = {
    "strings": dict(channel=2, program=48, pan=44, volume=84, reverb=60),
    "bass": dict(channel=1, program=33, pan=64, volume=96, reverb=20),
    "glock": dict(channel=4, program=9, pan=90, volume=60, reverb=60),
    "drums": dict(channel=DRUM_CH, program=0, pan=64, volume=80, reverb=60),
}


def band_tracks(piano, ev: dict[str, list]) -> list[dict]:
    end = max((s + d for s, d, *_ in piano), default=0.0)
    out = [dict(channel=0, program=0, reverb=40, events=notes_to_events(piano) + pedal(end))]
    return out + [dict(PARTS[k], events=notes_to_events(v)) for k, v in ev.items() if v]


def risers(
    L: np.ndarray, R: np.ndarray, runs, beat: float, sr: int, crash: np.ndarray | None = None, seed: int = 21
) -> None:
    """A rising noise (and a reversed cymbal) over the 2 bars into each dense run, in place."""
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(seed)
    peak = max(np.abs(L).max(), np.abs(R).max(), 1e-6)
    for a, _ in runs:
        at, n = int(a * 4 * beat * sr), int(8 * beat * sr)
        if at - n < 0 or at > len(L):
            continue
        rise = sosfilt(butter(2, 2500, "high", fs=sr, output="sos"), rng.normal(0, 1, n)) * np.linspace(0, 1, n) ** 2.2
        rise *= peak * 0.1 / (np.abs(rise).max() + 1e-9)
        for X in (L, R):
            X[at - n : at] += rise
        if crash is not None:
            rv = crash[: int(2.4 * sr)][::-1]
            rv = rv * peak * 10 ** (-13 / 20) / (np.abs(rv).max() + 1e-9)
            for X in (L, R):
                X[at - len(rv) : at] += rv


def render(mid: Path, wav: Path, runs, tempo: float, crash: Path | None = None, sr: int = 44100) -> Path:
    from . import band as cb

    sf, fs = cb.soundfont(), cb.fluidsynth()
    if sf is None or fs is None:
        raise SystemExit("needs fluidsynth and a General MIDI soundfont")
    raw = wav.with_suffix(".raw.wav")
    subprocess.run(
        [fs, "-ni", "-q", "-g", "0.5", "-r", str(sr), "-F", str(raw), str(sf), str(mid)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    L, R = (x.astype(float) for x in cb.stereo(raw))
    raw.unlink()
    c = None
    if crash is not None:
        cl, cr = cb.stereo(crash)
        c = (cl + cr) / 2
    risers(L, R, runs, 60 / tempo, sr, c)
    st = np.stack([L, R], 1)
    st /= max(1.0, np.abs(st).max() / 0.98)
    import wave

    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(st, -1, 1) * 32767).astype("<i2").tobytes())
    return wav


def _offsets(items: list[str]) -> list[tuple[float, float]]:
    out = []
    for x in items:
        f, _, o = x.rpartition(":")
        out.append((float(f) if f else 0.0, float(o)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("piano", help="an arrangement moved onto the UST's grid, humanised, with pedal")
    p.add_argument("arrangement", type=Path)
    p.add_argument("ust", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tempo", type=float, required=True)
    p.add_argument("--track", type=int, default=0, help="the arrangement's piano track")
    p.add_argument("--shift", type=int, default=0, help="semitones (12: an octave up)")
    p.add_argument(
        "--offset", action="append", default=[], help="[FROM:]BEATS - beats added from that arrangement beat on"
    )
    b = sub.add_parser("band", help="strings, bass, glockenspiel and drums that follow the piano")
    b.add_argument("piano", type=Path)
    b.add_argument("ust", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--tempo", type=float, help="default: the piano MIDI's")
    b.add_argument("--track", type=int, default=0)
    b.add_argument("--wav", type=Path, help="also render it (fluidsynth) with risers into the dense runs")
    b.add_argument("--crash", type=Path, help="a cymbal sample to reverse into each run")
    a = ap.parse_args(argv)
    mel = melody(a.ust)
    tracks, _ = midi_tracks(a.arrangement if a.cmd == "piano" else a.piano)
    notes = tracks[a.track][1]
    if a.cmd == "piano":
        ev = place_piano(notes, mel, _offsets(a.offset), a.shift, a.tempo)
        write_midi(a.out, [dict(channel=0, program=0, reverb=40, events=ev)], a.tempo)
        print(
            f"wrote {a.out}: {len(notes)} notes, {sum((round(s * 4), n) in melody_keys(mel) for s, d, n, v in notes)}"
            " double the voice"
        )
        return
    import mido

    tempo = a.tempo or next(
        (mido.tempo2bpm(m.tempo) for t in mido.MidiFile(str(a.piano)).tracks for m in t if m.type == "set_tempo"), 120.0
    )
    ev, runs = follow(notes, mel, tempo)  # type: ignore[assignment]  # moved code: the value is set on this path
    write_midi(a.out, band_tracks(notes, ev), tempo)  # type: ignore[arg-type]  # moved code: the value is set on this path
    print(f"wrote {a.out}: dense bars {runs}, notes { ({k: len(v) for k, v in ev.items()}) }")  # type: ignore[attr-defined]  # moved code: the value is set on this path
    if a.wav:
        render(a.out, a.wav, runs, tempo, a.crash)
        print(f"wrote {a.wav}")


if __name__ == "__main__":
    main()
