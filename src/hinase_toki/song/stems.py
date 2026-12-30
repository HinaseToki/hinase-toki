"""The MIDI band by instrument (song.yaml `band: {source: stems}`): drums, bass, a guitar on the left and one on
the right, keys, and the rest, each rendered on its own by the soundfont and kept in cover/stems/.

- tracks are sorted by what they play: channel 10 or a name with "drum" is the drums; General MIDI programs 33-40
  the bass, 25-32 a guitar, 1-24 keys (pianos, chromatic percussion, organs); everything else `other`
- the guitar that carries the song (a lone guitar track, or the busiest when it plays at least twice as much as
  the next) is played twice, by two players who are not quite together (each note up to 8 ms early or late and a
  little harder or softer), one on each side; the other guitar tracks go to the sides in turn
- an overdriven or distortion guitar is rendered clean and driven here, through an amp and a cabinet of our own
  (a soundfont's sampled distortion is one recording, the same for both players)
- the bass sits in the middle and gives way a little each time the kick hits
- a band without a guitar or without a bass gets the players of hinase_toki/song/_band_layers.py in their place
- the drummer is not a grid either (5 ms, a little velocity); `band.drum_soundfont` gives the drums a kit of their own

The stems are mixed by the profile mix (hinase_toki/song/mix_profile.py), which treats the drums and the bass on
their own; summed, they are a band like any other.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from .._audio import SR
from . import band as bd
from . import mix as mx
from ._midi import MidiFile

STEMS = ("drums", "bass", "guitar_l", "guitar_r", "keys", "other")
SIDE = 0.8  # how far to the side a guitar sits
DRIVEN = (29, 30)  # General MIDI overdriven guitar, distortion guitar (counted from 0)
CLEAN = 27  # electric guitar (clean): what a driven guitar is rendered as, before the amp
KICKS = (35, 36)
Play = Callable[..., tuple[np.ndarray, np.ndarray]]
Events = list[tuple[int, Any]]


def _program(ev: Events) -> int:
    return next((m.program for _, m in ev if m.type == "program_change"), 0)


def _notes(ev: Events) -> bool:
    return any(m.type == "note_on" and m.velocity for _, m in ev)


def classify(midi: Path, melody_track: int | None) -> dict[int, str]:
    """track index (as hinase_toki.song._midi reads the MIDI) -> drums | bass | guitar | keys | other; the melody
    and tracks without notes are left out."""
    out = {}
    for i, (name, ev) in enumerate(MidiFile(midi).tracks):
        if i == melody_track or not _notes(ev):
            continue
        on_ten = any(m.type == "note_on" and m.channel == 9 for _, m in ev)
        p = _program(ev)
        if on_ten or "drum" in (name or "").lower():
            out[i] = "drums"
        elif 32 <= p <= 39:
            out[i] = "bass"
        elif 24 <= p <= 31:
            out[i] = "guitar"
        elif p <= 23:
            out[i] = "keys"
        else:
            out[i] = "other"
    return out


def driven(midi: Path, track: int) -> bool:
    """Whether the track is an overdriven or distortion guitar (General MIDI 30, 31)."""
    return _program(MidiFile(midi).tracks[track][1]) in DRIVEN


def _clean(ev: Events) -> Events:
    return [(t, m.copy(program=CLEAN) if m.type == "program_change" else m) for t, m in ev]


def clean_guitar(midi: Path, track: int, out: Path) -> Path:
    """A MIDI of that one guitar track on a clean electric guitar: the amp does the driving."""
    mf = MidiFile(midi)
    name, ev = mf.tracks[track]
    return _write(mf, [(name, _clean(ev))], out)


def cab(x: np.ndarray) -> np.ndarray:
    """A guitar cabinet's tone, made here (no one's recording of a speaker): nothing under 90 Hz, a little less
    at 400 Hz, a little more at 2.5 kHz, and steeply nothing above 5 kHz."""
    y = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), np.asarray(x, float))
    y = mx.eq(y, [("peak", 400, -2.0, 1.0), ("peak", 2500, 3.0, 1.2)])
    return sosfilt(butter(8, 5000, "low", fs=SR, output="sos"), y)


def amp(x: np.ndarray, drive_db: float = 18.0) -> np.ndarray:
    """A clean guitar through a driven amp and cab(): the mids pushed into a curve that bends the two halves of
    the wave differently (even and odd harmonics), at the level it came in."""
    x = np.asarray(x, float)
    top = float(np.abs(x).max()) if len(x) else 0.0
    if top < 1e-9:
        return x
    pre = mx.eq(sosfilt(butter(1, 120, "high", fs=SR, output="sos"), x / top), [("peak", 800, 4.0, 0.8)])
    bias = 0.15
    y = cab(np.tanh(10 ** (drive_db / 20) * pre + bias) - np.tanh(bias))
    return y * float(np.sqrt(np.mean(x**2)) / (np.sqrt(np.mean(y**2)) + 1e-12))


def kick_times(midi: Path) -> list[float]:
    """When the MIDI's drums play a kick (seconds)."""
    mf = MidiFile(midi)
    out = set()
    for name, ev in mf.tracks:
        for tick, m in ev:
            drums = m.type == "note_on" and m.velocity and (m.channel == 9 or "drum" in (name or "").lower())
            if drums and m.note in KICKS:
                out.add(round(mf.seconds(tick), 4))
    return sorted(out)


def duck_bass(bass: np.ndarray, kicks: list[float], db: float = 1.5, hold: float = 0.08) -> np.ndarray:
    """The bass `db` lower from each kick for `hold` seconds (5 ms down, 60 ms back): the kick is heard, the
    bottom does not double."""
    bass = np.asarray(bass, float)
    g = np.zeros(len(bass))
    down, held, back = int(0.005 * SR), int(hold * SR), int(0.06 * SR)
    shape = np.concatenate([np.linspace(0, 1, down), np.ones(held), np.linspace(1, 0, back)])
    for t in kicks:
        a = int(t * SR) - down
        lo, hi = max(a, 0), min(a + len(shape), len(g))
        if lo < hi:
            g[lo:hi] = np.maximum(g[lo:hi], shape[lo - a : hi - a])
    return bass * 10 ** (-db * g / 20)


def _humanized(ev: Events, tpb: int, tempo_us: int, seed: int, timing_ms: float, velocity: int) -> Events:
    """The events with each note moved by up to `timing_ms` either way (its end with it) and struck up to
    `velocity` harder or softer. A note never ends after the next note of its pitch starts (moved apart, the end
    of one would release the next: a repeated note is the usual case), and never before it has sounded."""
    rng = np.random.default_rng(seed)
    reach = timing_ms / 1000 * 1e6 / tempo_us * tpb  # ticks
    out: list[list] = []  # [tick, message], in the order they came
    open_: dict[tuple[int, int], list[int]] = {}  # (channel, note) -> places in `out` of starts not yet ended
    notes: dict[tuple[int, int], list[list[int]]] = {}  # (channel, note) -> [place of the start, place of the end]
    for tick, m in ev:
        if m.type == "note_on" and m.velocity:
            dt = max(int(round(rng.uniform(-reach, reach))), -tick)
            dv = int(rng.integers(-velocity, velocity + 1))
            key = (m.channel, m.note)
            open_.setdefault(key, []).append(len(out))
            notes.setdefault(key, []).append([len(out), -1, dt])
            out.append([tick + dt, m.copy(velocity=int(np.clip(m.velocity + dv, 1, 127)))])
        elif m.type in ("note_off", "note_on"):
            key = (m.channel, m.note)
            if open_.get(key):
                start = open_[key].pop(0)
                note = next(n for n in notes[key] if n[0] == start)
                note[1] = len(out)
                out.append([tick + note[2], m])
            else:
                out.append([tick, m])
        else:
            out.append([tick, m])
    for same in notes.values():
        for this, after in zip(same, same[1:]):
            if this[1] >= 0:  # its end: not past the next start, not before its own start
                out[this[1]][0] = max(out[this[0]][0] + 1, min(out[this[1]][0], out[after[0]][0]))
    return [(tick, m) for tick, m in out]


def _with_length(ev: Events) -> Events:
    """The events with a note that ends at the tick it starts on ended one tick later: its end is written before the
    starts at its tick (see _write), and a note ended before it started sounds on to the end of the file."""
    out, open_ = [], {}  # type: ignore[var-annotated]
    for tick, m in ev:
        if m.type == "note_on" and m.velocity:
            open_.setdefault((m.channel, m.note), []).append(tick)
        elif m.type in ("note_off", "note_on") and open_.get((m.channel, m.note)):
            tick = max(tick, open_[m.channel, m.note].pop(0) + 1)
        out.append((tick, m))
    return out


def _write(mf: MidiFile, tracks: list[tuple[str, Events]], out: Path) -> Path:
    """A type-1 MIDI of the tempo map and these tracks; written only when it changed (a render kept by its
    file's time stays valid)."""
    import io

    import mido

    new = mido.MidiFile(type=1, ticks_per_beat=mf.tpb)
    tempo, last = mido.MidiTrack(), 0
    for tick, us in mf.tempos:
        tempo.append(mido.MetaMessage("set_tempo", tempo=us, time=tick - last))
        last = tick
    new.tracks.append(tempo)
    for name, ev in tracks:
        tr, last = mido.MidiTrack([mido.MetaMessage("track_name", name=name or "", time=0)]), 0
        ev = _with_length(ev)
        # a note's end before the next note's start at the same tick, so a repeated note is not cut
        order = sorted(ev, key=lambda e: (e[0], not (e[1].type == "note_off" or not getattr(e[1], "velocity", 1))))
        for tick, m in order:
            tr.append(m.copy(time=tick - last))
            last = tick
        new.tracks.append(tr)
    buf = io.BytesIO()
    new.save(file=buf)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_bytes() != buf.getvalue():
        out.write_bytes(buf.getvalue())
    return out


def humanize(midi: Path, track: int, out: Path, seed: int, timing_ms: float = 8.0, velocity: int = 8) -> Path:
    """A MIDI of that one track, played by a person: each note up to `timing_ms` early or late and up to
    `velocity` harder or softer, the same way for the same seed."""
    mf = MidiFile(midi)
    name, ev = mf.tracks[track]
    return _write(mf, [(name, _humanized(ev, mf.tpb, mf.tempos[0][1], seed, timing_ms, velocity))], out)


def _soundfont_play(s, work: Path) -> Play:
    sf = bd.soundfont(s.band.get("soundfont"))
    if not bd.fluidsynth() or not sf:
        raise SystemExit("band.source stems: needs fluidsynth on the PATH and a soundfont (band.soundfont)")

    def play(path: Path, soundfont: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
        return bd.render_soundfont(path, -1, Path(soundfont or sf), work)

    return play


def _sum(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    n = max((len(x) for pair in parts for x in pair), default=0)
    L, R = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for left, right in parts:
        L[: len(left)] += left
        R[: len(right)] += right
    return L, R


def render(
    s, work: Path, at_least: int = 0, play: Play | None = None, fill: bool = True
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """({stem: (L, R)}, info) for a spec: every stem of STEMS, all of one length (`at_least` samples or more),
    silent where the MIDI has no such instrument. play(midi, soundfont=None) -> (L, R) renders one MIDI (default:
    FluidSynth on the spec's soundfont)."""
    play = play or _soundfont_play(s, work)
    folder = work / "stems"
    mf = MidiFile(s.midi)
    kinds = classify(s.midi, s.melody_track)
    tempo = mf.tempos[0][1]
    of = lambda kind: [i for i, k in kinds.items() if k == kind]  # noqa: E731
    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in STEMS}
    names: dict[str, list[str]] = {k: [] for k in STEMS}

    def one(stem: str, file: str, tracks: list[tuple[str, Events]], soundfont=None) -> tuple[np.ndarray, np.ndarray]:
        names[stem] += [n or "?" for n, _ in tracks]
        return play(_write(mf, tracks, folder / file), soundfont=soundfont)

    if of("drums"):
        kit = [(mf.tracks[i][0], _humanized(mf.tracks[i][1], mf.tpb, tempo, 3 + i, 5.0, 6)) for i in of("drums")]
        parts["drums"].append(one("drums", "stem_drums.mid", kit, s.band.get("drum_soundfont")))
    for stem, kind in (("bass", "bass"), ("keys", "keys"), ("other", "other")):
        if of(kind):
            parts[stem].append(one(stem, f"stem_{stem}.mid", [mf.tracks[i] for i in of(kind)]))
    guitars = of("guitar")
    sides = (("guitar_l", -SIDE), ("guitar_r", SIDE))
    count = lambda i: sum(1 for _, m in mf.tracks[i][1] if m.type == "note_on" and m.velocity)  # noqa: E731
    by_notes = sorted(guitars, key=count, reverse=True)
    # (track, side, seed). The guitar that carries the song is played by two players, one on each side: a lone
    # guitar, or the busiest when it plays at least twice as much as the next; the others go to the sides in turn
    both = by_notes[:1] if len(guitars) == 1 or (guitars and count(by_notes[0]) >= 2 * count(by_notes[1])) else []
    plays = [(g, side, 1 + side) for g in both for side in (0, 1)]
    plays += [(g, k % 2, 3 + k) for k, g in enumerate(g for g in guitars if g not in both)]
    for track, side, seed in plays:
        stem, where = sides[side]
        name, ev = mf.tracks[track]
        hot = _program(ev) in DRIVEN
        played = _humanized(_clean(ev) if hot else ev, mf.tpb, tempo, seed, 8.0, 8)
        left, right = one(stem, f"stem_{stem}_{track}.mid", [(name, played)])
        mono = (np.asarray(left, float) + np.asarray(right, float)) / 2
        parts[stem].append(mx.pan(amp(mono) if hot else mono, where))
    out = {k: _sum(v) for k, v in parts.items()}
    if parts["bass"]:  # in the middle, under the kick
        mono = duck_bass((out["bass"][0].astype(float) + out["bass"][1]) / 2, kick_times(s.midi)).astype(np.float32)
        out["bass"] = (mono, mono.copy())
    filled: list[str] = []
    missing = [k for k in ("guitar_l", "guitar_r", "bass") if not parts[k]]
    if fill and missing and any(parts.values()):
        from ._band_layers import band_layer_parts
        from .band_mix import by_track

        L, R = _sum(list(out.values()))
        total = max(at_least, len(L))
        L, R = np.pad(L, (0, total - len(L))), np.pad(R, (0, total - len(R)))
        layers = band_layer_parts(by_track(s.midi, work / "band_tracks.mid"), s.melody_track, total, L, R)
        for k in missing:
            if np.abs(layers[k]).max() > 0:
                out[k] = (layers[k][0], layers[k][1])
                filled.append(k)
    n = max(at_least, max(len(x) for pair in out.values() for x in pair))
    out = {
        k: (np.pad(a, (0, n - len(a))).astype(np.float32), np.pad(b, (0, n - len(b))).astype(np.float32))
        for k, (a, b) in out.items()
    }
    return out, {"tracks": names, "filled": filled}
