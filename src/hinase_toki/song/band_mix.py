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

from .._audio import SR, read_wav
from . import backing_mix as bm
from . import band as cb
from . import mix as mx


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
                np.pad(R, (0, n - len(R))) + g * np.pad(sr, (0, n - len(sr))),  # type: ignore[arg-type]  # moved code: the value is set on this path
            )
    return L.astype(np.float32), R.astype(np.float32), gains  # type: ignore[union-attr]  # moved code: the value is set on this path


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


from ._band_reading import CHORD_SHAPES  # noqa: E402,F401  (moved; the name stays)
from ._band_reading import chords, clear_of, energy, follow_bass, midi_notes, midi_parts, section_starts, segments  # noqa: E402,F401  (moved; the names stay)
from ._band_layers import band_layers, follow_stops, noise_hit, place, saw, under_band  # noqa: E402,F401  (moved; the names stay)
from ._band_flourish import flourish_band, instrumental, intro_hook, ping_pong, riser  # noqa: E402,F401  (moved; the names stay)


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
