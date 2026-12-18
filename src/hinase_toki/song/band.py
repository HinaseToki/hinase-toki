"""The band under the voice (song.yaml `band`), one of:

- soundfont  the MIDI without the melody track played by FluidSynth on a General MIDI soundfont (band.soundfont,
             $HINASE_SOUNDFONT, or the system's FluidR3_GM: apt fluid-soundfont-gm / brew fluid-synth + a .sf2)
- audio      a recording (band.audio): an instrumental, or with band.separate the whole song with its voice
             taken out (Demucs htdemucs, two stems); placed on the score by band.offset seconds (the recording's
             time of the score's 0), or found by lining its onsets up with the MIDI's (offset: auto)
- stems      the MIDI by instrument (hinase_toki/song/stems.py): drums, bass, two guitars, keys, the rest, each
             rendered by the soundfont on its own and kept in cover/stems/; the profile mix treats them one by one
- synth      backing_mix's own sounds (no soundfont), as before
- auto       audio if band.audio is set, else soundfont where FluidSynth and a soundfont are found, else synth

Every band is kept in cover/ next to what it was made from.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .._audio import SR
from . import mix as mx

SOUNDFONTS = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/soundfonts/default.sf2",
    "/opt/homebrew/share/soundfonts/default.sf2",
    "/usr/local/share/soundfonts/default.sf2",
]
HOP = 441  # onset envelope: 10 ms


def soundfont(setting: Path | None = None) -> Path | None:
    for c in [
        setting,
        os.environ.get("HINASE_SOUNDFONT"),
        *SOUNDFONTS,
        *sorted(glob.glob(str(Path.home() / "Library/Audio/Sounds/Banks/*.sf2"))),
    ]:
        if c and Path(c).is_file():
            return Path(c)
    return None


def fluidsynth() -> str | None:
    return shutil.which("fluidsynth")


def band(s, work: Path, at_least: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """(L, R, what was used) for the spec s, at least `at_least` samples long."""
    b = s.band
    src, note = b["source"], None
    if src == "auto":
        if b["audio"]:
            src = "audio"
        elif fluidsynth() and soundfont(b["soundfont"]):
            src = "soundfont"
        else:
            src, note = "synth", "FluidSynth or a soundfont not found"
    info = {"source": src}
    if src == "none":  # no band: the voices alone
        L = R = np.zeros(at_least, np.float32)
    elif src == "synth":
        L, R = mx.band(s.midi, s.melody_track, work / "band.npy")
    elif src == "soundfont":
        sf = soundfont(b["soundfont"])
        if not fluidsynth() or not sf:
            raise SystemExit("band.source soundfont: needs fluidsynth on the PATH and a soundfont (band.soundfont)")
        L, R = render_soundfont(s.midi, s.melody_track, sf, work)
        info["soundfont"] = sf.name
    elif src == "stems":
        L, R, extra = from_stems(s, work, at_least)
        info.update(extra)
    else:
        L, R, extra = recording(s, Path(b["audio"]), work)
        info.update(extra)
    if note:
        info["note"] = note
    n = max(len(L), at_least)
    return np.pad(L, (0, n - len(L))), np.pad(R, (0, n - len(R))), info


# ---------------------------------------------------------------- stems
def from_stems(s, work: Path, at_least: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """The band as the sum of its stems, each kept as cover/stems/<name>.wav; info["_stems"] holds them for the mix
    (taken out again before the report is written)."""
    from . import stems as stm
    from .master import write

    parts, info = stm.render(s, work, at_least)
    kept = {}
    for name, (left, right) in parts.items():
        f = work / "stems" / f"{name}.wav"
        f.parent.mkdir(parents=True, exist_ok=True)
        write(f, np.stack([left, right], 1))
        kept[name] = str(f)
    L = np.sum([a for a, _ in parts.values()], axis=0).astype(np.float32)
    R = np.sum([b for _, b in parts.values()], axis=0).astype(np.float32)
    return L, R, {"stems": kept, "stem_tracks": info["tracks"], "filled": info["filled"], "_stems": parts}


# ---------------------------------------------------------------- soundfont
def midi_without(midi: Path, melody_track: int, out: Path) -> Path:
    """The MIDI (as ai.core.midi reads its tracks) without the melody track: a type-1 file, tempo map first."""
    import mido

    from ._midi import MidiFile

    mf = MidiFile(midi)
    new = mido.MidiFile(type=1, ticks_per_beat=mf.tpb)
    tempo = mido.MidiTrack()
    last = 0
    for tick, us in mf.tempos:
        tempo.append(mido.MetaMessage("set_tempo", tempo=us, time=tick - last))
        last = tick
    new.tracks.append(tempo)
    for i, (_, ev) in enumerate(mf.tracks):
        if i == melody_track:
            continue
        tr, last = mido.MidiTrack(), 0
        for tick, m in sorted(ev, key=lambda e: e[0]):
            tr.append(m.copy(time=tick - last))
            last = tick
        new.tracks.append(tr)
    out.parent.mkdir(parents=True, exist_ok=True)
    new.save(str(out))
    return out


def _key(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, Path) and p.exists():
            st = p.stat()
            h.update(f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode())
        else:
            h.update(json.dumps(p, default=str).encode())
    return h.hexdigest()[:12]


def render_soundfont(midi: Path, melody_track: int, sf: Path, work: Path) -> tuple[np.ndarray, np.ndarray]:
    key = _key(midi, melody_track, sf, "fluidsynth-1")
    cache = work / f"band_sf_{key}.npy"
    if cache.exists():
        L, R = np.load(cache)
        return L, R
    mid = midi_without(midi, melody_track, work / "band_sf.mid")
    wav = work / "band_sf.wav"
    subprocess.run(
        [fluidsynth(), "-ni", "-q", "-g", "0.5", "-r", str(SR), "-F", str(wav), str(sf), str(mid)],  # type: ignore[list-item]  # moved code: the value is set on this path
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    L, R = stereo(wav)
    np.save(cache, np.array([L, R], np.float32))
    return L, R


def stereo(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Left and right at SR. A WAV reads without ffmpeg; any other format needs ffmpeg."""
    if Path(path).suffix.lower() == ".wav" and shutil.which("ffmpeg") is None:
        from .._audio import read_wav_channels, resample

        x, sr = read_wav_channels(path)
        left, right = x[:, 0], x[:, -1]
        return resample(left, sr).astype(np.float32), resample(right, sr).astype(np.float32)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2)
    return x[:, 0].astype(np.float32), x[:, 1].astype(np.float32)


# ---------------------------------------------------------------- a recording
def separate(audio: Path, work: Path) -> Path:
    """The song without its voice (Demucs htdemucs, two stems)."""
    out = work / f"sep_{_key(audio, 'htdemucs')}"
    hits = sorted(out.glob("**/no_vocals.wav"))
    if hits:
        return hits[0]
    subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", str(out), str(audio)],
        check=True,
    )
    hits = sorted(out.glob("**/no_vocals.wav"))
    if not hits:
        raise SystemExit(f"demucs left no no_vocals.wav in {out}")
    return hits[0]


def onsets(y: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Spectral flux every hop (log magnitude, rises only), zero mean, unit spread."""
    n = (len(y) - 2048) // hop
    if n <= 1:
        return np.zeros(max(n, 1))
    fr = np.lib.stride_tricks.sliding_window_view(np.asarray(y, np.float32), 2048)[::hop][:n] * np.hanning(2048).astype(
        np.float32
    )
    mag = np.log1p(100 * np.abs(np.fft.rfft(fr, axis=1)))
    flux = np.maximum(np.diff(mag, axis=0), 0).sum(1)
    flux = np.concatenate([[0], flux])
    return (flux - flux.mean()) / (flux.std() + 1e-9)


def best_lag(ref: np.ndarray, rec: np.ndarray, within: int | None = None) -> tuple[int, float]:
    """The frame lag d with rec[t + d] most like ref[t], and how far its peak stands out (z)."""
    n = 1 << int(np.ceil(np.log2(len(ref) + len(rec))))
    c = np.fft.irfft(np.conj(np.fft.rfft(ref, n)) * np.fft.rfft(rec, n), n)
    lags = np.concatenate([np.arange(0, len(rec)), np.arange(-len(ref) + 1, 0)])
    c = np.concatenate([c[: len(rec)], c[n - len(ref) + 1 :]])
    if within is not None:
        keep = np.abs(lags) <= within
        c, lags = c[keep], lags[keep]
    k = int(np.argmax(c))
    return int(lags[k]), float((c[k] - c.mean()) / (c.std() + 1e-9))


def smooth(e: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    k = np.exp(-0.5 * (np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma) ** 2)
    return np.convolve(e, k / k.sum(), "same")


def align(ref: np.ndarray, rec: np.ndarray, window_s: float = 20.0, reach_s: float = 1.0) -> dict:
    """Where the recording's onsets line up with the MIDI's (seconds: the recording's time of the score's 0) and
    how far the parts of the song stray from that (ms: tempo drift shows here). Onset curves are smoothed a
    little (40 ms) so a recording that drifts still lines up as a whole."""
    e1, e2 = onsets(ref), onsets(rec)
    s1, s2 = smooth(e1), smooth(e2)
    lag, z = best_lag(s1 - s1.mean(), s2 - s2.mean())
    w, reach, drift = int(window_s * SR / HOP), int(reach_s * SR / HOP), []
    for a in range(0, len(e1) - w + 1, w):
        seg = s1[a : a + w] - s1[a : a + w].mean()
        if e1[a : a + w].std() < 0.5:
            continue
        best, at = -np.inf, None
        for d in range(-reach, reach + 1):
            lo = a + lag + d
            if lo < 0 or lo + w > len(s2):
                continue
            c = float(seg @ (s2[lo : lo + w] - s2[lo : lo + w].mean()))
            if c > best:
                best, at = c, d
        if at is not None:
            drift.append(at)
    return {
        "offset": round(lag * HOP / SR, 3),
        "confidence": round(z, 1),
        "drift_ms": round(max(abs(x) for x in drift) * HOP / SR * 1000) if drift else None,
    }


def chroma(
    y: np.ndarray, size: int = 8192, hop: int = 2048, low: float = 180.0, high: float = 2500.0
) -> tuple[np.ndarray, np.ndarray]:
    """(frame times s, each frame's energy by pitch class, summing to 1) of a recording."""
    win = np.hanning(size)
    y = np.pad(np.asarray(y, float), (0, max(0, size - len(y))))  # shorter than one frame: one frame of it
    frames = np.array([np.abs(np.fft.rfft(win * y[i : i + size])) ** 2 for i in range(0, max(1, len(y) - size), hop)])
    f = np.fft.rfftfreq(size, 1 / SR)
    ok = (f > low) & (f < high)
    pc = np.round(69 + 12 * np.log2(f[ok] / 440.0)).astype(int) % 12
    c = np.stack([frames[:, ok][:, pc == k].sum(1) for k in range(12)], 1)
    return (np.arange(len(frames)) * hop + size / 2) / SR, c / (c.sum(1, keepdims=True) + 1e-12)


def align_score(
    notes: list[tuple[float, float, int]], rec: np.ndarray, tempo: float, earliest: float = -30.0, latest: float = 30.0
) -> dict:
    """Where a recording lines up with a sung score that has no MIDI beside it.

    notes: the sung notes (start s, length s, MIDI pitch).  The pitch class of each held sung note should be in
    the recording while it is sung: the offset (the recording's time of the score's 0, between `earliest` and
    `latest` s) is the half beat where they are there most, then set to 10 ms.  confidence: how far that fit
    stands above the other half beats' (z).  Under 4 it is a guess: a recording that plays the tune lines up
    clearly; one with no tune and the same chords all through fits everywhere alike, and an instrumental made by
    taking the voice out of the song has the tune's notes taken out with it.  Give band.offset then."""
    beat = 60.0 / tempo
    t, c = chroma(rec)
    lengths = sorted(d for _, d, _ in notes)
    least = lengths[int(0.6 * len(lengths))] if lengths else 0.0  # the longest two fifths of the notes: the held ones
    held = [(a, d, p) for a, d, p in notes if d >= least]
    end = len(rec) / SR
    if len(held) < 12 or len(t) < 4:
        return {"offset": 0.0, "confidence": 0.0, "by": "score", "fit": 0.0}

    def fit(off: float) -> float:
        got = []
        for a, d, p in held:
            if a + off < 0 or a + off + d > end:
                continue
            w = (t >= a + off + 0.03) & (t < a + off + d)
            if w.any():
                got.append(c[w, p % 12].mean())
        return float(np.mean(got)) if len(got) >= max(12, len(held) // 4) else 0.0

    cands = np.arange(np.ceil(earliest / (beat / 2)), np.floor(latest / (beat / 2)) + 1) * beat / 2  # half beats
    fits = np.asarray([fit(float(off)) for off in cands])
    if not len(fits) or float(np.max(fits)) <= 0.0:  # the recording covers too little of the score anywhere: not found
        return {"offset": 0.0, "confidence": 0.0, "by": "score", "fit": 0.0}
    best = int(np.argmax(fits))
    fine = np.arange(-beat / 4, beat / 4 + 1e-9, 0.01) + cands[best]  # then to 10 ms around the best half beat
    exact = float(fine[int(np.argmax([fit(float(off)) for off in fine]))])
    rest = np.delete(fits, best)
    rest = rest[rest > 0]
    z = float((fits[best] - rest.mean()) / (rest.std() + 1e-9)) if len(rest) > 2 else 0.0
    return {"offset": round(exact, 3), "confidence": round(z, 1), "by": "score", "fit": round(float(fits[best]), 3)}


def recording(s, audio: Path, work: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    b, info = s.band, {}
    src = separate(audio, work) if b["separate"] else audio
    if b["separate"]:
        info["separated"] = True
    L, R = stereo(src)
    off = b["offset"]
    if off == "auto" and s.midi is None:  # no MIDI beside the recording: it is lined up with what she sings
        from ..score import Score

        sc = Score.load(s.score)
        sc = Score(list(sc), s.tempo)
        sung, at = [], 0.0
        for n in sc:
            if n.midi is not None and n.lyric not in ("", "AP"):
                sung.append((sc.time_at(at), sc.time_at(at + n.beats) - sc.time_at(at), int(n.midi)))
            at += n.beats
        got = align_score(sung, (L + R) / 2, s.tempo)
        info.update(got)
        off = got["offset"]
        if got["confidence"] < 4:
            print(
                f"band: the recording lines up with the sung notes only weakly (z {got['confidence']}, {off} s): "
                "check it by ear and give band.offset (seconds: the recording's time of the score's start)",
                flush=True,
            )
    elif off == "auto":
        ref = (
            render_soundfont(s.midi, s.melody_track, soundfont(b["soundfont"]), work)  # type: ignore[arg-type]  # moved code: the value is set on this path
            if fluidsynth() and soundfont(b["soundfont"])
            else mx.band(s.midi, s.melody_track, work / "band.npy")
        )
        got = align((ref[0] + ref[1]) / 2, (L + R) / 2)
        info.update(got)
        off = got["offset"]
        if got["confidence"] < 6:
            print(
                f"band: the recording lines up with the MIDI only weakly (z {got['confidence']}): check band.offset",
                flush=True,
            )
    info["offset"] = float(off)  # type: ignore[assignment]  # moved code: the value is set on this path
    k = int(round(float(off) * SR))
    if k >= 0:
        L, R = L[k:], R[k:]
    else:
        L, R = np.pad(L, (-k, 0)), np.pad(R, (-k, 0))
    return L, R, info
