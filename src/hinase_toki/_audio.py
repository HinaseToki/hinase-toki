"""WAV input/output and note names (standard library + numpy)."""

from __future__ import annotations

import re
import shutil
import subprocess
import warnings
import wave
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .errors import ScoreError

SR = 44100
HOP = 512
FT = HOP / SR  # seconds per frame

Array = npt.NDArray[Any]

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")
_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_to_midi(name: str) -> int:
    """`"A4"` -> 69. Raises ScoreError (a ValueError) for anything else."""
    m = _NOTE_RE.match(str(name).strip())
    if not m:
        raise ScoreError(f"bad note name: {name!r} (a letter A-G, # or b, an octave: A4, C#5, Bb3)")
    letter, acc, octave = m.groups()
    semi = _SEMI[letter.upper()] + (1 if acc == "#" else -1 if acc == "b" else 0)
    return (int(octave) + 1) * 12 + semi


def midi_to_note(midi: int) -> str:
    """69 -> `"A4"`."""
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def read_wav(path: str | Path) -> tuple[Array, int]:
    """Mono float [-1, 1] and sample rate; 16/24/32-bit PCM, any channel count."""
    y, sr = read_wav_channels(path)
    return (y.mean(axis=1) if y.shape[1] > 1 else y[:, 0]), sr


class NotAWav(wave.Error, ValueError):
    """A file given as audio that is not a WAV file (also a wave.Error, which it was before it had a name)."""


def read_wav_channels(path: str | Path) -> tuple[Array, int]:
    """Float [-1, 1] as (samples, channels) and sample rate; 16/24/32-bit PCM."""
    try:
        with wave.open(str(path)) as w:
            ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise NotAWav(f"{path}: not a WAV file ({e or 'it is empty'})") from None
    if sw == 2:
        y = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        y = (
            (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)) << 8 >> 8
        ).astype(np.float64) / 8388608
    elif sw == 4:
        y = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    return y.reshape(-1, ch), sr


def write_wav(path: str | Path, y: Array, sr: int = SR) -> Path:
    """16-bit mono, clipped to [-1, 1]."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return out


def midi_to_hz(midi: Any) -> Array:
    """MIDI number(s) -> Hz."""
    hz: Array = 440.0 * np.power(2.0, (np.asarray(midi, dtype=float) - 69) / 12.0)
    return hz


def resample(y: Array, sr: int, target: int = SR) -> Array:
    if sr == target:
        return y
    from scipy.signal import resample_poly

    g = gcd(target, sr)
    out: Array = resample_poly(y, target // g, sr // g)
    return out


def load(path: Path, target: int = SR) -> Array:
    """read_wav + resample to `target`."""
    y, sr = read_wav(path)
    return resample(y, sr, target)


def true_peak(y: Any) -> float:
    """The highest level between the samples as well as on them (four times oversampled; linear, full scale 1): what a
    player's converter reaches. Read a part at a time, and only where a sample comes within 12 dB of the highest."""
    x = np.asarray(y, np.float64).reshape(-1)
    top = float(np.abs(x).max()) if len(x) else 0.0
    if not np.isfinite(top) or top <= 0:
        return top
    size, edge = 1 << 14, 512  # a part, and what is read either side of it (eased to 0, so that no edge rings into it)
    ease = 0.5 - 0.5 * np.cos(np.pi * (np.arange(edge) + 0.5) / edge)
    padded = np.pad(x, (edge, edge + size))
    n = size + 2 * edge
    peak = top
    for a in range(0, len(x), size):
        if np.abs(x[a : a + size]).max() < 0.25 * top:
            continue
        part = padded[a : a + n].copy()
        part[:edge] *= ease
        part[-edge:] *= ease[::-1]
        spec = np.fft.rfft(part)
        spec[-1] *= 0.5  # the highest bin is shared with its mirror image in the longer row
        fine = np.fft.irfft(np.pad(spec, (0, 2 * n - n // 2)), 4 * n) * 4
        peak = max(peak, float(np.abs(fine[4 * edge : 4 * (edge + size)]).max()))
    return peak


def loud_threshold(levels_db: Any, gap: float = 1.0) -> float | None:
    """The level (dB) above which a part of a song counts as its loud part (the choruses): the levels in three groups
    (quiet, verse, chorus; 1-D k-means from the 10/50/90th percentiles), halfway between the top two; None when there
    are under three levels or the top group is not `gap` dB above the middle one (no louder part to speak of)."""
    lv = np.asarray(levels_db, float)
    if len(lv) < 3:
        return None
    c = np.percentile(lv, [10, 50, 90])
    for _ in range(30):
        lab = np.abs(lv[:, None] - c[None]).argmin(1)
        c = np.array([lv[lab == k].mean() if (lab == k).any() else c[k] for k in range(3)])
    c.sort()
    return float((c[1] + c[2]) / 2) if c[2] - c[1] >= gap else None


def db(x: Any) -> float:
    """The RMS level of x in dB (-inf-safe: an empty or silent x is about -180 dB)."""
    x = np.asarray(x, float)
    return float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)) if x.size else -180.0


def envelope(x: Any, ms: float = 10.0, sr: int = SR) -> Array:
    """The RMS envelope of x over a moving window of `ms` milliseconds, one value per sample."""
    w = max(1, int(ms / 1000 * sr))
    env: Array = np.sqrt(np.convolve(np.asarray(x, float) ** 2, np.ones(w) / w, "same") + 1e-12)
    return env


def to_mp3(wav: Path, mp3: Path | None = None, quality: int = 2) -> Path:
    """An MP3 (LAME VBR `quality`, 0 best) next to the WAV (or at `mp3`); returns its path.

    Without ffmpeg on PATH it warns and returns the WAV: the MP3 is a convenience, not a step.
    """
    mp3 = Path(mp3) if mp3 else Path(wav).with_suffix(".mp3")
    if shutil.which("ffmpeg") is None:
        warnings.warn(f"ffmpeg not found: kept {wav} without an MP3 (install ffmpeg for MP3s)", stacklevel=2)
        return Path(wav)
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            str(quality),
            str(mp3),
        ],
        check=True,
    )
    return mp3


def mmss(seconds: float) -> str:
    """m:ss.s, the way reports and pictures name a place in a song."""
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"
