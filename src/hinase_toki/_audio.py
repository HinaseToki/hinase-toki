"""WAV input/output and note names (standard library + numpy)."""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

SR = 44100
HOP = 512
FT = HOP / SR  # seconds per frame

Array = npt.NDArray[Any]

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")
_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_to_midi(name: str) -> int:
    """`"A4"` -> 69. Raises ValueError for anything else."""
    m = _NOTE_RE.match(name.strip())
    if not m:
        raise ValueError(f"bad note name: {name!r}")
    letter, acc, octave = m.groups()
    semi = _SEMI[letter.upper()] + (1 if acc == "#" else -1 if acc == "b" else 0)
    return (int(octave) + 1) * 12 + semi


def midi_to_note(midi: int) -> str:
    """69 -> `"A4"`."""
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def read_wav(path: str | Path) -> tuple[Array, int]:
    """Mono float [-1, 1] and sample rate; 16/24/32-bit PCM, any channel count."""
    with wave.open(str(path)) as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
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
    if ch > 1:
        y = y.reshape(-1, ch).mean(axis=1)
    return y, sr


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
