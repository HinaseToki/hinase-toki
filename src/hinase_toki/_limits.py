"""The ranges a voice's inputs stay in: what a style may write on a note, what the voices were trained on, and the
note from which a voice no longer holds its pitch.

A style's values are clamped (`clamp`); what a person writes in a score never is: `beyond` only says where a curve
left the trained range, for one warning.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from ._audio import Array

# the curve the acoustic graph is given, after everything was added to the voice's own (dB; tension: logit)
TRAINED: dict[str, tuple[float, float]] = {
    "breathiness": (-96.0, -20.0),
    "voicing": (-96.0, -12.0),
    "tension": (-4.0, 2.5),
}
UNITS = {"breathiness": "dB", "voicing": "dB", "tension": "logit"}
# what a style may write on a note at most (a person's own score is not held to these)
STYLE: dict[str, tuple[float, float]] = {
    "br": (-6.0, 6.0),
    "voi": (-6.0, 0.0),
    "gen": (-0.12, 0.12),
    "ten": (-6.0, 0.0),
    "vel": (0.8, 1.3),
    "vs": (-0.08, 0.08),
    "shift": (0.0, 0.0),
    "pres": (-4.0, 4.0),
    "press": (-4.0, 4.0),
    "asp": (-6.0, 6.0),
    "sib": (-4.0, 2.0),
    "body": (-4.0, 4.0),
    "shine": (-4.0, 4.0),
    "fmt": (-5.0, 5.0),
    "drive": (0.0, 0.6),
    "atk": (-1.0, 1.0),
}
HARMONIC = ("pres", "press", "body", "shine")  # gains on the harmonics: together at most HARMONIC_SUM dB
HARMONIC_SUM = 6.0
# the MIDI note from which a voice loses its pitch (docs/voices.md): Toki 1.5 fails at C6
HIGH_FAILS: dict[str, int] = {"toki-1.5": 84}
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def clamp(values: Mapping[str, float]) -> dict[str, float]:
    """A style's values for one note, each inside `STYLE` and the harmonic gains together inside `HARMONIC_SUM`
    (scaled down as one, so their balance stays). Keys without a limit pass as they are."""
    out = {k: float(np.clip(v, *STYLE[k])) if k in STYLE else v for k, v in values.items()}
    total = sum(out.get(k, 0.0) for k in HARMONIC)
    if abs(total) > HARMONIC_SUM:
        for k in HARMONIC:
            if k in out:
                out[k] *= HARMONIC_SUM / abs(total)
    return out


def beyond(name: str, given: Array, own: Array) -> tuple[float, float] | None:
    """Where the curve the graph is given leaves the range the voices were trained on further than the voice's own
    prediction does: (its lowest, its highest), or None when it stays inside. What the voice predicts by itself is
    never reported, only what was added to it."""
    lo, hi = TRAINED[name]
    low, high = float(np.min(given)), float(np.max(given))
    if low < min(lo, float(np.min(own))) - 1e-6 or high > max(hi, float(np.max(own))) + 1e-6:
        return low, high
    return None


def note_name(midi: int) -> str:
    return f"{_NAMES[midi % 12]}{midi // 12 - 1}"


def too_high(voice: str, midis: Iterable[int | None]) -> dict[str, Any] | None:
    """The notes at or above the pitch from which `voice` (a name: toki-1.5) fails: how many, the note it fails
    from and the highest. None: the voice holds every note (or is not known to fail anywhere)."""
    top = HIGH_FAILS.get(voice)
    if top is None:
        return None
    high = [m for m in midis if m is not None and m >= top]
    if not high:
        return None
    return {"notes": len(high), "from": note_name(top), "highest": note_name(max(high))}
