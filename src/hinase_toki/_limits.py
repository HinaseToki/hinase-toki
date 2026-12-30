"""The ranges a voice's inputs stay in: what a style may write on a note, what the voices were trained on, and the
note from which a voice no longer holds its pitch.

A style's values are clamped (`clamp`); what a person writes in a score never is: `beyond` only says where what
they wrote took a curve out of the trained range, for one warning.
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
# what the graph is given at the most, whoever asked for it (OpenUtau holds the curves to the same): no level is over
# 0 dB, and beyond these there is only noise
SOUND: dict[str, tuple[float, float]] = {"breathiness": (-96.0, 0.0), "voicing": (-96.0, 0.0), "tension": (-10.0, 10.0)}
UNITS = {"breathiness": "dB", "voicing": "dB", "tension": "logit"}
VELOCITY = (0.5, 2.0)  # x: what the consonants' speed stays in where a style moves it
KEYS = {"breathiness": "br", "voicing": "voi", "tension": "ten"}  # the note expression added to each curve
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


def clamp(values: Mapping[str, float], total: float | None = HARMONIC_SUM) -> dict[str, float]:
    """A style's values for one note, each inside `STYLE` and the harmonic gains together inside `total`
    (scaled down as one, so their balance stays; None: not summed here. `pres` and `press` lie on different
    harmonics, and hinase_toki._tone holds what a harmonic really gets to the same 6 dB). Keys without a limit pass
    as they are. A value that is no number (NaN) is no value: its key is left out, so the style writes nothing
    there."""
    out = {k: float(np.clip(v, *STYLE[k])) if k in STYLE else v for k, v in values.items() if v == v}
    added = sum(out.get(k, 0.0) for k in HARMONIC)
    if total is not None and abs(added) > total:
        for k in HARMONIC:
            if k in out:
                out[k] *= total / abs(added)
    return out


def beyond(
    name: str, given: Array, base: Array, where: Array | None = None, span: tuple[float, float] | None = None
) -> tuple[float, float] | None:
    """Where what a score added to a curve takes it out of the range the voices were trained on. given: the curve
    the graph is given; base: the same curve without what the score added (the voice's own prediction and the
    engine's shaping); where: the frames looked at (the sung vowels; None: all). Only the frames the score changed
    count, each against the base at that same frame: a frame is out when it lies outside `TRAINED` (span: a voice's
    own range in its place) and further out than the base does there, so neither what the voice predicts by itself
    (in a silent margin, on a consonant) nor what the engine wrote is ever reported, and neither hides what the
    score did. Returns the
    lowest and highest value on the frames the score changed, (nan, nan) when it gave the graph a value that is
    no number, or None when it stays inside."""
    lo, hi = span or TRAINED[name]
    g, b = np.ravel(np.asarray(given, np.float64)), np.ravel(np.asarray(base, np.float64))
    changed = (g != b) & ~(np.isnan(g) & np.isnan(b))
    if where is not None:
        changed &= np.ravel(where)[: len(g)]
    x, y = g[changed], b[changed]
    inside = (x <= np.maximum(hi, y) + 1e-6) & (x >= np.minimum(lo, y) - 1e-6)  # a NaN is inside nothing
    if inside.all():
        return None
    if np.isnan(x).any():
        return float("nan"), float("nan")
    return float(x.min()), float(x.max())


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
