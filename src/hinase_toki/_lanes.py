"""Curves over the whole song (DAW-style automation): one lane per control, applied after the engine shapes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._audio import Array

LANES = ("pitch", "dynamics", "breathiness", "voicing", "gender", "velocity", "expr", "roughness", "tension")
MODES = ("add", "scale", "replace")
INTERPS = ("linear", "step", "smooth")


@dataclass(frozen=True)
class Lane:
    """Points (seconds from the start of the song, value), sorted. Before the first point the lane does nothing;
    after the last it holds the last value."""

    points: tuple[tuple[float, float], ...]
    mode: str = "add"
    interp: str = "linear"

    def values(self, times: Array) -> tuple[Array, Array]:
        """The lane's value at each time and where it applies."""
        t = np.array([p[0] for p in self.points], float)
        v = np.array([p[1] for p in self.points], float)
        on = times >= t[0]
        if len(t) == 1:
            return np.full(len(times), v[0]), on
        if self.interp == "step":
            idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 1)
            return v[idx], on
        out = np.interp(times, t, v)
        if self.interp == "smooth":  # cosine between points
            idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
            span = np.maximum(t[idx + 1] - t[idx], 1e-9)
            x = np.clip((times - t[idx]) / span, 0, 1)
            w = 0.5 - 0.5 * np.cos(np.pi * x)
            out = np.where(times >= t[-1], v[-1], v[idx] + (v[idx + 1] - v[idx]) * w)
        return out, on


def apply(arr: Array, lane: Lane | None, times: Array, unit_scale: float = 1.0, base: Array | None = None) -> Array:
    """arr [1, n] with the lane over it. unit_scale turns the lane's unit into arr's (cents -> semitones: 0.01).
    scale multiplies arr (or, with base, its distance from base: a pitch lane scales the melody's movement)."""
    if lane is None:
        return arr
    vals, on = lane.values(times)
    out = np.array(arr, copy=True)
    row = out[0]
    if lane.mode == "add":
        row[on] += (vals[on] * unit_scale).astype(row.dtype)
    elif lane.mode == "replace":
        row[on] = (vals[on] * unit_scale).astype(row.dtype)
    else:
        ref = base[0] if base is not None else np.zeros_like(row)
        row[on] = (ref[on] + (row[on] - ref[on]) * vals[on]).astype(row.dtype)
    return out


def frame_times(t0: float, n: int, ft: float) -> Array:
    return t0 + np.arange(n) * ft


def per_note(nf: Sequence[int], values: Sequence[float]) -> Array:
    """A per-frame row [1, n] holding each note's value over its frames."""
    return np.concatenate([np.full(f, v, np.float32) for f, v in zip(nf, values)])[None]
