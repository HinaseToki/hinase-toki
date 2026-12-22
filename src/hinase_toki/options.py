"""How a voice sings: :class:`SingOptions` over the voice's recommended values."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from . import _voice
from .errors import ScoreError

__all__ = ["OFF", "SingOptions"]


class _Off:
    """Turns a feature off (``SingOptions(center=OFF)``); ``None`` means "the voice's recommended value"."""

    _instance: _Off | None = None

    def __new__(cls) -> _Off:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "OFF"


OFF: Final = _Off()

# fields still waiting for a listening test: accepted only through the private `experimental` mapping
_EXPERIMENTAL = ("hold_late", "floor_release", "vib_jitter", "dyn_timbre", "gate_soft", "natural")


@dataclass(frozen=True)
class SingOptions:
    """Settings for :meth:`Voice.sing`. A field left ``None`` takes the voice's recommended value
    (``toki.json`` ``defaults``), else the engine's default; ``OFF`` turns an optional feature off.

    >>> SingOptions(vowel_br=-6).replace(steps=50).steps
    50
    """

    steps: int | None = None  # acoustic sampling steps
    vsteps: int | None = None  # pitch / variance sampling steps
    clamp: bool | None = None  # consonants, ん and っ keep an audible length
    split: float | None = None  # rests this long (beats) separate phrases
    max_seconds: float | None = None  # longer phrases are cut at an inner rest
    center: float | _Off | None = None  # notes further off than this (semitones) are moved onto the score
    center_min: float | _Off | None = None  # only notes at least this long (s) are centred
    vibrato: bool | None = None  # long straight notes get a late, gentle vibrato
    floor: float | _Off | None = None  # sung vowels stay within this many dB of the phrase's voicing
    depth: float | None = None  # acoustic depth (0..0.6)
    vowel_share: float | _Off | None = None  # a vowel keeps at least this share of its note
    attack: float | _Off | None = None  # a note reached from the one before is on its pitch by then (s)
    hold: float | _Off | None = None  # a phrase's last note falls at most this far into the rest (semitones)
    speed: float | None = None  # short notes' consonant speed, up to this
    high: int | _Off | None = None  # notes at this MIDI number or above, held long: vowels less breathy, voiced
    high_br: float | None = None
    high_floor: float | None = None
    vowel_br: float | _Off | None = None  # every sung vowel this many dB less breathy
    gate: bool | None = None  # silent margins, quiet inner rests, softer breaths
    breaths: str | _Off | None = None  # where she breathes: auto (before phrases and in rests), few, none or score
    tail: bool | None = None  # a phrase fades out over 30 ms from its last sung frame: nothing hums on in the rest

    def replace(self, **changes: Any) -> SingOptions:
        """A copy with these fields changed."""
        return dataclasses.replace(self, **changes)

    def resolve(
        self, defaults: Mapping[str, Any] | None = None, experimental: Mapping[str, Any] | None = None
    ) -> _voice.Options:
        """The engine's options: its defaults, then ``defaults`` (``null`` turns off), then the fields set here."""
        known = {f.name for f in dataclasses.fields(_voice.Options)}
        merged: dict[str, Any] = {}
        for name, value in (defaults or {}).items():
            if name not in known:
                raise ScoreError(f"unknown option {name!r} in the voice's defaults")
            merged[name] = value
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is not None:
                merged[f.name] = None if value is OFF else value
        for name, value in (experimental or {}).items():
            if name not in _EXPERIMENTAL:
                raise ScoreError(f"unknown experimental option {name!r} (one of {', '.join(_EXPERIMENTAL)})")
            merged[name] = value
        tail = merged.get("tail")
        if tail is not None and not isinstance(tail, (bool, np.bool_)):  # "false" in a file would turn it on
            raise ScoreError(f"option tail: {tail!r} (true or false)")
        if "breaths" in merged and merged["breaths"] is None:  # breaths turned off: none
            merged["breaths"] = "none"
        return _voice.Options(**merged)
