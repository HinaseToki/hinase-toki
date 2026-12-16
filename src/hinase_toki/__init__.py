"""Hinase Toki: a Japanese singing voice.

>>> import hinase_toki as toki
>>> voice = toki.load("toki-1.5")                     # doctest: +SKIP
>>> voice.sing(toki.Score.load("score.txt")).save("vocal.wav")   # doctest: +SKIP

Importing the package does not load onnxruntime; the first :func:`load` does.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__all__ = [
    "OFF",
    "PhrasePlan",
    "Plan",
    "DownloadError",
    "LyricError",
    "MissingExtra",
    "Curve",
    "NotAVoice",
    "Note",
    "Score",
    "ScoreError",
    "SingOptions",
    "Song",
    "TokiError",
    "UnsupportedControl",
    "Voice",
    "VoiceInfo",
    "VoiceNotFound",
    "__version__",
    "load",
]

_WHERE = {
    "OFF": "options",
    "Plan": "plan",
    "PhrasePlan": "plan",
    "SingOptions": "options",
    "Curve": "score",
    "Note": "score",
    "Score": "score",
    "Song": "voice",
    "Voice": "voice",
    "VoiceInfo": "voice",
    "load": "voice",
    "DownloadError": "errors",
    "LyricError": "errors",
    "MissingExtra": "errors",
    "NotAVoice": "errors",
    "ScoreError": "errors",
    "TokiError": "errors",
    "UnsupportedControl": "errors",
    "VoiceNotFound": "errors",
}

if TYPE_CHECKING:
    from .errors import (
        DownloadError,
        LyricError,
        MissingExtra,
        NotAVoice,
        ScoreError,
        TokiError,
        UnsupportedControl,
        VoiceNotFound,
    )
    from .options import OFF, SingOptions
    from .plan import PhrasePlan, Plan
    from .score import Curve, Note, Score
    from .voice import Song, Voice, VoiceInfo, load


def __getattr__(name: str) -> Any:
    if name == "__version__":
        try:
            from ._version import __version__ as v
        except ImportError:  # a source checkout without a build
            v = "0.0.0"
        return v
    if name in _WHERE:
        value = getattr(importlib.import_module(f".{_WHERE[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'hinase_toki' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
