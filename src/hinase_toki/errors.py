"""Exceptions. Every error the library raises on purpose is a :class:`TokiError`."""

from __future__ import annotations

__all__ = [
    "DownloadError",
    "LyricError",
    "MissingExtra",
    "ScoreError",
    "TokiError",
    "UnsupportedControl",
    "VoiceNotFound",
]


class TokiError(Exception):
    """Base class of the library's errors."""


class ScoreError(TokiError, ValueError):
    """A score, a score file or a curve that cannot be sung as given."""


class LyricError(ScoreError):
    """A lyric the voice has no reading for."""


class VoiceNotFound(TokiError, FileNotFoundError):
    """No voice by that name or at that path."""


class DownloadError(TokiError, OSError):
    """A voice could not be downloaded."""


class UnsupportedControl(ScoreError):
    """An expression or curve the voice does not take (see ``Voice.info.controls``)."""


class MissingExtra(TokiError, ImportError):
    """A feature that needs an optional dependency, with the ``pip install`` line that adds it."""

    def __init__(self, feature: str, extra: str) -> None:
        super().__init__(f'{feature} needs an optional dependency: pip install "hinase-toki[{extra}]"')
        self.extra = extra
