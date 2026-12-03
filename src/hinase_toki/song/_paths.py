"""Where song making keeps its files and finds voices; a host (the maintainers' workshop) may set these."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

from ..hub import cache_dir

MODELS: dict[str, Path] = {}  # short voice names a host maps to export folders
DATA: Path | None = None
_FETCHED: dict[str, Path] = {}  # where the corrector keeps what it learnt (default: <TOKI_HOME>/song)


def work() -> Path:
    """The library's own folder for song making (``$TOKI_HOME/song``)."""
    return DATA or cache_dir() / "song"


def model_dir(name: str | os.PathLike[str] | None) -> Path | None:
    """An export folder: a name a host registered, a folder, or a Hugging Face voice (downloaded once)."""
    if not name:
        return None
    key = str(name)
    if key in MODELS:
        return Path(MODELS[key])
    p = Path(key)
    if p.is_absolute() or p.exists():
        return p
    if key not in _FETCHED:
        from ..errors import TokiError
        from ..hub import fetch

        try:
            _FETCHED[key] = fetch(key)
        except TokiError:  # not a voice anywhere: callers see a folder that does not exist
            return p
    return _FETCHED[key]


def python(_env: str = "main") -> str:
    """The interpreter takes are sung with (this one)."""
    return sys.executable


def env_vars(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a take's process."""
    return {**os.environ, **(extra or {})}
