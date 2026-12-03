"""The score rules (hinase_toki.rules) with the song's lyrics given as a file (song.yaml `lyrics:`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .. import rules as _rules
from ..rules import DEVOICE, SAME, VOICELESS, devoice, long_notes, restore_sokuon  # noqa: F401
from . import _en as en


def apply(
    notes: list[en.Note],
    beat: float,
    read: Callable[[str], list[str]],
    settings: Mapping[str, Any],
    lyrics: Path | None = None,
) -> dict[str, int]:
    """The rules turned on in settings (sokuon, devoice, center_long, flat_long), in place."""
    text = Path(lyrics).read_text(encoding="utf-8") if lyrics is not None and Path(lyrics).exists() else None
    return _rules.apply(notes, beat, read, settings, text)
