"""Extension points for a host that runs parts of song making elsewhere (e.g. on a cloud GPU).

hear_remote(spec, wavs, segs, texts, sang) -> {take: scored}: transcribe takes away from this process when
``listen.remote`` is on. spec_raw(raw) -> raw: rewrite a song.yaml's settings before they are read.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

hear_remote: Callable[..., dict[str, Any]] | None = None
spec_raw: Callable[[dict[str, Any]], dict[str, Any]] | None = None
report_lang: str = "en"  # "ko": reports in Korean (the workshop sets it)
