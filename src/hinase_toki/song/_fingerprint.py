"""An export folder's fingerprint: its file names, sizes and times (a replaced export sings again)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def fingerprint(export: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in Path(export).rglob("*") if p.is_file()):
        st = f.stat()
        h.update(f"{f.relative_to(export)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]
