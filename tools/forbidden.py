"""Fails when the repository mentions what stays private: workshop modules, cover song names, private paths.

python tools/forbidden.py [paths...]      # default: the repository
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

WORDS = [
    # workshop modules and paths
    r"music_video",
    r"lyric_video",
    r"thumbnail",
    r"mv_lyrics",
    r"\bmv_",
    r"kaggle",
    r"\bai\.train\b",
    r"build/covers",
    r"docs/design",
    r"HinaseToki_web",
    # cover projects of other people's songs
    r"\basuno\b",
    r"\binochi\b",
    r"\blostone\b",
    r"\bmelt\b",
    r"\bshinkai\b",
    r"\bshippai\b",
    r"\blize\d",
]
PATTERN = re.compile("|".join(WORDS), re.IGNORECASE)
SKIP_DIRS = {".git", ".venv", "dist", "build", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache"}
SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".txt", ".json", ".cfg", ".ini", ".sh"}


def hits(root: Path) -> list[str]:
    me = Path(__file__).resolve()
    files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
    out = []
    for f in files:
        if f.resolve() == me or f.suffix not in SUFFIXES or SKIP_DIRS & set(f.parts):
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            m = PATTERN.search(line)
            if m:
                out.append(f"{f}:{i}: {m.group()}")
    return out


def main(argv: list[str]) -> int:
    found = [h for p in (argv or ["."]) for h in hits(Path(p))]
    for h in found:
        print(h)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
