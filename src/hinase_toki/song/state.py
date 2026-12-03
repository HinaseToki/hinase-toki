"""cover-run's saved work (cover/run/): one JSON per phrase and its candidates' audio, keyed by what they were
made from, so a run that stops is continued and a changed phrase alone is sung again."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, default=str, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Store:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _json(self, phrase: int) -> Path:
        return self.folder / f"phrase_{phrase:03d}.json"

    def get(self, phrase: int) -> dict | None:
        f = self._json(phrase)
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def put(self, phrase: int, data: dict) -> None:
        tmp = self._json(phrase).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._json(phrase))

    def cand_path(self, phrase: int, n: int) -> Path:
        return self.folder / f"cand_{phrase:03d}_{n}.npy"
