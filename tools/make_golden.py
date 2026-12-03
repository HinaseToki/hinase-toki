"""Sings the golden scores with the workshop's engine: the package must sing them sample for sample the same.

    python tools/make_golden.py WORKSHOP_DIR MODEL_DIR [--out tests/golden]

Writes <score>.sha256 (of the float32 samples) and, untracked, <score>.npy for inspection. Settings: the
toki.json defaults and score rules of tests/golden/toki.json, seed 1, the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "tests" / "golden"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workshop", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    sys.path.insert(0, str(a.workshop))
    from ai.cover import score_rules as sr  # type: ignore[import-not-found]
    from ai.render import engine as en  # type: ignore[import-not-found]

    meta = json.loads((HERE / "toki.json").read_text(encoding="utf-8"))
    voice = en.Voice(a.model, seed=1)
    for f in sorted(HERE.glob("*.txt")):
        notes = en.read_score(f)
        tempo = en.score_tempo(f)
        sr.apply(notes, 60 / tempo, voice.kana_phonemes, meta["rules"], None)
        song = en.render(voice, notes, tempo, en.Options(**meta["defaults"]))
        y = np.asarray(song.audio, np.float32)
        (a.out / f"{f.stem}.sha256").write_text(hashlib.sha256(y.tobytes()).hexdigest() + "\n", encoding="utf-8")
        np.save(a.out / f"{f.stem}.npy", y)
        print(f.stem, len(y) / 44100, "s")


if __name__ == "__main__":
    main()
