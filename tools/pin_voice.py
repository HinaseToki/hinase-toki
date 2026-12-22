"""Pins what a voice from Hugging Face sings: the sha256 of its samples, per platform and onnxruntime.

    python tools/pin_voice.py [--voice toki-1.6] [--write]

Sings tests/golden/b.txt on the CPU, seed 1, twice: the voice alone (feel plain) and performed (the default), and
compares the hashes with tests/golden/hub/<voice>.json. --write records this platform's. Exit 1 when a pin
differs, 2 when this platform has none yet. The same voice, score, seed, platform and onnxruntime give the same
samples (an export that takes its noise as an input), so a changed hash is a changed sound.

Opt-in in the tests: TOKI_HUB_GOLDEN=1 pytest tests/test_hub_golden.py (the voice must be in the cache, or
downloadable). onnxruntime's float results differ by platform and version: a pin holds only where it was made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT / "tests" / "golden" / "b.txt"
PINS = ROOT / "tests" / "golden" / "hub"
TAKES = {"plain": "plain", "performed": None}


def where() -> str:
    """This platform and onnxruntime: `linux-x86_64-onnxruntime1.20.1`."""
    import onnxruntime

    return f"{sys.platform}-{platform.machine().lower()}-onnxruntime{onnxruntime.__version__}"


def sing(voice: str) -> tuple[str, str, dict[str, str]]:
    """(voice name, its release, {take: sha256 of the float32 samples})."""
    import hinase_toki as toki

    v = toki.load(voice, providers=["CPUExecutionProvider"])
    score = toki.Score.load(SCORE)
    hashes = {}
    for take, feel in TAKES.items():
        y = np.asarray(v.sing(score, seed=1, feel=feel).audio, np.float32)
        hashes[take] = hashlib.sha256(y.tobytes()).hexdigest()
    return v.info.name, v.info.release, hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voice", default="latest", help="a voice name or folder (default: latest)")
    ap.add_argument("--write", action="store_true", help="record this platform's hashes")
    a = ap.parse_args(argv)
    name, release, got = sing(a.voice)
    path = PINS / f"{name}.json"
    pins = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = f"{release} {where()}"
    for take, h in got.items():
        print(f"{name} {key} {take}: {h}")
    if a.write:
        pins[key] = got
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(sorted(pins.items())), indent=1) + "\n", encoding="utf-8")
        print(f"written: {path}")
        return 0
    if key not in pins:
        print(f"no pin for {key} in {path} (--write records it)")
        return 2
    moved = [take for take, h in got.items() if pins[key].get(take) != h]
    for take in moved:
        print(f"DIFFERS: {take} (pinned {pins[key].get(take)})")
    return 1 if moved else 0


if __name__ == "__main__":
    raise SystemExit(main())
