"""Speed of singing: real-time factor on a 30 s score, first-call latency, peak memory.

python tools/bench.py MODEL_DIR [--steps 40]
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

import hinase_toki as toki

GOLDEN = Path(__file__).resolve().parents[1] / "tests" / "golden"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for sub in ("acoustic", "variance", "vocoder"):
            (folder / sub).symlink_to((a.model / sub).resolve())
        (folder / "toki.json").write_text((GOLDEN / "toki.json").read_text(encoding="utf-8"), encoding="utf-8")
        one = toki.Score.load(GOLDEN / "a.txt")
        score = toki.Score(list(one) * 3, one.tempo)  # ~29 s
        t0 = time.perf_counter()
        voice = toki.load(folder, providers=["CPUExecutionProvider"])
        voice.sing(toki.Score.load(GOLDEN / "c.txt")[:3])
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        song = voice.sing(score)
        took = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1 / 1024)
    print(
        json.dumps(
            {
                "machine": f"{platform.system()} {platform.machine()}",
                "python": platform.python_version(),
                "seconds": round(song.seconds, 2),
                "rtf": round(took / song.seconds, 3),
                "first_call_s": round(first, 2),
                "peak_rss_mb": round(rss / 2**20, 1),
            }
        )
    )


if __name__ == "__main__":
    main()
