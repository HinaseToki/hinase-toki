"""Writes the default mix's fingerprint (tests/song/golden/mix_default.json): run it only when the default mix is
meant to change, and say why in the commit.

    python tools/make_mix_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "song"))


def main() -> None:
    from mix_signal import fingerprint, signal

    from hinase_toki.song import mix as mx
    from hinase_toki.song import spec as sp

    v, left, right = signal()
    out = ROOT / "tests" / "song" / "golden" / "mix_default.json"
    out.write_text(json.dumps(fingerprint(mx.mix(v, left, right, dict(sp.MIX))), indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
