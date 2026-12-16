"""No unannounced break of the public API since the last release.

python tools/api_check.py PREVIOUS_TAG

Runs `griffe check` against the tag and fails on any break that docs/api-breaks.txt does not list. A break made on
purpose is announced there (one line as this tool prints it, under the version that makes it) and in the
CHANGELOG; anything else stops the release.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOUNCED = ROOT / "docs" / "api-breaks.txt"


def line(raw: str) -> str:
    """A griffe finding without its checkout path and line number: `song/spec.py: Spec.workers: ... removed`."""
    return re.sub(r":\d+: ", ": ", raw.strip().replace("\\", "/").removeprefix("src/hinase_toki/"), count=1)


def announced() -> set[str]:
    rows = ANNOUNCED.read_text(encoding="utf-8").splitlines() if ANNOUNCED.exists() else []
    return {r.strip() for r in rows if r.strip() and not r.lstrip().startswith("#")}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    run = subprocess.run(
        [sys.executable, "-m", "griffe", "check", "hinase_toki", "-s", "src", "-a", argv[0]],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    found = [line(r) for r in (run.stdout + run.stderr).splitlines() if r.strip()]
    if run.returncode not in (0, 1):
        print("\n".join(found), file=sys.stderr)
        return run.returncode
    known = announced()
    new = [f for f in found if f not in known]
    print(f"{len(found)} breaks since {argv[0]}, {len(found) - len(new)} announced in {ANNOUNCED.relative_to(ROOT)}")
    for f in new:
        print("unannounced:", f)
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
