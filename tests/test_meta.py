"""The repository itself: nothing private in it."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_forbidden_words_absent():
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "forbidden.py"), str(ROOT)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout


def test_forbidden_words_are_found(tmp_path):
    (tmp_path / "x.py").write_text("# from the " + "kag" + "gle run\n", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "forbidden.py"), str(tmp_path)], capture_output=True, text=True
    )
    assert r.returncode == 1 and "kag" + "gle" in r.stdout
