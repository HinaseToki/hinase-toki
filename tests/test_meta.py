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


def test_readme_names_the_default_voice():
    """The default voice is named in hub.LATEST; what a reader copies must sing with it."""
    import re
    from pathlib import Path

    from hinase_toki import hub

    root = Path(__file__).resolve().parents[1]
    files = [root / "README.md", root / "pyproject.toml"]
    named = {v for f in files for v in re.findall(r"toki-\d+\.\d+", f.read_text(encoding="utf-8"))}
    assert named == {hub.LATEST}


def test_the_api_check_passes_announced_breaks_and_stops_on_others(monkeypatch, tmp_path, capsys):
    """The release's API check: a break listed in docs/api-breaks.txt passes, any other stops the release."""
    import importlib.util
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("api_check", root / "tools" / "api_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.line("src/hinase_toki/song/spec.py:12: Spec.workers: Public object was removed") == (
        "song/spec.py: Spec.workers: Public object was removed"
    )
    listed = tmp_path / "breaks.txt"
    listed.write_text("# 15.1\nsong/spec.py: Spec.workers: Public object was removed\n", encoding="utf-8")
    monkeypatch.setattr(mod, "ANNOUNCED", listed)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    found = ["src/hinase_toki/song/spec.py:0: Spec.workers: Public object was removed"]

    def griffe(*a, **k):
        return subprocess.CompletedProcess(a, 1 if found else 0, "\n".join(found), "")

    monkeypatch.setattr(mod.subprocess, "run", griffe)
    assert mod.main(["v15.0"]) == 0
    found.append("src/hinase_toki/voice.py:0: Voice.sing(seed): Parameter was removed")
    assert mod.main(["v15.0"]) == 1 and "unannounced: voice.py: Voice.sing(seed)" in capsys.readouterr().out
    assert mod.announced() == {"song/spec.py: Spec.workers: Public object was removed"}
