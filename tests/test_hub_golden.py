"""What a voice from Hugging Face sings, pinned per platform (tools/pin_voice.py).

The pins are checked only with TOKI_HUB_GOLDEN=1 (they sing with the real voice, from the cache or downloaded);
the tool itself is checked always, on made-up hashes."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "tests" / "golden" / "hub"


def _tool():
    spec = importlib.util.spec_from_file_location("pin_voice", ROOT / "tools" / "pin_voice.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(os.environ.get("TOKI_HUB_GOLDEN") != "1", reason="set TOKI_HUB_GOLDEN=1 to sing the hub voices")
@pytest.mark.parametrize("voice", sorted(p.stem for p in PINS.glob("*.json")))
def test_a_hub_voice_sings_as_pinned(voice):
    tool = _tool()
    name, release, got = tool.sing(voice)
    pins = json.loads((PINS / f"{name}.json").read_text(encoding="utf-8"))
    key = f"{release} {tool.where()}"
    if key not in pins:
        pytest.skip(f"no pin for {key}: python tools/pin_voice.py --voice {voice} --write records it")
    assert got == pins[key]


def test_pin_voice_writes_compares_and_says_when_a_platform_has_no_pin(monkeypatch, tmp_path, capsys):
    tool = _tool()
    takes = {"plain": "a" * 64, "performed": "b" * 64}
    monkeypatch.setattr(tool, "PINS", tmp_path)
    monkeypatch.setattr(tool, "sing", lambda voice: ("toki-9.9", "v99.0", dict(takes)))
    assert tool.main(["--voice", "toki-9.9"]) == 2 and "--write records it" in capsys.readouterr().out
    assert tool.main(["--voice", "toki-9.9", "--write"]) == 0
    pins = json.loads((tmp_path / "toki-9.9.json").read_text(encoding="utf-8"))
    assert pins == {f"v99.0 {tool.where()}": takes}
    assert tool.main(["--voice", "toki-9.9"]) == 0
    takes["performed"] = "c" * 64
    assert tool.main(["--voice", "toki-9.9"]) == 1 and "DIFFERS: performed" in capsys.readouterr().out
