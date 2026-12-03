import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

TOKI_JSON = {
    "name": "toki-test",
    "sample_rate": 44100,
    "license": "CC-BY-NC-SA-4.0",
    "defaults": {
        "steps": 40,
        "vsteps": 20,
        "vowel_share": 0.46,
        "floor": 2,
        "center": None,
        "vibrato": True,
        "attack": 0.08,
        "hold": 0,
        "vowel_br": -3,
        "high": None,
        "high_br": -6,
        "high_floor": 2,
    },
    "rules": {"sokuon": True, "devoice": -30.0, "devoice_br": 6.0, "center_long": 0.4, "flat_long": 1.0},
}


class StandIn:
    """Answers like the exported graphs: the pitch asked for, a quiet breath, a tone for the waveform."""

    calls: list = []

    def __init__(self, path):
        self.kind = path.name.split(".")[0]

    def run(self, _, f):
        StandIn.calls.append((self.kind, f))
        if self.kind == "linguistic":
            n = f["tokens"].shape[1]
            return [np.zeros((1, n, 4), "float32"), np.zeros((1, n), bool)]
        if self.kind == "dur":
            return [np.ones((1, f["ph_midi"].shape[1]), "float32")]
        if self.kind == "pitch":
            return [f["pitch"] + 0.2]
        if self.kind == "variance":
            return [np.full(f["pitch"].shape, -20, "float32")] * 3
        if self.kind == "acoustic":
            return [np.zeros((1, f["f0"].shape[1], 128), "float32")]
        hz = np.repeat(f["f0"][0], 512)
        return [(0.3 * np.sin(2 * np.pi * np.cumsum(hz) / 44100))[None].astype("float32")]


def make_voice_dir(root: Path, toki_json: dict | None = TOKI_JSON) -> Path:
    for d, names in (
        ("acoustic", ["acoustic.onnx"]),
        ("vocoder", ["vocoder.onnx"]),
        (
            "variance",
            ["linguistic.x.linguistic.onnx", "dur.x.dur.onnx", "pitch.x.pitch.onnx", "variance.x.variance.onnx"],
        ),
    ):
        (root / d).mkdir(parents=True)
        for n in names:
            (root / d / n).write_bytes(b"")
    ids = {
        p: i for i, p in enumerate(["AP", "SP", "cl", "N", "a", "k", "z", "e", "r", "t", "o", "u", "s", "w", "n", "b"])
    }
    (root / "acoustic" / "x.phonemes.json").write_text(json.dumps(ids))
    (root / "acoustic" / "dictionary-ja.txt").write_text(
        "か\tk a\nぜ\tz e\nら\tr a\nと\tt o\nあ\ta\nく\tk u\nわ\tw a\nて\tt e\nな\tn a\nす\ts u\nぼ\tb o\n",
        encoding="utf-8",
    )
    if toki_json is not None:
        (root / "toki.json").write_text(json.dumps(toki_json))
    return root


@pytest.fixture
def voice_dir(tmp_path):
    StandIn.calls = []
    return make_voice_dir(tmp_path / "voice")


@pytest.fixture
def voice(voice_dir):
    from hinase_toki.voice import Voice

    return Voice(voice_dir, _session=StandIn)
