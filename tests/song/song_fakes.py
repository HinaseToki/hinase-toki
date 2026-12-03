"""Stand-in graphs for tests that sing (the engine itself is tested in the hinase-toki package)."""

import json

import numpy as np

from hinase_toki.song import _en as en


def _notes(*rows):
    return [en.Note(l, m, b) for l, m, b in rows]


class FakeSession:
    """Answers like the exported graphs: the pitch asked for, a quiet breath, a tone for the waveform."""

    calls = []

    def __init__(self, path):
        self.kind = path.name.split(".")[0]

    def run(self, _, f):
        FakeSession.calls.append((self.kind, f))
        if self.kind == "linguistic":
            n = f["tokens"].shape[1]
            return [np.zeros((1, n, 4), "float32"), np.zeros((1, n), bool)]
        if self.kind == "dur":
            return [np.ones((1, f["ph_midi"].shape[1]), "float32")]
        if self.kind == "pitch":
            return [f["pitch"] + 0.6]  # sung 60 cents sharp
        if self.kind == "variance":
            return [np.full(f["pitch"].shape, -20, "float32")] * 3
        if self.kind == "acoustic":
            return [np.zeros((1, f["f0"].shape[1], 128), "float32")]
        n = f["f0"].shape[1] * 512
        hz = np.repeat(f["f0"][0], 512)
        return [(0.3 * np.sin(2 * np.pi * np.cumsum(hz) / 44100))[None].astype("float32")]


def _fake_voice_dir(root, acoustic_bin0=0.0):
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
    ids = {p: i for i, p in enumerate(["AP", "SP", "cl", "N", "a", "k", "z", "e", "r", "t", "o"])}
    (root / "acoustic" / "x.phonemes.json").write_text(json.dumps(ids), encoding="utf-8")
    (root / "acoustic" / "dictionary-ja.txt").write_text(
        "か\tk a\nぜ\tz e\nら\tr a\nと\tt o\nあ\ta\n", encoding="utf-8"
    )
    return root


class TaggedSession(FakeSession):
    """FakeSession that also says which voice folder it belongs to; its acoustic graph can answer a set level."""

    bin0 = {}

    def __init__(self, path):
        super().__init__(path)
        self.owner = path.parent.parent.name

    def run(self, _, f):
        FakeSession.calls.append((f"{self.owner}:{self.kind}", f))
        if self.kind == "pitch" and self.owner == "melody":
            return [f["pitch"] - 0.4]
        if self.kind == "acoustic":
            m = np.zeros((1, f["f0"].shape[1], 128), "float32")
            m[..., 0] = TaggedSession.bin0.get(self.owner, 0.0)
            return [m]
        out = super().run(_, f)
        FakeSession.calls.pop()  # recorded once, under its tagged name
        return out
