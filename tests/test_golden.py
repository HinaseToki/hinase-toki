"""The package sings the golden scores sample for sample as the workshop's engine did (tools/make_golden.py).

Needs the original export: TOKI_TEST_MODEL=<folder with acoustic/ variance/ vocoder/>, the graphs with their random
nodes (workshop build/tools/onnx_jamerge2d). The Hugging Face export takes its noise as an input and sings differently
by design (CHANGELOG 14.2). CPU only, on macOS arm64 (where
the hashes were made: onnxruntime's float results differ by platform). The voice workflow sings with the real voice
everywhere else."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

import hinase_toki as toki

GOLDEN = Path(__file__).parent / "golden"
MODEL = os.environ.get("TOKI_TEST_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set TOKI_TEST_MODEL to an export folder")


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    folder = tmp_path_factory.mktemp("voice")
    for sub in ("acoustic", "variance", "vocoder"):
        (folder / sub).symlink_to(Path(MODEL, sub).resolve())
    (folder / "toki.json").write_text((GOLDEN / "toki.json").read_text(encoding="utf-8"), encoding="utf-8")
    # feel="plain": the goldens pin the voice alone, as the workshop engine sang it (the default performs since 17.0)
    return toki.load(folder, providers=["CPUExecutionProvider"], feel="plain")


@pytest.mark.parametrize("name", sorted(p.stem for p in GOLDEN.glob("*.txt")))
def test_sings_as_the_workshop_engine(voice, name):
    song = voice.sing(toki.Score.load(GOLDEN / f"{name}.txt"))
    y = np.asarray(song.audio, np.float32)
    want = (GOLDEN / f"{name}.sha256").read_text(encoding="utf-8").strip()
    if hashlib.sha256(y.tobytes()).hexdigest() != want and (GOLDEN / f"{name}.npy").exists():
        ref = np.load(GOLDEN / f"{name}.npy")
        assert len(y) == len(ref), (len(y), len(ref))
        assert np.array_equal(y, ref), float(np.abs(y - ref).max())
    assert hashlib.sha256(y.tobytes()).hexdigest() == want
