"""The default mix stays as it is: its loudness, peak and balance by octave (tools/make_mix_golden.py)."""

import json
from pathlib import Path

import pytest

from hinase_toki.song import mix as mx
from hinase_toki.song import spec as sp

from mix_signal import fingerprint, signal

GOLDEN = Path(__file__).parent / "golden"


def test_the_default_mix_is_as_it_was():
    v, L, R = signal()
    got = fingerprint(mx.mix(v, L, R, dict(sp.MIX)))
    want = json.loads((GOLDEN / "mix_default.json").read_text())
    assert got["lufs"] == pytest.approx(want["lufs"], abs=0.02)
    assert got["peak"] == pytest.approx(want["peak"], abs=0.05)
    assert got["mid"] == pytest.approx(want["mid"], abs=0.05)
    assert got["side"] == pytest.approx(want["side"], abs=0.05)
