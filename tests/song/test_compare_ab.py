"""The blind A/B plays both versions at the same loudness: the louder one does not win for being louder."""

import json

import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song import compare as cp
from hinase_toki.song import master as ms
from hinase_toki.song import spec as sp


def _song(tmp_path):
    (tmp_path / "song.yaml").write_text("name: t\nscore: s.txt\ntempo: 120\n", encoding="utf-8")
    s = sp.load(tmp_path / "song.yaml")
    s.work.mkdir()
    a = {"version": "v1", "spans": [[1.0, 4.0]], "notes": {"faults": 1.0}, "listen_here": []}
    quiet = 0.05 * np.random.default_rng(1).standard_normal((6 * SR, 2))
    return s, a, {**a, "version": "v2"}, quiet, quiet * 2


def _clips(wav):
    x = ms.read(wav)
    n = int(3.8 * SR)  # one clip: 0.3 s before the phrase, the phrase, 0.5 s after
    return x[:n], x[n + int(0.4 * SR) : 2 * n + int(0.4 * SR)]


def test_ab_plays_both_versions_at_the_same_loudness(tmp_path):
    s, a, b, quiet, loud = _song(tmp_path)
    wav, key = cp.ab(s, a, b, n=1, audio=lambda r: quiet if r is a else loud)
    first, second = _clips(wav)
    assert abs(ms.lufs(first) - ms.lufs(second)) < 0.3
    assert json.loads(key.read_text())[0]["matched_lufs"] == pytest.approx(ms.lufs(quiet), abs=0.1)


def test_ab_can_leave_the_levels_alone(tmp_path):
    s, a, b, quiet, loud = _song(tmp_path)
    wav, key = cp.ab(s, a, b, n=1, audio=lambda r: quiet if r is a else loud, match=False)
    first, second = _clips(wav)
    assert abs(ms.lufs(first) - ms.lufs(second)) == pytest.approx(6.0, abs=0.5)
    assert "matched_lufs" not in json.loads(key.read_text())[0]


def test_ab_with_a_silent_version_changes_nothing(tmp_path):
    s, a, b, quiet, _ = _song(tmp_path)
    wav, key = cp.ab(s, a, b, n=1, audio=lambda r: quiet if r is a else np.zeros_like(quiet))
    assert "matched_lufs" not in json.loads(key.read_text())[0]
    assert np.isfinite(ms.read(wav)).all()
