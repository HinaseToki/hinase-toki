"""A mix as numbers: loudness, range, crest, and per octave the middle's level and how wide it is."""

import json

import numpy as np
import pytest

from hinase_toki._audio import SR, write_wav
from hinase_toki.song import master as ms
from hinase_toki.song import profile as pf


def _sine(hz, seconds=4.0, amp=0.3):
    return amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR)


def _noise(seconds, amp, seed=0):
    return amp * np.random.default_rng(seed).standard_normal((int(seconds * SR), 2))


def test_a_tone_on_one_side_reads_as_wide_in_its_band_only():
    low, high = _sine(100), _sine(1000)
    p = pf.measure(np.stack([low + high, low], 1))
    assert p.side[pf.CENTRES.index(1000)] == pytest.approx(0, abs=0.5)  # left only: side as loud as mid
    assert p.side[pf.CENTRES.index(125)] < -40


def test_mid_levels_sum_to_the_whole():
    p = pf.measure(_noise(4, 0.1))
    assert 10 * np.log10(sum(10 ** (m / 10) for m in p.mid)) == pytest.approx(0, abs=0.1)


def test_lra_of_a_steady_noise_is_near_zero_and_of_two_levels_their_distance():
    assert ms.lra(_noise(20, 0.1)) < 0.5
    two = np.concatenate([_noise(20, 0.03), _noise(20, 0.03 * 10**0.5, seed=1)])
    assert ms.lra(two) == pytest.approx(10, abs=1)


def test_crest_of_a_sine_is_three_db():
    x = _sine(440, 12.0)
    assert ms.crest(np.stack([x, x], 1)) == pytest.approx(3.01, abs=0.1)


def test_compare_marks_what_is_over_its_limit():
    want = pf.load("band")
    got = pf.Profile("x", -15.0, want.lra, want.crest, [m + 2 for m in want.mid], list(want.side), want.corr)
    rows = {r["what"]: r for r in pf.compare(got, want)}
    assert rows["lufs"]["over"] and rows["lufs"]["diff"] == pytest.approx(-3.0)
    assert not rows["mid 1000 Hz"]["over"] and rows["mid 1000 Hz"]["diff"] == pytest.approx(2.0)
    assert not rows["lra"]["over"] and not rows["side 1000 Hz"]["over"]


def test_silence_and_a_very_short_sound_measure_without_nan():
    for x in (np.zeros((SR, 2)), np.zeros((1000, 2)), np.zeros((0, 2))):
        p = pf.measure(x)
        assert p.lufs == float("-inf")
        assert np.isfinite(p.mid).all() and np.isfinite(p.side).all() and np.isfinite([p.lra, p.crest, p.corr]).all()
        assert all(isinstance(r["over"], bool) for r in pf.compare(p, pf.load("band")))


def test_a_mono_file_is_measured_as_the_same_on_both_sides(tmp_path, monkeypatch, capsys):
    write_wav(tmp_path / "ref.wav", _noise(3, 0.1)[:, 0].astype(np.float32))
    monkeypatch.setattr("sys.argv", ["toki song profile", str(tmp_path / "ref.wav"), "-o", str(tmp_path / "p.json")])
    pf.main()
    p = pf.load(tmp_path / "p.json")
    assert max(p.side) <= -60 and p.name == "ref"
    assert set(json.loads((tmp_path / "p.json").read_text())) == {"name", "lufs", "lra", "crest", "mid", "side", "corr"}


def test_the_band_profile_ships():
    p = pf.load("band")
    assert p.lufs == -12.0 and len(p.mid) == len(p.side) == len(pf.CENTRES)


def test_an_unknown_profile_names_the_file():
    with pytest.raises(FileNotFoundError, match="nope"):
        pf.load("nope")


def test_a_broken_profile_names_its_file(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        pf.load(tmp_path / "bad.json")
    (tmp_path / "short.json").write_text('{"name": "x", "lufs": -12}', encoding="utf-8")
    with pytest.raises(ValueError, match="short.json"):
        pf.load(tmp_path / "short.json")


def test_a_bottom_narrower_than_the_profile_is_not_marked():
    want = pf.load("band")
    low = pf.CENTRES.index(63)
    narrow = pf.Profile("x", want.lufs, want.lra, want.crest, list(want.mid), [s - 30 for s in want.side], want.corr)
    rows = {r["what"]: r for r in pf.compare(narrow, want)}
    assert not rows["side 63 Hz"]["over"] and rows["side 63 Hz"]["diff"] == pytest.approx(
        -30
    )  # in the middle: as meant
    assert rows["side 1000 Hz"]["over"]  # higher up, narrower than wanted is a difference
    wide = pf.Profile("x", want.lufs, want.lra, want.crest, list(want.mid), [s + 8 for s in want.side], want.corr)
    assert {r["what"]: r for r in pf.compare(wide, want)}["side 63 Hz"]["over"] and low == 1
