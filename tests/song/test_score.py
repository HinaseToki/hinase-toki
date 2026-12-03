"""Rule-based note scores for cover-run (ai/cover/score.py)."""

import numpy as np
import pytest

from hinase_toki.song import judge as jd
from hinase_toki.song import score as sc
from test_cover import SR, tone


def test_badness_follows_the_rules_at_their_edges():
    raw = np.array([[0.11, 0.15, -4.3, 0.7, 6, 40, -6], [0.61, 0.30, -6.8, 0.3, 0, 120, -14]])
    assert np.allclose(sc.badness(raw), [[0] * 7, [1] * 7])


def test_one_broken_item_breaks_the_note_and_weights_soften_the_rest():
    b = np.zeros((2, 7))
    b[0, 0] = 1
    b[1, 6] = 1
    assert np.allclose(sc.note_bad(b), [1, 0.5])


def test_phrase_bad_counts_notes_and_adds_up_to_two_for_naturalness():
    nb = np.array([0.2, 0.1])
    assert sc.phrase_bad(nb, 4.0) == pytest.approx(0.3) and sc.phrase_bad(nb, 2.0) == pytest.approx(2.3)
    assert sc.phrase_bad(nb, None) == pytest.approx(0.3)
    assert sc.passes(nb, 0.3) and not sc.passes(np.array([0.6]), 0.6) and not sc.passes(nb, 0.6)


def test_unknown_raw_values_count_as_half_bad():
    assert np.allclose(sc.badness(np.full((1, 7), np.nan)), 0.5)


def test_gop_is_zero_for_the_expected_phoneme_and_negative_for_another():
    classes = ["a", "k", "SP"]
    logp = np.log(np.array([[0.9, 0.05, 0.05]] * 10 + [[0.1, 0.8, 0.1]] * 10))
    g = sc.gop(logp, [["a", 0, 0.1], ["a", 0.1, 0.2]], classes)
    assert g[0] == pytest.approx(0) and g[1] < -1.5


def test_hiss_counts_the_noise_at_a_note_start():
    notes = [jd.Sung("さ", 69, 0.5, 0.6), jd.Sung("ら", 69, 1.5, 0.6)]
    y = tone(notes, 2.5)
    a = int(0.5 * SR)
    y[a : a + int(0.1 * SR)] = 0.3 * np.random.default_rng(0).standard_normal(int(0.1 * SR))
    h = sc.hiss_ms(y, SR, notes)
    assert 60 <= h[0] <= 130 and h[1] < 20


def test_measure_without_ears_leaves_timing_and_pronunciation_unknown():
    notes = [jd.Sung("ら", 69, 0.3, 0.5), jd.Sung("ら", 72, 1.0, 0.5)]
    raw = sc.measure(tone(notes, 2.0), SR, notes, [["r", "a"], ["r", "a"]], None, None)
    assert raw.shape == (2, 7) and np.isnan(raw[:, 1:3]).all() and np.isfinite(raw[:, [0, 3, 4, 5, 6]]).all()
    assert raw[0, 0] < 0.1


class FewFrames:
    def logp(self, y, sr):
        return np.log(np.full((2, 3), 1 / 3))


def test_a_phrase_the_aligner_cannot_fit_gets_half_bad_pronunciation(monkeypatch):
    notes = [jd.Sung("ら", 69, 0.3, 0.5), jd.Sung("ら", 72, 1.0, 0.5), jd.Sung("ら", 74, 1.6, 0.3)]
    raw = sc.measure(tone(notes, 2.2), SR, notes, [["r", "a"]] * 3, None, FewFrames())
    assert np.isnan(raw[:, 2]).all() and np.allclose(sc.badness(raw)[:, 2], 0.5)


class Flat:
    def logp(self, y, sr):
        from hinase_toki.song import _align as aligner

        return np.log(np.full((int(len(y) / sr / aligner.FRAME), len(aligner.CLASSES)), 1 / len(aligner.CLASSES)))


def test_an_aligned_phrase_gets_timing_and_pronunciation():
    notes = [jd.Sung("ら", 69, 0.3, 0.5), jd.Sung("か", 72, 1.0, 0.5)]
    raw = sc.measure(tone(notes, 2.0), SR, notes, [["r", "a"], ["k", "a"]], [0.3, 1.0], Flat())
    assert np.isfinite(raw[:, 1]).all() and np.allclose(raw[:, 2], 0)


def test_pause_segments_from_the_aligner_do_not_shift_the_notes(monkeypatch):
    from hinase_toki.song import _align as aligner

    notes = [jd.Sung("ら", 69, 0.3, 0.5), jd.Sung("か", 72, 1.0, 0.5)]
    segs = [["AP", 0, 0.25], ["r", 0.25, 0.3], ["a", 0.3, 0.8], ["SP", 0.8, 0.9], ["k", 0.9, 1.0], ["a", 1.02, 1.5]]
    monkeypatch.setattr(aligner, "align", lambda logp, ph, total, *a, **k: (segs, 0.0))
    raw = sc.measure(tone(notes, 2.0), SR, notes, [["r", "a"], ["k", "a"]], [0.3, 1.0], Flat())
    assert raw[0, 1] == pytest.approx(0) and raw[1, 1] == pytest.approx(0.02)
