"""toki check --ear: the words written down by a recogniser and counted against the lyrics (no recogniser here:
a fake one stands in)."""

import builtins
import sys

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki._audio import SR
from hinase_toki.errors import MissingExtra
from hinase_toki.song import ear

N = toki.Note


def test_text_is_compared_as_it_sounds():
    assert ear.normalize("キミは、そらへ!") == "きみわそらえ"  # katakana, particles as sung, marks dropped
    assert ear.normalize("つづく ぢめん") == "つずくじめん"
    assert ear.normalize("空へ") == "そらえ"  # kanji read (pykakasi)


def test_cer_counts_letters_wrong_over_letters_meant_and_is_capped():
    assert ear.cer("そらへ", "空へ") == 0.0
    assert ear.cer("あいうえ", "あいかえ") == pytest.approx(0.25)
    assert ear.cer("あいうえ", "あい") == pytest.approx(0.5)
    assert ear.cer("あい", "さくらさくらさくら") == 1.0  # a loop counts as every letter wrong, no worse
    assert ear.cer("", "") == 0.0


def test_lines_are_the_scores_notes_between_rests():
    score = toki.Score(
        [N("そ", 60, 1), N("ら", 62, 1), N("ー", 62, 1), N.rest(0.25), N("へ", 64, 1), N.rest(2), N("と", 60, 1)], 120
    )
    got = ear.lines(score)  # a quarter beat (0.125 s) of rest stays inside the line, a whole second ends it
    assert [x[2] for x in got] == ["そらへ", "と"]  # a held vowel (ー) adds no letter
    assert got[0][0] == 0.0 and got[0][1] == pytest.approx(2.125) and got[1][0] == pytest.approx(3.125)


def test_a_take_is_heard_line_by_line_and_the_worst_lines_named():
    score = toki.Score([N("そ", 60, 1), N("ら", 62, 1), N.rest(2), N("う", 64, 1), N("み", 64, 1)], 120)
    audio = np.zeros(int(3.5 * SR), np.float32)
    audio[: int(1.0 * SR)] = 0.1
    audio[int(2.0 * SR) :] = 0.3
    heard = []

    def fake(x):
        heard.append(x)
        return "空" if len(heard) == 1 else "うに"

    rep = ear.hear(audio, score, recognizer=fake)
    assert [r["cer"] for r in rep["lines"]] == [0.0, 0.5]
    assert rep["cer"] == pytest.approx(0.25) and [r["want"] for r in rep["worst"]] == ["うみ"]
    assert rep["worst"][0]["from"] == 2.0 and rep["worst"][0]["heard"] == "うに"
    assert all(x.dtype == np.float32 and abs(float(np.abs(x).max()) - 0.7) < 1e-3 for x in heard)  # each at one level
    assert len(heard[0]) == pytest.approx((1.0 + ear.MARGIN + 0.6) * ear.RATE, abs=2)  # 16 kHz, margin, padding
    assert ear.report(rep)[0].startswith("heard: CER 0.250 over 2 lines")
    assert ear.hear(audio, toki.Score([N.rest(4)], 120), recognizer=fake)["cer"] is None


def test_without_the_recogniser_the_extra_is_named(monkeypatch):
    real = builtins.__import__

    def no_whisper(name, *a, **k):
        if name == "faster_whisper":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_whisper)
    with pytest.raises(MissingExtra, match=r"hinase-toki\[listen\]"):
        ear.whisper()
