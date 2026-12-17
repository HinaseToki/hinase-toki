"""How she sings a score, written into it."""

import pytest

import hinase_toki as toki
from hinase_toki.song import feel as fl

N = toki.Note


def _score():
    return toki.Score(
        [N("あ", 60, 1), N("い", 67, 2), N.rest(1), N.breath(0.25), N("う", 64, 0.5), N.rest(0.25), N("え", 65, 4)], 120
    )


def test_plain_changes_nothing_and_the_score_given_is_left_alone():
    s = _score()
    out = fl.shape(s, "plain")
    assert list(out) == list(s) and out.curves == {} and s.curves == {}


def test_a_manner_sets_level_air_lean_push_and_vibrato():
    out = fl.shape(_score(), "rock")
    dyn = dict(out.curves["dynamics"].points)
    assert out.curves["breathiness"].points[0][1] == pytest.approx(-0.2)
    assert max(dyn.values()) > 0.6 + 0.5  # the level, the lean toward the line's top and a push on the beat together
    held = [n for n in out if n.lyric in ("い", "え")]
    assert all(n.expr["vib"] == 0.2 and n.expr["vib_delay"] > 0 for n in held)
    assert "vib" not in next(n for n in out if n.lyric == "う").expr  # too short to open
    close = fl.shape(_score(), "close")
    assert all("vib" not in n.expr for n in close) and close.curves["breathiness"].points[0][1] == 0.5


def test_an_arc_moves_through_sections_and_marks_what_is_sung_out():
    out = fl.shape(_score(), "close", arc=[(0, 4, -2.0, -1.0, 1.0), (4, 9, 0.0, 1.0, 0.0, True)])
    pts = out.curves["dynamics"].points
    at = lambda t: min(pts, key=lambda p: abs(p[0] - t))[1]  # noqa: E731
    assert at(0.0) == pytest.approx(-2.0, abs=0.35) and at(1.75) < at(4.4)
    assert (
        "vib" in next(n for n in out if n.lyric == "え").expr
        and "vib" not in next(n for n in out if n.lyric == "い").expr
    )


def test_breaths():
    s = _score()
    assert [n.lyric for n in fl.breathe(s, "none")] == ["あ", "い", "", "う", "", "え"]
    few = fl.breathe(s, "few")  # only the 0.625 s rest has room (the old breath is part of it now)
    assert [n.lyric for n in few] == ["あ", "い", "", "AP", "う", "", "え"]
    assert sum(n.beats for n in few) == pytest.approx(sum(n.beats for n in s))
    cut = fl.breathe(s, "keep", cut=0.2)
    assert [n.lyric for n in cut] == ["あ", "い", "", "う", "", "え"]  # a 0.125 s breath is a cut, not a breath
    with pytest.raises(ValueError, match="breaths"):
        fl.breathe(s, "lots")
