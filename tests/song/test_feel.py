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


def _song():
    """Two verses (low, a note a beat) and two choruses (a sixth higher, two notes a beat), lines of 8 beats."""

    def line(midi, per_beat):
        return [N("ら", midi + (i % 3), 1 / per_beat) for i in range(6 * per_beat)] + [N.rest(2)]

    verse, chorus = line(60, 1) * 3, line(69, 2) * 3
    return toki.Score(verse + chorus + verse + chorus, 120)


def test_sections_finds_the_soft_and_the_sung_out_parts_from_the_score():
    parts = fl.sections(_song())
    assert [k for _, _, k in parts] == ["soft", "out", "soft", "out"]
    assert [(a, e) for a, e, _ in parts] == [(0, 24), (24, 48), (48, 72), (72, 96)]
    flat = toki.Score([N("ら", 64, 1), N.rest(1)] * 12, 120)
    assert fl.sections(flat) == [(0.0, 24.0, "mid")] and fl.arc(flat, "bright") == []
    assert fl.sections(toki.Score([], 120)) == []
    short = _song()[:60]  # one verse and one chorus, 12 s each: a short score has short parts
    assert fl.sections(toki.Score(list(short), 120)) == [(0.0, 24.0, "soft"), (24.0, 48.0, "out")]
    two = toki.Score(list(_song()[:14]), 120)  # two lines alike: one part, never "sung out" all through
    assert [k for _, _, k in fl.sections(two)] == ["mid"]


def test_the_automatic_arc_is_under_and_airy_where_soft_over_and_clean_where_sung_out():
    arc = fl.arc(_song(), "lead")
    soft, out = arc[0], arc[1]
    assert soft[2] < soft[3] < 0 < out[2] < out[3] and soft[4] > 0 > out[4] and (soft[5], out[5]) == (False, True)
    shaped = fl.shape(_song(), "bright")  # a new manner: the arc is found
    same = lambda a, b: list(a) == list(b) and a.curves == b.curves  # noqa: E731
    assert same(shaped, fl.shape(_song(), "bright", arc="auto")) and not same(
        shaped, fl.shape(_song(), "bright", arc=[])
    )
    dyn, air = shaped.curves["dynamics"].points, shaped.curves["breathiness"].points
    at = lambda pts, t: min(pts, key=lambda p: abs(p[0] - t))[1]  # noqa: E731
    assert at(dyn, 6.0) < at(dyn, 18.0) and at(air, 6.0) > at(air, 18.0)  # verse at 6 s, chorus at 18 s
    assert same(fl.shape(_song(), "lead"), fl.shape(_song(), "lead", arc=[]))  # the old manners: as before
    assert not same(fl.shape(_song(), "lead", arc="auto"), fl.shape(_song(), "lead"))
    with pytest.raises(ValueError, match="auto"):
        fl.shape(_song(), "lead", arc="wide")


def test_the_new_manners_differ_as_they_say():
    held = toki.Score([N("あ", 67, 4), N.rest(1), N("あ", 65, 1)], 120)
    bright, sweet, clear = (fl.shape(held, m) for m in ("bright", "sweet", "clear"))
    assert bright[0].expr["vib"] > sweet[0].expr["vib"] > 0 and "vib" not in clear[0].expr
    air = lambda sc: sc.curves["breathiness"].points[0][1]  # noqa: E731
    assert air(sweet) > 0 > air(bright) > air(clear)


def test_bake_writes_the_curves_on_the_notes_for_a_file_without_curves(tmp_path):
    shaped = fl.shape(_song(), "sweet")
    baked = fl.bake(shaped)
    assert baked.curves == {} and "dynamics" in shaped.curves  # the score given keeps its curves
    verse, chorus = baked[2], baked[30]
    assert verse.expr["dyn"] < chorus.expr.get("dyn", 0.0) and verse.expr["br"] > chorus.expr.get("br", 0.0)
    baked.save(tmp_path / "s.txt")
    again = toki.Score.load(tmp_path / "s.txt")
    assert again[2].expr == verse.expr and again[30].expr == chorus.expr
    own = toki.Score([N("あ", 60, 2, dyn=-1.0)], 120)
    own.curves["dynamics"] = toki.Curve([(0, 2.0)], unit="dB")
    own.curves["pitch"] = toki.Curve([(0, 10.0)], unit="cents")
    out = fl.bake(own)
    assert out[0].expr["dyn"] == 1.0 and list(out.curves) == ["pitch"]  # added to the note's own; other lanes stay
