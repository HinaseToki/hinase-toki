"""The ranges a voice's inputs stay in (hinase_toki._limits): a style's clamp, the warning for a score that leaves
the trained range, and the note from which a voice no longer holds its pitch."""

import json
import logging

import numpy as np
import pytest

import hinase_toki as toki
from fakes import TOKI_JSON, StandIn, make_voice_dir
from hinase_toki import _limits
from hinase_toki.voice import Voice

N = toki.Note


def test_a_style_s_values_are_clamped_key_by_key():
    got = _limits.clamp({"br": 9.0, "voi": 2.0, "ten": 1.5, "gen": -0.5, "vel": 2.0, "vs": 0.3, "shift": 120.0})
    assert got == {"br": 6.0, "voi": 0.0, "ten": 0.0, "gen": -0.12, "vel": 1.3, "vs": 0.08, "shift": 0.0}
    low = _limits.clamp({"br": -9.0, "voi": -20.0, "ten": -9.0, "vel": 0.1, "sib": -9.0, "drive": 2.0, "atk": -3.0})
    assert low == {"br": -6.0, "voi": -6.0, "ten": -6.0, "vel": 0.8, "sib": -4.0, "drive": 0.6, "atk": -1.0}
    inside = {"br": -3.0, "voi": -1.0, "gen": 0.08, "ten": -2.0, "vel": 1.2, "vs": 0.05, "pres": 2.0, "asp": -3.0}
    assert _limits.clamp(inside) == inside  # what is inside stays as written
    assert _limits.clamp({"dyn": -40.0, "vib": 3.0}) == {"dyn": -40.0, "vib": 3.0}  # no limit: not a style's to clamp


def test_tension_and_voicing_are_never_raised_by_a_style():
    assert _limits.STYLE["ten"][1] == 0.0 and _limits.STYLE["voi"][1] == 0.0
    assert all(_limits.clamp({"ten": x})["ten"] <= 0.0 for x in (0.1, 1.0, 6.0))


def test_the_harmonic_gains_stay_within_six_db_together_and_keep_their_balance():
    got = _limits.clamp({"pres": 9.0, "press": 4.0, "body": 4.0, "asp": 6.0})
    assert got["pres"] == got["press"] == got["body"] == pytest.approx(2.0) and got["asp"] == 6.0  # 12 dB -> 6
    cut = _limits.clamp({"pres": -4.0, "press": -4.0, "shine": -1.0})
    assert sum(cut.values()) == pytest.approx(-6.0) and cut["pres"] / cut["shine"] == pytest.approx(4.0)
    assert _limits.clamp({"pres": 4.0, "press": -4.0}) == {"pres": 4.0, "press": -4.0}  # they cancel: 0 dB together


def test_only_what_was_added_to_the_voice_s_own_curve_is_out_of_range():
    own = np.full((1, 50), -30.0, np.float32)
    assert _limits.beyond("breathiness", own, own) is None
    assert _limits.beyond("breathiness", own + 9.0, own) is None  # -21 dB: inside
    assert _limits.beyond("breathiness", own + 12.0, own) == (-18.0, -18.0)
    assert _limits.beyond("voicing", own - 70.0, own) == (-100.0, -100.0)
    hot = np.full((1, 50), -5.0, np.float32)  # a voice that predicts outside the range by itself: not the score's
    assert _limits.beyond("breathiness", hot, hot) is None and _limits.beyond("breathiness", hot - 3.0, hot) is None
    assert _limits.beyond("breathiness", hot + 1.0, hot) == (-4.0, -4.0)
    ten = np.zeros((1, 50), np.float32)
    assert _limits.beyond("tension", ten + 2.5, ten) is None and _limits.beyond("tension", ten - 4.0, ten) is None
    assert _limits.beyond("tension", ten + 3.0, ten) == (3.0, 3.0) and _limits.beyond("tension", ten - 4.5, ten)


def _warned(caplog):
    return [r.getMessage() for r in caplog.records if "trained" in r.getMessage()]


def test_a_score_that_leaves_the_trained_range_is_sung_as_written_with_one_warning(voice, caplog):
    notes = [N("か", 69, 2, br=30), N("ら", 71, 2), N.rest(3), N("と", 67, 1, br=30), N("あ", 69, 3), N.rest(2)]
    score = toki.Score(notes, 120)
    StandIn.calls = []
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        song = voice.sing(score)
    said = _warned(caplog)
    assert len(song.phrases) == 2 and len(said) == 1  # two phrases leave it: said once
    assert said[0].startswith("breathiness reaches") and "-96 to -20" in said[0] and "sung as written" in said[0]
    given = [f["breathiness"] for k, f in StandIn.calls if k == "acoustic"]
    assert max(float(g.max()) for g in given) == pytest.approx(-20 + 30 - 3)  # nothing clamped (vowel_br -3)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        voice.sing(score)
    assert len(_warned(caplog)) == 1  # the next render says it again, once


def test_a_score_inside_the_range_and_the_engine_s_own_shaping_say_nothing(voice, caplog):
    score = toki.Score([N("か", 69, 2, br=-10, voi=-30), N("ら", 84, 2), N.rest(1)], 120)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        voice.sing(score)
        voice.sing(score, options=toki.SingOptions(floor=1, high=80, vowel_br=-12))
    assert _warned(caplog) == []


def test_a_curve_over_the_song_that_leaves_the_range_is_warned_of_too(voice, caplog):
    score = toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(1)], 120)
    score.curves["voicing"] = toki.Curve([(0.0, 15.0)], unit="dB")
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        voice.sing(score)
    assert [m.split()[0] for m in _warned(caplog)] == ["voicing"]


def _named(root, name):
    return Voice(make_voice_dir(root, {**TOKI_JSON, "name": name}), feel="plain", _session=StandIn)


def test_the_note_a_voice_fails_from():
    assert _limits.note_name(84) == "C6" and _limits.note_name(69) == "A4" and _limits.note_name(61) == "C#4"
    assert _limits.too_high("toki-1.5", [60, 83, None]) is None
    assert _limits.too_high("toki-1.5", [60, 84, 86, None]) == {"notes": 2, "from": "C6", "highest": "D6"}
    assert _limits.too_high("toki-1.6", [60, 84, 86]) is None and _limits.too_high("other", [100]) is None


def test_planning_a_c6_for_toki_1_5_warns_and_for_other_voices_does_not(tmp_path, caplog):
    score = toki.Score([N("か", "A5", 1), N("ら", "C6", 1), N("あ", "D6", 2), N.rest(1)], 120)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        plan = _named(tmp_path / "a", "toki-1.5").plan(score)
    said = [r.getMessage() for r in caplog.records]
    assert said == ["2 notes at C6 or above (the highest D6): toki-1.5 loses its pitch there"]
    assert len(plan.phrases) == 1  # a warning: it is planned and sung all the same
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        _named(tmp_path / "b", "toki-1.6").plan(score)
        _named(tmp_path / "c", "toki-1.5").plan(toki.Score([N("か", "B5", 1), N.rest(1)], 120))
    assert caplog.records == []


def test_the_limits_table_names_every_key_of_the_spec():
    assert set(_limits.TRAINED) == {"breathiness", "voicing", "tension"}
    assert set(_limits.HARMONIC) <= set(_limits.STYLE)
    assert all(lo <= hi for lo, hi in [*_limits.STYLE.values(), *_limits.TRAINED.values()])
    assert json.dumps(_limits.STYLE)  # plain numbers: a style file can quote them
