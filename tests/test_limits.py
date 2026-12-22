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


def test_a_style_s_value_that_is_no_number_is_not_written():
    nan = float("nan")
    assert _limits.clamp({"br": nan, "pres": nan, "body": 1.0, "dyn": nan}) == {"body": 1.0}
    assert _limits.clamp({"pres": nan, "press": 4.0, "body": 4.0}) == {"press": 3.0, "body": 3.0}  # the sum still holds
    assert _limits.clamp({"br": float("inf"), "pres": float("-inf")}) == {"br": 6.0, "pres": -4.0}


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


def test_the_voice_s_own_extremes_elsewhere_hide_nothing_the_score_did():
    """Toki 1.6 predicts about -7.8 and +7.3 logit of tension in a phrase's silent margins: each frame is held
    against the voice's own value at that frame, not against the phrase's lowest and highest."""
    own = np.array([[-7.83] * 26 + [1.0] * 200 + [7.28] * 26], np.float32)
    fed = own.copy()
    fed[0, 26:226] += 3.0
    assert _limits.beyond("tension", fed, own) == (4.0, 4.0)  # every sung frame at 4, the top is 2.5
    fed[0, 26:226] -= 9.0
    assert _limits.beyond("tension", fed, own) == (-5.0, -5.0)
    loud = np.array([[-30.0] * 50 + [-16.0] * 10 + [-30.0] * 50], np.float32)  # its own highest on a consonant
    asked = loud.copy()
    asked[0, :50] += 12.0
    assert _limits.beyond("breathiness", asked, loud) == (-18.0, -18.0)


def test_only_the_frames_the_score_changed_and_asked_about_are_looked_at():
    own = np.array([[9.0] * 10 + [0.0] * 30 + [-9.0] * 10], np.float32)  # outside by itself at both ends
    assert _limits.beyond("tension", own, own) is None
    fed = own + 1.0  # a curve over the whole phrase: the margins move too
    assert _limits.beyond("tension", fed, own) == (-8.0, 10.0)
    sung = np.array([False] * 10 + [True] * 30 + [False] * 10)
    assert _limits.beyond("tension", fed, own, sung) is None  # on the sung frames it is 1: inside
    assert _limits.beyond("tension", own + 3.0, own, sung) == (3.0, 3.0)  # what is said is what the notes got


def test_a_value_that_is_no_number_is_outside_every_range():
    own = np.full((1, 40), -30.0, np.float32)
    fed = own.copy()
    fed[0, 10:20] = np.nan
    low, high = _limits.beyond("breathiness", fed, own)
    assert np.isnan(low) and np.isnan(high)
    assert _limits.beyond("breathiness", fed, fed) is None  # the voice's own NaN is not the score's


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


def test_a_phrase_taken_from_the_phrase_cache_is_warned_of_like_one_sung(tmp_path, caplog):
    from test_seeds import NoisySession

    folder = make_voice_dir(tmp_path / "v")
    meta = json.loads((folder / "toki.json").read_text(encoding="utf-8"))
    (folder / "toki.json").write_text(json.dumps({**meta, "noise_inputs": True}), encoding="utf-8")
    noisy = Voice(folder, feel="plain", _session=NoisySession)
    notes = [N("か", 69, 2, br=30), N("ら", 71, 2), N.rest(3), N("と", 67, 1, voi=40), N("あ", 69, 3), N.rest(2)]
    plan = noisy.plan(toki.Score(notes, 120))
    for reused in (0, 2, 2):  # the default of `toki sing`: the second run of a score sings nothing again
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hinase_toki"):
            song = noisy.render(plan, cache=tmp_path / "cache")
        assert song.reused == reused
        assert sorted(m.split()[0] for m in _warned(caplog)) == ["breathiness", "voicing"]
    inside = noisy.plan(toki.Score([N("か", 69, 2, br=3), N.rest(1)], 120))
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hinase_toki"):
            noisy.render(inside, cache=tmp_path / "cache")
        assert _warned(caplog) == []


def test_every_retake_says_what_its_own_phrase_leaves_the_range_with(voice, caplog):
    def score(first=0.0, second=0.0):
        notes = [N("か", 69, 2, br=first), N("ら", 71, 2), N.rest(3), N("と", 67, 1, br=second), N("あ", 69, 3)]
        return toki.Score([*notes, N.rest(2)], 120)

    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        song = voice.sing(score())
        assert _warned(caplog) == []
        song = voice.retake(song, phrase=0, score=score(30.0))
        assert len(_warned(caplog)) == 1
        caplog.clear()
        song = voice.retake(song, phrase=1, score=score(30.0, 40.0))  # another phrase, the same curve
        assert len(_warned(caplog)) == 1 and _warned(caplog)[0].startswith("breathiness reaches")
        caplog.clear()
        voice.retake(song, phrase=0, score=score(3.0, 40.0))  # this phrase is inside now
        assert _warned(caplog) == []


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


def _lines():
    one = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 1), N("な", 65, 0.5), N("て", 67, 0.5), N("あ", 69, 3)]
    two = [N("す", 67, 0.5), N("く", 69, 0.5), N("わ", 71, 1), N("ぼ", 64, 1), N("か", 72, 0.5), N("ぜ", 74, 3.5)]
    return toki.Score([*one, N.rest(2), *two, N.rest(2), *one, N.rest(2), *two, N.rest(2)], 120)


def test_what_the_performance_and_the_rules_write_is_not_the_score_s(performer, caplog):
    """A score in which nobody wrote br, voi or ten says nothing, however it is performed: the engine's own air on
    a note and the devoice rule's +6 dB on a whispered す take the stand-in's breathiness over the table's top."""
    score = _lines()
    done = performer.perform(score, "rock:1")
    assert any("br" in n.expr for n in done.score) and not any("br" in n.expr for n in score)
    StandIn.calls = []
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        performer.sing(score, feel="rock:1")
        performer.sing(score)  # the manner chosen from the song
        performer.sing(done.score, feel="plain")  # the performed score, sung as it is
        performer.sing(score, feel="plain")  # the rules alone
    assert _warned(caplog) == []
    given = [f["breathiness"] for k, f in StandIn.calls if k == "acoustic"]
    assert max(float(g.max()) for g in given) > -20.0  # it did leave the range: by the engine's hand


def test_what_a_person_wrote_is_still_warned_of_under_a_performance(performer, caplog):
    notes = list(_lines())
    notes[5] = notes[5].replace(br=30)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        performer.sing(toki.Score(notes, 120), feel="rock:1")
    said = _warned(caplog)
    assert len(said) == 1 and said[0].startswith("breathiness reaches") and "in phrase 1" in said[0]


def test_a_person_who_changes_what_the_engine_wrote_owns_it(performer, caplog):
    done = performer.perform(_lines(), "rock:1")
    k = next(i for i, n in enumerate(done.score) if "br" in n.expr and n.beats >= 2)
    assert "br" in done.score[k]._auto and done.score[k].replace(beats=1)._auto == done.score[k]._auto
    notes = list(done.score)
    notes[k] = notes[k].replace(br=30)
    assert "br" not in notes[k]._auto and notes[k] == done.score[k].replace(br=30)  # the mark is no part of a note
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        performer.sing(done.score._with(notes), feel="plain")
    assert [m.split()[0] for m in _warned(caplog)] == ["breathiness"]


def test_a_value_in_the_score_that_is_no_number_is_warned_of(voice, caplog):
    score = toki.Score([N("か", 69, 2, br=float("nan")), N("ら", 71, 2), N.rest(1)], 120)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        voice.sing(score)
    said = _warned(caplog)
    assert len(said) == 1 and said[0].startswith("breathiness is not a number where the score sets it in phrase 1")


def test_a_curve_is_held_against_the_range_on_the_sung_vowels(voice, caplog):
    """The stand-in is at -20 dB on every frame and the vowels are sung 3 dB under it: 2 dB more over the whole
    song leaves the range on the consonants only, where no voice's own curve says much; 4 dB leaves it on the
    vowels, and the line gives their value."""
    score = toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(1)], 120)
    score.curves["breathiness"] = toki.Curve([(0.0, 2.0)], unit="dB")
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        voice.sing(score)
    assert _warned(caplog) == []
    score.curves["breathiness"] = toki.Curve([(0.0, 4.0)], unit="dB")
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        voice.sing(score)
    said = _warned(caplog)
    assert len(said) == 1 and said[0].startswith("breathiness reaches -19.0 to -19.0 dB where the score sets it")


def test_what_a_score_rule_writes_is_marked_as_the_engine_s_and_a_person_s_own_is_not(voice):
    rows = [N("す", 67, 0.25), N("か", 69, 2), N("く", 69, 0.25, voi=-12), N("と", 71, 2), N.rest(1)]
    ruled = voice.apply_rules(toki.Score(rows, 120))
    assert ruled[0].expr["voi"] == -30 and {"voi", "br"} <= ruled[0]._auto  # the devoice rule's whisper
    assert ruled[2].expr["voi"] == -12 and "voi" not in ruled[2]._auto  # the person's own: the rule left it
    engine = ruled[0]._engine()
    assert engine.auto == ruled[0]._auto and N._from_engine(engine)._auto == ruled[0]._auto
    assert ruled[0].replace(voi=-20)._auto == ruled[0]._auto - {"voi"} and ruled[0].replace(voi=None)._auto <= {"br"}
    assert N("か", 69, 1, br=2)._auto == frozenset() and repr(ruled[0]) == repr(N("す", 67, 0.25, **ruled[0].expr))
    assert engine == type(engine)(engine.lyric, engine.midi, engine.beats, dict(engine.expr))  # no part of a note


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


def test_what_a_style_adds_never_takes_a_curve_out_of_the_range_or_further_out():
    own = np.array([-30.0, -21.0, -15.0, -96.0, -97.0])
    assert _limits.held(own, np.full(5, 3.0), (-96.0, -20.0)).tolist() == [-27.0, -20.0, -15.0, -93.0, -94.0]
    assert _limits.held(own, np.full(5, -3.0), (-96.0, -20.0)).tolist() == [-33.0, -24.0, -18.0, -96.0, -97.0]
    assert _limits.held(own, np.zeros(5), (-96.0, -20.0)).tolist() == own.tolist()


def test_the_sum_of_the_harmonic_gains_may_be_left_to_the_tone():
    assert _limits.clamp({"pres": 9.0, "press": 4.0}, total=None) == {"pres": 4.0, "press": 4.0}
