"""The `exact` style: a pitch that is straight and there on time, light taps, level vowels, nothing whispered."""

import numpy as np
import pytest

from hinase_toki import _exact, perform, rules
from hinase_toki._audio import HOP, SR
from hinase_toki._pitch import STEP_FRAMES, exact_notes
from hinase_toki._score import Note as Row
from hinase_toki.score import Note, Score


def rows(*midis, exact=1.0):
    return [Row("ら" if m else "", m, 1.0, {"exact": exact} if m and exact else {}) for m in midis]


# ---------------------------------------------------------------- the pitch
def test_the_pitch_is_on_the_note_from_its_first_frame():
    sung = np.concatenate([np.linspace(58, 60.4, 30), np.linspace(61, 64.4, 30)])[None]
    p = exact_notes(sung, [30, 30], rows(60, 64))[0]
    assert np.abs(p[: 30 - STEP_FRAMES] - 60).max() <= 0.051 and np.abs(p[30:] - 64).max() <= 0.051
    assert np.all(np.diff(p[30 - STEP_FRAMES : 31]) > 0)  # the way between them is in the first note's end


def test_out_of_a_rest_the_pitch_is_there_before_the_note():
    sung = np.full((1, 60), 57.0)
    p = exact_notes(sung, [30, 30], rows(None, 60))[0]
    assert np.abs(p[27:] - 60).max() <= 0.051 and np.all(p[:20] == 57)


def test_a_share_moves_it_that_far_and_none_not_at_all():
    sung = np.full((1, 20), 61.0)
    assert exact_notes(sung, [20], rows(60, exact=0.5))[0].mean() == pytest.approx(60.525, abs=0.01)
    assert np.array_equal(exact_notes(sung, [20], rows(60, exact=0)), sung.astype("float32"))


# ---------------------------------------------------------------- the sound
PH, DURS = ["a", "r", "a"], [30, 3, 30]


def phrase(dip=9.0, swing=0.0, ph=PH, durs=DURS):
    n = sum(durs) * HOP
    t = np.arange(n) / SR
    at = np.concatenate([[0], np.cumsum(durs)]) * HOP
    level = swing * np.sin(2 * np.pi * 5.5 * t)
    if dip:
        off = np.clip((np.arange(n) - (at[1] + at[2]) / 2) / (0.03 * SR), -1, 1)
        level -= dip * (0.5 + 0.5 * np.cos(np.pi * off))
    return (0.2 * np.sin(2 * np.pi * 220 * t) * 10 ** (level / 20)).astype(np.float32)


def levels(y):
    return _exact._level(np.asarray(y, float), 0.010)


def made(y, exact=1.0, ph=PH, durs=DURS):
    notes = [Row("あ", 57, 1.0, {"exact": exact}), Row("ら", 57, 1.0, {"exact": exact})]
    return _exact.apply(y, ph, durs, [0] + [1] * (len(ph) - 1), notes)


def depth(y):
    v = levels(y)[25 * HOP : 38 * HOP]
    return np.median(v[:HOP]) - v.min()


def test_a_deep_tap_is_made_light_and_stays_one_tap():
    out = made(phrase(9.0))
    assert depth(phrase(9.0)) > 7.5 and depth(out) == pytest.approx(_exact.TAP, abs=0.8)
    v = levels(out)[27 * HOP : 36 * HOP : 44]
    low = int(np.argmin(v))
    assert np.all(np.diff(v[: low + 1]) < 0.15) and np.all(np.diff(v[low:]) > -0.15)


def test_a_light_tap_and_another_consonant_are_left():
    y = phrase(3.0)
    assert np.abs(_exact.taps(np.asarray(y, float), PH, DURS, [0, 1, 1], rows(57, 57))).max() == 0
    y = phrase(9.0)
    assert depth(made(y, ph=["a", "g", "a"])) == pytest.approx(depth(y), abs=0.3)


def test_a_held_vowel_stands_still_and_keeps_its_level():
    y = phrase(0.0, swing=2.0, ph=["a"], durs=[60])
    out = _exact.apply(y, ["a"], [60], [0], rows(57))
    inside = slice(8 * HOP, 52 * HOP)
    assert np.std(levels(y)[inside]) > 1.2 and np.std(levels(out)[inside]) < 0.35
    assert np.median(levels(out)[inside]) == pytest.approx(np.median(levels(y)[inside]), abs=0.5)


def test_without_the_key_nothing_is_done():
    assert not _exact.wanted(rows(57, exact=0)) and _exact.wanted(rows(57))
    y = phrase(9.0, 2.0)
    assert np.array_equal(made(y, exact=0.0), y)


# ---------------------------------------------------------------- the style
def song():
    words = "かくしてきみのそらにひかりをまつ"
    return Score([Note(w, 60 + i % 5, 0.4) for i, w in enumerate(words)] + [Note("あ", 67, 2)], tempo=140)


def test_the_name_alone_is_the_style():
    done = perform.perform(song(), "exact")
    assert done.rev == 2 and all(n.expr["exact"] == 1.0 for n in done.score if n.midi)
    assert perform.perform(song(), "exact:0.5").score[0].expr["exact"] == 0.5
    assert "exact" in perform.manners()


def test_every_note_starts_where_it_is_written_and_nothing_slides():
    done = perform.perform(song(), "exact")
    assert [n.beats for n in done.score] == [n.beats for n in song()]
    for n in done.score:
        assert not n.expr.keys() & {"scoop", "ovs", "fall", "drop", "rough"} and not n.expr.get("vib")


def test_no_syllable_is_whispered():
    read = {"か": ["k"], "し": ["sh"], "て": ["t"]}  # the first sound is all that is asked for

    def whispered(feel):
        got = [n._engine() for n in perform.perform(song(), feel).score]
        return rules.devoice(got, 60 / 140, lambda kana: read.get(kana, ["a"]))

    assert whispered("clear@2") and not whispered("exact")


def test_what_a_person_wrote_wins():
    notes = [n.replace(voi=-30) if n.lyric == "く" else n for n in song()]
    notes[0] = notes[0].replace(exact=0.3)
    done = perform.perform(Score(notes, tempo=140), "exact").score
    assert done[0].expr["exact"] == 0.3 and done[1].expr["voi"] == -30


def test_the_other_styles_ask_for_none_of_it():
    from hinase_toki import styles

    for name in set(styles.STYLES) - {"exact"}:
        assert not any("exact" in n.expr for n in perform.perform(song(), f"{name}@2").score)
