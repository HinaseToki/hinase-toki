"""The edges of what is sung: a line's first consonant is heard whole, and a note is left on its own pitch."""

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn
from hinase_toki._audio import FT, HOP, SR
from hinase_toki._render import lead_of, place
from hinase_toki._score import Note as Row
from hinase_toki._voice import PAD, Phrase, rest_notes

N = toki.Note
FADE = 0.02


def heard_from(audio, until):
    """The first sample that is not silent, before `until` s."""
    return np.flatnonzero(np.abs(audio[: int(until * SR)]) > 1e-4)[0] / SR


@pytest.mark.parametrize("breaths", ["none", "score"])
def test_a_lines_first_consonant_is_heard_whole_without_a_breath(voice, breaths):
    """The consonant is sung before the note's beat: only its last 40 ms were kept (most of a し was lost)."""
    score = toki.Score([N.rest(0.5), N("す", "A4", 1), N.rest(2), N("す", "A4", 1)], 60)
    song = voice.sing(score, options=toki.SingOptions(breaths=breaths))
    p = song.phrases[-1]
    assert p.ph[:2] == ["SP", "s"]
    consonant = p.durs[1] * FT
    assert consonant > 0.08
    quiet = np.array(song.audio)
    quiet[: int(2.0 * SR)] = 0  # the line before
    first = heard_from(quiet, p.start)
    assert first <= p.start - consonant + FADE / 2


def test_a_line_that_breathes_in_starts_as_it_did(voice):
    p = voice.sing(toki.Score([N.rest(2), N("す", "A4", 1)], 60)).phrases[0]
    assert p.ph[:2] == ["SP", "AP"] and lead_of(p.ph, p.durs) == 0


def test_a_consonant_longer_than_the_margin_stays_inside_it():
    wav = np.ones(int(2 * PAD * SR), np.float32)
    mix = np.zeros(int(3 * SR), np.float32)
    place(mix, wav, 1.0, None, lead=int(5 * SR))
    assert mix[: int((1 - PAD) * SR)].any() == False  # noqa: E712
    assert abs(mix[int(0.95 * SR)] - 1) < 1e-6


def test_the_song_minus_a_retaken_line_is_the_song_without_it(voice):
    """A retake takes the old line out where it was put in, first consonant and all."""
    score = toki.Score([N("か", "A4", 1), N.rest(2), N("す", "A4", 1), N.rest(1)], 60)
    song = voice.sing(score, options=toki.SingOptions(breaths="none"))
    again = voice.retake(song, phrase=1, seed=song.plan.phrases[1].seed)
    assert np.allclose(again.audio, song.audio, atol=1e-6)


def test_lead_of_counts_the_consonants_before_the_first_vowel():
    assert lead_of(["SP", "s", "a", "SP"], [20, 6, 40, 26]) == 6 * HOP
    assert lead_of(["SP", "k", "ya", "SP"], [22, 4, 40, 26]) == 4 * HOP
    assert lead_of(["SP", "a", "SP"], [26, 40, 26]) == 0
    assert isinstance(Phrase(0.0, np.zeros(1), ["SP"], [26], np.zeros(26)), Phrase) and lead_of(["SP"], [26]) == 0


# ---------------------------------------------------------------- rests as the pitch model is told them
def rows(*mids):
    return [Row("" if m is None else "ら", m, 1) for m in mids]


def test_a_rest_between_two_notes_is_half_the_one_and_half_the_other():
    """As the model learned it (the nearest note): told the next note's pitch for the whole rest, it left a note
    before a leap at the pitch of the note after the rest, up to an octave off."""
    got = rest_notes(rows(None, 60, None, 72, None), [26, 40, 21, 40, 26])
    assert got == ([60, 60, 60, 72, 72, 72], [True, False, True, True, False, True], [26, 40, 10, 11, 40, 26])


def test_a_rest_and_the_breath_after_it_go_to_the_notes_beside_them():
    notes = rows(None, 60, None, None, 72, None)
    notes[3].lyric = "AP"
    assert rest_notes(notes, [26, 40, 9, 12, 40, 26])[0] == [60, 60, 60, 72, 72, 72]


def test_a_rest_of_one_frame_and_a_line_of_rests():
    assert rest_notes(rows(60, None, 72), [40, 1, 40]) == ([60, 60, 72], [False, True, False], [40, 1, 40])
    assert rest_notes(rows(None, None), [3, 4]) == ([60, 60], [True, True], [3, 4])


def test_the_pitch_graph_is_told_so_in_a_plan_and_when_it_predicts_again(voice):
    score = toki.Score([N("か", "C4", 1), N.rest(0.5), N("ら", "C5", 1)], 120)
    plan = voice.plan(score, options=toki.SingOptions(breaths="none"))
    voice.replan(plan, keep="durations")
    asked = [f for k, f in StandIn.calls if k == "pitch"]
    assert len(asked) == 2
    for f in asked:
        assert f["note_midi"][0].tolist() == [60, 60, 60, 72, 72, 72]
        assert f["note_dur"].sum() == f["pitch"].shape[1] == f["ph_dur"].sum()


# ---------------------------------------------------------------- what the graphs can be given, and the file's start
def test_curves_never_leave_what_a_level_can_be(voice):
    """OpenUtau holds breathiness and voicing to -96..0 dB; a score that asked for more was sung as noise here and
    not there."""
    plan = voice.plan(toki.Score([N("か", "A4", 2, br=80, voi=90)], 120), options=toki.SingOptions(vowel_br=toki.OFF))
    feeds, _ = voice._engine.conditions(plan.phrases[0]._plan, plan.options)
    assert feeds["breathiness"].max() == 0 and feeds["voicing"].max() == 0
    low = voice.plan(toki.Score([N("か", "A4", 2, br=-200)], 120))
    assert voice._engine.conditions(low.phrases[0]._plan, low.options)[0]["breathiness"].min() == -96


def test_a_song_that_starts_on_its_first_consonant_says_so(voice, caplog):
    """The consonant is sung before the beat, which is before the file starts: it was cut without a word."""
    voice.sing(toki.Score([N("す", "A4", 1)], 60))
    said = [r.message for r in caplog.records if "before the song starts" in r.message]
    assert len(said) == 1 and "'s'" in said[0]
    caplog.clear()
    voice.sing(toki.Score([N.rest(1), N("す", "A4", 1)], 60))
    voice.sing(toki.Score([N("あ", "A4", 1)], 60))
    assert not [r for r in caplog.records if "before the song starts" in r.message]
