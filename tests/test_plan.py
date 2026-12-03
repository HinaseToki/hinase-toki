"""Editing ③④: plan, replan, render, retake (stand-in graphs)."""

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn


def song_score():
    return toki.Score(
        [
            toki.Note("か", "A4", 2),
            toki.Note.rest(2),
            toki.Note("ら", "C5", 2),
            toki.Note.rest(2),
            toki.Note("と", "D5", 2),
        ],
        tempo=120,
    )


def test_plan_then_render_is_sing(voice):
    a = voice.sing(song_score(), rules=False)
    plan = voice.plan(song_score(), rules=False)
    b = voice.render(plan)
    assert len(plan) == 3 and np.array_equal(a.audio, b.audio)


def test_an_edited_pitch_is_sung(voice):
    plan = voice.plan(song_score(), rules=False)
    plan.phrases[1].pitch[:] += 1.0
    voice.render(plan)
    f0 = [f["f0"][0] for k, f in StandIn.calls if k == "acoustic"][-2]
    assert np.allclose(f0, 440 * 2 ** ((plan.phrases[1].pitch - 69) / 12), rtol=1e-4)


def test_replan_keeps_the_pitch_and_predicts_the_curves(voice):
    plan = voice.plan(song_score(), rules=False)
    plan.phrases[0].pitch[:] = 70.0
    again = voice.replan(plan, keep="pitch", seed=7)
    assert np.all(again.phrases[0].pitch == 70.0) and again.phrases[0].seed == 7


def test_lengths_edited_stretch_the_arrays(voice):
    plan = voice.plan(song_score(), rules=False)
    p = plan.phrases[0]
    n = len(p.pitch)
    p.durations[1] += 4
    again = voice.replan(plan, keep="durations")
    assert len(again.phrases[0].pitch) == n + 4


def test_a_retake_changes_one_phrase_only(voice):
    song = voice.sing(song_score(), rules=False)
    other = voice.retake(song, phrase=1, seed=99)
    p0 = song.plan.phrases[0]
    a = int((p0.start - 0.3) * 44100)
    b = int(song.plan.phrases[1].start * 44100) - 44100 // 2
    assert np.array_equal(song.audio[a:b], other.audio[a:b]) and other.plan.phrases[1].seed == 99
    with pytest.raises(toki.ScoreError):
        voice.retake(song)
