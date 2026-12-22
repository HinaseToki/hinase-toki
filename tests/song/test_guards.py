"""The guards of a take as one row for a bench (audit.guards), the phrase-end leak that Options.tail cures, and
the line a song says when its voice cannot hold its highest notes."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import hinase_toki as toki
from fakes import TOKI_JSON, make_voice_dir
from hinase_toki._audio import SR
from hinase_toki._score import Note as EngineNote
from hinase_toki.song import audit as au
from hinase_toki.song import run as rn

N = toki.Note


def _tone(midi, seconds, level=0.3):
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    return (level * (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t))).astype(np.float32)


def _score():
    return toki.Score([N("あ", 69, 2), N.rest(2), N.breath(1), N("い", 72, 2), N("う", 67, 2)], 120)


def _clean():
    return np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])


def test_a_clean_take_passes_every_guard():
    got = au.guards(_clean(), _score(), gain=1.0)
    assert (got["leaks"], got["sung_breaths"], got["squeaks"], got["bad_notes"]) == (0, 0, 0, 0)
    assert got["rest_noise_db"] is not None and got["rest_noise_db"] < -80
    assert got["peak_db"] == pytest.approx(-8.3, abs=0.6) and got["ceiling_gain_db"] == 0.0
    assert -25 < got["lufs"] < -8
    assert json.dumps(got)  # plain numbers: a bench prints the row


def test_each_fault_moves_its_own_guard():
    score = _score()
    y = _clean()
    a = int(1.4 * SR)
    y[a : a + int(0.3 * SR)] = _tone(60, 0.3)  # sound in the rest
    leak = au.guards(y, score)
    assert leak["leaks"] == 1 and leak["rest_noise_db"] > -10 and leak["ceiling_gain_db"] is None
    y = _clean()
    b = int(2.0 * SR)
    y[b : b + int(0.5 * SR)] = _tone(71, 0.5)  # the breath sung
    assert au.guards(y, score)["sung_breaths"] == 1
    y = _clean()
    y[int(0.5 * SR)] += 0.6  # one sample knocked out of the tone
    assert au.guards(y, score)["clicks"] > au.guards(_clean(), score)["clicks"]  # (the test tones start abruptly)
    assert au.guards(_clean(), score, gain=0.5)["ceiling_gain_db"] == pytest.approx(-6.02)
    rep = au.audit(_clean(), score)
    assert au.guards(_clean(), score, report=rep) == au.guards(_clean(), score)  # the audit already made: reused


def test_the_hum_a_voice_leaves_after_a_phrase_is_a_leak_and_the_tail_fade_cures_it(voice):
    """The stand-in vocoder sings a tone through every frame it is given, so each phrase hums on into its rest:
    the stored case of the leak that Options.tail is for."""
    score = toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(3), N("と", 67, 1), N("あ", 69, 3), N.rest(2)], 120)
    plain = voice.sing(score, options=toki.SingOptions(breaths="none"))
    tailed = voice.sing(score, options=toki.SingOptions(breaths="none", tail=True))
    before = au.guards(plain.audio, score, gain=plain.gain, plan=plain.plan)
    after = au.guards(tailed.audio, score, gain=tailed.gain, plan=tailed.plan)
    assert before["leaks"] == 2 and after["leaks"] == 0  # one after each phrase; none with the fade
    at = [x["at"] for x in au.audit(plain.audio, score)["leaks"]]
    assert at == pytest.approx([2.15, 5.65], abs=0.03)  # 0.15 s after each phrase's last note ends (2.0 s, 5.5 s)
    assert after["rest_noise_db"] < before["rest_noise_db"] - 20
    assert (after["clicks"], after["squeaks"], after["bad_notes"]) == (0, 0, before["bad_notes"])


def _spec(tmp_path, name):
    folder = make_voice_dir(tmp_path / name, {**TOKI_JSON, "name": name})
    return SimpleNamespace(voice={"timbre": str(folder)})


def test_a_song_says_when_its_voice_cannot_hold_its_highest_notes(tmp_path):
    notes = [EngineNote("ら", 81, 1), EngineNote("ら", 84, 1), EngineNote("", None, 1), EngineNote("ら", 86, 1)]
    line = rn.too_high(_spec(tmp_path, "toki-1.5"), notes)
    assert line is not None and line.startswith("2 notes at C6 or above (the highest D6): toki-1.5 loses its pitch")
    assert rn.too_high(_spec(tmp_path, "toki-1.6"), notes) is None
    assert rn.too_high(_spec(tmp_path, "toki-1.5b"), notes[:1]) is None
    assert rn.voice_name(_spec(tmp_path, "toki-1.4")) == "toki-1.4"
    bare = make_voice_dir(tmp_path / "bare", None)  # no toki.json: the folder's name
    assert rn.voice_name(SimpleNamespace(voice={"timbre": str(bare)})) == "bare"
    assert rn.voice_name(SimpleNamespace(voice={"timbre": None})) == ""
