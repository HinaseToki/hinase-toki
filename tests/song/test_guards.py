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


def test_two_channels_and_a_wav_s_whole_numbers_are_the_same_take():
    score, y = _score(), _clean()
    want = au.guards(y, score, gain=1.0)
    assert au.guards(np.stack([y, y], 1), score, gain=1.0) == want  # (samples, channels)
    assert au.guards(np.stack([y, y], 0), score, gain=1.0) == want  # (channels, samples)
    pcm = au.guards(np.round(y * 32767).astype(np.int16), score, gain=1.0)
    assert pcm["peak_db"] == pytest.approx(want["peak_db"], abs=0.01) and pcm["peak_db"] < 0
    assert pcm["lufs"] == pytest.approx(want["lufs"], abs=0.1) and pcm["leaks"] == 0
    assert au.guards(list(y), score, gain=1.0) == want


def test_a_take_with_no_samples_is_refused_by_name():
    for nothing in (np.zeros(0, np.float32), np.zeros((0, 2), np.float32), np.zeros((2, 3, 4), np.float32)):
        with pytest.raises(ValueError, match="guards: a take is samples in one or two channels"):
            au.guards(nothing, _score())


@pytest.mark.parametrize("samples", [1, 2, 3, 10, 15, 16, 43, 44, 100, 883, 884, 1000, 2048])
def test_a_take_of_a_few_samples_is_measured_like_any_other(samples):
    got = au.guards(_clean()[100 : 100 + samples], _score(), gain=1.0)
    json.dumps(got, allow_nan=False)
    assert got["clicks"] == 0 and got["leaks"] == 0 and got["bad_notes"] == 3  # no note is in it
    assert got["peak_db"] is not None and got["peak_db"] < -8 and got["rest_noise_db"] is None


def test_a_short_take_in_two_channels_and_three_channels():
    assert au.guards(np.zeros((2, 2), np.float32), _score())["peak_db"] is None  # two samples of silence
    with pytest.raises(ValueError, match="guards: a take is samples in one or two channels"):
        au.guards(np.stack([_clean()] * 3, 1), _score())
    assert au.guards(_clean(), _score(), gain="0.5")["ceiling_gain_db"] is None  # no number: no gain


@pytest.mark.parametrize("what", [np.nan, np.inf, -np.inf])
def test_a_sample_that_is_no_number_is_counted_and_the_row_stays_numbers(what):
    y = _clean()
    y[1000] = y[30000] = what
    got = au.guards(y, _score(), gain=1.0)
    assert got["not_finite"] == 2 and au.guards(_clean(), _score())["not_finite"] == 0
    json.dumps(got, allow_nan=False)  # every value finite or None
    assert got["peak_db"] == pytest.approx(-8.3, abs=0.6) and -25 < got["lufs"] < -8  # the rest of it, measured


@pytest.mark.parametrize("gain", [float("nan"), float("inf"), 0.0, -1.0])
def test_a_gain_that_is_none_gives_no_ceiling_gain(gain):
    got = au.guards(_clean(), _score(), gain=gain)
    assert got["ceiling_gain_db"] is None
    json.dumps(got, allow_nan=False)


def test_a_report_that_is_not_audit_s_is_measured_again():
    assert au.guards(_clean(), _score(), report={}) == au.guards(_clean(), _score())
    silent = au.guards(np.zeros(len(_clean()), np.float32), _score(), gain=1.0)
    assert silent["peak_db"] is None and silent["lufs"] is None and silent["rest_noise_db"] is None
    json.dumps(silent, allow_nan=False)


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


def test_whole_numbers_wider_than_a_wav_s_are_refused_not_read_at_a_scale_of_their_own():
    """A wav's int16 samples in an int64 array (a list of ints, .astype(int)) were read at a full scale of 2^63."""
    score, y = _score(), _clean()
    pcm = np.round(y * 32767).astype(np.int16)
    want = au.guards(pcm, score, gain=1.0)
    assert au.guards(pcm.astype(np.int32) * 65536, score, gain=1.0) == want  # a 32-bit wav's
    for wide in (pcm.astype(np.int64), pcm.astype(np.uint64), [int(x) for x in pcm[:2000]]):
        with pytest.raises(ValueError, match="guards: whole-number samples in u?int64 have no full scale"):
            au.guards(wide, score, gain=1.0)
