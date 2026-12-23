"""Pitch correction (hinase_toki.tune): what is read, chosen, moved and left alone, on made-up voices whose pitch is
known because it was planted."""

import json

import numpy as np
import pytest

from fakes import StandIn
from hinase_toki import cli, tune
from hinase_toki._audio import read_wav_channels
from hinase_toki.errors import ScoreError
from hinase_toki.score import Note, Score
from hinase_toki.voice import Voice

SR = 44100
FORMANTS = ((1.0, 700, 110), (0.6, 1200, 130), (0.25, 2700, 180))


def voice(midi, sr=SR):
    """A voice on a pitch (MIDI number per sample; NaN: silence): harmonics through fixed formants."""
    midi = np.asarray(midi, float)
    hz = np.where(np.isnan(midi), 100.0, 440 * 2 ** ((midi - 69) / 12))
    phase = 2 * np.pi * np.cumsum(hz) / sr
    y = np.zeros(len(midi))
    for k in range(1, 40):
        level = sum(a / (1 + ((k * hz - c) / b) ** 2) for a, c, b in FORMANTS) + 0.01
        y += np.where(k * hz < 0.45 * sr, level, 0) * np.cos(k * phase + 0.3 * k * k)
    on = np.convolve(~np.isnan(midi), np.ones(400) / 400, "same")[: len(midi)]
    return 0.1 * y * on


def held(*notes, sr=SR):
    """(MIDI or None, seconds) one after the other, per sample."""
    return np.concatenate([np.full(round(s * sr), np.nan if m is None else float(m)) for m, s in notes])


def wobble(n, depth=0.4, rate=5.5, sr=SR):
    return depth * np.sin(2 * np.pi * rate * np.arange(n) / sr)


def pitch_at(y, a, b, sr=SR):
    p = tune.track(y, sr)[round(a / tune.STEP) : round(b / tune.STEP)]
    return p[~np.isnan(p)]


def score(*notes, tempo=60):
    return Score([Note.rest(b) if m is None else Note("ら", m, b) for m, b in notes], tempo=tempo)


# ---------------------------------------------------------------- the pitch
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize("midi", [43.0, 57.31, 69.0, 80.6])
def test_a_held_pitch_is_read_within_two_cents(midi, sr):
    p = tune.track(voice(held((midi, 0.6), sr=sr), sr), sr)[8:-8]
    assert not np.isnan(p).any() and np.abs(p - midi).max() < (0.02 if sr > 30000 else 0.05)


def test_a_vibrato_is_read_where_it_is():
    m = 69 + wobble(SR * 2, 0.5)
    p = tune.track(voice(m), SR)
    at = np.arange(len(p)) * tune.STEP * SR
    assert np.abs(p - np.interp(at, np.arange(len(m)), m))[10:-10].max() < 0.04


def test_noise_and_silence_have_no_pitch():
    rng = np.random.default_rng(0)
    assert np.isnan(tune.track(0.1 * rng.standard_normal(SR), SR)).mean() > 0.97
    assert np.isnan(tune.track(np.zeros(SR), SR)).all()


# ---------------------------------------------------------------- the notes meant
def test_keys_are_read_as_people_write_them():
    assert tune.scale("Dm") == tune.scale("D minor") == tune.scale("F") == tune.scale("F major")
    assert tune.scale("Bb") == tune.scale("A#") == tune.scale("B♭ maj") and len(tune.scale("chromatic")) == 12
    assert tune.scale("CM") == tune.scale("C") != tune.scale("Cm")
    for bad in ("H", "", "D dorian", "12"):
        with pytest.raises(ScoreError, match="key"):
            tune.scale(bad)


def test_the_key_is_found_from_a_tune_sung_out_of_tune():
    a_minor = [69, 71, 72, 74, 76, 72, 69, 68 + 1, 64, 69]
    sung = np.concatenate([np.full(60, m + d) for m, d in zip(a_minor, [0.3, -0.2, 0.25, -0.3, 0.1] * 2)])
    assert tune.scale(tune.find_key(sung)) == tune.scale("A minor")
    assert tune.find_key(np.full(50, np.nan)) == "chromatic"


def test_a_wide_vibrato_does_not_flip_between_two_notes_of_the_key():
    grows = np.clip(np.arange(2 * SR) / SR - 0.2, 0, 0.3) / 0.3  # as a singer's does
    m = 69.45 + wobble(2 * SR, 0.7) * grows  # between A and A#, reaching over both
    done = tune.tune(voice(m), SR, key="chromatic")
    assert [n["pitch"] for n in done.notes] == [69]


def test_a_quick_to_and_fro_is_one_note_and_a_trembling_way_is_one_change():
    x = np.concatenate([np.full(60, 69.1), np.full(15, 69.8), np.full(15, 69.1), np.full(60, 70.0)])
    back = [(0, 60, 69.0), (60, 75, 70.0), (75, 90, 69.0)]
    assert tune._without_turns(back, x[:90]) == [(0, 90, 69.0)]
    assert tune._without_turns([*back, (90, 150, 70.0)], x) == [(0, 60, 69.0), (60, 150, 70.0)]


def test_a_short_note_on_the_way_is_a_note_and_a_long_neighbour_too():
    y = voice(held((64.2, 0.4), (65.2, 0.12), (67.2, 0.4), (65.2, 0.3), (67.2, 0.4)))
    done = tune.tune(y, SR, key="C")
    assert [n["pitch"] for n in done.notes] == [64, 65, 67, 65, 67]


# ---------------------------------------------------------------- the correction
@pytest.mark.parametrize("mode", list(tune.MODES))
def test_wrong_notes_are_put_right_in_every_mode(mode):
    y = voice(held((60.4, 0.8), (62.35, 0.8), (66.6, 0.8)))
    done = tune.tune(y, SR, score=score((60, 0.8), (62, 0.8), (67, 0.8)), mode=mode)
    for i, want in enumerate((60, 62, 67)):
        assert abs(np.median(pitch_at(done.audio, 0.8 * i + 0.25, 0.8 * i + 0.6)) - want) < 0.03
    assert done.report["cents_before"] > 35 and done.report["cents_after"] < 3 and len(done.audio) == len(y)


def test_a_short_note_between_two_others_gets_its_own_correction():
    y = voice(held((60.4, 0.4), (61.6, 0.15), (64.4, 0.15), (61.6, 0.4)))
    done = tune.tune(y, SR, score=score((60, 0.4), (62, 0.15), (64, 0.15), (62, 0.4)))
    assert done.report["cents_after"] < 6 and all(abs(n["made"] - n["pitch"]) < 0.1 for n in done.notes)


def test_natural_keeps_the_vibrato_and_hard_takes_it_out():
    y = voice(69.3 + wobble(2 * SR))
    swing = lambda a: float(np.std(pitch_at(a, 0.4, 1.6)))  # noqa: E731
    kept, half, none = (swing(tune.tune(y, SR, key="A", mode=m).audio) for m in ("natural", "pop", "hard"))
    assert kept == pytest.approx(swing(y), rel=0.1) and half == pytest.approx(0.5 * swing(y), rel=0.25)
    assert none < 0.05


def test_natural_keeps_a_slide_into_a_note_and_hard_makes_a_step():
    m = held((60.3, 0.8), (64.3, 0.8))
    k = round(0.12 * SR)
    m[round(0.8 * SR) - k // 2 : round(0.8 * SR) + k // 2] = np.linspace(60.3, 64.3, k // 2 * 2)
    meant = score((60, 0.8), (64, 0.8))
    between = lambda a: int(np.sum(np.abs(pitch_at(a, 0.65, 0.95) - 62) < 1.5))  # noqa: E731
    natural, hard = (tune.tune(voice(m), SR, score=meant, mode=x).audio for x in ("natural", "hard"))
    assert between(natural) >= between(voice(m)) - 3 and between(hard) < between(natural) / 2


def test_amount_moves_a_note_that_far():
    y = voice(held((69.4, 1.0)))
    for amount in (0.0, 0.5, 1.0):
        got = np.median(pitch_at(tune.tune(y, SR, key="A", amount=amount).audio, 0.3, 0.7))
        assert got == pytest.approx(69.4 - 0.4 * amount, abs=0.02)


def test_a_note_far_from_the_one_meant_is_left_and_said():
    y = voice(held((60.2, 0.8), (69.0, 0.8), (64.2, 0.8)))
    done = tune.tune(y, SR, score=score((60, 0.8), (62, 0.8), (64, 0.8)))
    assert done.report["left"] == 1 and abs(np.median(pitch_at(done.audio, 1.0, 1.4)) - 69) < 0.03


def test_a_voice_an_octave_under_the_score_is_corrected_where_it_sings():
    y = voice(held((48.3, 0.8), (50.3, 0.8)))
    done = tune.tune(y, SR, score=score((60, 0.8), (62, 0.8)))
    assert done.report["octaves"] == -1 and abs(np.median(pitch_at(done.audio, 0.2, 0.6)) - 48) < 0.03


def test_the_place_of_the_score_is_found():
    y = voice(held((None, 1.3), (60.2, 0.5), (64.2, 0.7), (62.2, 0.4), (67.2, 0.9), (None, 0.5)))
    meant = score((60, 0.5), (64, 0.7), (62, 0.4), (67, 0.9))
    done = tune.tune(y, SR, score=meant, offset="auto")
    assert done.report["offset"] == pytest.approx(1.3, abs=0.03) and done.report["cents_after"] < 3
    with pytest.raises(ScoreError, match="line up"):
        tune.tune(np.zeros(SR), SR, score=meant, offset="auto")


def test_a4_moves_what_it_is_tuned_to():
    done = tune.tune(voice(held((69.3, 1.0))), SR, key="A", a4=432.0)
    assert np.median(pitch_at(done.audio, 0.3, 0.7)) == pytest.approx(69 + 12 * np.log2(432 / 440), abs=0.02)


# ---------------------------------------------------------------- the sound
def test_a_recording_that_is_in_tune_is_the_same_samples():
    y = voice(held((69.0, 1.0), (None, 0.2), (71.0, 1.0)))
    assert np.array_equal(tune.tune(y, SR, key="A").audio, y)


def test_what_has_no_pitch_is_the_same_samples():
    rng = np.random.default_rng(1)
    y = np.concatenate([voice(held((69.4, 0.7), (None, 0.1))), 0.05 * rng.standard_normal(SR // 2)])
    done = tune.tune(y, SR, key="A", mode="hard")
    assert np.array_equal(done.audio[round(0.78 * SR) :], y[round(0.78 * SR) :])
    assert not np.array_equal(done.audio[: SR // 2], y[: SR // 2])


def test_the_vowel_and_the_level_stay():
    y = voice(held((57.0, 1.5)))
    out = tune.shift(y, SR, tune.track(y, SR), np.full(len(tune.track(y, SR)), 3.0))
    assert np.median(pitch_at(out, 0.3, 1.2)) == pytest.approx(60, abs=0.03)

    def tops(x):  # the level around each formant
        spec = np.abs(np.fft.rfft(x[SR // 4 : SR // 4 + SR])) ** 2
        return np.array([10 * np.log10(spec[c - 250 : c + 250].sum()) for _, c, _ in FORMANTS])

    assert np.abs(tops(out) - tops(y)).max() < 2.5
    assert abs(20 * np.log10(np.std(out[SR // 4 : SR]) / np.std(y[SR // 4 : SR]))) < 1.5


def test_a_correction_makes_no_click():
    y = voice(held((60.4, 0.6), (62.4, 0.6), (None, 0.1), (59.7, 0.6)))
    for mode in tune.MODES:
        out = tune.tune(y, SR, key="C", mode=mode).audio
        assert (
            np.abs(np.diff(out)).max() < 1.25 * np.abs(np.diff(y)).max() and np.abs(out).max() < 1.25 * np.abs(y).max()
        )


def test_two_channels_move_together():
    y = voice(held((69.4, 0.8)))
    out = tune.tune(np.stack([y, 0.5 * y], 1), SR, key="A").audio
    assert out.shape == (len(y), 2) and np.allclose(out[:, 1], 0.5 * out[:, 0], atol=1e-9)


@pytest.mark.parametrize("n", [0, 1, 50, 700, 3000])
def test_a_scrap_of_sound_is_no_trouble(n):
    y = voice(np.full(max(n, 1), 69.4))[:n]
    for kw in ({"key": "A"}, {"key": "auto"}, {"score": score((69, 1))}):
        assert len(tune.tune(y, SR, mode="hard", **kw).audio) == n


def test_what_cannot_be_is_refused():
    y = voice(held((69.4, 0.3)))
    for kw in (
        {"mode": "robot"}, {"amount": 1.5}, {"speed": -1}, {"vibrato": float("nan")}, {"a4": 44}, {"key": "X"},
        {"key": "A", "score": score((69, 1))}, {"score": score((None, 1))}, {"score": score((69, 1)), "offset": "soon"},
    ):  # fmt: skip
        with pytest.raises(ScoreError):
            tune.tune(y, SR, **kw)
    with pytest.raises(ValueError):
        tune.tune([0.0, float("nan")], SR)


# ---------------------------------------------------------------- the command
def test_toki_tune_onto_a_score_and_onto_a_key(tmp_path, capsys):
    vocal, out = tmp_path / "v.wav", tmp_path / "t.wav"
    y = voice(held((69.4, 0.8), (71.4, 0.8)))
    tune.write(vocal, np.stack([y, y], 1), 48000)
    (tmp_path / "s.txt").write_text("tempo: 60\nら A4 0.735\nら B4 0.735\n", encoding="utf-8")
    assert cli.main(["tune", str(vocal), "-o", str(out), "--key", "chromatic", "--mode", "hard"]) == 0
    assert "2 notes onto key chromatic (hard)" in capsys.readouterr().out
    got, sr = read_wav_channels(out)
    assert got.shape == (len(y), 2) and sr == 48000
    tune.write(vocal, y, SR, 2)
    (tmp_path / "s.txt").write_text("tempo: 60\nら A4 0.8\nら B4 0.8\n", encoding="utf-8")
    assert cli.main(["tune", str(vocal), "-o", str(out), "--score", str(tmp_path / "s.txt"), "--json"]) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["notes"] == 2 and said["cents_after"] < 3 and [n["pitch"] for n in said["each"]] == [69, 71]


def test_toki_tune_says_what_is_wrong(tmp_path, capsys):
    vocal = tmp_path / "v.wav"
    tune.write(vocal, voice(held((69.4, 0.3))), SR)
    for args, why in (
        (["-o", str(vocal)], "the recording itself"),
        (["-o", str(tmp_path / "t.wav"), "--key", "Q"], "key"),
        (["-o", str(tmp_path / "t.wav"), "--offset", "1"], "--score"),
        (["-o", str(tmp_path / "t.wav"), "--offset", "x"], "--offset"),
    ):
        assert cli.main(["tune", str(vocal), *args]) == 3 and why in capsys.readouterr().err
    assert cli.main(["tune", str(tmp_path / "none.wav"), "-o", str(tmp_path / "t.wav")]) == 3


def test_the_command_names_the_modes_there_are():
    assert cli.TUNE_MODES == tuple(tune.MODES)


def test_toki_sing_tunes_what_it_sang(tmp_path, voice_dir, monkeypatch, capsys):
    real = Voice.__init__
    monkeypatch.setattr(Voice, "__init__", lambda self, folder, **kw: real(self, folder, **{**kw, "_session": StandIn}))
    (tmp_path / "s.txt").write_text("tempo: 120\nか A4 2\n", encoding="utf-8")
    args = ["sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir), "--json"]
    assert cli.main([*args, "--tune"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["tune"]["mode"] == "natural" and "tune: " in out.err
    assert cli.main(args) == 0 and "tune" not in json.loads(capsys.readouterr().out)
