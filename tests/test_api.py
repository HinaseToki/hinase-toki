"""The public singing API over stand-in graphs."""

import subprocess
import sys

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn, make_voice_dir
from hinase_toki.voice import Voice


def score(*rows, tempo=120):
    return toki.Score([toki.Note(*r) if r[0] else toki.Note.rest(r[2]) for r in rows], tempo=tempo)


def test_import_is_lazy():
    code = "import sys, hinase_toki; print('onnxruntime' in sys.modules, 'numpy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["False", "False"]


def test_public_names_are_what_all_says():
    for name in toki.__all__:
        assert getattr(toki, name) is not None
    assert toki.__version__


def test_options_merge_keeps_defaults():
    o = toki.SingOptions(vowel_br=-6).resolve({"steps": 40, "floor": 2})
    assert (o.steps, o.floor, o.vowel_br, o.center) == (40, 2, -6, 0.35)


def test_toki_json_null_turns_off_and_off_turns_off():
    assert toki.SingOptions().resolve({"center": None}).center is None
    assert toki.SingOptions(center=toki.OFF).resolve({"center": 0.2}).center is None
    assert toki.SingOptions(center=0.5).resolve({"center": None}).center == 0.5


def test_unknown_options_are_named():
    with pytest.raises(toki.ScoreError, match="wobble"):
        toki.SingOptions().resolve({"wobble": 1})
    with pytest.raises(toki.ScoreError, match="natural"):
        toki.SingOptions().resolve({}, {"nope": 1})
    assert toki.SingOptions().resolve({}, {"natural": True}).natural is True


def test_note_is_a_value():
    n = toki.Note("か", "A4", 1, vib=0.3)
    assert n.midi == 69 and n.expr == {"vib": 0.3} and n == toki.Note("か", 69, 1.0, vib=0.3)
    assert n.replace(vib=None).expr == {} and n.replace(pitch="C5").midi == 72
    with pytest.raises(AttributeError):
        n.lyric = "ぜ"
    with pytest.raises(toki.ScoreError, match="wobble"):
        toki.Note("か", "A4", 1, wobble=1)
    with pytest.raises(toki.ScoreError, match="bad note name"):
        toki.Note("か", "H9", 1)


def test_score_file_round_trip(tmp_path):
    s = score(("か", "A4", 1), ("", None, 0.5), ("ぜ", "C5", 0.25), tempo=90)
    s = toki.Score([*s[:2], s[2].replace(br=2, cents=-20)], tempo=90)
    s.save(tmp_path / "s.txt")
    assert toki.Score.load(tmp_path / "s.txt") == s
    assert s.transpose(2)[0].midi == 71 and s.seconds == pytest.approx(1.75 * 60 / 90)


def test_bad_score_file_is_a_score_error(tmp_path):
    (tmp_path / "s.txt").write_text("か A4\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match="line 1"):
        toki.Score.load(tmp_path / "s.txt")


def test_sing_gives_audio_at_the_voice_rate(voice):
    song = voice.sing(score(("か", "A4", 2), ("", None, 2), ("ら", "C5", 2)))
    assert song.sample_rate == 44100 and song.audio.dtype == np.float32 and len(song.phrases) == 2
    assert song.seed == 1 and np.abs(song.audio).max() > 0.1


def test_sing_uses_the_voices_defaults_and_options_over_them(voice):
    voice.sing(score(("か", "A4", 2)))
    steps = [int(f["steps"]) for k, f in StandIn.calls if k == "acoustic"]
    StandIn.calls.clear()
    voice.sing(score(("か", "A4", 2)), options=toki.SingOptions(steps=12))
    assert steps == [40] and [int(f["steps"]) for k, f in StandIn.calls if k == "acoustic"] == [12]


def test_unknown_lyric_fails_before_singing(voice):
    with pytest.raises(toki.LyricError, match='note 2 \\("ゔぁ"\\)'):
        voice.sing(score(("か", "A4", 1), ("", None, 1), ("ゔぁ", "A4", 1)))
    assert StandIn.calls == []


def test_empty_score(voice):
    with pytest.raises(toki.ScoreError, match="no notes"):
        voice.sing(score(("", None, 4)))
    with pytest.raises(toki.ScoreError, match="no notes"):
        voice.sing(toki.Score([], tempo=120))


def test_no_tempo_is_a_score_error(voice):
    with pytest.raises(toki.ScoreError, match="tempo"):
        voice.sing(score(("か", "A4", 1), tempo=None))


def test_folder_without_toki_json_warns(tmp_path):
    folder = make_voice_dir(tmp_path / "bare", toki_json=None)
    with pytest.warns(UserWarning, match="toki.json"):
        v = Voice(folder, _session=StandIn)
    assert v.defaults.steps == 50 and v.info.rules == {}


def test_rules_false_sings_the_score_as_written(voice):
    s = score(("な", "A4", 0.25), ("く", "A4", 0.25), ("て", "A4", 4))
    ruled = voice.apply_rules(s)
    assert ruled[1].expr == {"voi": -30.0, "br": 6.0} and ruled[2].expr == {"center": 0.35, "flat": 1.0}
    assert voice.apply_rules(s, rules=False) == s
    assert voice.apply_rules(s, rules={"devoice": False})[1].expr == {}
    with pytest.raises(toki.ScoreError, match="unknown rules"):
        voice.apply_rules(s, rules={"loud": False})


def test_a_high_short_syllable_stays_voiced_unless_the_rule_is_told_otherwise(voice):
    s = score(("な", "C5", 0.25), ("く", "C5", 0.25), ("て", "C5", 0.25))
    assert voice.apply_rules(s)[1].expr == {}
    assert voice.apply_rules(s, rules={"devoice_top": None})[1].expr == {"voi": -30.0, "br": 6.0}
    assert voice.apply_rules(s, rules={"devoice_top": 73})[1].expr == {"voi": -30.0, "br": 6.0}
    for off in (None, False):
        assert voice._rule_settings({"devoice_top": off})["devoice_top"] is None  # whispered at any pitch
    assert voice._rule_settings({"devoice_top": 0})["devoice_top"] == 0  # the lowest note there is: never whispered
    assert voice.apply_rules(s.transpose(-1))[1].expr == {"voi": -30.0, "br": 6.0}
    with pytest.raises(toki.ScoreError, match="devoice_top"):
        voice.apply_rules(s, rules={"devoice_top": "high"})


def test_lyrics_put_small_tsu_back(voice):
    s = score(("な", "A4", 1), ("て", "A4", 1))
    assert [n.lyric for n in voice.apply_rules(s, lyrics="なって")] == ["なっ", "て"]


def test_seed_chooses_the_take(voice, monkeypatch):
    seeds = []
    monkeypatch.setattr("hinase_toki._voice._set_seed", seeds.append)
    voice.sing(score(("か", "A4", 2)), seed=7)
    assert seeds and set(seeds) == {7}


def test_progress_is_reported_per_phrase(voice):
    seen = []
    voice.sing(score(("か", "A4", 2), ("", None, 2), ("ら", "C5", 2)), progress=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 2), (2, 2)]


def test_song_saves_a_wav(voice, tmp_path):
    out = voice.sing(score(("か", "A4", 2))).save(tmp_path / "o" / "v.wav")
    from hinase_toki._audio import read_wav

    y, sr = read_wav(out)
    assert sr == 44100 and len(y) > 44100


def test_controls_follow_the_export(voice):
    assert "gen" not in voice.info.controls and "dyn" in voice.info.controls
