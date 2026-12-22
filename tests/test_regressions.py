"""Faults found reading the engine (2026-12-16), each held by a test."""

import mido
import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn
from hinase_toki import _score, export
from hinase_toki._score_io import tempo_map


def calls(kind):
    return [f for k, f in StandIn.calls if k == kind]


def test_a_vowels_own_length_keeps_the_phrase_in_frames(voice):
    """ph_len on a note that is one vowel changed the phoneme lengths' sum but not the pitch's frames."""
    for note in (toki.Note("あ", "A4", 2, ph_len=[0.3]), toki.Note("か", "A4", 2, ph_len=[0.05, 0.3])):
        StandIn.calls.clear()
        voice.sing(toki.Score([note], tempo=120), rules=False)
        f = calls("acoustic")[-1]
        assert int(f["durations"].sum()) == f["f0"].shape[1]


def _midi(path, tempos):
    mid = mido.MidiFile(ticks_per_beat=480)
    meta, tr = mido.MidiTrack(), mido.MidiTrack()
    last = 0
    for beat, bpm in tempos:
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=int(beat * 480) - last))
        last = int(beat * 480)
    for _ in range(12):
        tr += [mido.Message("note_on", note=69, velocity=90, time=0), mido.Message("note_off", note=69, time=480)]
    mid.tracks += [meta, tr]
    mid.save(str(path))
    return path


def test_a_midi_that_starts_at_120_and_changes_keeps_both_tempos(tmp_path):
    s = toki.Score.from_midi(_midi(tmp_path / "a.mid", [(0, 120), (8, 140)]), lyrics="あ" * 12)
    assert s.tempo[0] == (0.0, 120.0) and s.tempo[1] == (8.0, pytest.approx(140.0, abs=0.01)) and len(s.tempo) == 2


def test_a_midi_whose_first_tempo_comes_late_starts_at_midis_120(tmp_path):
    s = toki.Score.from_midi(_midi(tmp_path / "b.mid", [(4, 90), (8, 140)]), lyrics="あ" * 12)
    assert [b for b, _ in s.tempo] == [0.0, 4.0, 8.0] and s.tempo[0][1] == 120.0


def test_tempo_changes_that_change_nothing_are_one_tempo():
    assert tempo_map([(0.0, 100.0), (8.0, 100.0)]) == 100.0
    assert tempo_map([]) == 120.0
    assert tempo_map([(0.0, 90.0), (0.0, 100.0)]) == 100.0  # the later event at a beat wins


def test_a_breath_is_read_from_and_written_to_a_text_score(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("tempo: 120\nか A4 1\nAP 0 0.5\nぜ C5 1\n- 0 1\n", encoding="utf-8")
    notes = _score.read_score(f)
    assert [(n.lyric, n.midi) for n in notes] == [("か", 69), ("AP", None), ("ぜ", 72), ("", None)]
    _score.write_score(tmp_path / "t.txt", notes, 120)
    assert (tmp_path / "t.txt").read_text(encoding="utf-8").splitlines()[2] == "AP 0 0.5"
    assert _score.score_tempo(tmp_path / "t.txt") == 120


def test_score_tempo_reads_the_first_tempo_of_a_tempo_map(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("tempo: 120\ntempo: 140 at 32\nか A4 1\n", encoding="utf-8")
    assert _score.score_tempo(f) == 120


def test_everything_predicted_again_is_shaped_like_a_first_plan(voice):
    """replan(keep="durations") gave the pitch model's own line: no vibrato, no scoop, no pitch lane."""
    s = toki.Score([toki.Note("か", "A4", 4, vib=0.5, scoop=0.3), toki.Note("ぜ", "C5", 2, cents=30)], tempo=120)
    s.curves["pitch"] = toki.Curve([(0.0, 40), (3.0, 40)], unit="cents")
    plan = voice.plan(s, rules=False)
    again = voice.replan(plan, keep="durations")
    # the stand-in pitch graph answers its input + 0.2: a first plan and a second differ only by that echo
    a, b = plan.phrases[0], again.phrases[0]
    assert np.ptp(b.pitch - a.pitch) > 0  # not a copy
    wobble = lambda p: float(np.abs(np.diff(p.pitch, 2)).sum())  # noqa: E731
    assert wobble(b) > 0.5 * wobble(a) > 0  # the vibrato is there again
    assert b.raw_pitch is not None and not np.allclose(b.raw_pitch, b.pitch)


def test_a_stretch_predicted_again_leaves_the_rest_as_it_was(voice):
    s = toki.Score([toki.Note("か", "A4", 4, vib=0.5), toki.Note("ぜ", "C5", 4)], tempo=120)
    song = voice.sing(s, rules=False)
    new = voice.retake(song, at=(1.0, 1.5), seed=5)
    a, b = song.plan.phrases[0].pitch, new.plan.phrases[0].pitch
    changed = np.flatnonzero(a != b)
    t = song.plan.phrases[0].start - 0.3 + changed * (512 / 44100)
    assert len(changed) and t.min() >= 1.0 - 0.02 and t.max() <= 1.5 + 0.02


def test_export_refuses_to_write_into_the_export_it_reads(tmp_path, capsys):
    src = tmp_path / "v"
    (src / "acoustic").mkdir(parents=True)
    (src / "acoustic" / "keep.txt").write_text("x")
    assert export.main([str(src), str(src)]) == 2
    assert export.main([str(src), str(src / "out")]) == 2
    assert export.main([str(src)]) == 2
    assert (src / "acoustic" / "keep.txt").exists()


def test_render_takes_seed_zero(tmp_path, voice_dir, monkeypatch):
    from hinase_toki import cli
    from hinase_toki import voice as voice_mod

    seen = {}
    real = voice_mod.Voice.sing

    def sing(self, score, **kw):
        seen["seed"] = kw.get("seed")
        return real(self, score, **kw)

    monkeypatch.setattr(voice_mod.Voice, "sing", sing)
    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice_mod.Voice(voice_dir, _session=StandIn))
    toki.Score([toki.Note("か", "A4", 1)], tempo=120).save(tmp_path / "p.toki.yaml")
    text = (tmp_path / "p.toki.yaml").read_text(encoding="utf-8")
    (tmp_path / "p.toki.yaml").write_text(text + "seed: 7\n", encoding="utf-8")
    assert cli.main(["render", str(tmp_path / "p.toki.yaml"), "-o", str(tmp_path / "o.wav"), "--seed", "0"]) == 0
    assert seen["seed"] == 0


def test_what_a_user_can_put_right_is_a_toki_error(tmp_path, voice, monkeypatch):
    """A bad note name, an unknown word in a score line, a folder that is no voice, a lyric with no vowel, a bad
    seed and a bad TOKI_THREADS were bare ValueErrors (a traceback from the command)."""
    from hinase_toki import _session, errors
    from hinase_toki.voice import Voice

    with pytest.raises(errors.ScoreError, match="A4"):
        toki.Note("か", "H9", 1)
    f = tmp_path / "s.txt"
    f.write_text("か A4 1 wobble=2\n", encoding="utf-8")
    with pytest.raises(errors.ScoreError, match="wobble"):
        toki.Score.load(f)
    (tmp_path / "empty" / "acoustic").mkdir(parents=True)
    with pytest.raises(errors.NotAVoice) as e:
        Voice(tmp_path / "empty", _session=StandIn)
    assert isinstance(e.value, errors.VoiceNotFound) and isinstance(e.value, ValueError)
    with pytest.raises(errors.LyricError, match="vowel"):
        voice.sing(toki.Score([toki.Note("x", "A4", 1, phonemes=["k"])], tempo=120), rules=False)
    with pytest.raises(errors.ScoreError, match="seed"):
        voice.sing(toki.Score([toki.Note("か", "A4", 1)], tempo=120), seed=-1)
    monkeypatch.setenv("TOKI_THREADS", "many")
    with pytest.raises(errors.TokiError, match="TOKI_THREADS"):
        _session.ort_sessions()


def test_a_voice_at_another_sample_rate_is_refused(tmp_path):
    import json

    from fakes import TOKI_JSON, make_voice_dir
    from hinase_toki import errors
    from hinase_toki.voice import Voice

    folder = make_voice_dir(tmp_path / "v", {**TOKI_JSON, "sample_rate": 48000})
    assert json.loads((folder / "toki.json").read_text(encoding="utf-8"))["sample_rate"] == 48000
    with pytest.raises(errors.NotAVoice, match="48000"):
        Voice(folder, _session=StandIn)


def test_the_command_says_what_is_wrong_without_a_traceback(tmp_path, capsys, voice_dir, monkeypatch):
    from hinase_toki import cli
    from hinase_toki import voice as voice_mod

    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice_mod.Voice(voice_dir, _session=StandIn))
    p = tmp_path / "p.toki.yaml"
    p.write_text("tempo: 120\nnotes:\n- [か, A4, 1]\noptions: {wobble: 3}\n", encoding="utf-8")
    assert cli.main(["render", str(p), "-o", str(tmp_path / "o.wav")]) == cli.EXIT_SCORE
    assert "options" in capsys.readouterr().err
    p.write_text("tempo: 120\nnotes:\n- [か, A4, 1]\ncurves: {pitch: {unit: cents}}\n", encoding="utf-8")
    assert cli.main(["render", str(p), "-o", str(tmp_path / "o.wav")]) == cli.EXIT_SCORE
    assert "points" in capsys.readouterr().err


def test_a_midi_melody_is_sung_with_its_words_from_the_command(tmp_path, voice_dir, monkeypatch):
    from hinase_toki import cli
    from hinase_toki import voice as voice_mod

    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice_mod.Voice(voice_dir, _session=StandIn))
    mid = _midi(tmp_path / "m.mid", [(0, 120)])
    words = tmp_path / "w.txt"
    words.write_text("か" * 12, encoding="utf-8")
    out = tmp_path / "o.wav"
    assert cli.main(["sing", str(mid), "--lyrics", str(words), "--track", "1", "-o", str(out), "--quiet"]) == 0
    assert out.stat().st_size > 1000


def test_help_names_the_song_commands(capsys):
    from hinase_toki import cli

    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    assert "toki song explain" in text and "toki score midi" in text and "exit codes" in text


def test_a_score_from_an_openutau_project_saves_as_a_project_that_loads(tmp_path):
    # what a .ustx load keeps for baking back (its track) was written as an unknown key; now it is a key of a
    # .toki.yaml (the project keeps its singer), and a key that is not one is still left out
    score = toki.Score([toki.Note("か", "A4", 1)], tempo=120)
    score.meta["openutau_track"] = {"singer": "x"}
    score.meta["seed"] = 3
    score.meta["scratch"] = "not a project key"
    score.save(tmp_path / "p.toki.yaml")
    back = toki.Score.load(tmp_path / "p.toki.yaml")
    assert back.meta == {"seed": 3, "openutau_track": {"singer": "x"}} and len(list(back)) == 1
