"""ai/cover/band: the band under the voice - a soundfont's MIDI without the melody, a recording lined up with the
score, the old synthesised band where neither can be had."""

import mido
import numpy as np
import pytest

from hinase_toki.song._midi import MidiFile
from hinase_toki.song import band as bd
from hinase_toki.song import mix as mx
from hinase_toki.song import spec as sp

SR = 44100


def song_midi(path):
    m = mido.MidiFile(type=1, ticks_per_beat=480)
    conductor = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)])
    melody, bass = mido.MidiTrack(), mido.MidiTrack()
    for tr, ch, note in ((melody, 0, 72), (bass, 1, 40)):
        tr.append(mido.Message("program_change", channel=ch, program=33 if ch else 0, time=0))
        for _ in range(4):
            tr.append(mido.Message("note_on", channel=ch, note=note, velocity=90, time=0))
            tr.append(mido.Message("note_off", channel=ch, note=note, velocity=0, time=480))
    m.tracks += [conductor, melody, bass]
    m.save(str(path))
    return path


def test_the_soundfont_gets_the_midi_without_its_melody(tmp_path):
    out = bd.midi_without(song_midi(tmp_path / "s.mid"), 1, tmp_path / "band.mid")
    mf = MidiFile(out)
    notes = [m.note for _, ev in mf.tracks for _, m in ev if m.type == "note_on"]
    assert notes == [40] * 4 and mf.bpm == pytest.approx(120)
    assert [m.program for _, ev in mf.tracks for _, m in ev if m.type == "program_change"] == [33]
    assert MidiFile(out).length == pytest.approx(MidiFile(tmp_path / "s.mid").length, abs=0.01)


def clicks(times, total, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int(total * SR))
    for t in times:
        a = int(t * SR)
        y[a : a + 2000] += rng.standard_normal(2000) * np.exp(-np.arange(2000) / 300)
    return y


def test_a_recording_is_lined_up_with_the_midi_by_its_onsets():
    rng = np.random.default_rng(1)
    times = np.cumsum(rng.uniform(0.15, 0.6, 120))
    ref = clicks(times, times[-1] + 2)
    rec = clicks(times + 1.23, times[-1] + 4, seed=2) + rng.standard_normal(int((times[-1] + 4) * SR)) * 0.01
    got = bd.align(ref, rec)
    assert got["offset"] == pytest.approx(1.23, abs=0.011) and got["confidence"] > 6
    assert got["drift_ms"] is None or got["drift_ms"] <= 20


def test_a_recording_is_placed_by_its_offset(tmp_path, monkeypatch):
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\nband: {source: audio, audio: inst.wav, offset: 0.5}\n", encoding="utf-8"
    )
    s = sp.load(tmp_path / "song.yaml")
    x = np.zeros(3 * SR, np.float32)
    x[int(1.5 * SR)] = 1
    monkeypatch.setattr(bd, "stereo", lambda p: (x, x * 0.5))
    L, R, info = bd.band(s, tmp_path, at_least=4 * SR)
    assert np.argmax(L) == SR and R.max() == 0.5 and len(L) == 4 * SR  # 1.5 s in the recording is 1.0 s of the score
    assert info == {"source": "audio", "offset": 0.5}


def test_auto_falls_back_to_the_synthesised_band_and_says_why(tmp_path, monkeypatch):
    (tmp_path / "song.yaml").write_text("score: s.txt\ntempo: 120\nmidi: m.mid\nmelody_track: 1\n", encoding="utf-8")
    s = sp.load(tmp_path / "song.yaml")
    monkeypatch.setattr(bd, "fluidsynth", lambda: None)
    monkeypatch.setattr(mx, "band", lambda midi, track, cache=None: (np.ones(10), np.ones(10)))
    L, R, info = bd.band(s, tmp_path)
    assert len(L) == 10 and info["source"] == "synth" and "FluidSynth" in info["note"]
    monkeypatch.setattr(bd, "fluidsynth", lambda: "/bin/fluidsynth")
    monkeypatch.setattr(bd, "soundfont", lambda setting=None: tmp_path / "gm.sf2")
    monkeypatch.setattr(bd, "render_soundfont", lambda midi, track, sf, work: (np.zeros(5), np.zeros(5)))
    assert bd.band(s, tmp_path)[2] == {"source": "soundfont", "soundfont": "gm.sf2"}


def test_soundfont_is_found_where_it_is_set(tmp_path, monkeypatch):
    sf = tmp_path / "my.sf2"
    sf.write_bytes(b"x")
    assert bd.soundfont(sf) == sf
    monkeypatch.setenv("HINASE_SOUNDFONT", str(sf))
    assert bd.soundfont(None) == sf


def test_a_recording_that_drifts_from_the_midi_says_so():
    rng = np.random.default_rng(3)
    times = np.cumsum(rng.uniform(0.15, 0.6, 240))
    ref = clicks(times, times[-1] + 2)
    rec = clicks(times * 1.004 + 0.5, times[-1] * 1.004 + 3, seed=4)
    assert bd.align(ref, rec)["drift_ms"] >= 100


def test_a_recording_is_lined_up_with_the_sung_notes_when_there_is_no_midi():
    rng = np.random.default_rng(3)
    pitches = rng.choice([60, 62, 64, 65, 67, 69, 71], 60)
    notes = [(i * 0.5, 0.45 if i % 3 else 0.2, int(p)) for i, p in enumerate(pitches)]
    rec = 0.01 * rng.normal(0, 1, int(40 * bd.SR))
    for a, d, p in notes:  # the band plays her note an octave down, 2.34 s into the recording
        n = int(d * bd.SR)
        at = int((a + 2.34) * bd.SR)
        rec[at : at + n] += 0.3 * np.sin(2 * np.pi * 440 * 2 ** ((p - 81) / 12) * np.arange(n) / bd.SR)
    got = bd.align_score(notes, rec, 120.0)
    assert abs(got["offset"] - 2.34) <= 0.03 and got["confidence"] >= 4 and got["by"] == "score"
    blind = bd.align_score(notes, 0.1 * rng.normal(0, 1, int(40 * bd.SR)), 120.0)
    assert blind["confidence"] < 4  # nothing of her tune in it: a guess, and it says so


def test_a_recording_that_covers_too_little_is_not_found_and_a_short_one_has_a_chroma():
    import numpy as np

    from hinase_toki._audio import SR
    from hinase_toki.song import band as bd

    sung = [(i * 0.5, 0.5, 60 + i % 7) for i in range(400)]
    got = bd.align_score(sung, np.random.default_rng(0).normal(0, 0.1, SR * 20), 120.0)
    assert got["offset"] == 0.0 and got["confidence"] == 0.0
    assert bd.chroma(np.zeros(4000))[1].shape == (1, 12)
