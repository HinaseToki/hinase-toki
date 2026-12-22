"""An OpenUtau project of several tracks (hinase_toki.openutau.Project), and every track of a .ustx read.

tests/data/two_tracks.ustx was made by the library: Score.save of a lead (か ら, rest, さ at 120 BPM) and of a
harmony (か ら, with a tension curve 0 -> 1.5 logit over its first half second), each part placed in a Project,
the harmony on track 1 a bar later at volume -6 and pan 30.
"""

import logging
import wave
from pathlib import Path

import pytest
import yaml

import hinase_toki as toki
from hinase_toki import openutau
from hinase_toki.errors import ScoreError, UnsupportedControl

N = toki.Note
TWO = Path(__file__).parent / "data" / "two_tracks.ustx"


@pytest.fixture
def voice(tmp_path):
    from fakes import StandIn, make_voice_dir
    from hinase_toki.voice import Voice

    folder = make_voice_dir(tmp_path / "voice")
    (folder / "acoustic" / "dsconfig.yaml").write_text("use_key_shift_embed: true\n", encoding="utf-8")
    return Voice(folder, _session=StandIn)


def _wav(path, seconds=2.0, rate=44100):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))
    return path


def _lines():
    lead = toki.Score([N("か", "A4", 1), N("ぜ", "C5", 1), N("ら", "B4", 2), N.rest(1), N("と", "G4", 1)], 120)
    low = toki.Score([N("か", "E4", 1), N("ぜ", "G4", 1), N("ら", "G4", 2), N.rest(1), N("と", "E4", 1)], 120)
    high = toki.Score([N("か", "C5", 2), N("ら", "D5", 2), N.rest(1), N("と", "B4", 1)], 120)
    return lead, low, high


def test_three_voice_tracks_and_a_backing_round_trip(voice, tmp_path):
    lead, low, high = _lines()
    song = openutau.Project(lead.tempo_map, offset=1.25, name="cover")
    song.add_voice(openutau.bake_part(voice, lead, seed=1), name="Lead")
    song.add_voice(openutau.bake_part(voice, low, seed=2), name="Low", volume=-6, pan=-30)
    song.add_voice(openutau.bake_part(voice, high, seed=3), name="High", volume=-4.5, pan=40, mute=True)
    song.add_wave(_wav(tmp_path / "inst.wav"), name="Backing", volume=-3)
    song.save(tmp_path / "cover.ustx")

    back = openutau.Project.load(tmp_path / "cover.ustx")
    assert back == song
    assert [t.name for t in back.tracks] == ["Lead", "Low", "High", "Backing"]
    assert [(t.volume, t.pan, t.mute) for t in back.tracks] == [
        (0, 0, False),
        (-6, -30, False),
        (-4.5, 40, True),
        (-3, 0, False),
    ]
    back.save(tmp_path / "again.ustx")
    assert (tmp_path / "again.ustx").read_bytes() == (tmp_path / "cover.ustx").read_bytes()
    doc = yaml.safe_load((tmp_path / "cover.ustx").read_text(encoding="utf-8"))
    assert doc["wave_parts"] == [
        {
            "name": "inst.wav",
            "comment": "",
            "track_no": 3,
            "position": 0,
            "relative_path": "inst.wav",
            "file_duration_ms": 2000,
            "skip": 0,
            "trim": 0,
        }
    ]
    assert [p["track_no"] for p in doc["voice_parts"]] == [0, 1, 2]
    # every track reads back as the score its part was baked from
    for k, line in enumerate((lead, low, high)):
        sung = [n.lyric for n in toki.Score.load(tmp_path / "cover.ustx", track=k) if n.lyric not in ("", "AP")]
        assert sung == [n.lyric for n in line if n.midi is not None]


def test_the_offset_moves_the_voice_parts_and_not_the_recording(voice, tmp_path):
    lead = _lines()[0]
    song = openutau.Project(120, offset=1.25)  # 1.25 s at 120 BPM: 2.5 beats, 1200 ticks
    song.add_voice(openutau.bake_part(voice, lead, seed=1))
    song.add_wave(_wav(tmp_path / "inst.wav"))
    song.save(tmp_path / "a.ustx")
    doc = yaml.safe_load((tmp_path / "a.ustx").read_text(encoding="utf-8"))
    assert [p["position"] for p in doc["voice_parts"]] == [1200]
    assert [p["position"] for p in doc["wave_parts"]] == [0]
    assert all(p.get("skip", 0) == 0 for p in doc["wave_parts"])  # OpenUtau would not skip the audio's start

    late = openutau.Project(120, offset=-1.25)  # the recording starts after the score
    late.add_voice(openutau.bake_part(voice, lead, seed=1))
    late.add_wave(tmp_path / "inst.wav")
    assert [t.parts[0].position for t in late.tracks] == [0, 1200]

    # a tempo change moves with the voice parts: the lead-in is at the first tempo
    moved = openutau.Project([(0.0, 120.0), (4.0, 90.0)], offset=1.25)
    assert moved.tempos == [(0, 120.0), (4 * 480 + 1200, 90.0)]


def test_a_part_baked_at_another_tempo_is_refused(voice):
    song = openutau.Project(100)
    with pytest.raises(ScoreError, match="tempo"):
        song.add_voice(openutau.bake_part(voice, _lines()[0], seed=1))


def test_bake_writes_a_project_of_one_baked_part(voice, tmp_path):
    lead = _lines()[0]
    report = openutau.bake(voice, lead, tmp_path / "b.ustx", seed=4, feel="lead:0.7")
    part = openutau.bake_part(voice, lead, seed=4, feel="lead:0.7")
    assert report == {"path": str(tmp_path / "b.ustx"), **part.report}
    song = openutau.Project(lead.tempo_map, comment=part.comment)
    song.add_voice(part)
    (tmp_path / "p").mkdir()
    song.save(tmp_path / "p" / "b.ustx")
    assert (tmp_path / "p" / "b.ustx").read_bytes() == (tmp_path / "b.ustx").read_bytes()
    assert song.tracks[0].name == "Toki (baked)" and song.tracks[0].singer == report["singer"]


def test_the_two_track_fixture_keeps_track_1(tmp_path):
    lead, harmony = toki.Score.load(TWO), toki.Score.load(TWO, track=1)
    assert [(n.lyric, n.midi) for n in lead if n.midi is not None] == [("か", 69), ("ら", 71), ("さ", 72)]
    assert [(n.lyric, n.midi, n.beats) for n in harmony] == [("", None, 4), ("か", 64, 1), ("ら", 67, 1)]  # a bar in
    assert harmony.curves["tension"] == toki.Curve([(2.0, 0.0), (2.5, 1.5)], unit="logit")  # TENC 0 -> 30
    assert "tension" not in lead.curves

    song = openutau.Project.load(TWO)
    assert [(t.name, t.volume, t.pan) for t in song.tracks] == [("Lead", 0, 0), ("Harmony", -6, 30)]
    song.save(tmp_path / "again.ustx")
    again = openutau.Project.load(tmp_path / "again.ustx")
    assert again == song and again.tracks[1].parts[0].position == 1920
    assert list(toki.Score.load(tmp_path / "again.ustx", track=1)) == list(harmony)
    with pytest.raises(ScoreError, match="no track 2"):
        toki.Score.load(TWO, track=2)


def test_a_track_with_a_tension_curve_is_kept_by_a_project_and_named_by_a_ust(tmp_path, caplog):
    harmony = toki.Score.load(TWO, track=1)
    harmony.save(tmp_path / "h.toki.yaml")  # everything: the TENC curve and the track's singer
    again = toki.Score.load(tmp_path / "h.toki.yaml")
    assert again.same(harmony) and again.curves["tension"] == harmony.curves["tension"]
    assert again.meta["openutau_track"] == harmony.meta["openutau_track"]
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        harmony.save(tmp_path / "h.ust")  # a UST has no curves: the save says which it left out
    assert "curves (tension)" in caplog.text
    back = toki.Score.from_ust(tmp_path / "h.ust")
    assert [(n.lyric, n.midi, n.beats) for n in back] == [(n.lyric, n.midi, n.beats) for n in harmony]
    assert not back.curves


def test_the_first_track_with_notes_is_read_by_default(tmp_path):
    song = openutau.Project.load(TWO)
    song.tracks.insert(0, openutau.Track("Backing", [openutau.WavePart(tmp_path / "inst.wav")]))
    song.save(tmp_path / "b.ustx")
    assert [n.lyric for n in toki.Score.load(tmp_path / "b.ustx") if n.midi is not None] == ["か", "ら", "さ"]


def test_overlapping_notes_are_left_out_as_openutau_leaves_them_out(tmp_path):
    song = openutau.Project.load(TWO)
    lead = song.tracks[0].parts[0]
    assert isinstance(lead, openutau.VoicePart)
    lead.notes.insert(1, {**lead.notes[0], "position": 240, "duration": 120, "lyric": "ぜ"})  # starts inside か
    song.save(tmp_path / "o.ustx")
    with pytest.warns(UserWarning, match="1 note starting before the note before has ended is left out.*tick 240"):
        score = toki.Score.load(tmp_path / "o.ustx")
    assert [n.lyric for n in score if n.midi is not None] == ["か", "ら", "さ"]
    assert score.seconds == toki.Score.load(TWO).seconds


def test_a_tension_curve_goes_to_openutau_as_tenc_and_back(tmp_path, voice):
    score = toki.Score([N("か", "A4", 2)], 120)
    score.curves["tension"] = toki.Curve([(0.0, -1.0), (0.5, 2.0)], unit="logit")
    score.save(tmp_path / "t.ustx")
    doc = yaml.safe_load((tmp_path / "t.ustx").read_text(encoding="utf-8"))
    # the last value is held to the part's end (tick 960), where OpenUtau would go back to TENC's default
    assert doc["voice_parts"][0]["curves"] == [{"xs": [0, 480, 960], "ys": [-20, 40, 40], "abbr": "tenc"}]
    assert toki.Score.load(tmp_path / "t.ustx").curves["tension"] == score.curves["tension"]
    with pytest.raises(UnsupportedControl, match="tension"):  # a voice without tension cannot sing it
        voice.plan(score)


def test_a_late_recording_is_placed_through_the_tempo_map():
    # 1.25 s: 0.5 s at 120 BPM (one beat), then 0.75 s at 60 BPM (0.75 beat): beat 1.75, tick 840
    late = openutau.Project([(0, 120), (1, 60)], offset=-1.25)
    late.add_wave("inst.wav")
    assert late.tracks[0].parts[0].position == 840
    assert late.tempos == [(0, 120), (480, 60)]


def _part(notes, position, name):
    notes = [{"position": at, "duration": d, "tone": 60, "lyric": lyric} for at, d, lyric in notes]
    return openutau.VoicePart(notes, [], position, 1920, name)


def test_notes_of_overlapping_parts_are_all_sung_and_cut_short_where_the_next_starts(tmp_path):
    song = openutau.Project(120)
    song.tracks.append(openutau.Track("Lead"))
    song.tracks[0].parts += [
        _part([(0, 960, "か"), (960, 960, "ら")], 0, "A"),
        _part([(0, 960, "と")], 480, "B"),  # a part over part A, as OpenUtau sings it: both sing
    ]
    song.save(tmp_path / "o.ustx")
    with pytest.warns(UserWarning, match="parts overlap.*2 notes cut short.*tick 0"):
        score = toki.Score.load(tmp_path / "o.ustx")
    assert [(n.lyric, n.beats) for n in score] == [("か", 1), ("と", 1), ("ら", 2)]


def test_the_overlap_rule_is_kept_inside_each_part(tmp_path):
    song = openutau.Project(120)
    song.tracks.append(openutau.Track("Lead"))
    song.tracks[0].parts += [
        _part([(0, 480, "か")], 0, "A"),
        _part([(0, 960, "ら"), (480, 480, "さ")], 960, "B"),  # さ starts inside ら: OpenUtau leaves it out
    ]
    song.save(tmp_path / "o.ustx")
    with pytest.warns(UserWarning, match=r"track 0: 1 note starting before .* left out.*tick 1440"):
        score = toki.Score.load(tmp_path / "o.ustx")
    assert [(n.lyric, n.beats) for n in score] == [("か", 1), ("", 1), ("ら", 2)]


def test_a_loaded_project_keeps_its_lead_in_when_told_it(voice, tmp_path):
    lead = toki.Score([N("か", "A4", 2), N("ら", "B4", 2), N("と", "G4", 2)], [(0, 120), (3, 90)])
    song = openutau.Project(lead.tempo_map, offset=1.0, name="a")
    song.add_voice(openutau.bake_part(voice, lead, seed=1), name="Lead")
    song.save(tmp_path / "a.ustx")

    back = openutau.Project.load(tmp_path / "a.ustx", offset=1.0)
    assert back == song and back.tempo_map == song.tempo_map
    back.add_voice(openutau.bake_part(voice, lead, seed=2), name="Again")
    assert [t.parts[0].position for t in back.tracks] == [960, 960]
    # without the offset the lead-in is part of the tempo map, and a part baked without it is refused
    with pytest.raises(ScoreError, match="tempo"):
        openutau.Project.load(tmp_path / "a.ustx").add_voice(openutau.bake_part(voice, lead, seed=2))
    with pytest.raises(ScoreError, match="lead-in"):
        openutau.Project.load(tmp_path / "a.ustx", offset=4.0)  # the tempo change at tick 2400 is inside it


def test_a_project_without_tracks_reads_as_score_load_reads_it(tmp_path):
    doc = {"resolution": 480, "tempos": [{"position": 0, "bpm": 120}]}
    doc["voice_parts"] = [{"track_no": 0, "position": 0, "notes": [{"position": 0, "duration": 480, "tone": 60}]}]
    (tmp_path / "bare.ustx").write_text(yaml.safe_dump(doc), encoding="utf-8")
    song = openutau.Project.load(tmp_path / "bare.ustx")
    assert len(song.tracks) == 1 and len(song.tracks[0].parts) == 1
    assert [n.midi for n in toki.Score.load(tmp_path / "bare.ustx")] == [60]


def test_a_tempo_is_any_real_number_and_compared_with_a_part_to_rounding(voice):
    import numpy as np

    assert openutau.Project(np.int64(120)).tempo_map == [(0.0, 120)]
    lead = _lines()[0]
    part = openutau.bake_part(voice, lead, seed=1)
    openutau.Project(120 + 1e-9).add_voice(part)
