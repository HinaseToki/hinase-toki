"""toki cover: the song folder written from the file you have."""

import mido
import pytest
import yaml

import hinase_toki as toki
from hinase_toki.song import cover as cv
from hinase_toki.song import spec as sp


def _mid(tmp_path, tempo_change=False):
    M, MM = mido.Message, mido.MetaMessage
    m = mido.MidiFile(type=1, ticks_per_beat=480)
    head = [MM("set_tempo", tempo=500000)] + ([MM("set_tempo", tempo=1000000, time=960)] if tempo_change else [])
    m.tracks.append(mido.MidiTrack(head))
    tune = [MM("track_name", name="Vocal")]
    for i, (p, w) in enumerate(((60, "ka"), (62, "ze"), (64, "no"), (65, "u"))):
        tune += [MM("lyrics", text=w), M("note_on", note=p, velocity=90), M("note_off", note=p, time=480)]
    m.tracks.append(mido.MidiTrack(tune))
    m.tracks.append(
        mido.MidiTrack(
            [M("note_on", note=n, velocity=80, time=0) for n in (36, 43, 48)]
            + [M("note_off", note=n, time=1920 if n == 36 else 0) for n in (36, 43, 48)]
        )
    )
    m.save(tmp_path / "song.mid")
    return tmp_path / "song.mid"


def test_a_midi_becomes_a_song_folder(tmp_path):
    path = cv.prepare(_mid(tmp_path), tmp_path / "out", quick=True)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["midi"] == "song.mid" and raw["melody_track"] == 1 and raw["tempo"] == 120
    assert raw["takes"]["seeds"] == [1] and raw["takes"]["retake"]["rounds"] == 0
    s = sp.load(path)
    assert s.missing() == []
    assert [n.lyric for n in toki.Score.load(s.score) if n.midi] == ["か", "ぜ", "の", "う"]


def test_a_tempo_change_is_written_as_beats_of_the_first_tempo(tmp_path):
    path = cv.prepare(_mid(tmp_path, tempo_change=True), tmp_path / "out")
    s = toki.Score.load(tmp_path / "out" / "score.txt")
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["tempo"] == 120
    assert [n.beats for n in s] == [
        1.0,
        1.0,
        2.0,
        2.0,
    ]  # the half-speed half lasts twice as long, in beats of the first tempo
    assert s.seconds == pytest.approx(toki.Score.load(tmp_path / "song.mid").seconds)


def test_ust_parts_and_a_recording(tmp_path):
    def ust(name, rows):
        text = "[#SETTING]\r\nTempo=132\r\n" + "".join(
            f"[#{i:04d}]\r\nLength={n}\r\nLyric={ly}\r\nNoteNum={p}\r\n" for i, (n, p, ly) in enumerate(rows)
        )
        (tmp_path / name).write_bytes((text + "[#TRACKEND]\r\n").encode("cp932"))
        return tmp_path / name

    lead = ust("main.ust", [(480, 67, "あ"), (60, 60, "R"), (480, 69, "い")])
    harm = ust("harm.ust", [(480, 64, "あ"), (540, 65, "い")])
    (tmp_path / "inst.wav").write_bytes(b"RIFF")
    path = cv.prepare(lead, tmp_path / "out", voices=[(harm, -1.0, -10.0)], backing=tmp_path / "inst.wav", through=0.3)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["band"] == {"source": "audio", "audio": "backing.wav"} and raw["tidy"] is False
    assert raw["voices"] == [{"score": "voice1.txt", "pan": -1.0, "db": -10.0}] and raw["harmony"] == {"enabled": False}
    assert sp.load(path).missing() == []
    assert [n.beats for n in toki.Score.load(tmp_path / "out" / "score.txt")] == [1.125, 1.0]  # sung through
    alone = yaml.safe_load(cv.prepare(lead, tmp_path / "alone").read_text(encoding="utf-8"))
    assert alone["band"] == {"source": "none"}


def test_voice_argument():
    assert cv.voice_arg("harm.ust") == (cv.Path("harm.ust"), 0.0, -8.0)
    assert cv.voice_arg("harm.ust:-1") == (cv.Path("harm.ust"), -1.0, -8.0)
    assert cv.voice_arg("C:/songs/harm.ust:0.5:-10") == (cv.Path("C:/songs/harm.ust"), 0.5, -10.0)
