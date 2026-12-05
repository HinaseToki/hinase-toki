"""Tempo maps, .toki.yaml and .ustx round trips, MIDI with lyrics."""

import mido
import pytest

import hinase_toki as toki
from hinase_toki import hub


def song():
    s = toki.Score(
        [toki.Note("か", "A4", 1, vib=0.3), toki.Note.rest(0.5), toki.Note("ら", "C5", 2, phonemes=["r", "a"])],
        tempo=[(0, 120), (1.5, 90)],
    )
    s.curves["pitch"] = toki.Curve([(0.2, 0), (0.6, 50)], unit="cents")
    s.phrase_seeds = {0: 7}
    s.meta = {"voice": "toki-1.4", "seed": 3, "options": {"vowel_br": -6}}
    return s


def test_tempo_map_places_notes():
    s = song()
    assert s.time_at(1.5) == pytest.approx(0.75) and s.seconds == pytest.approx(0.75 + 2 * 60 / 90)
    bpm, notes = s._for_engine()
    assert bpm == 120 and notes[2].beats == pytest.approx(2 * 120 / 90)


def test_toki_yaml_keeps_everything(tmp_path):
    s = song()
    s.save(tmp_path / "p.toki.yaml")
    back = toki.Score.load(tmp_path / "p.toki.yaml")
    assert back == s and back.tempo == s.tempo and back.curves == s.curves
    assert back.phrase_seeds == {0: 7} and back.meta["options"] == {"vowel_br": -6}


def test_ustx_round_trip_keeps_notes_tempo_phonemes_and_add_curves(tmp_path):
    s = song()
    s.save(tmp_path / "p.ustx")
    back = toki.Score.load(tmp_path / "p.ustx")
    assert [(n.lyric, n.midi, n.beats, n.phonemes) for n in back] == [(n.lyric, n.midi, n.beats, n.phonemes) for n in s]
    assert back.tempo == s.tempo
    assert [round(v) for _, v in back.curves["pitch"].points] == [0, 50]


def test_txt_keeps_a_tempo_map(tmp_path):
    s = song()
    s.save(tmp_path / "p.txt")
    assert toki.Score.load(tmp_path / "p.txt").tempo == s.tempo


def test_midi_with_lyrics(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(100))])
    for i, n in enumerate((69, 71, 72)):
        tr += [
            mido.Message("note_on", note=n, velocity=90, time=240 if i else 0),
            mido.Message("note_off", note=n, time=480),
        ]
    mid.tracks.append(tr)
    mid.save(tmp_path / "m.mid")
    s = toki.Score.load(tmp_path / "m.mid", lyrics="きゃっと")
    sung = [n for n in s if n.midi is not None]
    assert [n.lyric for n in sung] == ["きゃっ", "と", "ー"] and s.tempo == 100


def test_a_written_ustx_sings_in_openutau_with_toki(tmp_path):
    import yaml

    toki.Score([toki.Note("か", "A4", 1)], tempo=120).save(tmp_path / "p.ustx")
    track = yaml.safe_load((tmp_path / "p.ustx").read_text(encoding="utf-8"))["tracks"][0]
    assert track["singer"] == "HinaseToki_" + hub.LATEST.split("-", 1)[1]   # the default voice's voicebank
    assert track["phonemizer"] == "OpenUtau.Core.DiffSinger.DiffSingerJapanesePhonemizer"
    assert track["renderer_settings"] == {"renderer": "DIFFSINGER"}


def test_a_ustx_keeps_its_own_singer(tmp_path):
    import yaml

    toki.Score([toki.Note("か", "A4", 1)], tempo=120).save(tmp_path / "a.ustx")
    raw = yaml.safe_load((tmp_path / "a.ustx").read_text(encoding="utf-8"))
    raw["tracks"][0].update(singer="Other", phonemizer="OpenUtau.Core.DefaultPhonemizer")
    (tmp_path / "a.ustx").write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    toki.Score.load(tmp_path / "a.ustx").save(tmp_path / "b.ustx")
    track = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["tracks"][0]
    assert (track["singer"], track["phonemizer"]) == ("Other", "OpenUtau.Core.DefaultPhonemizer")


def test_a_written_ustx_has_only_lyrics_the_voicebank_reads(tmp_path):
    import yaml

    from hinase_toki import _ustx

    notes = [toki.Note(ly, "A4", 1) for ly in ("か", "かっ", "ー", "しよう", "きゃ", "ん")]
    toki.Score(notes, tempo=120).save(tmp_path / "p.ustx")
    raw = yaml.safe_load((tmp_path / "p.ustx").read_text(encoding="utf-8"))
    lyrics = [n["lyric"] for n in raw["voice_parts"][0]["notes"]]
    assert lyrics == ["か", "k a cl", "a", "sh i yo u", "きゃ", "ん"]
    assert all(ly in _ustx._dictionary() or _ustx._as_phonemes(ly) for ly in lyrics)
    back = toki.Score.load(tmp_path / "p.ustx")
    assert [n.phonemes for n in back] == [None, ("k", "a", "cl"), ("a",), ("sh", "i", "yo", "u"), None, None]
