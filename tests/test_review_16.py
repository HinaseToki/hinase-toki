"""Regressions from the review of 16.0: scores read from odd MIDI and UST files."""

import mido

from hinase_toki._score_io import meta_text, text_encoding
from hinase_toki.score import Score


def _save(path, tracks):
    m = mido.MidiFile(type=1 if len(tracks) > 1 else 0)
    for events in tracks:
        tr, last = mido.MidiTrack(), 0
        for tick, msg in sorted(events, key=lambda e: e[0]):
            tr.append(msg.copy(time=tick - last))
            last = tick
        m.tracks.append(tr)
    m.save(str(path))
    return path


def _tune(n=16, channel=0):
    out = []
    for i in range(n):
        out.append((i * 480, mido.Message("note_on", note=60 + i % 5, velocity=90, channel=channel)))
        out.append((i * 480 + 400, mido.Message("note_off", note=60 + i % 5, channel=channel)))
    return out


def test_a_files_texts_decide_their_encoding_together():
    korean = [w.encode("cp949").decode("latin-1") for w in "가나다라마바사아자차카타파하"]
    enc = text_encoding(korean)
    assert enc == "cp949" and "".join(meta_text(t, enc) for t in korean) == "가나다라마바사아자차카타파하"
    japanese = [w.encode("cp932").decode("latin-1") for w in ["か", "ぜ", "の", "歌"]]
    enc = text_encoding(japanese)
    assert enc == "cp932" and "".join(meta_text(t, enc) for t in japanese) == "かぜの歌"
    assert meta_text("かぜ".encode().decode("latin-1")) == "かぜ"


def test_a_cvvc_scores_vowel_to_consonant_notes_hold_the_syllable(tmp_path):
    body = "[#SETTING]\nTempo=120\n"
    for i, (ly, pitch, ticks) in enumerate(
        [("- ka", 60, 480), ("a s", 60, 120), ("sa", 62, 480), ("a n", 62, 120), ("na", 64, 480)]
    ):
        body += f"[#{i:04d}]\nLength={ticks}\nLyric={ly}\nNoteNum={pitch}\n"
    f = tmp_path / "cvvc.ust"
    f.write_text(body + "[#TRACKEND]\n", encoding="utf-8")
    assert [(n.lyric, n.midi, n.beats) for n in Score.load(f)] == [("か", 60, 1.25), ("さ", 62, 1.25), ("な", 64, 1.0)]


def test_one_tracks_drums_are_not_sung(tmp_path):
    drums = []
    for i in range(16):
        drums.append((i * 480 + 240, mido.Message("note_on", note=36, velocity=90, channel=9)))
        drums.append((i * 480 + 300, mido.Message("note_off", note=36, channel=9)))
    f = _save(tmp_path / "type0.mid", [_tune() + drums])
    sung = [n.midi for n in Score.load(f) if n.midi is not None]
    assert len(sung) == 16 and 36 not in sung and not Score.midi_tracks(f)[0]["drums"]


def test_words_on_a_track_of_their_own_are_sung(tmp_path):
    words = [(i * 480, mido.MetaMessage("lyrics", text=s)) for i, s in enumerate(["ka", "ze", "no", "u"] * 4)]
    f = _save(tmp_path / "kar.mid", [words, _tune()])
    assert [n.lyric for n in Score.load(f) if n.midi is not None][:4] == ["か", "ぜ", "の", "う"]
    assert Score.midi_tracks(f)[0]["words"] == 16
