"""Regressions found by the first bug hunt after the breath policy, the UST writer and the OpenUtau project."""

import pytest
import yaml

from hinase_toki import Curve, Note, Score
from hinase_toki.errors import ScoreError


# ---------------------------------------------------------------- the score itself
def test_a_score_with_a_tempo_map_can_be_hashed():
    a = Score([Note("ら", 60, 1)], [(0, 120), (4, 90)])
    b = Score([Note("ら", 60, 1)], [(0, 120), (4, 90)])
    assert hash(a) == hash(b) and len({a, b}) == 1
    assert hash(Score([Note("ら", 60, 1)], 120)) == hash(Score([Note("ら", 60, 1)], 120))


def test_transpose_moves_a_pitch_curve_that_replaces_the_pitch(tmp_path):
    s = Score([Note("ら", "A4", 2)], tempo=120)
    s.curves["pitch"] = Curve([(0.0, 69.0), (1.0, 69.5)], unit="midi", mode="replace")
    s.curves["dynamics"] = Curve([(0.0, -3.0)], unit="dB")
    up = s.transpose(12)
    assert up[0].midi == 81 and up.curves["pitch"].points == ((0.0, 81.0), (1.0, 81.5))
    assert up.curves["pitch"].mode == "replace" and up.curves["dynamics"] == s.curves["dynamics"]
    assert s.curves["pitch"].points == ((0.0, 69.0), (1.0, 69.5))  # the score it was made from is left alone
    up.save(tmp_path / "up.ustx")  # written as cents from the notes: none, not an octave back down
    pitd = yaml.safe_load((tmp_path / "up.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["curves"][0]
    assert pitd["abbr"] == "pitd" and [round(y) for y in pitd["ys"]][:2] == [0, 50]
    bent = Score([Note("ら", "A4", 2)], tempo=120)
    bent.curves["pitch"] = Curve([(0.0, 0.0), (1.0, 30.0)], unit="cents")
    assert bent.transpose(12).curves["pitch"] == bent.curves["pitch"]  # a bend in cents goes with the notes


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_tempo_or_a_length_that_is_not_a_number_is_refused(tmp_path, bad):
    one = [Note("か", "A4", 1)]
    with pytest.raises(ScoreError, match="tempo"):
        Score(one, bad)
    with pytest.raises(ScoreError, match="tempo"):
        Score(one, [(0, 120), (4, bad)])
    with pytest.raises(ScoreError, match="tempo"):
        Score(one, [(0, 120), (bad, 90)])
    with pytest.raises(ScoreError, match="length"):
        Note("か", "A4", bad)
    with pytest.raises(ScoreError, match="tempo"):
        Score(one, 120)._for_engine(bad)
    (tmp_path / "n.txt").write_text(f"tempo: {bad}\nか A4 1\n", encoding="utf-8")
    with pytest.raises(ScoreError, match=r"n\.txt.*tempo"):
        Score.load(tmp_path / "n.txt")
    (tmp_path / "b.txt").write_text(f"tempo: 120\nか A4 {bad}\n", encoding="utf-8")
    with pytest.raises(ScoreError, match=r"b\.txt.*length"):
        Score.load(tmp_path / "b.txt")


@pytest.mark.parametrize("pitch", [128, 200, -1, -5, "G#15", "A44", True, [60], float("nan")])
def test_a_pitch_outside_midi_is_refused_where_the_note_is_made(pitch):
    with pytest.raises(ScoreError, match="か"):
        Note("か", pitch, 1)


def test_the_whole_midi_range_is_a_pitch():
    assert [Note("か", p, 1).midi for p in (0, 127, "C-1", "G9")] == [0, 127, 0, 127]
    assert Note("か", "A4", 1).replace(pitch=60).midi == 60 and Note.rest(1).midi is None
    with pytest.raises(ScoreError):
        Score([Note("か", 127, 1)], 120).transpose(1)


# ---------------------------------------------------------------- .txt scores
BOM = "\ufeff"


@pytest.mark.parametrize("first", ["tempo: 120", "# a comment\ntempo: 120", "か A4 1\ntempo: 120"])
def test_a_txt_score_saved_with_a_byte_order_mark_is_read(tmp_path, first):
    (tmp_path / "b.txt").write_text(BOM + first + "\nき B4 1\n", encoding="utf-8")
    back = Score.load(tmp_path / "b.txt")
    assert back.tempo == 120.0 and [n.lyric for n in back][-1] == "き" and BOM not in "".join(n.lyric for n in back)
    from hinase_toki import _score

    assert _score.score_tempo(tmp_path / "b.txt") == 120.0


@pytest.mark.parametrize("line", ["tempo: 100", "  tempo: 100", "Tempo 100", "tempo : 100", "TEMPO: 100", "tempo:100"])
def test_every_line_the_txt_reader_takes_for_the_tempo_line_gives_the_tempo(tmp_path, line):
    from hinase_toki import _score

    (tmp_path / "t.txt").write_text(line + "\nか A4 1\n", encoding="utf-8")
    assert Score.load(tmp_path / "t.txt").tempo == 100.0 and len(Score.load(tmp_path / "t.txt")) == 1
    assert _score.score_tempo(tmp_path / "t.txt") == 100.0


def test_a_lone_tempo_change_does_not_become_the_tempo_from_the_start(tmp_path):
    (tmp_path / "t.txt").write_text("tempo: 140 at 32\nか A4 1\n", encoding="utf-8")
    with pytest.raises(ScoreError, match=r"t\.txt.*beat 0"):
        Score.load(tmp_path / "t.txt")
    (tmp_path / "u.txt").write_text("tempo: 120\ntempo: 140 at 32\nか A4 1\n", encoding="utf-8")
    assert Score.load(tmp_path / "u.txt").tempo == [(0.0, 120.0), (32.0, 140.0)]
    (tmp_path / "v.txt").write_text("tempo: 140 at 0\nか A4 1\n", encoding="utf-8")
    assert Score.load(tmp_path / "v.txt").tempo == 140.0


def test_a_lyric_with_spaces_is_written_to_a_txt_so_that_it_reads_back(tmp_path):
    s = Score([Note("か", "A4", 1), Note("かっ", "A4", 1), Note("ー", "A4", 1)], 120)
    s.save(tmp_path / "p.ustx")
    read = Score.load(tmp_path / "p.ustx")  # what the dictionary has no entry for comes back as phonemes
    assert read[1].lyric == "k a cl" and read[1].phonemes == ("k", "a", "cl")
    read.save(tmp_path / "p.txt")
    assert '"k a cl" A4 1 ph=k,a,cl' in (tmp_path / "p.txt").read_text(encoding="utf-8").splitlines()
    assert list(Score.load(tmp_path / "p.txt")) == list(read)
    odd = Score([Note("a  b", "A4", 1, vib=0.3), Note.rest(1), Note("か", "C5", 0.5)], 90)
    odd.save(tmp_path / "o.txt")
    assert list(Score.load(tmp_path / "o.txt")) == list(odd)
    with pytest.raises(ScoreError, match="quote"):
        Score([Note('say "a b"', "A4", 1)], 120).save(tmp_path / "q.txt")


def test_lyrics_saved_with_a_byte_order_mark_start_on_the_first_note(tmp_path, voice_dir, monkeypatch):
    import mido

    from hinase_toki import _score_io, cli

    assert _score_io.syllables(BOM + "かぜが") == ["か", "ぜ", "が"]
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    for pitch in (60, 62, 64):
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, time=480))
    mid.save(str(tmp_path / "m.mid"))
    (tmp_path / "lyr.txt").write_text(BOM + "かぜが", encoding="utf-8")
    seen = []
    monkeypatch.setattr(cli, "_perform", lambda a, voice, score: seen.append([n.lyric for n in score]) or 1 / 0)
    monkeypatch.setattr("hinase_toki.voice.load", lambda name: None)
    args = ["sing", str(tmp_path / "m.mid"), "--lyrics", str(tmp_path / "lyr.txt"), "-o", str(tmp_path / "o.wav")]
    with pytest.raises(ZeroDivisionError):
        cli.main(args)
    assert seen == [["か", "ぜ", "が"]]


# ---------------------------------------------------------------- MIDI
def _midi(path, events, tpb=480, tempo=None):
    """events: [(tick, "on" | "off", pitch)]."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    if tempo is not None:
        track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    now = 0
    for tick, kind, pitch in events:
        track.append(mido.Message(f"note_{kind}", note=pitch, velocity=80 if kind == "on" else 0, time=tick - now))
        now = tick
    mid.save(str(path))
    return path


def test_a_midi_note_struck_again_while_it_sounds_is_two_notes(tmp_path):
    again = [(0, "on", 60), (480, "on", 60), (960, "off", 60), (960, "off", 60), (960, "on", 62), (1440, "off", 62)]
    back = Score.from_midi(_midi(tmp_path / "re.mid", again))
    assert [(n.midi, n.beats) for n in back] == [(60, 1.0), (60, 1.0), (62, 1.0)]
    assert Score.midi_tracks(tmp_path / "re.mid")[0]["notes"] == 3
    legato = [(0, "on", 60), (470, "on", 60), (480, "off", 60), (960, "off", 60)]  # the second starts 10 ticks early
    back = Score.from_midi(_midi(tmp_path / "leg.mid", legato))
    assert [(n.midi, round(n.beats * 480)) for n in back] == [(60, 470), (60, 490)]


def test_a_midi_file_with_a_tempo_of_zero_or_no_ticks_a_beat_is_refused_by_name(tmp_path):
    one = [(0, "on", 60), (480, "off", 60)]
    _midi(tmp_path / "t0.mid", one, tempo=0)
    with pytest.raises(ScoreError, match=r"t0\.mid.*tempo"):
        Score.from_midi(tmp_path / "t0.mid")
    data = bytearray(_midi(tmp_path / "ok.mid", one).read_bytes())
    data[12:14] = b"\x00\x00"  # the header's ticks a beat
    (tmp_path / "tpb0.mid").write_bytes(bytes(data))
    with pytest.raises(ScoreError, match=r"tpb0\.mid.*ticks"):
        Score.from_midi(tmp_path / "tpb0.mid")


# ---------------------------------------------------------------- UTAU (.ust), read
def _ust(path, rows, tempo="120.00", enc="cp932"):
    """rows: [(ticks, pitch, lyric, {field: value})]."""
    text = f"[#VERSION]\r\nUST Version1.2\r\n[#SETTING]\r\nTempo={tempo}\r\n"
    for i, (ticks, pitch, lyric, fields) in enumerate(rows):
        text += f"[#{i:04d}]\r\nLength={ticks}\r\nLyric={lyric}\r\nNoteNum={pitch}\r\n"
        text += "".join(f"{k}={v}\r\n" for k, v in fields.items())
    path.write_bytes((text + "[#TRACKEND]\r\n").encode(enc))
    return path


def test_a_bracket_in_a_ust_value_does_not_end_the_note(tmp_path):
    back = Score.load(_ust(tmp_path / "br.ust", [(480, 67, "か [k a]", {}), (480, 69, "き", {})]))
    assert [(n.midi, n.beats) for n in back] == [(67, 1.0), (69, 1.0)]  # 67, not the 60 of a note with no NoteNum
    Score([Note("か", "A4", 1)], 120).save(tmp_path / "song[#1].ust")  # its ProjectName holds "[#1]"
    assert list(Score.load(tmp_path / "song[#1].ust")) == [Note("か", "A4", 1)]


@pytest.mark.parametrize(
    "flags, want",
    [
        ("Ng-10B80", {"gen": 0.24, "br": 7.2}),  # N has no number: it is not part of g's name
        ("g+10", {"gen": -0.24}),
        ("BRE0g20", {"gen": -0.48}),  # BRE is its own flag, not B
        ("B50g0", {}),
        ("g-10", {"gen": 0.24}),
        ("Mt50B60", {"br": 2.4}),
        ("e", {}),
        ("H10 g-20 B40", {"gen": 0.48, "br": -2.4}),
    ],
)
def test_ust_flags_are_read_one_flag_at_a_time(tmp_path, flags, want):
    back = Score.from_ust(_ust(tmp_path / "f.ust", [(480, 60, "か", {"Flags": flags})]), expression=True)
    assert dict(back[0].expr) == pytest.approx(want)


@pytest.mark.parametrize(
    "bad, kept",
    [
        ({"Intensity": "loud"}, {"vel", "gen", "vib", "scoop"}),
        ({"Velocity": "fast"}, {"dyn", "gen", "vib", "scoop"}),
        ({"VBR": "80,x,35,20,20,0,0,0"}, {"dyn", "vel", "gen", "scoop"}),
        ({"Intensity": "nan", "Velocity": "1e999"}, {"gen", "vib", "scoop"}),
        ({"PBS": "-40;x"}, {"dyn", "vel", "gen", "vib"}),
    ],
)
def test_a_ust_field_that_cannot_be_read_leaves_the_notes_other_fields(tmp_path, bad, kept):
    fields = {"Intensity": 80, "Velocity": 150, "VBR": "80,200,35,20,20,0,0,0", "Flags": "g-10"}
    fields.update({"PBS": "-40;-20", "PBW": "80", "PBY": "0"}, **bad)
    back = Score.from_ust(_ust(tmp_path / "e.ust", [(960, 60, "か", fields)]), expression=True)
    assert {"dyn", "vel", "gen", "vib", "scoop"} & set(back[0].expr) == kept


@pytest.mark.parametrize("words", ["가 나", "학 교 종 이 땡 땡 땡", "사 랑 해 요", "가 나 다 라 마 바 사"])
def test_a_korean_ust_in_cp949_is_read_as_korean(tmp_path, words):
    rows = [(480, 60, w, {}) for w in words.split()]
    want = list(Score.load(_ust(tmp_path / "u8.ust", rows, enc="utf-8")))
    assert list(Score.load(_ust(tmp_path / "ko.ust", rows, enc="cp949"))) == want


@pytest.mark.parametrize("words", ["か き", "ｶ き", "♪ か", "カ ﾀ か", "漢 か", "ｶﾀ ｶﾅ か"])
def test_a_shift_jis_ust_is_still_read_as_japanese(tmp_path, words):
    rows = [(480, 60, w, {}) for w in words.split()]
    want = list(Score.load(_ust(tmp_path / "u8.ust", rows, enc="utf-8")))
    assert list(Score.load(_ust(tmp_path / "jp.ust", rows, enc="cp932"))) == want


def test_a_ust_extender_at_another_pitch_is_a_held_note_of_its_own(tmp_path):
    rows = [(480, 60, "か", {}), (480, 64, "+", {}), (480, 67, "+~", {}), (240, 67, "+", {}), (480, 65, "き", {})]
    back = Score.load(_ust(tmp_path / "plus.ust", rows))
    assert [(n.lyric, n.midi, n.beats) for n in back] == [
        ("か", 60, 1.0),
        ("ー", 64, 1.0),
        ("ー", 67, 1.5),
        ("き", 65, 1.0),
    ]
    same = [(480, 60, "か", {}), (480, 60, "+", {}), (480, 65, "き", {})]  # what save() writes for a split note
    assert [(n.lyric, n.midi, n.beats) for n in Score.load(_ust(tmp_path / "s.ust", same))] == [
        ("か", 60, 2.0),
        ("き", 65, 1.0),
    ]


@pytest.mark.parametrize("tempo", ["0", "-10", "nan", "inf", "abc"])
def test_a_ust_tempo_that_is_no_tempo_is_refused_by_name(tmp_path, tempo):
    with pytest.raises(ScoreError, match=r"t\.ust.*tempo"):
        Score.load(_ust(tmp_path / "t.ust", [(480, 60, "か", {})], tempo=tempo))
    with pytest.raises(ScoreError, match=r"n\.ust.*tempo"):
        Score.load(_ust(tmp_path / "n.ust", [(480, 60, "か", {}), (480, 60, "き", {"Tempo": tempo})]))


@pytest.mark.parametrize("length", ["inf", "nan", "-480", "x"])
def test_a_ust_length_that_is_no_length_is_refused_by_name(tmp_path, length):
    with pytest.raises(ScoreError, match=r"l\.ust.*#0000"):
        Score.load(_ust(tmp_path / "l.ust", [(length, 60, "か", {})]))


# ---------------------------------------------------------------- UTAU (.ust), written
@pytest.mark.parametrize(
    "expr, said, vbr",
    [
        ({"vib": 2.5}, "vib beyond the field's range (clipped)", ",200,"),
        ({"vib": 0.5, "vib_rate": 1.0}, "vib_rate beyond the field's range (clipped)", ",512,50,"),
        ({"vib": 0.5, "vib_rate": 150}, "vib_rate beyond the field's range (clipped)", ",10,50,"),
        ({"vib": 0.004}, "vib too small for the field (left out)", None),
        ({"vib": 0.5, "vib_rate": 0}, "vib_rate of 0 or less (the vibrato is left out)", None),
    ],
)
def test_a_ust_save_says_when_it_clips_a_vibrato(tmp_path, caplog, expr, said, vbr):
    import logging

    from hinase_toki import _ust

    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        told = _ust.save(Score([Note("か", "A4", 2, vib_delay=0.1, **expr)], 120), tmp_path / "v.ust")
    text = (tmp_path / "v.ust").read_text(encoding="cp932")
    assert said in told and said in caplog.text
    assert (vbr in text) if vbr else ("VBR=" not in text)


def test_a_ust_save_says_nothing_of_a_vibrato_it_keeps(tmp_path):
    from hinase_toki import _ust

    assert _ust.save(Score([Note("か", "A4", 2, vib=2.0, vib_rate=100)], 120), tmp_path / "a.ust") == []
    assert _ust.save(Score([Note("か", "A4", 2, vib=0.006, vib_rate=1.96)], 120), tmp_path / "b.ust") == []


def test_a_ust_is_written_with_lyrics_its_reader_reads_as_the_same_notes(tmp_path, caplog):
    import logging

    from hinase_toki import _ust

    s = Score([Note("かっ", "A4", 1), Note("きゃ", "B4", 1), Note("ー", "B4", 1), Note("ん", "B4", 1)], 120)
    s.save(tmp_path / "a.ustx")
    read = Score.load(tmp_path / "a.ustx")  # かっ comes back as the phonemes "k a cl"
    assert read[0].lyric == "k a cl"
    assert _ust.save(read, tmp_path / "b.ust") == ["phonemes"]
    assert "Lyric=かっ" in (tmp_path / "b.ust").read_text(encoding="cp932")
    back = Score.load(tmp_path / "b.ust")
    assert [(n.lyric, n.midi, n.beats) for n in back] == [
        ("かっ", 69, 1.0),
        ("きゃ", 71, 1.0),
        ("あ", 71, 1.0),
        ("ん", 71, 1.0),
    ]
    three = Score([Note("か", "A4", 1), Note("かっ", "A4", 1), Note("ー", "A4", 1)], 120)
    three.save(tmp_path / "p.ustx")
    Score.load(tmp_path / "p.ustx").save(tmp_path / "p.ust")
    assert [(n.lyric, n.beats) for n in Score.load(tmp_path / "p.ust")] == [("か", 1.0), ("かっ", 1.0), ("あ", 1.0)]
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):  # no kana for it: said, not lost in silence
        told = _ust.save(
            Score([Note("x q", "A4", 1, phonemes=["x", "q"]), Note("か", "A4", 1)], 120), tmp_path / "q.ust"
        )
    assert any("lyric" in t and "x q" in t for t in told) and "x q" in caplog.text
