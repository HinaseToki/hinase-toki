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
    monkeypatch.setattr(cli, "_perform", lambda a, voice, score, *more: seen.append([n.lyric for n in score]) or 1 / 0)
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


# ---------------------------------------------------------------- OpenUtau (.ustx)
def _ustx(path, parts, **top):
    """parts: [(position, [note, ...], [curve, ...])] on track 0; a note: (position, duration, tone, lyric, {more})."""
    doc = {"ustx_version": "0.6", "resolution": 480, "tempos": [{"position": 0, "bpm": 120}], "tracks": [{}]}
    doc.update(top)
    doc["voice_parts"] = [
        {
            "position": at,
            "track_no": 0,
            "duration": max((n[0] + n[1] for n in notes), default=0),
            "notes": [{"position": n[0], "duration": n[1], "tone": n[2], "lyric": n[3], **n[4]} for n in notes],
            "curves": curves,
        }
        for at, notes, curves in parts
    ]
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _part(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))["voice_parts"][0]


def test_a_ustx_places_every_note_by_its_beat_not_by_lengths_rounded_one_by_one(tmp_path):
    s = Score([Note("ら", "A4", 1 / 7) for _ in range(70)] + [Note("ら", "C5", 1.0)], tempo=[(0, 120), (10, 60)])
    s.curves["pitch"] = Curve([(0.0, 0.0), (s.time_at(10), 100.0), (s.time_at(10.5), 0.0)], unit="cents")
    s.save(tmp_path / "drift.ustx")
    part = _part(tmp_path / "drift.ustx")
    assert part["notes"][-1]["position"] == 4800 and part["duration"] == 5280  # on the tempo change, as in the score
    assert part["curves"][0]["xs"] == [0, 4800, 5040]
    assert [n["position"] + n["duration"] for n in part["notes"][:-1]] == [n["position"] for n in part["notes"][1:]]
    back = Score.load(tmp_path / "drift.ustx")
    assert sum(n.beats for n in back) == pytest.approx(11.0) and back.seconds == pytest.approx(6.0)


def test_a_breath_note_of_a_ustx_is_read_as_a_breath(tmp_path, voice):
    from hinase_toki import openutau
    from hinase_toki.options import SingOptions

    notes = [(0, 960, 69, "か", {}), (1440, 480, 69, "AP", {}), (1920, 960, 71, "ら", {})]
    back = Score.load(_ustx(tmp_path / "ap.ustx", [(0, notes, [])]))
    assert list(back) == [Note("か", "A4", 2), Note.rest(1), Note.breath(1), Note("ら", "B4", 2)]
    written = {}
    for policy in ("auto", "none", "score"):
        out = tmp_path / f"{policy}.ustx"
        report = openutau.bake(voice, back, out, options=SingOptions(breaths=policy))
        written[policy] = (report["breaths"], [n["position"] for n in _part(out)["notes"] if n["lyric"] == "AP"])
    assert written["none"] == (0, [])  # README: toki bake song.ustx --breaths none writes no breath notes
    assert written["score"] == (1, [1440])
    assert written["auto"][0] == 1 and len(written["auto"][1]) == 1  # one breath in the pause, not two in a row
    again = Score.load(tmp_path / "auto.ustx")  # a baked project baked again does not double its breaths
    assert openutau.bake(voice, again, tmp_path / "again.ustx")["breaths"] == 1


@pytest.mark.parametrize(
    "lyric, overrides, want",
    [
        ("か", [{"index": 1, "phoneme": "o"}], ("k", "o")),
        ("か", [{"index": 0, "phoneme": "g"}], ("g", "a")),
        ("か", [{"index": 0, "offset": -30}, {"index": 1, "phoneme": "o", "offset": 10}], ("k", "o")),
        ("か", [{"index": 0, "phoneme": "g"}, {"index": 1, "phoneme": "o"}], ("g", "o")),
        ("か", [{"index": 0, "offset": -30}], None),
        ("k a cl", [{"index": 1, "phoneme": "o"}], ("k", "o", "cl")),
        ("+", [{"index": 0, "phoneme": "o"}], ("o",)),
        (
            "か",
            [{"index": 0, "phoneme": "k"}, {"index": 1, "phoneme": "a"}, {"index": 2, "phoneme": "N"}],
            ("k", "a", "N"),
        ),
    ],
)
def test_a_ustx_phoneme_override_replaces_the_phoneme_at_its_index(tmp_path, lyric, overrides, want):
    notes = [(0, 480, 60, "か", {}), (480, 480, 60, lyric, {"phoneme_overrides": overrides})]
    back = Score.load(_ustx(tmp_path / "o.ustx", [(0, notes, [])]))
    assert back[1].phonemes == want
    back.save(tmp_path / "again.ustx")
    assert Score.load(tmp_path / "again.ustx")[1].phonemes == want


def _at(curve, seconds):
    import numpy as np

    return float(curve._lane().values(np.array([seconds]))[0][0])


def test_a_ustx_curve_is_at_its_default_after_its_last_point_as_in_openutau(tmp_path):
    notes = [(0, 960, 60, "ら", {}), (3840, 960, 60, "ら", {})]
    curve = {"abbr": "pitd", "xs": [0, 240], "ys": [0, 100]}
    pitch = Score.load(_ustx(tmp_path / "c.ustx", [(0, notes, [curve])])).curves["pitch"]
    assert _at(pitch, 0.25) == pytest.approx(100) and _at(pitch, 0.125) == pytest.approx(50)
    assert _at(pitch, 0.3) == 0 and _at(pitch, 4.2) == 0  # the second note, 3600 ticks later, is not bent
    voic = {"abbr": "voic", "xs": [0, 240], "ys": [100, 50]}  # VOIC's default is 100: 0 dB
    voicing = Score.load(_ustx(tmp_path / "v.ustx", [(0, notes, [voic])])).curves["voicing"]
    assert _at(voicing, 0.25) == pytest.approx(-6) and _at(voicing, 4.2) == 0
    drawn = {"pitch": {"data": [{"x": 0, "y": 0, "shape": "l"}, {"x": 100, "y": 5, "shape": "l"}], "snap_first": True}}
    bent = [(0, 960, 60, "ら", {}), (3840, 960, 60, "ら", drawn)]  # pitch drawn on the second note, PITD on the first
    pitch = Score.load(_ustx(tmp_path / "d.ustx", [(0, bent, [curve])])).curves["pitch"]
    assert _at(pitch, 4.2) == pytest.approx(50) and _at(pitch, 3.9) == 0 and _at(pitch, 5.1) == 0


def test_the_curves_of_a_ustx_tracks_parts_each_keep_to_their_part(tmp_path):
    one = [(0, 480, 60, "ら", {})]
    first = (0, one, [{"abbr": "pitd", "xs": [0, 240], "ys": [100, 100]}])
    later = (1920, one, [{"abbr": "pitd", "xs": [0, 240], "ys": [-50, -50]}])
    pitch = Score.load(_ustx(tmp_path / "two.ustx", [first, later])).curves["pitch"]
    assert [_at(pitch, t) for t in (0.1, 0.3, 1.0, 1.99, 2.1, 2.3)] == pytest.approx([100, 0, 0, 0, -50, 0])
    long = [(0, 960, 60, "ら", {}), (1920, 960, 60, "ら", {})]
    under = (0, long, [{"abbr": "pitd", "xs": [0, 2880], "ys": [-50, -50]}])
    over = (960, [(0, 960, 64, "ら", {})], [{"abbr": "pitd", "xs": [0, 960], "ys": [10, 10]}])
    pitch = Score.load(_ustx(tmp_path / "over.ustx", [under, over])).curves["pitch"]
    # each note is bent by the curve of the part it is in: -50, then 10 while the other part's note sings, then -50
    assert [_at(pitch, t) for t in (0.5, 0.99, 1.01, 1.5, 1.99, 2.01, 2.9)] == pytest.approx(
        [-50, -50, 10, 10, 10, -50, -50]
    )


def test_a_curve_score_save_wrote_holds_to_the_end_in_openutau_and_reads_back_as_it_was(tmp_path):
    from hinase_toki import _ustx

    s = Score([Note("か", "A4", 2), Note("き", "A4", 2)], 120)
    s.curves["pitch"] = Curve([(0.0, 0.0), (0.5, 40.0)], unit="cents")  # Toki holds 40 cents to the end
    s.curves["dynamics"] = Curve([(0.0, -3.0), (0.5, 0.0)], unit="dB")  # back at its default: nothing to hold
    s.save(tmp_path / "h.ustx")
    curves = {c["abbr"]: c for c in _part(tmp_path / "h.ustx")["curves"]}
    assert (curves["pitd"]["xs"], curves["pitd"]["ys"]) == ([0, 480, 1920], [0, 40, 40])
    assert (curves["dyn"]["xs"], curves["dyn"]["ys"]) == ([0, 480], [-30, 0])
    assert _ustx._sample(list(zip(curves["pitd"]["xs"], curves["pitd"]["ys"])), 1900, 0) == 40  # as OpenUtau samples it
    assert Score.load(tmp_path / "h.ustx").curves == s.curves


def test_a_ustx_curve_is_written_as_openutau_reads_one(tmp_path):
    s = Score([Note("ら", 60, 1), Note("ら", 62, 1)], 120)
    s.curves["dynamics"] = Curve([(0.0, 0.0), (0.5, -1.234), (1.0, -30.0)], unit="dB")
    s.curves["pitch"] = Curve([(0.0, 0.0), (0.5, 33.3), (0.5, 5000.0)], unit="cents")
    s.curves["gender"] = Curve([(0.0, 0.5), (1.0, 0.0)])
    with pytest.warns(UserWarning) as said:
        s.save(tmp_path / "c.ustx")
    assert sorted(str(w.message).split(": ", 1)[1][:16] for w in said) == ["curve 'dynamics'", "curve 'pitch': v"]
    curves = {c["abbr"]: (c["xs"], c["ys"]) for c in _part(tmp_path / "c.ustx")["curves"]}
    assert curves["dyn"] == ([0, 480, 960], [0, -12, -239])  # whole numbers (UCurve's ys are ints), over DYN's mute
    assert curves["pitd"] == ([0, 480, 481, 960], [0, 33, 1200, 1200])  # no two points on a tick; held to the end
    assert curves["genc"] == ([0, 960], [-21, 0])
    assert all(type(v) is int for xs, ys in curves.values() for v in xs + ys)


def test_a_ustx_keeps_a_vibratos_own_fades_and_tokis_where_it_names_none(tmp_path):
    s = Score([Note("か", "A4", 4, vib=0.3), Note("き", "A4", 4, vib=0.3, vib_delay=1.5, vib_in=0.4, vib_out=0.3)], 120)
    s.save(tmp_path / "v.ustx")
    first, second = (n["vibrato"] for n in _part(tmp_path / "v.ustx")["notes"])
    assert (first["in"], first["out"]) == (20.3, 7.0)  # 0.35 s and 0.12 s of a vibrato 1.72 s long
    assert (second["in"], second["out"]) == (80.0, 20.0)  # together they are the whole vibrato, never more
    back = Score.load(tmp_path / "v.ustx")
    assert (back[0].expr["vib_in"], back[0].expr["vib_out"]) == pytest.approx((0.35, 0.12), abs=0.001)
    assert (back[1].expr["vib_in"], back[1].expr["vib_out"]) == pytest.approx((0.4, 0.1), abs=0.001)


NOTE = "{position: 0, duration: 480, tone: 60, lyric: か}"


@pytest.mark.parametrize(
    "text",
    [
        f"resolution: 0\nvoice_parts: [{{notes: [{NOTE}]}}]",
        "voice_parts: [{notes: [{position: 0, tone: 60, lyric: か}]}]",
        "voice_parts: [{notes: [{position: 0, duration: 480, lyric: か}]}]",
        "voice_parts: [{notes: [{duration: 480, tone: 60, lyric: か}]}]",
        "voice_parts: [{notes: [{position: 0, duration: 480, tone: 200, lyric: か}]}]",
        f"tempos: [{{position: 0}}]\nvoice_parts: [{{notes: [{NOTE}]}}]",
        f"tempos: [{{bpm: 100}}]\nvoice_parts: [{{notes: [{NOTE}]}}]",
        f"tempos: [{{position: 0, bpm: fast}}]\nvoice_parts: [{{notes: [{NOTE}]}}]",
        f"tempos: [{{position: 0, bpm: 0}}]\nvoice_parts: [{{notes: [{NOTE}]}}]",
        f"bpm: .nan\nvoice_parts: [{{notes: [{NOTE}]}}]",
        f"tracks: abc\nvoice_parts: [{{notes: [{NOTE}]}}]",
        f"tracks: [5]\nvoice_parts: [{{notes: [{NOTE}]}}]",
        "voice_parts: abc",
        "voice_parts: [{notes: [5]}]",
        f"voice_parts: [{{notes: [{NOTE}], curves: [{{abbr: pitd, xs: [0, 10]}}]}}]",
        f"voice_parts: [{{notes: [{NOTE}], curves: [{{abbr: pitd, xs: [0, 10], ys: [a, b]}}]}}]",
        "voice_parts: [{notes: [{position: 0, duration: 480, tone: 60, phoneme_overrides: [{phoneme: o}]}]}]",
        "voice_parts: [{notes: [{position: 0, duration: 480, tone: 60, pitch: {data: [{y: 0}, {x: 5, y: 0}]}}]}]",
        "voice_parts: [{notes: [{position: 0, duration: 480, tone: 60, vibrato: {length: long}}]}]",
        f"voice_parts: [{{notes: [{NOTE}]}}]\nwave_parts: [5]",
        f"voice_parts: [{{notes: [{NOTE}]}}]\ntime_signatures: [{{beat_per_bar: x}}]",
    ],
)
def test_a_ustx_that_is_not_shaped_as_a_project_is_refused_by_name(tmp_path, text):
    from hinase_toki import openutau

    (tmp_path / "bad.ustx").write_text(text, encoding="utf-8")
    for load in (Score.load, openutau.Project.load):
        with pytest.raises(ScoreError, match=r"bad\.ustx: "):
            load(tmp_path / "bad.ustx")


def test_a_project_saved_before_ustx_06_keeps_its_tempo_and_bar(tmp_path):
    from hinase_toki import openutau

    old = {
        "ustx_version": "0.5",
        "tempos": None,
        "bpm": 90,
        "beat_per_bar": 3,
        "beat_unit": 4,
        "tracks": [{"singer": "X"}],
    }
    path = _ustx(tmp_path / "old.ustx", [(0, [(0, 480, 60, "か", {})], [])], **old)
    score, project = Score.load(path), openutau.Project.load(path)
    assert score.tempo == 90.0 and score.meta["time_signatures"] == [[0, 3, 4]]
    assert project.tempos == [(0, 90)] and project.time_signatures == [(0, 3, 4)]
    for name, saved in (("score.ustx", score), ("project.ustx", project)):
        saved.save(tmp_path / name)
        doc = yaml.safe_load((tmp_path / name).read_text(encoding="utf-8"))
        assert (doc["bpm"], doc["beat_per_bar"], doc["beat_unit"]) == (90, 3, 4)
        assert doc["time_signatures"] == [{"bar_position": 0, "beat_per_bar": 3, "beat_unit": 4}]
        assert doc["tempos"] == [{"position": 0, "bpm": 90}]


def test_a_note_sung_with_fewer_phonemes_than_its_lyric_has_is_written_as_those_phonemes(tmp_path):
    s = Score([Note("か", "A4", 1, phonemes=["a"]), Note("か", "A4", 1, phonemes=["g", "a"])], 120)
    s.save(tmp_path / "p.ustx")  # an override at index 0 alone would leave か's own a after it: "a a"
    assert [n["lyric"] for n in _part(tmp_path / "p.ustx")["notes"]] == ["a", "か"]
    assert [n.phonemes for n in Score.load(tmp_path / "p.ustx")] == [("a",), ("g", "a")]


@pytest.mark.skipif(__import__("os").sep != "/", reason="a Windows path read on another system")
def test_a_wave_part_named_as_windows_names_it_is_found_on_another_system(tmp_path):
    from hinase_toki import openutau

    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "inst.wav").write_bytes(b"")
    doc = {
        "tracks": [{"track_name": "A"}],
        "wave_parts": [
            {"name": "inst.wav", "track_no": 0, "position": 0, "relative_path": "audio\\inst.wav"},
            {"name": "g.wav", "track_no": 0, "position": 960, "relative_path": "D:\\music\\g.wav"},
        ],
    }
    (tmp_path / "win.ustx").write_text(yaml.safe_dump(doc), encoding="utf-8")
    song = openutau.Project.load(tmp_path / "win.ustx")
    inst, far = song.tracks[0].parts
    assert inst.path == tmp_path / "audio" / "inst.wav" and inst.path.exists()
    assert far.named == "D:\\music\\g.wav" and "\\" not in str(far.path)
    (tmp_path / "sub").mkdir()
    song.save(tmp_path / "sub" / "again.ustx")
    again = yaml.safe_load((tmp_path / "sub" / "again.ustx").read_text(encoding="utf-8"))["wave_parts"]
    # a path of another system's drive is written back as the project named it
    assert [p["relative_path"] for p in again] == ["../audio/inst.wav", "D:\\music\\g.wav"]
    inst2, far2 = openutau.Project.load(tmp_path / "sub" / "again.ustx").tracks[0].parts
    assert inst2.path == inst.path and far2.named == far.named


# ---------------------------------------------------------------- .toki.yaml
ROW = "notes: [[か, A4, 1]]"


@pytest.mark.parametrize(
    "text",
    [
        f"tempo: [120, 90]\n{ROW}",
        f"tempo: fast\n{ROW}",
        f"tempo: [[0, 120], [4]]\n{ROW}",
        "tempo: 120\nnotes: [[か, A4, null]]",
        "tempo: 120\nnotes: [[か, A4, long]]",
        "tempo: 120\nnotes: 5",
        "tempo: 120\nnotes: [[か, true, 1]]",
        "tempo: 120\nnotes: [[か, [1], 1]]",
        "tempo: 120\nnotes: [[か, A4, 1, [vib]]]",
        "tempo: 120\nnotes: [[か, A4, 1, {vib: deep}]]",
        "tempo: 120\nnotes: [[か, A4, 1, {phonemes: 5}]]",
        f"tempo: 120\n{ROW}\ncurves: [1]",
        f"tempo: 120\n{ROW}\ncurves: {{pitch: {{points: [1, 2]}}}}",
        f"tempo: 120\n{ROW}\ncurves: {{pitch: {{points: 5}}}}",
        f"tempo: 120\n{ROW}\ncurves: {{pitch: {{points: [[0, x]]}}}}",
        f"tempo: 120\n{ROW}\nphrase_seeds: [3]",
        f"tempo: 120\n{ROW}\nphrase_seeds: {{a: b}}",
        f"tempo: 120\n1: 1\nx: 2\n{ROW}",
        f"tempo: 120\nvoice: 5\n{ROW}",
        f"tempo: 120\nlyrics: 5\n{ROW}",
        f"tempo: 120\nseed: one\n{ROW}",
        f"tempo: 120\noptions: [1]\n{ROW}",
        "- 1",
    ],
)
def test_a_toki_yaml_with_a_wrongly_shaped_value_is_refused_by_name(tmp_path, text):
    (tmp_path / "bad.toki.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ScoreError, match=r"bad\.toki\.yaml: "):
        Score.load(tmp_path / "bad.toki.yaml")


def test_a_toki_yaml_as_it_is_written_still_loads(tmp_path):
    text = "tempo: [[0, 120], [4, 90]]\nvoice: toki-1.5\nseed: 3\nlyrics: かき\nrules: {devoice: false}\n"
    text += "notes:\n- [か, A4, 1, {vib: 0.3, phonemes: [k, a], ph_len: [0.04, null]}]\n- [-, 0, 1]\n- [AP, 0, 0.5]\n"
    text += "- [き, 62, 1]\ncurves:\n  pitch: {points: [[0, 0], [1, 50]], unit: cents}\nphrase_seeds: {0: 7}\n"
    (tmp_path / "ok.toki.yaml").write_text(text, encoding="utf-8")
    back = Score.load(tmp_path / "ok.toki.yaml")
    assert [n.midi for n in back] == [69, None, None, 62] and back.phrase_seeds == {0: 7}
    assert back.meta == {"voice": "toki-1.5", "seed": 3, "rules": {"devoice": False}, "lyrics": "かき"}


# ---------------------------------------------------------------- the command
def _stand_in(monkeypatch):
    from fakes import StandIn
    from hinase_toki.voice import Voice

    real = Voice.__init__

    def init(self, folder, **kw):
        kw["_session"] = StandIn
        real(self, folder, **kw)

    monkeypatch.setattr(Voice, "__init__", init)
    StandIn.calls = []
    return StandIn


def _two_tracks(path):
    doc = yaml.safe_load(_ustx(path, [(0, [(0, 480, 60, "か", {})], [])]).read_text(encoding="utf-8"))
    doc["tracks"] = [{}, {}]
    notes = [
        {"position": 0, "duration": 480, "tone": 72, "lyric": "ら"},
        {"position": 480, "duration": 480, "tone": 74, "lyric": "か"},
    ]
    doc["voice_parts"].append({"position": 0, "track_no": 1, "duration": 960, "notes": notes, "curves": []})
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_the_command_sings_the_track_of_a_ustx_it_is_asked_for(tmp_path, voice_dir, monkeypatch, capsys):
    from hinase_toki import cli

    _stand_in(monkeypatch)
    multi = _two_tracks(tmp_path / "multi.ustx")
    out = tmp_path / "baked.ustx"
    assert cli.main(["bake", str(multi), "--track", "1", "-o", str(out), "--voice", str(voice_dir)]) == 0
    assert [n["tone"] for n in _part(out)["notes"] if n["lyric"] != "AP"] == [72, 74]
    seen = []
    monkeypatch.setattr(cli, "_perform", lambda a, voice, score, *more: seen.append([n.midi for n in score]) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        cli.main(["sing", str(multi), "--track", "1", "-o", str(tmp_path / "o.wav"), "--voice", str(voice_dir)])
    assert seen == [[72, 74]]
    (tmp_path / "two.txt").write_text("tempo: 120\nか A4 1\n", encoding="utf-8")
    capsys.readouterr()
    for cmd in ("sing", "bake"):  # a file with no tracks: said, not sung without a word
        args = [
            cmd,
            str(tmp_path / "two.txt"),
            "--track",
            "3",
            "-o",
            str(tmp_path / f"x{cmd}.ustx"),
            "--voice",
            str(voice_dir),
        ]
        assert cli.main(args) == 3 and "--track" in capsys.readouterr().err
    with pytest.raises(ScoreError, match="track"):
        Score.load(tmp_path / "two.txt", track=0)
    from hinase_toki.song import cover

    assert [n.midi for n in cover.load(multi, track=1)] == [72, 74]  # toki cover song.ustx --track 1
    assert [n.midi for n in cover.load(multi)] == [60]


def test_an_output_that_cannot_be_written_is_said_before_anything_is_sung(tmp_path, voice_dir, monkeypatch, capsys):
    from hinase_toki import cli

    calls = _stand_in(monkeypatch).calls
    one = tmp_path / "one.txt"
    one.write_text("tempo: 120\nか A4 1\n", encoding="utf-8")
    (tmp_path / "adir").mkdir()
    voice = ["--voice", str(voice_dir)]
    for args in (
        ["sing", str(one), "-o", str(tmp_path / "adir"), *voice],
        ["sing", str(one), "-o", str(one / "v.wav"), *voice],
        [
            "render",
            str(_ustx(tmp_path / "p.ustx", [(0, [(0, 480, 60, "か", {})], [])])),
            "-o",
            str(tmp_path / "adir"),
            *voice,
        ],
        ["bake", str(one), "-o", str(tmp_path / "adir"), *voice],
        ["bake", str(one), "-o", str(one / "b.ustx"), *voice],
        ["sing", str(tmp_path / "adir"), "-o", str(tmp_path / "x.wav"), *voice],
        ["bake", str(tmp_path / "adir"), "-o", str(tmp_path / "x.ustx"), *voice],
    ):
        assert cli.main(args) == 3, args
        err = capsys.readouterr().err
        assert err.startswith("toki: ") and "Traceback" not in err and not calls, args


def test_a_tempo_of_zero_is_refused_and_keep_score_needs_refine(tmp_path, voice_dir, monkeypatch, capsys):
    from hinase_toki import cli

    _stand_in(monkeypatch)
    one = tmp_path / "one.txt"
    one.write_text("tempo: 120\nか A4 1\n", encoding="utf-8")
    base = ["sing", str(one), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir)]
    for tempo in ("0", "-60", "nan", "inf"):
        assert cli.main([*base, "--tempo", tempo]) == 3
        assert "tempo must be positive" in capsys.readouterr().err and not (tmp_path / "v.wav").exists()
    with pytest.raises(SystemExit) as stop:
        cli.main([*base, "--keep-score", str(tmp_path / "kept.txt")])
    assert stop.value.code == 2 and "--keep-score" in capsys.readouterr().err


def test_song_commands_say_what_is_wrong_without_a_traceback(tmp_path, capsys):
    from hinase_toki import cli

    (tmp_path / "broken.yaml").write_text("a: [1", encoding="utf-8")
    (tmp_path / "list.yaml").write_text("- 1", encoding="utf-8")
    (tmp_path / "two.txt").write_text("tempo: 120\nか A4 1\n", encoding="utf-8")
    (tmp_path / "adir").mkdir()
    for args in (
        ["song", str(tmp_path / "broken.yaml")],
        ["song", str(tmp_path / "list.yaml")],
        ["song", str(tmp_path / "adir")],
        ["check", str(tmp_path / "two.txt"), str(tmp_path / "two.txt")],
    ):
        assert cli.main(args) == 3, args
        assert capsys.readouterr().err.startswith("toki: "), args
    (tmp_path / "v.wav").write_bytes(b"")  # the tempo is checked before the vocal is read
    assert cli.main(["check", str(tmp_path / "v.wav"), str(tmp_path / "two.txt"), "--tempo", "0"]) == 3
    assert "tempo must be positive" in capsys.readouterr().err


def test_sing_exact_help_lists_every_option(capsys):
    from hinase_toki import cli

    assert cli.main(["sing-exact", "--help"]) == 0
    out = capsys.readouterr().out
    for option in ("--preset", "--breaths", "--seed", "--vowel-share", "--steps", "--jobs"):
        assert option in out, option


# ---------------------------------------------------------------- phrases and breaths
def _phrases(notes, beat=0.5, policy="auto", max_seconds=12.0):
    """[(start s, [(lyric or "-", seconds)])] as the engine makes its phrases."""
    from hinase_toki import _score

    rows = [n._engine() for n in notes]
    got, _ = _score.phrases(rows, beat, 1.0, max_seconds, policy)
    return [(round(s * beat, 3), [(n.lyric or "-", round(n.beats * beat, 3)) for n in ns]) for s, ns in got]


@pytest.mark.parametrize("policy", ["auto", "few", "none", "score"])
def test_a_silence_written_as_two_rests_is_phrased_as_the_same_silence_written_as_one(policy):
    la, re = Note("ら", "C4", 1), Note("ら", "D4", 1)
    for whole, pieces in (([1.5], [0.75, 0.75]), ([0.9], [0.5, 0.4]), ([3], [1, 0.5, 1.5]), ([0.4], [0.2, 0.2])):
        one = _phrases([la, *map(Note.rest, whole), re], policy=policy)
        many = _phrases([la, *map(Note.rest, pieces), re], policy=policy)
        assert many == one, (policy, pieces)
    lead = [Note.rest(0.75), Note.rest(0.75), la]  # before the first note too
    assert _phrases(lead, 0.3, policy) == _phrases([Note.rest(1.5), la], 0.3, policy)


def test_a_breath_the_score_writes_is_part_of_the_rest_beside_it_when_the_engine_breathes():
    ka, ki = Note("か", "C4", 1), Note("き", "D4", 1)
    pause = [ka, Note.rest(0.75), Note.breath(0.2), ki]  # a UST's R then br: 0.95 s at 60 BPM
    for policy in ("auto", "few"):
        assert _phrases(pause, 1.0, policy) == _phrases([ka, Note.rest(0.95), ki], 1.0, policy)
        assert ("AP", 0.35) in _phrases(pause, 1.0, policy)[0][1][1:]  # the pause has its breath
    assert _phrases([ka, Note.rest(0.5), Note.breath(0.5), ki], 0.5, "none") == [
        (0.0, [("か", 0.5)]),
        (1.0, [("き", 0.5)]),
    ]
    gap = [Note.rest(2), Note.breath(0.5), ka, Note.rest(0.5), Note.breath(0.25), ki]
    assert _phrases(gap, 0.5, "auto")[0][1][2:] == [("-", 0.15), ("AP", 0.225), ("き", 0.5)]  # 0.375 s: breathed in
    written = _phrases(pause, 1.0, "score")  # as written under score: the rest, then the breath as long as it is
    assert written == [(0.0, [("か", 1.0), ("-", 0.75), ("AP", 0.2), ("き", 1.0)])]


def test_a_long_phrase_is_cut_at_a_breath_the_score_writes():
    rows = 8 * ([Note("ら", 60, 1)] * 4 + [Note.breath(0.5)])
    got = _phrases(rows, 1.0, "score")
    assert len(got) > 1 and all(sum(d for _, d in ns) <= 12.0 for _, ns in got)
    assert sum(ly == "AP" for _, ns in got for ly, _ in ns) == 7  # every breath before a line is still sung
    assert all(ns[0][0] in ("ら", "AP") and ns[-1][0] == "ら" for _, ns in got)
    starts = [s for s, _ in got]
    assert starts == sorted(starts) and all(s % 4.5 in (0.0, 4.0) for s in starts)
    for policy in ("auto", "few", "none"):  # where the written breaths are rests, as before
        assert len(_phrases(rows, 1.0, policy)) == 4


def _dips(done, below=-10.0):
    """The times (s) the performance's dynamics curve is taken down by more than `below` dB."""
    return [t for t, v in done.score.curves["dynamics"].points if v < below]


def test_the_breath_element_shapes_the_breath_before_the_first_line_of_a_score_that_starts_with_a_rest():
    from hinase_toki import perform

    feel = perform.Feel.parse("clear").with_set(["breath=0"])
    line = [Note("か", "C4", 1), Note("き", "D4", 1)]
    done = perform.perform(Score([Note.rest(2), *line, Note.rest(2), *line], 60.0), feel)
    dips = _dips(done)
    assert any(1.6 <= t < 2.0 for t in dips) and any(5.6 <= t < 6.0 for t in dips)  # both breaths are taken down
    done = perform.perform(Score([*line, Note.rest(2), *line], 60.0), feel)  # no opening rest: that breath is cut
    assert all(t > 3.0 for t in _dips(done))
    short = perform.perform(Score([Note.rest(0.3), *line], 60.0), feel)  # 0.3 s of it is heard: from 0 on
    assert _dips(short) and min(_dips(short)) == pytest.approx(0.0, abs=0.001)


def test_the_breath_element_shapes_a_written_breath_over_its_whole_length(voice_dir):
    from fakes import StandIn
    from hinase_toki import perform
    from hinase_toki.options import SingOptions
    from hinase_toki.voice import Voice

    feel = perform.Feel.parse("clear").with_set(["breath=0"])
    line = [Note("か", "C4", 1), Note("か", "D4", 1)]
    score = Score([*line, Note.breath(0.9), *line], 60.0)  # the breath is sung from 2.0 to 2.9 s
    dips = _dips(perform.perform(score, feel, breaths="score"))
    assert min(dips) == pytest.approx(2.0, abs=0.03) and max(dips) == pytest.approx(2.9 - 0.15, abs=0.03)
    auto = _dips(perform.perform(score, feel))  # the engine's own breath: the last 0.35 s of the pause
    assert min(auto) == pytest.approx(2.55, abs=0.03)
    voice = Voice(voice_dir, _session=StandIn)
    plan = voice.plan(score, feel=feel, options=SingOptions(breaths="score"))
    assert min(_dips(plan.performance)) == pytest.approx(2.0, abs=0.03)
    assert min(_dips(voice.perform(score, feel, options=SingOptions(breaths="score")))) == pytest.approx(2.0, abs=0.03)


@pytest.mark.filterwarnings("error")  # no division by a line's length of zero on the way
def test_a_score_whose_only_note_has_no_length_has_no_notes_to_sing(performer):
    for feel in (None, "plain", "lead"):
        with pytest.raises(ScoreError, match="no notes to sing"):
            performer.plan(Score([Note("か", "A4", 0)], 120), feel=feel)
    with pytest.raises(ScoreError, match="no notes to sing"):
        performer.plan(Score([Note("か", "A4", 0), Note.rest(2), Note("か", "A4", 0)], 120))
    plan = performer.plan(Score([Note("か", "A4", 0), Note.rest(2), Note("か", "A4", 1)], 120))
    assert len(plan.phrases) == 1


# ---------------------------------------------------------------- the bytes of a written file
def test_the_snapshot_suite_compares_bytes_not_text(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(__import__("pathlib").Path(__file__).parent / "snapshots"))
    import test_snapshots as snap

    assert not snap.UPDATE
    for name in ("save.txt", "save.toki.yaml", "save.ustx"):
        good = (snap.DATA / name).read_bytes()
        (tmp_path / name).write_bytes(good)
        snap.check_bytes(name, tmp_path / name)
        (tmp_path / name).write_bytes(good.replace(b"\n", b"\r\n"))  # the same text, other bytes
        with pytest.raises(pytest.fail.Exception, match="line end"):
            snap.check_bytes(name, tmp_path / name)
    sys.modules.pop("test_snapshots", None)


def test_score_files_are_written_with_line_feeds_on_every_system(tmp_path, monkeypatch):
    from pathlib import Path

    from hinase_toki import openutau

    seen = []
    real = Path.write_text

    def written(self, *args, **kw):  # patched here, not at io.open: Python 3.10's pathlib holds its own io.open
        seen.append((self.name.rsplit(".", 1)[-1], kw.get("newline")))
        return real(self, *args, **kw)

    monkeypatch.setattr(Path, "write_text", written)
    s = Score([Note("か", "A4", 1)], [(0, 120), (1, 90)])
    for name in ("s.txt", "s.toki.yaml", "s.ustx"):
        s.save(tmp_path / name)
    openutau.Project(120).save(tmp_path / "p.ustx")
    assert seen and all(newline == "\n" for _, newline in seen), seen
    assert {kind for kind, _ in seen} == {"txt", "yaml", "ustx"}


# ---------------------------------------------------------------- the release review of 17.2
def _sung(score):
    return [(n.midi, round(n.beats * 480)) if n.lyric else ("rest", round(n.beats * 480)) for n in score]


def test_a_midi_note_on_that_is_never_ended_leaves_the_later_notes_alone(tmp_path):
    tune = [(0, 60, 400), (480, 62, 440), (960, 64, 480), (1920, 62, 400), (2400, 62, 1380), (5760, 62, 480)]
    clean = [e for at, p, n in tune for e in ((at, "on", p), (at + n, "off", p))]
    want = _sung(Score.from_midi(_midi(tmp_path / "clean.mid", clean)))
    assert want[:4] == [(60, 400), ("rest", 80), (62, 440), ("rest", 40)] and want[-2:] == [("rest", 1980), (62, 480)]
    # a note of no length written off before on, a note-on written twice, a note-on whose note-off is missing
    ghost = [(0, "off", 62), (0, "on", 62), *clean]
    twice = sorted([*clean, (1920, "on", 62)], key=lambda e: e[0])
    for name, events in (("ghost", ghost), ("twice", twice)):
        back = Score.from_midi(_midi(tmp_path / f"{name}.mid", events))
        assert _sung(back) == want, name
        assert Score.midi_tracks(tmp_path / f"{name}.mid")[0]["notes"] == len(tune), name
    lost = [e for e in clean if e != (920, "off", 62)]  # the first D4 is never ended: it alone is lost
    back = Score.from_midi(_midi(tmp_path / "lost.mid", lost))
    assert _sung(back) == [(60, 400), ("rest", 560), *want[4:]]
    # a pitch struck again while it sounds is still two notes after such a note-on
    again = [(0, "on", 60), (0, "on", 60), (480, "off", 60), (960, "on", 60), (1440, "on", 60), (1450, "off", 60)]
    back = Score.from_midi(_midi(tmp_path / "again.mid", [*again, (1920, "off", 60)]))
    assert _sung(back) == [(60, 480), ("rest", 480), (60, 480), (60, 480)]


def test_an_output_that_can_be_written_is_not_refused_for_its_folder(tmp_path, monkeypatch):
    import os

    from hinase_toki import cli

    shut = tmp_path / "shut"
    shut.mkdir()
    (shut / "own.wav").write_bytes(b"")
    (shut / "locked.wav").write_bytes(b"")
    real = os.access

    def access(path, mode, **kw):  # a user who may not write in `shut` nor to locked.wav (root may write anywhere)
        if mode == os.W_OK and str(path) in (str(shut), str(shut / "locked.wav")):
            return False
        return real(path, mode, **kw)

    monkeypatch.setattr(cli.os, "access", access)
    cli._check_out(shut / "own.wav")  # the file is there and can be written: its folder is not asked
    cli._check_out(tmp_path / "new.wav")
    cli._check_out(tmp_path / "made" / "later" / "new.wav")
    for bad in (shut / "new.wav", shut / "locked.wav", shut / "made" / "new.wav"):
        with pytest.raises(ScoreError, match="no permission"):
            cli._check_out(bad)
    if os.path.exists("/dev/null"):
        folder = os.path.dirname(os.path.realpath("/dev/null"))
        monkeypatch.setattr(cli.os, "access", lambda path, mode, **kw: str(path) != folder and real(path, mode, **kw))
        cli._check_out(__import__("pathlib").Path("/dev/null"))


def test_a_ust_in_utf8_with_a_byte_order_mark_keeps_its_tempo(tmp_path):
    text = "[#SETTING]\r\nTempo=150.00\r\n[#0000]\r\nLength=480\r\nLyric=か\r\nNoteNum=60\r\n[#TRACKEND]\r\n"
    (tmp_path / "plain.ust").write_bytes(text.encode("utf-8"))
    (tmp_path / "bom.ust").write_bytes(text.encode("utf-8-sig"))
    want = Score.load(tmp_path / "plain.ust")
    back = Score.load(tmp_path / "bom.ust")
    assert back.tempo == want.tempo == 150.0 and list(back) == list(want)
    (tmp_path / "bom0.ust").write_bytes(text.replace("[#SETTING]\r\nTempo=150.00\r\n", "").encode("utf-8-sig"))
    assert list(Score.load(tmp_path / "bom0.ust")) == list(want)  # the first note is not lost either


@pytest.mark.parametrize("words", ["ｶｷ ｷｶ ｸｹ ｹｸ", "ｶﾞ ｷﾞ ｸﾞ ｹﾞ", "ｶﾞ", "ｷｬ ｷｭ ｷｮ", "ｻｸ ﾗｻ ｸｺ ｺﾆ"])
def test_a_shift_jis_ust_of_half_width_katakana_in_pairs_is_not_read_as_korean(tmp_path, words):
    from hinase_toki._ust import _decode

    rows = [(480, 60, w, {}) for w in words.split()]
    text = _decode(_ust(tmp_path / "jp.ust", rows, enc="cp932").read_bytes())
    assert [line[6:] for line in text.splitlines() if line.startswith("Lyric=")] == words.split()


def test_ustx_curves_of_parts_that_meet_on_one_tick_are_read_in_linear_time():
    import time

    from hinase_toki import _ustx

    n, step = 20000, 5
    end = n * step
    first = [(x, float(x % 7)) for x in range(0, end + 1, step)]  # its last point is on the part's end tick
    second = [(end + x, float(x % 5)) for x in range(0, end + 1, step)]  # and the next part's curve starts there
    owners = [(0, 0), (end, 1)]
    began = time.process_time()
    points = _ustx._lane_points([(0, end, first), (1, 2 * end, second)], 0.0, 2 * end, owners)
    spent = time.process_time() - began
    want = dict(first[:-1])
    want[end - 1] = first[-2][1] + (first[-1][1] - first[-2][1]) * (step - 1) / step  # between the last two points
    want.update(second)
    assert points == sorted(want.items())
    assert spent < 2.0, f"{spent:.1f} s for {2 * n} points: the time grows with the square of the song's length"
