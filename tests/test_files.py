"""Tempo maps, .toki.yaml and .ustx round trips, MIDI with lyrics."""

import mido
import numpy as np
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


def test_a_slice_from_the_start_keeps_everything_under_its_notes():
    s = song()
    head = s[:2]
    assert list(head) == list(s)[:2] and head.tempo == s.tempo and head.curves == s.curves
    assert head.phrase_seeds == {0: 7} and head.meta == s.meta
    head.meta["seed"] = 9
    assert s.meta["seed"] == 3  # a copy


def test_a_slice_later_on_moves_its_tempo_and_curves_to_its_first_note():
    s = song()
    s.curves["dynamics"] = toki.Curve([(0.1, 0), (0.7, -6), (1.4, 2)], unit="dB", interp="smooth")
    tail = s[1:]  # from beat 1 (0.5 s)
    assert list(tail) == list(s)[1:] and tail.tempo == [(0.0, 120.0), (0.5, 90.0)] and tail.meta == s.meta
    assert tail.phrase_seeds == {}  # phrases are counted from the first note
    times = np.linspace(0, tail.seconds, 50)
    for lane, c in s.curves.items():
        got, on = tail.curves[lane]._lane().values(times)
        want, was_on = c._lane().values(times + 0.5)
        assert (on == was_on).all() and np.allclose(got[on], want[on]), lane
    assert s[2:].tempo == 90.0  # one tempo left: a number


def test_a_slice_later_on_moves_what_the_meta_places_by_tick_and_bar():
    s = toki.Score([toki.Note("か", "A4", 2)] * 6, 120)  # 12 beats: 4/4, then 3/4 from bar 2 (beat 8)
    s.meta = {"seed": 3, "time_signatures": [[0, 4, 4], [2, 3, 4]], "openutau_offsets": {"1920": {"0": -60}}}
    tail = s[2:]  # from beat 4: bar 1
    assert tail.meta == {"seed": 3, "time_signatures": [[0, 4, 4], [1, 3, 4]], "openutau_offsets": {"0": {"0": -60}}}
    assert s[3:].meta == {
        "seed": 3,
        "time_signatures": [[0, 4, 4]],
    }  # from beat 6, inside bar 1; the moved note is before it
    assert s[4:].meta["time_signatures"] == [[0, 3, 4]]  # from beat 8: the 3/4 bar
    assert s[5:].meta["time_signatures"] == [[0, 3, 4]] and s.meta["openutau_offsets"] == {"1920": {"0": -60}}
    assert s[:1].meta == s.meta  # from the first note: as it is


def test_a_slice_with_a_step_keeps_the_meta_only_without_what_is_placed_in_time():
    s = song()
    every = s[::2]
    assert list(every) == list(s)[::2] and every.meta == s.meta and every.curves == {} and every.phrase_seeds == {}
    s.meta["time_signatures"], s.meta["openutau_offsets"] = [[0, 4, 4]], {"0": {"0": 10}}
    assert s[::2].meta == song().meta


def test_a_slice_copies_the_meta_all_the_way_down():
    s = song()
    for part in (s[:], s[1:], s[::2], s.transpose(1)):
        part.meta["options"]["vowel_br"] = 0
    assert s.meta["options"] == {"vowel_br": -6}


def test_same_compares_what_equality_leaves_out():
    s = song()
    assert s.same(song()) and s[:].same(s)
    for change in (
        lambda x: x.curves.pop("pitch"),
        lambda x: x.phrase_seeds.update({1: 2}),
        lambda x: x.meta.update(seed=4),
    ):
        other = song()
        change(other)
        assert other == s and not other.same(s)
    assert not s.same(s.transpose(1))


def test_ustx_round_trip_keeps_notes_tempo_phonemes_and_add_curves(tmp_path):
    s = song()
    s.save(tmp_path / "p.ustx")
    back = toki.Score.load(tmp_path / "p.ustx")
    assert [(n.lyric, n.midi, n.beats, n.phonemes) for n in back] == [(n.lyric, n.midi, n.beats, n.phonemes) for n in s]
    assert back.tempo == s.tempo
    assert [round(v) for _, v in back.curves["pitch"].points] == [0, 50]


# Known losses of a .ustx round trip: each passes once it is fixed, and strict=True then asks for its mark to go.
@pytest.mark.xfail(strict=True, reason="known loss: a vibrato is written with OpenUtau's fade in and out (_ustx.save)")
def test_ustx_round_trip_keeps_a_vibratos_fade_in_and_out(tmp_path):
    s = toki.Score([toki.Note("か", "A4", 4, vib=0.3, vib_rate=5.5, vib_delay=0.5, vib_in=0.4, vib_out=0.2)], 120)
    s.save(tmp_path / "v.ustx")
    e = toki.Score.load(tmp_path / "v.ustx")[0].expr
    assert (e["vib"], e["vib_rate"], e["vib_delay"]) == pytest.approx((0.3, 5.5, 0.5), abs=0.01)
    assert (e["vib_in"], e["vib_out"]) == pytest.approx((0.4, 0.2), abs=0.01)


@pytest.mark.xfail(
    strict=True, reason="known loss: every curve is written as an add curve in PITD's cents (_ustx.save)"
)
def test_ustx_round_trip_sings_a_replace_pitch_curve_in_midi_as_it_was(tmp_path):
    from hinase_toki._lanes import apply

    s = toki.Score([toki.Note("か", "A4", 2)], 120)
    s.curves["pitch"] = toki.Curve([(0.0, 69), (1.0, 71)], unit="midi", mode="replace")
    s.save(tmp_path / "r.ustx")
    back = toki.Score.load(tmp_path / "r.ustx").curves["pitch"]
    times, base = np.linspace(0, 1, 20), np.full((1, 20), 69.0)

    def sung(c):
        return apply(base, c._lane(), times, 0.01 if c.mode == "add" else 1.0, base)[0]

    assert np.allclose(sung(back), sung(s.curves["pitch"]), atol=0.01)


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
    # the newest OpenUtau voicebank (Toki 1.5's): the default voice, Toki 1.6, ships none
    assert track["singer"] == "HinaseToki_" + hub.VOICEBANK.split("-", 1)[1] == "HinaseToki_1.5"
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


def _midi(tmp_path, tracks, name="m.mid", enc="utf-8"):
    """tracks: [(track name, channel, [(start, end, pitch)], [(tick, word)])] at 480 ticks a beat."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    for title, channel, notes, words in tracks:
        ev = [(a, 1, mido.Message("note_on", note=p, velocity=90, channel=channel)) for a, _, p in notes]
        ev += [(b, 0, mido.Message("note_off", note=p, velocity=0, channel=channel)) for _, b, p in notes]
        ev += [(t, -1, mido.MetaMessage("lyrics", text=w.encode(enc).decode("latin-1"))) for t, w in words]
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=title.encode(enc).decode("latin-1"), time=0)])
        now = 0
        for tick, _, msg in sorted(ev, key=lambda e: (e[0], e[1])):
            tr.append(msg.copy(time=tick - now))
            now = tick
        mid.tracks.append(tr)
    mid.save(tmp_path / name)
    return tmp_path / name


def test_midi_sings_its_own_words_on_the_track_that_is_the_tune(tmp_path):
    chords = [(i * 960, i * 960 + 900, p) for i in range(8) for p in (48, 55, 60)]
    drums = [(i * 240, i * 240 + 60, 36) for i in range(32)]
    tune = [(0, 480, 67), (480, 960, 69), (960, 1920, 72), (2400, 2880, 71)]
    words = [(0, "か"), (470, "ze"), (960, "kyo"), (2400, "っ")]
    path = _midi(tmp_path, [("Piano", 0, chords, []), ("Drums", 9, drums, []), ("x", 1, tune, words)])
    info = {t["index"]: t for t in toki.Score.midi_tracks(path)}
    assert info[1]["drums"] and info[0]["solo"] < 0.5 and info[2]["words"] == 4
    s = toki.Score.load(path)
    assert [(n.lyric, n.midi, n.beats) for n in s] == [
        ("か", 67, 1.0),
        ("ぜ", 69, 1.0),
        ("きょっ", 72, 2.0),
        ("", None, 1.0),
        ("ー", 71, 1.0),
    ]
    assert [n.lyric for n in toki.Score.load(path, lyrics="あいうえ") if n.midi] == [
        "あ",
        "い",
        "う",
        "え",
    ]  # given words win


def test_midi_without_words_is_sung_on_la_and_a_chord_by_its_top_note(tmp_path):
    notes = [(0, 480, 60), (0, 480, 64), (0, 700, 67), (480, 960, 65)]
    path = _midi(tmp_path, [("Lead", 0, notes, [])])
    s = toki.Score.load(path)
    assert [(n.lyric, n.midi, n.beats) for n in s] == [
        ("ら", 67, 1.0),
        ("ら", 65, 1.0),
    ]  # the held note ends at the next
    with pytest.raises(toki.ScoreError, match="track 5"):
        toki.Score.load(path, track=5)
    sjis = _midi(tmp_path, [("ボーカル", 0, [(0, 480, 60)], [(0, "か")])], "sjis.mid", enc="cp932")
    assert toki.Score.midi_tracks(sjis)[0]["name"] == "ボーカル" and toki.Score.load(sjis)[0].lyric == "か"


def test_romaji_words():
    from hinase_toki._score_io import romaji_to_kana

    assert [romaji_to_kana(w) for w in ("ka", "shi", "kyo", "kitto", "n", "konna", "hello", "か")] == [
        "か",
        "し",
        "きょ",
        "きっと",
        "ん",
        "こんな",
        "hello",
        "か",
    ]


def _ust(tmp_path, rows, tempo=120, enc="cp932", name="s.ust"):
    """rows: [(ticks, pitch, lyric)]."""
    text = f"[#SETTING]\r\nTempo={tempo}\r\nProjectName=x\r\n"
    for i, (ticks, pitch, lyric) in enumerate(rows):
        text += f"[#{i:04d}]\r\nLength={ticks}\r\nLyric={lyric}\r\nNoteNum={pitch}\r\n"
    (tmp_path / name).write_bytes((text + "[#TRACKEND]\r\n").encode(enc))
    return tmp_path / name


def test_ust_is_read_as_what_its_sample_names_mean(tmp_path):
    rows = [
        (480, 60, "R"),
        (240, 67, "息"),
        (480, 69, "- ね"),
        (240, 67, "e あ D4"),
        (120, 67, "t"),
        (360, 60, "R"),
        (480, 65, "ka"),
        (240, 65, "a R"),
        (480, 64, "キ"),
        (30, 64, "く"),
        (240, 62, "br2 F4"),
    ]
    s = toki.Score.load(_ust(tmp_path, rows, tempo=132))
    assert s.tempo == 132
    got = [(n.lyric, n.midi, n.beats) for n in s]
    assert got == [
        ("", None, 1.0),
        ("AP", None, 0.5),
        ("ね", 69, 1.0),
        ("あっ", 67, 0.75),
        ("", None, 0.75),
        ("か", 65, 1.0),
        ("", None, 0.5),
        ("き", 64, 0.9375),
        ("く", 64, 0.125),
        ("AP", None, 0.5),
    ]


def test_ust_sung_through_and_with_real_breaths(tmp_path):
    rows = [
        (480, 60, "あ"),
        (60, 60, "R"),
        (480, 62, "い"),
        (480, 60, "R"),
        (40, 60, "br1"),
        (480, 64, "う"),
        (480, 60, "R"),
        (480, 60, "R"),
        (100, 60, "息"),
        (480, 65, "え"),
    ]
    path = _ust(tmp_path, rows, enc="utf-8")
    plain = [(n.lyric, n.beats) for n in toki.Score.from_ust(path)]
    assert ("", 0.125) in plain and ("AP", 40 / 480) in plain  # every rest and breath as written
    got = [(n.lyric, n.beats) for n in toki.Score.from_ust(path, through=0.3, breath=0.25)]
    assert got == [
        ("あ", 1.125),
        ("い", 1.0),
        ("", 0.8333333333333334),
        ("AP", 0.25),
        ("う", 1.0),
        ("", 1.9583333333333333),
        ("AP", 0.25),
        ("え", 1.0),
    ]
    with pytest.raises(toki.ScoreError, match="not a UST"):
        (tmp_path / "x.ust").write_text("hello")
        toki.Score.load(tmp_path / "x.ust")
