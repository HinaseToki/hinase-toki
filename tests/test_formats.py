"""What each score file keeps: the UST writer and reader, saves that refuse what they cannot write, .ustx curves
in the mode OpenUtau has, and the .txt and .toki.yaml bytes as they were."""

import logging

import pytest
import yaml

import hinase_toki as toki
from fakes import StandIn

SCORE_TXT = """tempo: 120
tempo: 90 at 4
- 0 1
か A4 1 dyn=-6 vel=1.5 vib=0.3 vib_rate=5.5 vib_delay=0.2 scoop=0.3 fall=0.5
AP 0 0.5
ら C5 2 port=0.08 dyn=3 gen=0.05 br=1.2
- 0 0.5
き G4 1.5 dyn=-20 vel=0.8 vib=0.12
"""


def _ust(tmp_path, rows, tempo=120, enc="cp932", head=""):
    """rows: [(ticks, pitch, lyric, {field: value})]."""
    text = f"{head}[#SETTING]\r\nTempo={tempo}\r\n"
    for i, (ticks, pitch, lyric, fields) in enumerate(rows):
        text += f"[#{i:04d}]\r\nLength={ticks}\r\nLyric={lyric}\r\nNoteNum={pitch}\r\n"
        text += "".join(f"{k}={v}\r\n" for k, v in fields.items())
    (tmp_path / "s.ust").write_bytes((text + "[#TRACKEND]\r\n").encode(enc))
    return tmp_path / "s.ust"


def test_txt_to_ust_and_back_keeps_notes_tempo_dynamics_velocity_vibrato_and_breaths(tmp_path):
    (tmp_path / "s.txt").write_text(SCORE_TXT, encoding="utf-8")
    s = toki.Score.load(tmp_path / "s.txt")
    s.save(tmp_path / "s.ust")
    back = toki.Score.from_ust(tmp_path / "s.ust", expression=True)
    assert [(n.lyric, n.midi, n.beats) for n in back] == [(n.lyric, n.midi, n.beats) for n in s]
    assert back.tempo == s.tempo == [(0.0, 120.0), (4.0, 90.0)]
    assert sum(n.lyric == "AP" for n in back) == 1
    for old, new in zip(s, back):
        e, got = old.expr, new.expr
        assert got.get("dyn", 0) == pytest.approx(e.get("dyn", 0), abs=1)
        assert got.get("vel", 1) == pytest.approx(e.get("vel", 1), rel=0.01)
        assert got.get("vib", 0) == pytest.approx(e.get("vib", 0), abs=0.005)
        for key in ("scoop", "fall", "port"):
            assert got.get(key, 0) == pytest.approx(e.get(key, 0), abs=0.01)
        assert got.get("gen", 0) == pytest.approx(e.get("gen", 0), abs=0.02)
        assert got.get("br", 0) == pytest.approx(e.get("br", 0), abs=0.25)
    ka = back[1].expr
    assert ka["vib_rate"] == pytest.approx(5.5, abs=0.05) and ka["vib_delay"] == pytest.approx(0.2, abs=0.01)
    assert set(back[3].expr) == {"port", "dyn", "gen", "br"}


def test_a_ust_is_written_as_utau_reads_it(tmp_path):
    (tmp_path / "s.txt").write_text(SCORE_TXT, encoding="utf-8")
    toki.Score.load(tmp_path / "s.txt").save(tmp_path / "s.ust")
    data = (tmp_path / "s.ust").read_bytes()
    text = data.decode("cp932")
    assert "Charset" not in text and "\r\n" in text and "\n" not in text.replace("\r\n", "")
    blocks = {tag: body for tag, body in (b.split("\r\n", 1) for b in text.split("[#")[1:])}
    assert "Tempo=120.00\r\n" in blocks["SETTING]"] and "Mode2=True" in blocks["SETTING]"]
    ka = blocks["0001]"]
    assert "Length=480\r\n" in ka and "Lyric=か\r\n" in ka and "NoteNum=69\r\n" in ka
    assert "Intensity=50\r\n" in ka and "Velocity=158\r\n" in ka  # -6 dB, 1.5 x
    assert "PBS=0;0\r\n" in ka and "PBY=0,-3,0,0,-5\r\n" in ka  # a scoop of 0.3 and a fall of 0.5 semitones
    assert ka.split("VBR=")[1].split(",")[1:3] == ["182", "30"]  # 5.5 Hz, 30 cents
    assert "Lyric=AP" in blocks["0002]"] and "PBS=0\r\n" in blocks["0003]"]  # a port starts on the note before
    assert "Flags=g-2B55\r\n" in blocks["0003]"]
    tempo = [tag for tag, body in blocks.items() if "Tempo=90.00" in body]
    assert tempo == ["0004]"] and "Lyric=+\r\n" in blocks["0004]"]  # beat 4 falls inside ら: split, held


def _blocks(path):
    """A UST's note blocks, each {field: value}."""
    text = path.read_bytes().decode("cp932")
    return [dict(x.split("=", 1) for x in b.split("\r\n")[1:] if "=" in x) for b in text.split("[#")[3:-1]]


def test_a_breath_a_tempo_change_cuts_comes_back_as_one_breath(tmp_path):
    s = toki.Score(
        [toki.Note.breath(0.5), toki.Note("い", "D4", 1), toki.Note("う", "E4", 1)], tempo=[(0, 100), (0.25, 95)]
    )
    s.save(tmp_path / "b.ust")
    assert [b["Lyric"] for b in _blocks(tmp_path / "b.ust")] == ["AP", "+", "い", "う"]
    back = toki.Score.from_ust(tmp_path / "b.ust", shortest=0)
    assert [(n.lyric, n.beats) for n in back] == [("AP", 0.5), ("い", 1.0), ("う", 1.0)]
    assert back.tempo == s.tempo


def test_a_note_a_tempo_change_cuts_keeps_its_bends_and_vibrato_where_they_were(tmp_path):
    """The fall ends with the note, not at the cut; the vibrato goes on over the cut at the phase it reached."""
    s = toki.Score(
        [toki.Note("い", "D4", 2, scoop=0.5, fall=1.0, vib=0.2, dyn=-6), toki.Note("う", "E4", 1)],
        tempo=[(0, 100), (1, 130)],
    )
    s.save(tmp_path / "c.ust")
    first, held, _ = _blocks(tmp_path / "c.ust")
    assert held["Lyric"] == "+" and held["Intensity"] == first["Intensity"] == "50" and "Velocity" not in held
    assert first["PBS"] == "0;0" and first["PBY"].split(",") == ["0", "-5", "0", "0"]  # the scoop, no fall at the cut
    assert held["PBY"].split(",")[-1] == "-10" and sum(map(float, held["PBW"].split(","))) == pytest.approx(461.5)
    late = 0.6 - 0.28  # the first piece is 0.6 s; the vibrato starts 0.28 s in (Toki's default delay)
    assert held["VBR"].split(",")[:6] == ["100", "189", "20", "0", "26", str(round(100 * late * 5.3) % 100)]
    (back, _) = toki.Score.from_ust(tmp_path / "c.ust", expression=True)
    assert back.beats == 2 and back.expr["fall"] == 1.0 and back.expr["scoop"] == 0.5
    assert back.expr["vib_delay"] == pytest.approx(0.28, abs=0.01) and back.expr["vib_out"] == pytest.approx(
        0.12, abs=0.01
    )


def test_a_vibrato_that_starts_after_a_tempo_change_is_kept(tmp_path):
    s = toki.Score([toki.Note("い", "D4", 4, vib=0.2, vib_delay=0.3)], tempo=[(0, 100), (0.25, 130)])
    s.save(tmp_path / "v.ust")
    first, held = _blocks(tmp_path / "v.ust")
    assert "VBR" not in first and held["VBR"].startswith("91,189,20,")  # the first piece is 0.15 s
    (back,) = toki.Score.from_ust(tmp_path / "v.ust", expression=True)
    assert back.expr["vib"] == 0.2 and back.expr["vib_delay"] == pytest.approx(0.3, abs=0.01)


def test_a_ust_tempo_comes_back_exactly(tmp_path):
    s = toki.Score([toki.Note("か", "A4", 1), toki.Note("き", "B4", 1)], tempo=[(0, 400 / 3), (1, 120)])
    s.save(tmp_path / "t.ust")
    assert "Tempo=120.00" in (tmp_path / "t.ust").read_bytes().decode("cp932")
    assert toki.Score.from_ust(tmp_path / "t.ust").tempo == s.tempo


@pytest.mark.parametrize(
    "notes, tempo, said",
    [
        ([toki.Note("か", "A4", 1, scoop=0.3, port=0.1)], 120, "port on a note that also scoops"),
        ([toki.Note("か", "A4", 1, port=2.0)], 120, "port beyond"),
        ([toki.Note("か", "A4", 1, dyn=-60)], 120, "dyn beyond"),
        ([toki.Note("か", "A4", 1, vib=-0.2)], 120, "vib below 0"),
        ([toki.Note("か", "A4", 1, vib=0.2, vib_delay=1.0)], 120, "no longer than its vib_delay"),
        ([toki.Note("か", "A4", 2, vib=0.2, vib_delay=0.2, vib_in=2.0)], 120, "vib_in beyond"),
        ([toki.Note("か", "A4", 1)], [(0, 120), (20, 60)], "tempo changes at or after the score's end"),
        ([toki.Note.rest(1)], 120, "no sung note"),
    ],
)
def test_a_ust_save_says_what_it_could_not_keep(tmp_path, caplog, notes, tempo, said):
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        toki.Score(notes, tempo=tempo).save(tmp_path / "w.ust")
    assert said in caplog.text


def test_a_fall_alone_starts_its_pitch_points_on_the_note(tmp_path):
    toki.Score([toki.Note("か", "A4", 1, fall=0.5)], tempo=120).save(tmp_path / "f.ust")
    assert _blocks(tmp_path / "f.ust")[0]["PBS"] == "0;0"  # not "0;-0"


def test_a_scoop_is_written_after_the_point_openutau_puts_on_the_note_before(tmp_path):
    """OpenUtau and UTAU put a note's first pitch point on the note before where the two touch, whatever height the
    file gives it: a scoop written there was no scoop. It comes after two points on the note before."""
    s = toki.Score([toki.Note("か", "B4", 1), toki.Note("ら", "A4", 1, scoop=2.0, fall=1.0)], tempo=120)
    s.save(tmp_path / "s.ust")
    ra = _blocks(tmp_path / "s.ust")[1]
    assert (ra["PBS"], ra["PBW"], ra["PBY"]) == ("0;0", "0,0,160,140,200", "20,-20,0,0,-10")  # B4, then under A4
    back = toki.Score.from_ust(tmp_path / "s.ust", expression=True)[1].expr
    assert back == {"scoop": 2.0, "fall": 1.0}
    old = _ust(tmp_path, [(480, 60, "か", {"PBS": "0;-20", "PBW": "160", "PBY": "0"})])  # as 17.5 wrote it
    assert toki.Score.from_ust(old, expression=True)[0].expr == {"scoop": 2.0}


def test_a_ust_s_delta_and_duration_place_its_notes(tmp_path):
    """UST 2.0: Delta is where a note starts after the start of the one before, Duration how long it sounds."""
    at = lambda delta, duration: {"Delta": delta, "Duration": duration}  # noqa: E731
    rows = [
        (960, 60, "か", at(0, 480)),
        (480, 62, "き", at(960, 960)),
        (480, 64, "く", at(480, 480)),
        (480, 65, "け", {}),
    ]
    notes = [(n.lyric, n.midi, n.beats) for n in toki.Score.from_ust(_ust(tmp_path, rows), through=0)]
    # か sounds for a beat of its two; き would run on under く and is cut where く starts; け follows く
    assert notes == [("か", 60, 1.0), ("", None, 1.0), ("き", 62, 1.0), ("く", 64, 1.0), ("け", 65, 1.0)]
    blank = _ust(tmp_path, [(480, 60, "か", {"Delta": "", "Duration": ""}), (480, 62, "き", {})])
    assert [n.beats for n in toki.Score.from_ust(blank)] == [1.0, 1.0]
    with pytest.raises(toki.ScoreError, match="#0000"):
        toki.Score.from_ust(_ust(tmp_path, [(480, 60, "か", {"Delta": "0", "Duration": "x"})]))


@pytest.mark.parametrize(
    "lyric, read",
    [("?き", "き"), ("!k u", "く"), ("!k a cl", "かっ"), ("か [s a]", "さ"), ("!か", "か"), ("? か", "か")],
)
def test_a_ust_lyric_openutau_reads_as_phonemes_or_without_a_prefix_map(tmp_path, lyric, read):
    path = _ust(tmp_path, [(480, 60, "ら", {}), (480, 60, lyric, {})])
    assert [n.lyric for n in toki.Score.from_ust(path)] == ["ら", read]


def test_a_ust_lyric_plus_tilde_holds_the_note_before(tmp_path):
    path = _ust(tmp_path, [(480, 60, "あ", {}), (480, 60, "+~", {}), (480, 62, "い", {})])
    assert [(n.lyric, n.beats) for n in toki.Score.from_ust(path)] == [("あ", 2.0), ("い", 1.0)]


def test_a_lyric_shift_jis_cannot_spell_is_written_in_utf8_and_read_back(tmp_path):
    s = toki.Score([toki.Note("사", "A4", 1), toki.Note("랑", "B4", 1)], tempo=100)
    s.save(tmp_path / "k.ust")
    text = (tmp_path / "k.ust").read_bytes().decode("utf-8")
    assert text.startswith("[#VERSION]\r\nUST Version1.2\r\nCharset=UTF-8\r\n")
    assert [(n.lyric, n.midi) for n in toki.Score.load(tmp_path / "k.ust")] == [("사", 69), ("랑", 71)]


def test_a_utf8_ust_is_read_as_written(tmp_path):
    from hinase_toki.song import ust_score

    path = _ust(tmp_path, [(480, 60, "R", {}), (1920, 67, "らららら", {})], enc="utf-8")
    assert [n.lyric for n in toki.Score.from_ust(path)] == ["", "らららら"]
    assert [e[1] for e in ust_score.read_ust(path)] == ["R", "らららら"]  # was Shift-JIS mojibake (繧峨ｉ繧峨ｉ)


def test_a_ust_saves_says_what_it_leaves_out(tmp_path, caplog):
    s = toki.Score([toki.Note("か", "A4", 1, rough=0.3, phonemes=["k", "a"]), toki.Note("き", "B4", 1, dyn=12)], 120)
    s.curves["pitch"] = toki.Curve([(0.0, 10.0)], unit="cents")
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        s.save(tmp_path / "s.ust")
    said = caplog.text
    assert "rough" in said and "phonemes" in said and "curves (pitch)" in said and "dyn beyond" in said
    assert "Intensity=200" in (tmp_path / "s.ust").read_bytes().decode("cp932")


def test_a_ust_sings_its_own_fields_only_when_asked(tmp_path):
    """A voicebank's UST keeps singing as before: its vibrato and bends are its bank's, not Toki's."""
    fields = {"Intensity": "80", "VBR": "65,180,35,20,20,0,0,0", "PBS": "-40", "PBW": "80", "Flags": "B60"}
    path = _ust(tmp_path, [(960, 67, "あ", fields), (480, 69, "い", {"PBS": "-20;-15", "PBW": "60"})])
    assert all(not n.expr for n in toki.Score.load(path)) and all(not n.expr for n in toki.Score.from_ust(path))
    a, i = toki.Score.from_ust(path, expression=True)
    assert a.expr["dyn"] == pytest.approx(-1.9) and a.expr["vib"] == 0.35 and a.expr["port"] == 0.04
    assert a.expr["br"] == pytest.approx(2.4) and a.expr["vib_delay"] == pytest.approx(0.35)
    assert i.expr == {"scoop": 1.5}  # another tool's first pitch point 1.5 semitones under the note


@pytest.mark.parametrize("name", ["s.mid", "s.MIDI", "s.wav", "s.mp3"])
def test_save_refuses_midi_and_audio(tmp_path, name):
    with pytest.raises(toki.ScoreError, match="writes no"):
        toki.Score([toki.Note("か", "A4", 1)], tempo=120).save(tmp_path / name)
    assert not (tmp_path / name).exists()


def test_a_ustx_writes_a_replaced_pitch_as_cents_from_the_notes(tmp_path):
    s = toki.Score([toki.Note("か", "C4", 1), toki.Note.rest(1), toki.Note("き", "D4", 1)], tempo=60)
    s.curves["pitch"] = toki.Curve([(0.0, 60.0), (0.5, 60.5), (1.5, 60.0), (2.5, 62.25)], unit="midi", mode="replace")
    s.save(tmp_path / "p.ustx")
    part = yaml.safe_load((tmp_path / "p.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    # was [60, 60.5, 60, 62.25]; D4 starts at 2 s, inside the last stretch. Whole cents, as OpenUtau's curve holds
    # them (112.031 and -87.5 before), and the last value held to the part's end, where Toki holds it
    cents = [0, 50, 0, 112, -88, 25]
    assert {c["abbr"]: c["ys"] for c in part["curves"]}["pitd"] == [*cents, 25]
    back = toki.Score.load(tmp_path / "p.ustx").curves["pitch"]
    assert back.mode == "add" and [v for _, v in back.points] == cents


def test_a_ustx_keeps_a_replaced_glide_across_a_note_start(tmp_path):
    """Cents at the curve's own points alone would write a C4-to-D4 glide over C4 and D4 as [0, 0]: no glide."""
    s = toki.Score([toki.Note("か", "C4", 1), toki.Note("き", "D4", 1)], tempo=60)
    s.curves["pitch"] = toki.Curve([(0.0, 60.0), (2.0, 62.0)], unit="midi", mode="replace")
    s.save(tmp_path / "g.ustx")
    pitd = yaml.safe_load((tmp_path / "g.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["curves"][0]
    assert pitd["xs"] == [0, 479, 480, 960] and pitd["ys"] == [0, 100, -100, 0]  # whole cents (99.79 before)


@pytest.mark.parametrize(
    "lane, curve",
    [
        ("pitch", toki.Curve([(0.0, 1.2)], mode="scale")),
        ("dynamics", toki.Curve([(0.0, -6.0)], unit="dB", mode="replace")),
        ("velocity", toki.Curve([(0.0, 0.5)], mode="add")),
    ],
)
def test_a_ustx_refuses_a_curve_its_openutau_curve_would_mean_otherwise(tmp_path, lane, curve):
    s = toki.Score([toki.Note("か", "C4", 1)], tempo=120)
    s.curves[lane] = curve
    with pytest.raises(toki.ScoreError, match=lane):
        s.save(tmp_path / "p.ustx")


def test_a_toki_yaml_keeps_the_feel_and_what_its_openutau_project_said(tmp_path):
    s = toki.Score([toki.Note("か", "A4", 1)], tempo=120)
    s.meta = {
        "feel": "lead:0.7",
        "openutau_track": {"singer": "HinaseToki_1.4"},
        "openutau_offsets": {"480": {"0": 25}},
    }
    s.save(tmp_path / "p.toki.yaml")
    assert toki.Score.load(tmp_path / "p.toki.yaml").meta == s.meta


def test_render_and_sing_perform_a_project_as_its_feel_says(tmp_path, voice_dir, monkeypatch):
    from hinase_toki import cli, perform
    from hinase_toki import voice as voice_mod

    seen = []
    real = voice_mod.Voice.perform

    def performed(self, score, feel=None, **kw):
        asked = perform.Feel.parse(feel)
        seen.append((asked.manner, asked.strength))
        return real(self, score, feel, **kw)

    monkeypatch.setattr(voice_mod.Voice, "perform", performed)
    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice_mod.Voice(voice_dir, _session=StandIn))
    s = toki.Score([toki.Note("か", "A4", 1)], tempo=120)
    s.meta = {"feel": "sweet:0.4"}
    s.save(tmp_path / "p.toki.yaml")
    assert cli.main(["render", str(tmp_path / "p.toki.yaml"), "-o", str(tmp_path / "o.wav")]) == 0
    assert cli.main(["sing", str(tmp_path / "p.toki.yaml"), "-o", str(tmp_path / "s.wav"), "--quiet"]) == 0
    assert cli.main(["sing", str(tmp_path / "p.toki.yaml"), "-o", str(tmp_path / "t.wav"), "--feel", "bright"]) == 0
    asked = [x for x in seen if x[0] != "plain"]  # toki sing plans what it performed with feel="plain"
    assert asked == [("sweet", 0.4), ("sweet", 0.4), ("bright", None)]


def test_a_projects_feel_file_is_beside_the_project(tmp_path, voice_dir, monkeypatch):
    from hinase_toki import cli, perform
    from hinase_toki import voice as voice_mod

    seen = []
    real = voice_mod.Voice.perform

    def performed(self, score, feel=None, **kw):
        asked = perform.Feel.parse(feel)
        seen.append((asked.manner, asked.strength))
        return real(self, score, feel, **kw)

    monkeypatch.setattr(voice_mod.Voice, "perform", performed)
    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice_mod.Voice(voice_dir, _session=StandIn))
    (tmp_path / "song").mkdir()
    (tmp_path / "song" / "mine.feel.yaml").write_text("feel: husky\nstrength: 0.6\n", encoding="utf-8")
    s = toki.Score([toki.Note("か", "A4", 1)], tempo=120)
    s.meta = {"feel": "mine.feel.yaml"}
    s.save(tmp_path / "song" / "p.toki.yaml")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["render", "song/p.toki.yaml", "-o", "o.wav"]) == 0
    assert cli.main(["sing", "song/p.toki.yaml", "-o", "s.wav", "--quiet"]) == 0
    assert [x for x in seen if x[0] != "plain"] == [("husky", 0.6), ("husky", 0.6)]


def test_txt_and_toki_yaml_bytes_are_as_they_were(tmp_path):
    """Written by 17.1 for this score: the UST writer and the .toki.yaml keys it gained change neither."""
    s = toki.Score(
        [
            toki.Note("か", "A4", 1, vib=0.3, dyn=-2.5),
            toki.Note.rest(0.5),
            toki.Note.breath(0.25),
            toki.Note("ら", "C5", 2, phonemes=["r", "a"], ph_len=[0.04, None], rough=0.2, rough_type=1),
        ],
        tempo=[(0, 120), (1.5, 90)],
    )
    s.curves["pitch"] = toki.Curve([(0.2, 0), (0.6, 50)], unit="cents")
    s.phrase_seeds = {0: 7}
    s.meta = {"voice": "toki-1.4", "seed": 3, "options": {"vowel_br": -6}}
    s.save(tmp_path / "p.txt")
    s.save(tmp_path / "p.toki.yaml")
    assert (tmp_path / "p.txt").read_bytes().decode("utf-8") == (  # the bytes: read_text would hide a CRLF
        "tempo: 120\ntempo: 90 at 1.5\nか A4 1 vib=0.3 dyn=-2.5\n- 0 0.5\nAP 0 0.25\n"
        "ら C5 2 rough=0.2 rough_type=breathy ph=r,a ph_len=0.04,\n"
    )
    assert (tmp_path / "p.toki.yaml").read_bytes().decode("utf-8") == (
        "tempo:\n- - 0.0\n  - 120.0\n- - 1.5\n  - 90.0\nvoice: toki-1.4\nseed: 3\noptions:\n  vowel_br: -6\n"
        "notes:\n- - か\n  - A4\n  - 1.0\n  - vib: 0.3\n    dyn: -2.5\n- - '-'\n  - 0\n  - 0.5\n- - AP\n  - 0\n"
        "  - 0.25\n- - ら\n  - C5\n  - 2.0\n  - rough: 0.2\n    rough_type: 1.0\n    phonemes:\n    - r\n    - a\n"
        "    ph_len:\n    - 0.04\n    - null\ncurves:\n  pitch:\n    points:\n    - - 0.2\n      - 0.0\n"
        "    - - 0.6\n      - 50.0\n    unit: cents\n    mode: add\n    interp: linear\nphrase_seeds:\n  0: 7\n"
    )
