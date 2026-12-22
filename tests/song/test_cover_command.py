"""toki cover: the song folder written from the file you have."""

import mido
import numpy as np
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


def _tune(n=64, seed=5):
    """A score of n one-beat notes at 120 (0.5 s each) and its tune as a recording."""
    import numpy as np

    from hinase_toki._audio import SR

    rng = np.random.default_rng(seed)
    pitches = [int(p) for p in rng.choice([60, 62, 64, 65, 67, 69, 71, 72], n)]
    score = toki.Score([toki.Note("ら", p, 1) for p in pitches], 120)
    t = np.arange(int(0.5 * SR)) / SR
    audio = np.concatenate([0.3 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t) for p in pitches])
    return score, audio.astype(np.float32)


def test_a_backing_shorter_than_the_score_cuts_the_score_to_what_it_covers(tmp_path, capsys):
    from hinase_toki._audio import SR, write_wav

    score, audio = _tune()
    score.save(tmp_path / "lead.txt")
    harm = toki.Score([toki.Note("ら", 60, 4)] * 16, 120)
    harm.save(tmp_path / "harm.txt")
    # the short version: from three beats into the score (1.5 s) to 16.5 s
    write_wav(tmp_path / "short.wav", audio[int(1.5 * SR) : int(16.5 * SR)])
    path = cv.prepare(
        tmp_path / "lead.txt", tmp_path / "given", backing=tmp_path / "short.wav", offset=-1.5,
        voices=[(tmp_path / "harm.txt", 0.0, -8.0)],
    )  # fmt: skip
    said = capsys.readouterr().out
    written = toki.Score.load(tmp_path / "given" / "score.txt")
    assert len(written) == 33 and written.seconds == 16.5  # the notes that end by 16.5 s (+ a quarter second)
    assert "33 of 64 notes written" in said and "offset -1.5 s, given" in said
    assert toki.Score.load(tmp_path / "given" / "voice1.txt").seconds == 16.0  # the other parts with it
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["band"]["offset"] == -1.5
    found = cv.prepare(tmp_path / "lead.txt", tmp_path / "found", backing=tmp_path / "short.wav")
    said = capsys.readouterr().out
    off = yaml.safe_load(found.read_text(encoding="utf-8"))["band"]["offset"]
    assert off == pytest.approx(-1.5, abs=0.03) and "found, confidence" in said  # lined up with the sung notes
    assert len(toki.Score.load(tmp_path / "found" / "score.txt")) == 33
    # a recording as long as the score: nothing cut, nothing said, the offset left to the run
    write_wav(tmp_path / "full.wav", audio)
    whole = cv.prepare(tmp_path / "lead.txt", tmp_path / "whole", backing=tmp_path / "full.wav")
    assert len(toki.Score.load(tmp_path / "whole" / "score.txt")) == 64 and capsys.readouterr().out == ""
    assert "offset" not in yaml.safe_load(whole.read_text(encoding="utf-8"))["band"]
    # shorter, and nothing to line it up by: said, not cut
    write_wav(tmp_path / "hum.wav", (0.1 * np.sin(np.arange(10 * SR) * 0.02)).astype(np.float32))
    cv.prepare(tmp_path / "lead.txt", tmp_path / "hum", backing=tmp_path / "hum.wav")
    assert "give --offset" in capsys.readouterr().out and len(toki.Score.load(tmp_path / "hum" / "score.txt")) == 64


def test_cut_to_drops_what_starts_after_and_leaves_no_rest_at_the_end():
    N = toki.Note
    s = toki.Score([N("あ", 60, 2), N.rest(1), N.breath(1), N("い", 62, 2), N("う", 64, 2)], 120)
    cut, gone = cv.cut_to(s, 2.0)
    assert [n.lyric for n in cut] == ["あ"] and gone == 2
    assert cv.cut_to(s, 3.1)[1] == 1 and len(cv.cut_to(s, 3.1)[0]) == 4  # い ends at 3.0 s
    assert cv.cut_to(s, 2.8)[1] == 1  # a quarter second past the end is still covered
    assert cv.cut_to(s, 99.0) == (s, 0)


def test_feel_mix_and_no_harmony_are_written_into_the_song_folder(tmp_path):
    def line(midi, per_beat):
        return [toki.Note("ら", midi + (i % 3), 1 / per_beat) for i in range(6 * per_beat)] + [toki.Note.rest(2)]

    toki.Score(line(60, 1) * 3 + line(69, 2) * 3, 120).save(tmp_path / "lead.txt")
    path = cv.prepare(tmp_path / "lead.txt", tmp_path / "out", feel="sweet", mix="dry", harmony=False, loudness=-14)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["mix"] == {"preset": "dry", "loudness": -14.0} and raw["harmony"] == {"enabled": False}
    s = sp.load(path)
    assert s.mix["reverb"] == 0.0 and s.mix["loudness"] == -14.0
    # since 17.0 the manner is a setting of the song (performed when it is run), not baked into its score
    assert raw["feel"] == "sweet" and s.feel == "sweet"
    written = toki.Score.load(tmp_path / "out" / "score.txt")
    assert list(written) == list(toki.Score.load(tmp_path / "lead.txt"))
    (tmp_path / "out" / "cover").mkdir()
    from hinase_toki.song import _run_prepare as rp

    sung = toki.Score.load(rp._perform(s, s.score))  # what the takes sing: the first line under the last
    assert sung[0].expr["dyn"] < sung[30].expr.get("dyn", 0.0) and (tmp_path / "out" / "cover" / "feel.yaml").exists()
    plain = cv.prepare(tmp_path / "lead.txt", tmp_path / "plain", feel="plain")
    assert rp._perform(sp.load(plain), sp.load(plain).score) == sp.load(plain).score  # the voice alone: as written
    with pytest.raises(toki.ScoreError, match="one of plain, close"):
        cv.prepare(tmp_path / "lead.txt", tmp_path / "worse", feel="loudly")
    with pytest.raises(ValueError, match="sweet, dry, bright, loud"):
        cv.prepare(tmp_path / "lead.txt", tmp_path / "bad", mix="wet")
    assert not (tmp_path / "bad").exists()


def test_a_song_is_performed_in_a_style(tmp_path):
    from hinase_toki.song import _run_prepare as rp

    toki.Score([toki.Note("ら", 60 + i % 5, 1) for i in range(16)], 120).save(tmp_path / "lead.txt")
    s = sp.load(cv.prepare(tmp_path / "lead.txt", tmp_path / "out", feel="shout@2"))
    s.work.mkdir(exist_ok=True)
    sung = toki.Score.load(rp._perform(s, s.score))
    assert all(n.expr["rev"] == 2 and n.expr["pres"] > 0 for n in sung if n.midi is not None)
    assert s.voice["attack"] == 0.05  # left alone in the song: the style's
    assert "rev: 2" in (s.work / "feel.yaml").read_text(encoding="utf-8")
    s.voice["attack"] = 0.2
    rp._perform(s, s.score)
    assert s.voice["attack"] == 0.2


def test_a_style_makes_room_for_the_recordings_scoops(tmp_path, caplog):
    from hinase_toki.song import _run_prepare as rp

    toki.Score([toki.Note("ら", 60 + 12 * (i % 2), 1) for i in range(16)], 120).save(tmp_path / "lead.txt")
    s = sp.load(cv.prepare(tmp_path / "lead.txt", tmp_path / "out", feel="lead@2"))
    s.work.mkdir(exist_ok=True)
    entry = {"scoop", "scoop_ms", "ovs"}
    assert any("ovs" in n.expr for n in toki.Score.load(rp._perform(s, s.score)))
    s.style["follow"], s.reference = True, tmp_path / "vocal.wav"
    assert not any(entry & set(n.expr) for n in toki.Score.load(rp._perform(s, s.score)))
    assert not caplog.records


def test_a_kept_take_of_a_style_is_covered_with_its_options(tmp_path):
    from hinase_toki.song import _run_prepare as rp

    rows = [toki.Note("ら", 60 + i % 5, 1) for i in range(16)]
    toki.Score(rows, 120).save(tmp_path / "lead.txt")
    s = sp.load(cv.prepare(tmp_path / "lead.txt", tmp_path / "out", feel="plain"))
    kept = tmp_path / "kept.toki.yaml"
    toki.perform.perform(toki.Score(rows, 120), "shout@2").score.save(kept)
    assert rp._perform(s, kept) == kept and s.voice["attack"] == 0.05


def test_a_recording_that_starts_after_the_score_is_placed_by_a_negative_offset(tmp_path):
    from types import SimpleNamespace

    from hinase_toki._audio import SR, write_wav
    from hinase_toki.song import band as bd

    write_wav(tmp_path / "inst.wav", np.full(2 * SR, 0.5, np.float32))

    def placed(offset):
        s = SimpleNamespace(band={**sp.BAND, "source": "audio", "audio": tmp_path / "inst.wav", "offset": offset})
        return bd.band(s, tmp_path, at_least=4 * SR)

    L, R, info = placed(-1.5)  # the recording's start is 1.5 s into the score
    assert info["offset"] == -1.5 and len(L) == 4 * SR
    assert np.abs(L[: int(1.45 * SR)]).max() < 1e-3 and abs(L[int(1.6 * SR)]) > 0.3 and abs(L[int(3.6 * SR)]) < 1e-3
    L, _, _ = placed(0.5)  # the score starts half a second into the recording
    assert abs(L[0]) > 0.3 and abs(L[int(1.4 * SR)]) > 0.3 and abs(L[int(1.6 * SR)]) < 1e-3


def test_toki_song_performs_for_its_voice_with_tension_where_it_takes_it(tmp_path):
    """toki song and toki cover perform as toki sing does: ten (and gen) written for a voice that takes them."""
    from fakes import TOKI_JSON, make_voice_dir

    from hinase_toki.song import _run_prepare as rp

    def line(midi):
        return [toki.Note("ら", midi + (i % 3), 1) for i in range(6)] + [toki.Note.rest(2)]

    toki.Score(line(60) * 3 + line(69) * 3, 120).save(tmp_path / "lead.txt")
    tense = make_voice_dir(
        tmp_path / "tense", {**TOKI_JSON, "tension": {"folder": "tension", "bias": 1.0, "under": 1.5, "over": 1.0}}
    )
    (tense / "acoustic" / "dsconfig.yaml").write_text("use_tension_embed: true\n", encoding="utf-8")
    sung = {}
    for name, voice in (("tense", tense), ("other", make_voice_dir(tmp_path / "other"))):
        path = cv.prepare(tmp_path / "lead.txt", tmp_path / name, feel="lead")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        path.write_text(yaml.safe_dump({**raw, "voice": {"timbre": str(voice)}}), encoding="utf-8")
        s = sp.load(path)
        (s.work).mkdir(parents=True, exist_ok=True)
        sung[name] = toki.Score.load(rp._perform(s, s.score))
    ten = [n.expr.get("ten", 0.0) for n in sung["tense"] if n.midi is not None]
    assert min(ten) < 0 < max(ten) and min(ten) >= -1.5 and max(ten) <= 1.0  # the voice's own toki.json mapping
    assert not any("ten" in n.expr for n in sung["other"])  # a voice without tension: none written


def test_toki_song_on_a_voice_with_only_folder_and_bias_never_raises_tension(tmp_path):
    """Configured as the published toki-1.6 (no "over"): no note is made more tense, the softer ones less."""
    from fakes import TOKI_JSON, make_voice_dir

    from hinase_toki.song import _run_prepare as rp

    def line(midi):
        return [toki.Note("ら", midi + (i % 3), 1) for i in range(6)] + [toki.Note.rest(2)]

    toki.Score(line(60) * 3 + line(69) * 3, 120).save(tmp_path / "lead.txt")
    voice = make_voice_dir(tmp_path / "toki16", {**TOKI_JSON, "tension": {"folder": "tension", "bias": 1.9}})
    (voice / "acoustic" / "dsconfig.yaml").write_text("use_tension_embed: true\n", encoding="utf-8")
    path = cv.prepare(tmp_path / "lead.txt", tmp_path / "song", feel="lead")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump({**raw, "voice": {"timbre": str(voice)}}), encoding="utf-8")
    s = sp.load(path)
    s.work.mkdir(parents=True, exist_ok=True)
    sung = [n for n in toki.Score.load(rp._perform(s, s.score)) if n.midi is not None]
    ten = [n.expr.get("ten", 0.0) for n in sung]
    assert all(t <= 0 for t in ten)  # nothing over the voice's own tension
    dyn = [n.expr.get("dyn", 0.0) for n in sung]
    middle = (min(dyn) + max(dyn)) / 2
    under = [t for t, d in zip(ten, dyn) if d < middle]
    assert under and min(under) < 0  # the notes asked softer get less tense
    # the takes sing from a .txt, which keeps no mark of who wrote a value: the song tells them the ten is the
    # engine's (kept inside the voice's range, as toki sing keeps it), unless a person wrote one too
    assert s.voice.get("engine_ten") is True
    rows = list(toki.Score.load(s.score))
    rows[1] = rows[1].replace(ten=1.5)
    toki.Score(rows, 120).save(s.score)
    s = sp.load(path)
    kept = [n for n in toki.Score.load(rp._perform(s, s.score)) if n.midi is not None]
    assert kept[1].expr["ten"] == 1.5 and "engine_ten" not in s.voice  # one of a person's: all sung as written
    other = make_voice_dir(tmp_path / "other")
    path.write_text(yaml.safe_dump({**raw, "voice": {"timbre": str(other)}}), encoding="utf-8")
    s = sp.load(path)
    rp._perform(s, s.score)
    assert "engine_ten" not in s.voice  # a voice without tension: nothing to tell, the takes' recipe as it was


def test_a_cover_keeps_breath_sounds_to_a_minimum_unless_asked(tmp_path):
    from hinase_toki.song import takes as tk

    lead = tmp_path / "lead.txt"
    lead.write_text("tempo: 120\nか A4 1\n- 0 2\nら B4 1\n", encoding="utf-8")
    raw = yaml.safe_load(cv.prepare(lead, tmp_path / "none").read_text(encoding="utf-8"))
    assert raw["voice"] == {"breaths": "none", "vowel_br": -6.0}  # no breaths, less air in the vowels
    assert raw["assemble"] == {"post": ["splice", "attacks", "booth"], "lead": 0.18}  # none added, quiet rests
    s = sp.load(tmp_path / "none" / "song.yaml")
    assert s.voice["breaths"] == "none" and s.voice["timbre"] == sp.VOICE["timbre"]
    assert s.assemble["clean_rests"] and s.assemble["lead"] == 0.18
    args = tk.command(s.voice, s.score, s.tempo, tmp_path / "o.wav", 1)
    assert args[args.index("--breaths") + 1] == "none" and args[args.index("--vowel-br") + 1] == "-6"
    quick = yaml.safe_load(cv.prepare(lead, tmp_path / "quick", quick=True).read_text(encoding="utf-8"))
    assert quick["assemble"] == {"post": False, "lead": 0.18} and quick["voice"]["breaths"] == "none"
    few = yaml.safe_load(cv.prepare(lead, tmp_path / "few", breaths="few").read_text(encoding="utf-8"))
    assert few["voice"] == {"breaths": "few"} and "assemble" not in few
    auto = yaml.safe_load(cv.prepare(lead, tmp_path / "auto", breaths="auto").read_text(encoding="utf-8"))
    assert "voice" not in auto and "assemble" not in auto  # as covers were made before
    assert "--breaths" not in tk.command(
        sp.load(tmp_path / "auto" / "song.yaml").voice, lead, 120, tmp_path / "o.wav", 1
    )
    with pytest.raises(ValueError, match="auto, few, none, score"):
        cv.prepare(lead, tmp_path / "bad", breaths="lots")
    assert not (tmp_path / "bad").exists()


def test_a_song_names_its_breaths_and_its_post_steps(tmp_path):
    from hinase_toki.song import post as po

    assert po.chosen(True) == po.STEPS and po.chosen(False) == ()
    assert po.chosen(["booth", "splice"]) == ("splice", "booth")  # in the order the pass takes them
    (tmp_path / "s.txt").write_text("tempo: 120\nあ A4 1\n", encoding="utf-8")
    head = "score: s.txt\ntempo: 120\nband: {source: none}\n"
    f = tmp_path / "song.yaml"
    f.write_text(head, encoding="utf-8")
    assert sp.load(f).voice["breaths"] == "auto" and sp.load(f).assemble["post"] is True
    f.write_text(head + "assemble: {post: [splice, booth]}\n", encoding="utf-8")
    assert po.chosen(sp.load(f).assemble["post"]) == ("splice", "booth")
    for bad, match in (
        ("voice: {breaths: lots}", "voice.breaths is one of auto, few, none, score"),
        ("voice: {breaths: [none]}", "voice.breaths is one of auto, few, none, score"),
        ("assemble: {post: [splice, echo]}", "assemble.post is true, false or a list of splice, attacks"),
        ("assemble: {post: [{splice: 1}]}", "assemble.post is true, false or a list of splice, attacks"),
    ):
        f.write_text(head + bad + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            sp.load(f)
