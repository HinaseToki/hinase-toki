"""Where the voice breathes: one policy (SingOptions.breaths) for the engine's phrases, toki sing and toki bake."""

from pathlib import Path

import pytest
import yaml

import hinase_toki as toki
from fakes import StandIn
from hinase_toki import _score, cli
from hinase_toki.errors import ScoreError
from hinase_toki.voice import Voice

SONG = Path(__file__).parent / "data" / "song" / "score.txt"


def _breaths(notes, beat, **kw):
    segs, _ = _score.phrases(notes, beat, **kw)
    return [n for _, ns in segs for n in ns if n.lyric == "AP"]


def _ka_rest_ki():
    return [_score.Note("か", 69, 1), _score.Note("", None, 1), _score.Note("き", 71, 1)]


def test_a_rest_between_two_notes_breathes_by_the_policy():
    beat = 60 / 120
    assert len(_breaths(_ka_rest_ki(), beat)) == 2  # before the first phrase and in the rest: as always
    assert len(_breaths(_ka_rest_ki(), beat, breaths="auto")) == 2
    assert len(_breaths(_ka_rest_ki(), beat, breaths="few")) == 1  # the rest is 0.5 s: too short for few
    assert len(_breaths(_ka_rest_ki(), beat, breaths="none")) == 0
    assert len(_breaths(_ka_rest_ki(), beat, breaths="score")) == 0  # the score writes none


def test_the_test_song_breathes_four_times_by_default_and_never_with_none():
    notes, beat = _score.read_score(SONG), 60 / _score.score_tempo(SONG)
    assert len(_breaths(notes, beat)) == 4
    assert len(_breaths(notes, beat, breaths="none")) == 0
    auto, _ = _score.phrases(notes, beat)
    none, _ = _score.phrases(notes, beat, breaths="none")
    assert len(none) == len(auto)  # the same phrases, each starting on its first note instead of its breath
    for (a, ns), (b, ms) in zip(auto, none):
        assert b == pytest.approx(a + ns[0].beats) and [n.lyric for n in ms] == [n.lyric for n in ns[1:]]


def test_none_and_few_drop_the_breaths_inside_a_phrase_by_their_length():
    beat = 0.5
    notes = [_score.Note("か", 69, 1), _score.Note("", None, 0.75), _score.Note("ら", 71, 1)]  # a rest of 0.375 s
    notes += [_score.Note("", None, 1.5), _score.Note("と", 72, 1)]  # a phrase's own rest of 0.75 s (split 2)
    assert len(_breaths(notes, beat, split=2.0)) == 3
    few = _breaths(notes, beat, split=2.0, breaths="few")
    assert len(few) == 2 and few[1].beats == pytest.approx(0.35 / beat)  # before the song, and in the long rest
    assert _breaths(notes, beat, split=2.0, breaths="none") == []


def test_score_sings_the_score_s_own_breaths_where_and_as_long_as_written():
    beat = 0.5
    notes = [_score.Note("AP", None, 0.5), _score.Note("か", 69, 1), _score.Note("", None, 0.5)]
    notes += [_score.Note("AP", None, 0.25), _score.Note("ら", 71, 1), _score.Note("", None, 2)]
    notes += [_score.Note("と", 72, 1), _score.Note("", None, 2)]
    notes += [_score.Note("AP", None, 0.5), _score.Note("あ", 69, 1)]
    segs, _ = _score.phrases(notes, beat, breaths="score")
    assert [round(s, 6) for s, _ in segs] == [0.0, 5.25, 8.25]  # a phrase that breathes starts on its breath
    assert [[(n.lyric, n.beats) for n in ns] for _, ns in segs] == [
        [("AP", 0.5), ("か", 1), ("", 0.5), ("AP", 0.25), ("ら", 1)],
        [("と", 1)],  # no breath written: none taken
        [("AP", 0.5), ("あ", 1)],
    ]
    auto = _breaths(notes, beat)  # auto: the written breaths are rests, the engine takes its own
    # the rest of 0.5 and the written breath of 0.25 after it are one rest of 0.375 s: the engine breathes in it
    # (60 % of it, 0.45 beats); judged piece by piece, as before, that pause had no breath at all
    assert [n.beats for n in auto] == pytest.approx([0.7, 0.45, 0.7, 0.7])


def test_an_unknown_policy_is_named():
    with pytest.raises(ScoreError, match="auto, few, none, score"):
        _score.phrases(_ka_rest_ki(), 0.5, breaths="some")


def _score_with_rests():
    notes = [toki.Note("か", "A4", 1), toki.Note("ぜ", "C5", 1), toki.Note.rest(0.75), toki.Note("ら", "B4", 2)]
    notes += [toki.Note.rest(2), toki.Note("と", "G4", 1), toki.Note.breath(0.5), toki.Note("あ", "A4", 1)]
    return toki.Score(notes, tempo=120)


def test_a_voice_plans_its_breaths_by_the_options_and_the_default_is_auto(voice):
    score = _score_with_rests()
    ap = lambda plan: sum(n.lyric == "AP" for p in plan for n in p._plan.notes)  # noqa: E731
    default = voice.plan(score)
    auto = voice.plan(score, options=toki.SingOptions(breaths="auto"))
    assert ap(default) == ap(auto) == 4  # before each phrase, and in each rest inside one (the written AP is one)
    assert [list(p.phonemes) for p in default] == [list(p.phonemes) for p in auto]
    assert ap(voice.plan(score, options=toki.SingOptions(breaths="none"))) == 0
    assert ap(voice.plan(score, options=toki.SingOptions(breaths="score"))) == 1  # the one the score writes
    with pytest.raises(ScoreError, match="breaths"):
        voice.plan(score, options=toki.SingOptions(breaths="lots"))


def _stand_in(monkeypatch):
    real = Voice.__init__

    def init(self, folder, **kw):
        kw["_session"] = StandIn
        real(self, folder, **kw)

    monkeypatch.setattr(Voice, "__init__", init)


def test_bake_with_breaths_none_writes_no_breath_notes(tmp_path, voice_dir, monkeypatch, capsys):
    _stand_in(monkeypatch)
    src = tmp_path / "s.toki.yaml"
    _score_with_rests().save(src)
    ap = {}
    for flag in ([], ["--breaths", "auto"], ["--breaths", "none"]):
        (tmp_path / "-".join(["b", *flag])).mkdir()
        out = tmp_path / "-".join(["b", *flag]) / "b.ustx"  # the project's name is its file's
        assert cli.main(["--quiet", "bake", str(src), "-o", str(out), "--voice", str(voice_dir), *flag]) == 0
        capsys.readouterr()
        notes = yaml.safe_load(out.read_text(encoding="utf-8"))["voice_parts"][0]["notes"]
        ap[" ".join(flag)] = sum(n["lyric"] == "AP" for n in notes)
        assert [n["lyric"] for n in notes if n["lyric"] != "AP"] == ["か", "ぜ", "ら", "と", "あ"]
    assert ap[""] == ap["--breaths auto"] == 3 and ap["--breaths none"] == 0
    assert (tmp_path / "b" / "b.ustx").read_bytes() == (tmp_path / "b---breaths-auto" / "b.ustx").read_bytes()


def test_sing_takes_the_policy_and_the_old_names(tmp_path, voice_dir, monkeypatch, capsys):
    _stand_in(monkeypatch)
    src = tmp_path / "s.txt"
    src.write_text("tempo: 120\nか A4 1\n- 0 2\nら B4 1\n", encoding="utf-8")
    base = ["--quiet", "sing", str(src), "--voice", str(voice_dir), "--feel", "plain", "--no-cache"]
    breaths = {}
    for flag in ("", "auto", "keep", "normal", "none"):
        StandIn.calls = []
        assert cli.main([*base, "-o", str(tmp_path / f"{flag}.wav"), *(["--breaths", flag] if flag else [])]) == 0
        tokens = [f["tokens"] for k, f in StandIn.calls if k == "linguistic"]
        breaths[flag] = sum(int((t == 0).sum()) for t in tokens)  # AP is phoneme 0 of the stand-in voice
    assert breaths[""] == breaths["auto"] == breaths["keep"] == breaths["normal"] == 2
    assert breaths["none"] == 0
    assert (tmp_path / ".wav").read_bytes() == (tmp_path / "auto.wav").read_bytes()
    with pytest.raises(SystemExit):
        cli.main([*base, "-o", str(tmp_path / "x.wav"), "--breaths", "lots"])
    assert "auto, few, none, score" in capsys.readouterr().err


def test_a_long_phrase_is_numbered_as_the_takes_sing_it():
    from hinase_toki.song import judge as jd

    beat = 0.5  # 11.8 s of singing: 12.15 s with auto's breath before it, so auto cuts it in two
    notes = [_score.Note("ら", 69, 1) for _ in range(11)] + [_score.Note("", None, 0.5)]
    notes += [_score.Note("ら", 71, 1) for _ in range(12)] + [_score.Note("ら", 72, 0.1)]
    spans = lambda **kw: [(round(a, 6), round(b, 6)) for a, b in jd.phrase_spans(notes, beat, **kw)]  # noqa: E731
    assert spans() == [(-0.35, 5.5), (5.6, 11.8)]  # the second part starts on the rest's breath
    assert spans(breaths="none") == [(0.0, 11.8)]
    for policy in _score.BREATHS:
        segs, _ = _score.phrases(notes, beat, breaths=policy)
        assert len(jd.phrase_spans(notes, beat, breaths=policy)) == len(segs)


def test_breaths_turned_off_are_none():
    assert toki.SingOptions(breaths=toki.OFF).resolve().breaths == "none"
    assert toki.SingOptions().resolve({"breaths": None}).breaths == "none"  # null in toki.json's defaults
    assert toki.SingOptions().resolve().breaths == "auto"
