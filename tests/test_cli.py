"""The toki command."""

from fakes import StandIn
from hinase_toki import cli, hub
from hinase_toki.voice import Voice


def _patch(monkeypatch):
    real = Voice.__init__

    def init(self, folder, **kw):
        kw["_session"] = StandIn
        real(self, folder, **kw)

    monkeypatch.setattr(Voice, "__init__", init)


def test_sing_writes_a_wav(tmp_path, voice_dir, monkeypatch, capsys):
    _patch(monkeypatch)
    (tmp_path / "s.txt").write_text("tempo: 120\nか A4 2\n", encoding="utf-8")
    code = cli.main(
        ["--quiet", "sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir), "--json"]
    )
    assert code == 0 and (tmp_path / "v.wav").exists() and '"seed": 1' in capsys.readouterr().out


def test_sing_says_how_long_is_left_and_takes_the_devoice_top(tmp_path, voice_dir, monkeypatch, capsys):
    _patch(monkeypatch)
    (tmp_path / "s.txt").write_text(
        "tempo: 120\nな C5 0.5\nく C5 0.5\nて C5 1\n- 0 2\nか A4 2\n- 0 2\nか A4 1\n", encoding="utf-8"
    )
    args = ["sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir), "--feel", "auto"]
    StandIn.calls = []
    assert cli.main(args) == 0
    err = capsys.readouterr().err
    assert "phrase 1/3, about " in err and " left" in err and "phrase 3/3" in err.splitlines()[-1]
    voicing = lambda: [f["voicing"].min() for k, f in StandIn.calls if k == "acoustic"][0]  # noqa: E731
    high = voicing()  # く on C5 stays voiced
    StandIn.calls = []
    assert cli.main(["--quiet", *args, "--devoice-top", "128"]) == 0 and capsys.readouterr().err == ""
    assert voicing() < high - 20  # whispered at any pitch, as before 16.0


def test_sing_refine_corrects_the_take_and_keeps_the_mended_score(tmp_path, voice_dir, monkeypatch, capsys):
    import json

    class Sharp(StandIn):
        def run(self, _, f):
            return [f["pitch"] + 0.6] if self.kind == "pitch" else super().run(_, f)

    real = Voice.__init__
    monkeypatch.setattr(Voice, "__init__", lambda self, folder, **kw: real(self, folder, **{**kw, "_session": Sharp}))
    (tmp_path / "s.txt").write_text("tempo: 120\nか A4 0.6\nら B4 0.6\nと C5 0.6\n", encoding="utf-8")
    code = cli.main(
        ["sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir), "--json"]
        + ["--feel", "auto", "--refine", "--keep-score", str(tmp_path / "kept.txt")]
    )
    out = capsys.readouterr()
    got = json.loads(out.out)
    assert code == 0 and got["phrases"] == 1 and got["refine"]["after"]["within_third"] == 1.0
    assert "refine: 3 notes changed in the score" in out.err and "faults" in out.err
    assert "cents=-4" in (tmp_path / "kept.txt").read_text(encoding="utf-8")


def test_a_bad_score_exits_3(tmp_path, voice_dir, monkeypatch):
    _patch(monkeypatch)
    (tmp_path / "s.txt").write_text("tempo: 120\nゔぁ A4 2\n", encoding="utf-8")
    assert (
        cli.main(["--quiet", "sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir)])
        == 3
    )


def test_an_unknown_voice_exits_4(tmp_path):
    (tmp_path / "s.txt").write_text("tempo: 120\nか A4 2\n", encoding="utf-8")
    assert cli.main(["--quiet", "sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", "nope"]) == 4


def test_voices_lists_the_default(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("TOKI_HOME", str(tmp_path))
    assert cli.main(["voices"]) == 0 and f"latest: {hub.LATEST}" in capsys.readouterr().out


def test_song_explain_lists_the_settings(capsys):
    assert cli.main(["song", "explain"]) == 0
    out = capsys.readouterr().out
    assert "voice:" in out and "harmony:" in out and "listen:" in out


def test_song_tools_have_help(capsys):
    for args in (["song", "--help"], ["score", "ust", "--help"], ["master", "--help"], ["song", "compare", "--help"]):
        assert cli.main(args) == 0, args


def test_bake_offers_a_feel_and_single_elements(capsys):
    import pytest

    with pytest.raises(SystemExit) as e:
        cli.main(["bake", "--help"])
    said = capsys.readouterr().out
    assert e.value.code == 0 and "--feel NAME[:STRENGTH]" in said and "--set ELEMENT=VALUE" in said
    assert "dropped" in said  # the report says what OpenUtau cannot carry
