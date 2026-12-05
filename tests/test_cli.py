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
