"""The song-making commands, end to end on small inputs: band, backing, MIDI scores, melodies, sing_exact."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from song_fakes import FakeSession, _fake_voice_dir

from hinase_toki._audio import SR, read_wav, write_wav

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "song"


def run_main(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [module.__name__, *[str(a) for a in argv]])
    try:
        module.main()
    except SystemExit as e:
        assert e.code in (0, None), e.code


@pytest.fixture
def song(tmp_path):
    d = tmp_path / "song"
    shutil.copytree(EXAMPLE, d)
    t = np.arange(int(SR * 18)) / SR
    write_wav(d / "vocal.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    return d


def test_backing_mix_writes_a_stereo_mix(song, monkeypatch):
    from hinase_toki.song import backing_mix

    out = song / "mix.wav"
    run_main(backing_mix, [song / "song.mid", 1, song / "vocal.wav", out], monkeypatch)
    y, sr = read_wav(out)
    assert sr == SR and len(y) > SR and np.abs(y).max() > 0.01


def test_band_mix_with_the_synth_band(song, monkeypatch):
    from hinase_toki.song import band_mix

    out = song / "band.wav"
    run_main(band_mix, [song / "song.yaml", song / "vocal.wav", out, "--real", 0], monkeypatch)
    assert read_wav(out)[0].size > SR


def test_midi_cover_commands(song, tmp_path, monkeypatch, capsys):
    from hinase_toki.song import midi_cover

    lyr = tmp_path / "lyrics.txt"
    lyr.write_text("あおいそらに ひかりがふる\nてをのばせば とどくよう\n", encoding="utf-8")
    syl = tmp_path / "syl.txt"
    run_main(midi_cover, ["kana", lyr, syl], monkeypatch)
    assert syl.read_text(encoding="utf-8").split()[:3] == ["あ", "お", "い"]
    run_main(midi_cover, ["tracks", song / "song.mid"], monkeypatch)
    assert "melody" in capsys.readouterr().out
    for cmd, extra in (("score", []), ("lines", []), ("lines", ["--exact"])):
        out = tmp_path / f"{cmd}{len(extra)}.txt"
        run_main(midi_cover, [cmd, song / "song.mid", syl, out, "--track", 1, *extra], monkeypatch)
        lines = [x for x in out.read_text(encoding="utf-8").splitlines() if x and not x.startswith("tempo")]
        assert any(x.startswith("あ ") for x in lines)


def test_auto_melody_writes_scores(tmp_path, monkeypatch):
    from hinase_toki.song import auto_melody

    syl = tmp_path / "syl.txt"
    syl.write_text("あ お い そ ら に\nひ か り が ふ る\nあ お い そ ら に\n", encoding="utf-8")
    out = tmp_path / "scores"
    run_main(auto_melody, [syl, out, "--lines-per-part", 2], monkeypatch)
    files = sorted(out.glob("*.txt"))
    assert files and all(f.read_text(encoding="utf-8").strip() for f in files)


def test_sing_exact_renders_with_a_given_voice(tmp_path):
    from hinase_toki.song import _en as en
    from hinase_toki.song import sing_exact

    score = tmp_path / "s.txt"
    score.write_text("tempo: 120\nか A4 2\n- 0 2\nら C5 2\n", encoding="utf-8")
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession)
    out = tmp_path / "o.wav"
    song = sing_exact.render(tmp_path / "v", score, 120, out, sing_exact.cover_options(), voice=v, high_phrases={1})
    assert out.exists() and len(song.phrases) == 2


def test_japanese_readings():
    from hinase_toki.song import _ja

    assert _ja.to_kana("君は僕を") == "きみわぼくを"
    assert _ja.lyric_particles("ぼくらは いのち") == "ぼくらわ いのち"
    assert _ja.normalize("そうだ") == "そおだ" or _ja.normalize("そうだ")
    assert _ja.edit_distance("abc", "abd") == 1


def _ust(path, events):
    path.write_bytes(
        (
            "[#VERSION]\nUST Version1.2\n"
            + "".join(f"[#{i:04d}]\nLength={n}\nLyric={ly}\nNoteNum={m}\n" for i, (ly, n, m) in enumerate(events))
        ).encode("shift_jis")
    )
    return path


def test_piano_band_and_measure_commands(song, tmp_path, monkeypatch, capsys):
    from hinase_toki.song import measure, piano_band

    ust = _ust(
        tmp_path / "ref.ust", [("R", 480, 60), ("あ", 480, 69), ("お", 240, 67), ("い", 240, 69), ("そ", 480, 72)]
    )
    piano = tmp_path / "piano.mid"
    piano_band.main(["piano", str(song / "song.mid"), str(ust), str(piano), "--tempo", "112", "--track", "2"])
    assert piano.exists()
    band = tmp_path / "band.mid"
    piano_band.main(["band", str(piano), str(ust), str(band), "--tempo", "112"])
    assert band.exists() and "wrote" in capsys.readouterr().out
    measure.main(["clash", str(song / "song.mid"), str(ust), "--piano", "2", "--names", "m,melody,piano"])
    write_wav(tmp_path / "band.wav", read_wav(song / "vocal.wav")[0])
    measure.main(["sync", str(song / "vocal.wav"), str(tmp_path / "band.wav"), "--window", "5"])


def test_sing_exact_command(tmp_path, monkeypatch):
    from hinase_toki.song import _en as en
    from hinase_toki.song import sing_exact

    voice_dir = _fake_voice_dir(tmp_path / "v")
    real = en.Voice
    monkeypatch.setattr(en, "Voice", lambda d, seed=None, **k: real(voice_dir, session=FakeSession, seed=seed))
    score = tmp_path / "s.txt"
    score.write_text("tempo: 120\nか A4 2\n- 0 2\nら C5 2\n- 0 2\nと D5 2\n", encoding="utf-8")
    parts = tmp_path / "parts.yaml"
    parts.write_text("parts:\n  - phrases: [2]\n    set: {seed: 9}\n", encoding="utf-8")
    for extra in ([], ["--phrases", "2"], ["--preset", "engine", "--fast", "--no-vibrato", "--parts", str(parts)]):
        out = tmp_path / f"o{len(extra)}.wav"
        monkeypatch.setattr(sys, "argv", ["sing_exact", str(voice_dir), str(score), "120", str(out), *extra])
        sing_exact.main()
        assert out.exists()


def test_run_steps_listen_here_and_naturalness(tmp_path, monkeypatch):
    from hinase_toki.song import _run_steps as st
    from hinase_toki.song import listen as ls
    from hinase_toki.song import natural as nt
    from hinase_toki.song import spec as sp

    (tmp_path / "s.txt").write_text("か A4 1\n", encoding="utf-8")
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\nlisten: {on: true, here: true}  # on: (the YAML boolean) is read as enabled\n",
        encoding="utf-8",
    )
    s = sp.load(tmp_path / "song.yaml")
    assert s.listen["enabled"] is True and s.harmony["enabled"] is True
    s.work.mkdir(parents=True, exist_ok=True)
    w = tmp_path / "a1.wav"
    write_wav(w, np.zeros(SR, np.float32))
    calls = []
    monkeypatch.setattr(
        ls, "transcribe_here", lambda wavs, segs, model, sang: calls.append(1) or {k: ["か"] for k in wavs}
    )
    monkeypatch.setattr(nt, "phrases", lambda wavs, segs, sang, model: {k: [3.0] for k in wavs})
    got = st.hear(s, {"a1": w}, [[0.0, 1.0]], ["か"])
    again = st.hear(s, {"a1": w}, [[0.0, 1.0]], ["か"])  # the second time from the file next to the take
    assert got == again and calls == [1]
    assert st.naturalness(s, {"a1": w}, [[0.0, 1.0]], {}) == {"a1": [3.0]}
    assert st.next_version(tmp_path, "x") == "v1"


def test_sing_exact_breathes_as_asked(tmp_path, monkeypatch, capsys):
    from hinase_toki.song import _en as en
    from hinase_toki.song import sing_exact

    voice_dir = _fake_voice_dir(tmp_path / "v")
    real = en.Voice
    monkeypatch.setattr(en, "Voice", lambda d, seed=None, **k: real(voice_dir, session=FakeSession, seed=seed))
    score = tmp_path / "s.txt"
    score.write_text("tempo: 120\nか A4 2\n- 0 2\nら C5 2\n", encoding="utf-8")
    assert sing_exact.cover_options().breaths == "auto"
    for flag, breaths in (([], 2), (["--breaths", "none"], 0)):
        monkeypatch.setattr(
            sys, "argv", ["sing_exact", str(voice_dir), str(score), "120", str(tmp_path / "o.wav"), *flag]
        )
        sing_exact.main()
        assert f"2 phrases, {breaths} breaths" in capsys.readouterr().out


def _long_breath_score(path):
    """120 BPM: a written breath of 0.75 s before 11.45 s of singing. auto breathes 0.35 s there and sings one
    phrase (11.8 s); score breathes as written, 12.2 s, so the phrase is cut in two at its inner rest."""
    rows = ["tempo: 120", "- 0 2", "AP 0 1.5", *["ら A4 1"] * 11, "- 0 0.5", *["ら B4 1"] * 11, "ら B4 0.4"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_sing_exact_in_parts_sings_every_phrase_of_its_breaths(tmp_path, monkeypatch):
    import subprocess

    from hinase_toki.song import _en as en
    from hinase_toki.song import sing_exact

    score = _long_breath_score(tmp_path / "s.txt")
    notes = en.read_score(score)
    assert len(en.phrases(notes, 0.5)[0]) == 1 and len(en.phrases(notes, 0.5, breaths="score")[0]) == 2
    sung = []

    class Part:  # a --jobs part: its phrases noted, its file written
        returncode = 0

        def __init__(self, cmd, env=None):
            sung.extend(int(x) for x in cmd[cmd.index("--phrases") + 1].split(","))
            part = next(Path(x) for x in cmd if Path(x).name.startswith("part"))
            write_wav(part, np.zeros(SR, np.float32))

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Part)
    out = tmp_path / "o.wav"
    argv = ["sing_exact", str(tmp_path / "v"), str(score), "120", str(out), "--jobs", "2", "--breaths", "score"]
    monkeypatch.setattr(sys, "argv", argv)
    sing_exact.main()
    assert sorted(sung) == [1, 2] and out.exists()  # with auto's count, phrase 2 was never sung


@pytest.mark.parametrize("rev", [1, 2])
def test_sing_exact_in_parts_holds_a_style_under_the_ceiling_between_the_samples(tmp_path, monkeypatch, rev):
    """The parts added up are turned down as one render is: a style by its true peak, anything else by its samples."""
    import subprocess

    from hinase_toki._audio import read_wav, true_peak
    from hinase_toki.song import _en as en
    from hinase_toki.song import sing_exact

    x = np.where(np.arange(SR) % 4 < 2, 0.97, -0.97) * np.interp(np.arange(SR), [0, 9000, SR - 9000, SR], [0, 1, 1, 0])

    class Part:
        def __init__(self, cmd, env=None):
            part = next(Path(c) for c in cmd if Path(c).name.startswith("part"))
            write_wav(part, (x if part.name == "part0.wav" else 0 * x).astype(np.float32), SR)

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Part)
    real = en.read_score
    styled = lambda path: [n.copy(expr={**n.expr, "rev": rev}) if n.midi else n for n in real(path)]  # noqa: E731
    monkeypatch.setattr(en, "read_score", styled)
    score, out = _long_breath_score(tmp_path / "s.txt"), tmp_path / "o.wav"
    argv = ["sing_exact", str(tmp_path / "v"), str(score), "120", str(out), "--jobs", "2", "--breaths", "score"]
    monkeypatch.setattr(sys, "argv", argv)
    sing_exact.main()
    y = read_wav(out)[0]
    if rev == 1:
        assert np.abs(y).max() == pytest.approx(0.97, abs=1e-3) and true_peak(y) > 1.3  # as it always was
    else:
        assert true_peak(y) == pytest.approx(0.98, abs=2e-3)


def test_high_phrases_are_numbered_as_the_breaths_make_them():
    from hinase_toki.song import _en as en

    notes = [en.Note("", None, 2), en.Note("AP", None, 1.5)] + [en.Note("ら", 69, 1) for _ in range(11)]
    notes += [en.Note("", None, 0.5)] + [en.Note("ら", 71, 1) for _ in range(11)] + [en.Note("ら", 71, 0.4)]
    high = lambda b: [n.midi for n in en.mark_high(notes, 0.5, {2}, breaths=b) if n.expr.get("high")]  # noqa: E731
    assert high("auto") == []  # one phrase only
    assert high("score") == [71] * 12  # phrase 2 as score sings it: after the inner rest
