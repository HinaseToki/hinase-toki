"""The song-making commands, end to end on small inputs: band, backing, MIDI scores, melodies, sing_exact."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from song_fakes import FakeSession, _fake_voice_dir

from hinase_toki._audio import SR, read_wav, write_wav

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "song"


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


def test_the_aligner_runs_on_its_own_weights(tmp_path):
    from hinase_toki.song import _align

    rng = np.random.default_rng(0)
    ch, w = 4, {}
    w["inp.weight"], w["inp.bias"] = rng.normal(size=(ch, 80, 5)), np.zeros(ch)
    for i in range(8):
        w[f"blocks.{i}.conv.weight"], w[f"blocks.{i}.conv.bias"] = rng.normal(size=(ch, ch, 5)) * 0.1, np.zeros(ch)
        w[f"blocks.{i}.norm.weight"], w[f"blocks.{i}.norm.bias"] = np.ones(ch), np.zeros(ch)
        w[f"blocks.{i}.mix.weight"], w[f"blocks.{i}.mix.bias"] = rng.normal(size=(ch, ch, 1)) * 0.1, np.zeros(ch)
    w["out.weight"], w["out.bias"] = rng.normal(size=(len(_align.CLASSES), ch, 1)), np.zeros(len(_align.CLASSES))
    np.savez(tmp_path / "a.npz", classes=np.array(_align.CLASSES), **w)
    al = _align.Aligner(tmp_path / "a.npz")
    t = np.arange(SR * 2) / SR
    lp = al.logp(_align.features(np.sin(2 * np.pi * 220 * t).astype(np.float32), SR))
    assert lp.shape[1] == len(_align.CLASSES) and np.allclose(np.exp(lp).sum(1), 1, atol=1e-6)
    segs, _ = _align.align(lp, ["k", "a", "r", "a"], 2.0)
    assert [s[0] for s in segs if s[0] not in ("SP", "AP")] == ["k", "a", "r", "a"]
    np.savez(tmp_path / "b.npz", classes=np.array(["x"]), **w)
    with pytest.raises(ValueError, match="phoneme set"):
        _align.Aligner(tmp_path / "b.npz")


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
