"""ai/cover: a whole cover in one command. Each step on synthetic sound, and the whole run with stand-in takes."""

import json
import wave

import numpy as np
import pytest

from hinase_toki.song import arrange as ar
from hinase_toki.song import assemble as asm
from hinase_toki.song import band as bd
from hinase_toki.song import judge as jd
from hinase_toki.song import listen as ls
from hinase_toki.song import mix as mx
from hinase_toki.song import natural as nt
from hinase_toki.song import run as rn
from hinase_toki.song import spec as sp
from hinase_toki.song import takes as tk
from hinase_toki.song import _en as en

SR = 44100


def tone(notes, total, off=None, quiet=(), breath=None, seed=0):
    """A sung line: one harmonic tone per note (offset by `off[i]` semitones), silent rests, optional breath
    noise in the rests and notes made 20 dB quiet."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(total * SR))
    for i, n in enumerate(notes):
        a, b = int(n.start * SR), int((n.start + n.dur) * SR)
        hz = 440 * 2 ** ((n.midi + (off[i] if off is not None else 0) - 69) / 12)
        t = np.arange(b - a) / SR
        x = sum(0.3 / h * np.sin(2 * np.pi * hz * h * t) for h in range(1, 6))
        x *= np.clip(t / 0.01, 0, 1) * np.clip((t[-1] - t) / 0.01, 0, 1)
        y[a:b] += x * (0.1 if i in quiet else 1)
    if breath is not None:
        for p, q in zip(notes, notes[1:]):
            if q.start - p.start - p.dur > 0.4:
                a, b = int((q.start - 0.45) * SR), int((q.start - 0.12) * SR)
                y[a:b] += breath * rng.standard_normal(b - a)
    return y


def line(n=8, dur=0.5, gap=0.0, rest_every=4, rest=1.0, start=0.5, midi=69):
    out, t = [], start
    for i in range(n):
        out.append(jd.Sung("ら", midi + (i % 3), t, dur))
        t += dur + gap + (rest if (i + 1) % rest_every == 0 else 0)
    return out


# ---------------------------------------------------------------- spec
def test_spec_paths_are_relative_to_its_folder_and_defaults_fill_in(tmp_path):
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\nmidi: m.mid\nmelody_track: 3\nvoice: {timbre: jafast3}\n", encoding="utf-8"
    )
    s = sp.load(tmp_path / "song.yaml")
    assert s.score == tmp_path / "s.txt" and s.midi == tmp_path / "m.mid" and s.beat == 0.5
    assert s.voice["timbre"] == "jafast3" and s.voice["vowel_share"] == 0.46 and s.takes["seeds"] == [1, 2, 3]
    from hinase_toki.song import _paths as paths

    paths.MODELS["mine"] = tmp_path / "onnx_mine"  # a host names its exports
    assert sp.model_dir("mine").name == "onnx_mine" and sp.model_dir(str(tmp_path)) == tmp_path
    del paths.MODELS["mine"]


@pytest.mark.parametrize(
    "text, msg",
    [
        ("score: s.txt\n", "tempo"),
        ("score: s.txt\ntempo: 1\ncolour: red\n", "unknown settings"),
        ("score: s.txt\ntempo: 1\nvoice: {timber: jamerge2d}\n", "unknown voice"),
        ("score: s.txt\ntempo: 1\nmidi: m.mid\n", "melody_track"),
    ],
)
def test_spec_says_what_is_wrong(tmp_path, text, msg):
    (tmp_path / "song.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=msg):
        sp.load(tmp_path / "song.yaml")


# ---------------------------------------------------------------- arrange
def test_long_notes_get_vibrato_growing_with_length_and_marked_ones_keep_theirs():
    ns = [en.Note("ら", 69, 0.8), en.Note("ら", 69, 4), en.Note("ら", 69, 2, {"vib": 0.0}), en.Note("", None, 4)]
    assert ar.vibrato(ns, 0.5, 0.5, (0.16, 0.30), 1.0) == 1
    assert (
        "vib" not in ns[0].expr
        and ns[1].expr["vib"] == pytest.approx(min(0.30, 0.16 + 0.12 * 1.5))
        and ns[2].expr["vib"] == 0.0
    )


def test_habitual_slips_are_taken_back_with_cents_on_top_of_any_detune():
    ns = [en.Note("ら", 69, 1), en.Note("", None, 1), en.Note("ら", 69, 1, {"cents": 20}), en.Note("ら", 69, 1)]
    assert ar.correct(ns, np.array([0.5, -0.4, 0.1]), over=0.28, gain=0.75) == 2
    assert ns[0].expr["cents"] == -38 and ns[2].expr["cents"] == 50 and "cents" not in ns[3].expr
    with pytest.raises(ValueError, match="offsets"):
        ar.correct(ns, np.array([0.1]))


def test_a_song_naming_a_removed_two_export_recipe_says_where_it_still_sings(tmp_path):
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\nvoice: {timbre: jamerge2d, singing: jafast3}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="singing.*v14.2"):
        sp.load(tmp_path / "song.yaml")


# ---------------------------------------------------------------- takes
def test_take_command_carries_the_voice_and_a_take_is_not_sung_twice(tmp_path):
    score = tmp_path / "s.txt"
    score.write_text("ら A4 1\n", encoding="utf-8")
    voice = {**sp.VOICE, "timbre": "jamerge2d"}
    args = tk.command(voice, score, 120, tmp_path / "o.wav", 7)
    assert args[:3] == ["-m", "hinase_toki.song.sing_exact", str(sp.model_dir("jamerge2d"))]
    assert not any(a in args for a in ("--fast-from", "--variance-from", "--pitch-from", "--blend"))  # one export sings
    assert args[args.index("--seed") + 1] == "7" and args[args.index("--vowel-share") + 1] == "0.46"
    sung = []

    def fake(a, log, threads):
        sung.append(a[a.index("--seed") + 1])
        open(a[5], "wb").write(b"x")

    tk.sing(voice, score, 120, tmp_path / "t", [1, 2], runner=fake)
    tk.sing(voice, score, 120, tmp_path / "t", [1, 2, 3], runner=fake)
    assert sorted(sung) == ["1", "2", "3"]
    score.write_text("ら B4 1\n", encoding="utf-8")
    tk.sing(voice, score, 120, tmp_path / "t", [1], runner=fake)
    assert sung.count("1") == 2


# ---------------------------------------------------------------- judge


def test_takes_say_how_many_are_done_and_about_how_long_is_left(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("AI_COVER_QUIET", raising=False)
    score = tmp_path / "s.txt"
    score.write_text("ら A4 1\n", encoding="utf-8")
    tk.sing(sp.VOICE, score, 120, tmp_path / "t", [1, 2, 3], jobs=1, runner=lambda args, log, threads: None)
    said = capsys.readouterr().out.splitlines()
    assert len(said) == 2 and said[0].startswith("  take 1/3, about ") and said[1].startswith("  take 2/3, about ")
    assert all(line.endswith(" left") for line in said)
    tk.sing(sp.VOICE, score, 120, tmp_path / "u", [1], runner=lambda args, log, threads: None)
    assert capsys.readouterr().out == ""  # one take: nothing to count


@pytest.mark.parametrize("hz", [196.0, 330.0, 659.3, 987.8])
def test_pitch_is_read_within_a_few_cents(hz):
    t = np.arange(SR) / SR
    f0, ap, _ = jd.yin(0.3 * np.sin(2 * np.pi * hz * t) + 0.1 * np.sin(4 * np.pi * hz * t), SR)
    assert abs(1200 * np.log2(np.nanmedian(f0) / hz)) < 5 and np.median(ap) < 0.05


def test_notes_off_quiet_and_unsung_are_found():
    ns = line(8)
    y = tone(ns, 8, off=[0, 0.6, 0, 0, 0, 0, 0, -0.35], quiet={3})
    y[int(ns[5].start * SR) : int((ns[5].start + ns[5].dur) * SR)] = (
        np.random.default_rng(1).standard_normal(int(ns[5].dur * SR)) * 0.05
    )
    r = jd.analyse(y, SR, ns)
    assert r[0, 0] < 0.05 and r[1, 1] == pytest.approx(0.6, abs=0.05) and r[7, 1] == pytest.approx(-0.35, abs=0.05)
    assert r[3, 3] < -15 and r[5, 2] < 0.4
    # off .8, near miss .3, quiet 1; the noise: unsung 1, no pitch .8, rough .5, quiet 1
    assert jd.faults(r) == pytest.approx(0.8 + 0.3 + 1 + (1 + 0.8 + 0.5 + 1), abs=0.01)
    s = jd.summary(r)
    assert s["unvoiced"] == 1 and s["quiet"] == 2 and s["within_half"] == pytest.approx(6 / 8)


def test_habit_is_what_the_takes_share():
    a = np.array([[0, 0.4], [0, np.nan], [0, 0.1]], float)
    b = np.array([[0, 0.5], [0, 0.3], [0, 0.1]], float)
    c = np.array([[0, 0.3], [0, np.nan], [0, -0.1]], float)
    assert np.allclose(jd.habit([a, b, c]), [0.4, 0.3, 0.1])


def test_manner_and_breaths():
    ns = line(8, dur=0.6)
    y = tone(ns, 9, breath=0.01)
    m = jd.manner(y, SR, ns)
    assert m["movement"][1] < 5 and m["vibrato"][1] < 5
    b = jd.breaths(y, SR, ns)
    assert b["rests"] == 1 and -40 < b["median_db"] < 0


def test_clarity_is_high_for_the_voice_alone_and_falls_under_noise():
    ns = line(16, dur=0.25)
    y = tone(ns, 8)
    noise = np.random.default_rng(2).standard_normal(len(y)) * 0.3
    assert jd.clarity(y, y, SR) > 0.95 > jd.clarity(y, y + noise, SR)


# ---------------------------------------------------------------- assemble
def test_choice_keeps_the_base_unless_another_take_is_clearly_better():
    ok, bad = np.zeros((4, 5)), np.zeros((4, 5))
    ok[:, 2] = bad[:, 2] = 1
    ok[:, 4] = bad[:, 4] = 10
    bad[0:2, 2] = 0  # two unsung notes in its first phrase
    rows = {"a": ok.copy(), "b": bad}
    rows["a"][2, 0] = 0.4  # a near miss in a's second phrase
    base, pick = asm.choose(rows, [[0, 1], [2, 3]], margin=0.45)
    assert base == "a" and pick == ["a", "a"]
    base, pick = asm.choose(rows, [[0, 1], [2, 3]], misheard={"a": [0, 0.9], "b": [0, 0]}, weight=0.35)
    assert pick == ["a", "b"]


def test_join_cuts_in_the_rests_and_matches_levels():
    ns = line(8, dur=0.5)
    spans = [(ns[0].start, ns[3].start + 0.5), (ns[4].start, ns[7].start + 0.5)]
    a, b = tone(ns, 7), 2 * tone(ns, 7, off=[1] * 8)
    out = asm.join({"a": a, "b": b}, spans, ["a", "b"], ns, [[0, 1, 2, 3], [4, 5, 6, 7]], SR)
    r = jd.analyse(out, SR, ns)
    assert np.allclose(r[:4, 1], 0, atol=0.05) and np.allclose(r[4:, 1], 1, atol=0.05)
    lv = lambda y, i: np.std(y[int(ns[i].start * SR) : int((ns[i].start + 0.5) * SR)])  # noqa: E731
    assert lv(out, 5) / lv(a, 5) == pytest.approx(2 * 0.85, abs=0.02)  # b twice as loud, brought down by at most 1.4 dB


def test_loud_breaths_go_back_and_a_dead_stop_is_eased():
    ns = line(8, dur=0.6)
    y = tone(ns, 9, breath=0.05)
    before = jd.breaths(y, SR, ns)["median_db"]
    assert asm.quiet_breaths(y, SR, ns, under=27) == 1
    assert jd.breaths(y, SR, ns)["median_db"] < before - 10
    z = np.zeros(SR * 2)
    z[int(0.2 * SR) : int(1 * SR)] = np.sin(2 * np.pi * 440 * np.arange(int(0.8 * SR)) / SR) * 0.5
    assert asm.ease_ends(z, SR, [jd.Sung("ら", 69, 0.2, 0.8), jd.Sung("ら", 69, 1.8, 0.1)]) == 1
    assert np.abs(z[int(0.97 * SR) : int(1 * SR)]).max() < 0.3


# ---------------------------------------------------------------- mix
def test_eq_sections_do_what_they_say():
    t = np.arange(SR) / SR
    x = np.sin(2 * np.pi * 2000 * t)
    y = mx.eq(x, [("peak", 2000, -6, 0.6)])
    assert 20 * np.log10(y[SR // 2 :].std() / x[SR // 2 :].std()) == pytest.approx(-6, abs=0.3)
    lo = mx.eq(np.sin(2 * np.pi * 40 * t), [("lowshelf", 80, -6, 0.7)])
    assert 20 * np.log10(lo[SR // 2 :].std() / x[SR // 2 :].std()) == pytest.approx(-6, abs=1)


def test_plain_mix_reaches_its_loudness_and_keeps_the_band_steady():
    from hinase_toki.song import master as ms

    ns = line(12, dur=0.5)
    v = tone(ns, 9)
    rng = np.random.default_rng(3)
    band = np.convolve(rng.standard_normal(9 * SR), np.ones(20) / 20, "same") * 0.1
    st = mx.mix(v, band, band.copy(), {**sp.MIX, "loudness": -16.0})
    assert (
        st.shape == (9 * SR, 2)
        and ms.lufs(st) == pytest.approx(-16, abs=0.5)
        and np.abs(st).max() <= 10 ** (-1 / 20) + 1e-3
    )


def test_named_mixes_are_what_they_say_and_lie_under_the_song_s_own_settings(tmp_path):
    from hinase_toki.song import master as ms

    v = tone(line(12, dur=0.5), 9)
    rng = np.random.default_rng(3)
    L = np.convolve(rng.standard_normal(9 * SR), np.ones(20) / 20, "same") * 0.1
    R = np.convolve(rng.standard_normal(9 * SR), np.ones(20) / 20, "same") * 0.1
    sweet, dry, loud = (mx.mix(v, L, R, mx.preset(name)) for name in ("sweet", "dry", "loud"))
    assert np.allclose(sweet, mx.mix(v, L, R, dict(sp.MIX)))  # sweet: the defaults
    old = {k: x for k, x in sp.MIX.items() if k not in ("band_reverb", "preset")}
    assert np.allclose(sweet, mx.mix(v, L, R, old))  # settings from before 16.0 mix as they did
    tail = lambda st: 20 * np.log10(np.abs(st[int(8.7 * SR) :]).std() / np.abs(st).std())  # after the last note
    side = lambda st: (st[:, 0] - st[:, 1]).std() / (st[:, 0] + st[:, 1]).std()
    assert side(dry) < 0.8 * side(sweet)  # no added width, no hall spreading it
    silent = np.zeros_like(L)
    assert tail(mx.mix(v, silent, silent, mx.preset("dry"))) < tail(mx.mix(v, silent, silent, mx.preset("sweet"))) - 6
    assert ms.lufs(loud) == pytest.approx(-10, abs=0.7) and ms.lufs(sweet) == pytest.approx(-15, abs=0.5)
    assert mx.preset("bright")["presence"] > sp.MIX["presence"] and mx.preset("bright")["reverb"] < sp.MIX["reverb"]
    assert mx.preset("dry", loudness=-14.0)["loudness"] == -14.0
    (tmp_path / "s.txt").write_text("tempo: 120\nあ A4 1\n", encoding="utf-8")
    f = tmp_path / "song.yaml"
    head = "score: s.txt\ntempo: 120\nband: {source: none}\n"
    f.write_text(head + "mix: {preset: dry, presence: 1.0}\n", encoding="utf-8")
    m = sp.load(f).mix
    assert (m["reverb"], m["band_reverb"], m["wide"], m["presence"]) == (0.0, 0.0, 0.0, 1.0)  # the song's key wins
    assert m["voice_eq"][0][:2] == ["peak", 350] and sp.MIX["reverb"] == 0.15  # the defaults are not touched
    f.write_text(head, encoding="utf-8")
    assert sp.load(f).mix == sp.MIX
    f.write_text(head + "mix: {preset: wet}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sweet, dry, bright, loud"):
        sp.load(f)


# ---------------------------------------------------------------- listen
def test_same_sounds_spelt_differently_are_not_errors():
    assert ls.same_sound("そう") == ls.same_sound("そお") == "そ"
    assert ls.same_sound("きみ") == ls.same_sound("くん")
    assert ls.edits("あいう", "あう") == 1 and ls.edits("", "あ") == 1


def test_listening_score_caps_a_hallucinated_line():
    r = ls.score({"a": ["そうだね", "ああああああああああああ"]}, ["そおだね", "かみ"], normalize=lambda s: s)
    assert r["a"]["phrases"] == [0.0, 1.0] and r["a"]["misheard"] == pytest.approx(2 / 5)


def test_phrase_windows_and_their_lyrics():
    ns = line(8)
    spans = [(ns[0].start, ns[3].start + 0.5), (ns[4].start, ns[7].start + 0.5)]
    segs, texts = ls.phrases_text(ns, spans)
    assert texts == ["らららら", "らららら"] and segs[0][0] == pytest.approx(0.25)


# ---------------------------------------------------------------- the whole run
def test_whole_cover_with_stand_in_takes(tmp_path, monkeypatch):
    score = tmp_path / "s.txt"
    rows = [("ら", "A4", 1), ("ら", "B4", 1), ("ら", "C#5", 1), ("ら", "A4", 2), ("-", "0", 2)] * 3
    score.write_text("".join(f"{a} {b} {c}\n" for a, b, c in rows), encoding="utf-8")
    (tmp_path / "m.mid").write_bytes(b"")
    (tmp_path / "song.yaml").write_text(
        "name: t\nscore: s.txt\ntempo: 120\nmidi: m.mid\nmelody_track: 1\n"
        "takes: {seeds: [1, 2], again: [3]}\nmix: {loudness: -16}\n",
        encoding="utf-8",
    )
    s = sp.load(tmp_path / "song.yaml")

    def fake_sing(voice, sc, tempo, folder, seeds, jobs, threads, tag="s", runner=None, phrases=None):
        folder.mkdir(parents=True, exist_ok=True)
        notes = jd.sung_notes(en.read_score(sc), 60 / tempo)
        out = {}
        for k in seeds:
            off = [0.4 if (i == 1 and tag == "a") else 0 for i in range(len(notes))]
            y = tone(notes, 24, off=off, seed=k)
            assert phrases is None or tag != "a"
            out[k] = folder / f"{tag}{k}.wav"
            from hinase_toki._audio import write_wav

            write_wav(out[k], y, SR)
        return out

    monkeypatch.setattr(tk, "sing", fake_sing)
    monkeypatch.setattr(
        mx, "band", lambda midi, track, cache=None: (np.random.default_rng(0).standard_normal(24 * SR) * 0.02,) * 2
    )
    monkeypatch.setattr(bd, "fluidsynth", lambda: None)
    monkeypatch.setattr(rn, "to_mp3", lambda w, *a, **k: w)  # no mp3 in the test
    r = rn.build(s, listen=False)
    assert (
        r["version"] == "v1"
        and (tmp_path / "t_toki_mix_v1.wav").exists()
        and (tmp_path / "t_toki_vocal_v1.wav").exists()
    )
    assert r["habit_notes"] == 1 and "cents" in (s.work / "score_2.txt").read_text(encoding="utf-8")
    assert r["notes"]["within_half"] == 1.0 and r["clicks"] == 0
    assert r["rests_cleaned"] >= 3 and r["clicks_mended"] == 0  # 3 phrases: before, between, after
    rep = (s.work / "report_v1.md").read_text(encoding="utf-8")
    assert "within half a semitone" in rep and "base take" in rep and "rests cleaned" in rep and "score tidied" in rep
    assert (s.work / "score_0.txt").exists() and r["tidy"] == {"legato": 0, "borrowed": 0, "short": []}
    with wave.open(str(tmp_path / "t_toki_mix_v1.wav")) as w:
        assert w.getnchannels() == 2
    # the song's structure is kept, and the report says how far the mix is from the band profile
    assert (s.work / "structure.json").is_file() and r["sections"] and r["sections"][0][1] == 0
    assert r["profile"]["against"] == "band" and {x["what"] for x in r["profile"]["rows"]} >= {"lufs", "side 1000 Hz"}
    assert "against profile `band`" in rep and "| lufs |" in rep
    assert rn.next_version(tmp_path, "t") == "v2"
    r2 = rn.build(s, listen=False)
    assert "before" in (s.work / "report_v2.md").read_text(encoding="utf-8") or r2["notes"] == r["notes"]
    assert json.loads((s.work / "report_v2.json").read_text(encoding="utf-8"))["version"] == "v2"
    # the same song toward a profile: denser and at the profile path's loudness, the report against that profile
    s.mix.update(profile="band")
    r3 = rn.build(s, listen=False)
    from hinase_toki.song import master as ms

    st3 = ms.read(tmp_path / "t_toki_mix_v3.wav")
    assert ms.lufs(st3) == pytest.approx(-12.0, abs=0.5) and np.isfinite(st3).all()
    assert r3["profile"]["against"] == "band" and r3["phrases"] == r["phrases"]
    json.dumps(r3)  # nothing in the report that cannot be written


# ---------------------------------------------------------------- no leaking hiss, no clicks, rough notes count more
def test_rests_go_silent_but_keep_the_release_and_what_comes_before_the_next_phrase():
    ns = line(n=8, rest_every=4, rest=1.6)  # two phrases, a 1.6 s rest between them
    y = tone(ns, ns[-1].start + ns[-1].dur + 1.0)
    rng = np.random.default_rng(3)
    y += 0.01 * rng.standard_normal(len(y))  # hiss everywhere (-40 dB)
    sung = y.copy()
    assert asm.clean_rests(y, SR, ns, release=0.12, lead=0.30) == 3  # before the song, the rest inside, after the song
    end, nxt = ns[3].start + ns[3].dur, ns[4].start
    db = lambda a, b: 20 * np.log10(np.sqrt(np.mean(y[int(a * SR) : int(b * SR)] ** 2)) + 1e-12)  # noqa: E731
    assert db(end + 0.3, nxt - 0.5) < -100  # the middle of the rest: nothing
    assert np.allclose(
        y[int(end * SR) - 200 : int((end + 0.1) * SR)], sung[int(end * SR) - 200 : int((end + 0.1) * SR)]
    )  # release kept
    assert np.allclose(
        y[int((nxt - 0.28) * SR) : int(nxt * SR)], sung[int((nxt - 0.28) * SR) : int(nxt * SR)]
    )  # consonant / breath kept
    assert np.allclose(
        y[int(ns[1].start * SR) : int(ns[2].start * SR)], sung[int(ns[1].start * SR) : int(ns[2].start * SR)]
    )  # inside a phrase: untouched
    assert db(ns[-1].start + ns[-1].dur + 0.4, len(y) / SR) < -100  # after the last note


def test_a_click_is_smoothed_away_and_a_clean_voice_is_left_alone():
    t = np.arange(SR) / SR
    clean = 0.3 * np.sin(2 * np.pi * 220 * t)
    y = clean.copy()
    assert asm.declick(y, SR) == 0 and np.array_equal(y, clean)
    y[20000] += 0.5
    y[30000:30003] -= 0.4
    assert asm.declick(y, SR) == 2
    assert np.abs(y - clean).max() < 0.02


def test_rough_notes_can_weigh_more_in_the_choice():
    r = np.zeros((4, 5))
    r[:, 2] = 1
    r[:, 4] = 20
    rough = r.copy()
    rough[1, 4] = 1
    assert jd.faults(rough) == 0.5 and jd.faults(rough, rough=2.0) == 2.0
    base, pick = asm.choose({"a": rough, "b": r}, [[0, 1, 2, 3]], rough=2.0, margin=1.0)
    assert pick == ["b"]


def test_short_rests_inside_a_phrase_keep_the_release_and_the_next_consonant_only():
    ns = [
        jd.Sung("ら", 69, 0.5, 0.5),
        jd.Sung("す", 71, 1.5, 0.5),
        jd.Sung("ら", 72, 2.05, 0.5),
    ]  # rests of .5 s and .05 s
    y = tone(ns, 3.5) + 0.01 * np.random.default_rng(4).standard_normal(int(3.5 * SR))
    sung = y.copy()
    asm.clean_rests(y, SR, ns, release=0.12, lead=0.30, inner_release=0.08, inner_lead=0.18)
    db = lambda a, b: 20 * np.log10(np.sqrt(np.mean(y[int(a * SR) : int(b * SR)] ** 2)) + 1e-12)  # noqa: E731
    assert db(1.12, 1.28) < -100  # the middle of the .5 s rest
    assert np.allclose(y[int(1.0 * SR) : int(1.07 * SR)], sung[int(1.0 * SR) : int(1.07 * SR)])  # the release
    assert np.allclose(y[int(1.33 * SR) : int(1.5 * SR)], sung[int(1.33 * SR) : int(1.5 * SR)])  # す's consonant
    assert np.allclose(
        y[int(1.95 * SR) : int(2.1 * SR)], sung[int(1.95 * SR) : int(2.1 * SR)]
    )  # a 50 ms rest: untouched


def test_presence_lifts_the_voice_around_3_5_khz_and_nothing_else_changes_without_it():
    rng = np.random.default_rng(5)
    v = rng.standard_normal(3 * SR) * 0.1
    band = np.zeros(3 * SR)
    flat = {**sp.MIX, "reverb": 0, "loudness": -16.0, "voice_eq": []}
    plain = mx.mix(v, band, band.copy(), {**flat, "presence": 0.0})
    assert sp.MIX["presence"] == 2.0  # the sweet, blended voice is the default (2026-12-02)
    lifted = mx.mix(v, band, band.copy(), {**flat, "presence": 4.0})

    def share(st):  # 3-4.5 kHz against the whole, of the left channel
        X = np.abs(np.fft.rfft(st[:, 0])) ** 2
        f = np.fft.rfftfreq(len(st), 1 / SR)
        return X[(f > 3000) & (f < 4500)].sum() / X.sum()

    assert 10 * np.log10(share(lifted) / share(plain)) > 1.5  # white noise: the filter alone gives 2.0


# ---------------------------------------------------------------- retakes, pieces, naturalness
def test_a_retake_sings_only_its_phrases_and_is_another_recipe(tmp_path):
    score = tmp_path / "s.txt"
    score.write_text("ら A4 1\n", encoding="utf-8")
    args = tk.command(sp.VOICE, score, 120, tmp_path / "o.wav", 7, [5, 2])
    assert args[args.index("--phrases") + 1] == "2,5"
    assert "--phrases" not in tk.command(sp.VOICE, score, 120, tmp_path / "o.wav", 7)
    sung = []

    def fake(a, log, threads):
        sung.append(a)
        open(a[5], "wb").write(b"x")

    tk.sing(sp.VOICE, score, 120, tmp_path / "t", [1], runner=fake, tag="r")
    tk.sing(sp.VOICE, score, 120, tmp_path / "t", [1], runner=fake, tag="r", phrases=[2])
    tk.sing(sp.VOICE, score, 120, tmp_path / "t", [1], runner=fake, tag="r", phrases=[2])
    assert len(sung) == 2 and "--phrases" in sung[1]


def test_phrases_split_into_pieces_at_their_inner_rests():
    ns = [
        jd.Sung("ら", 69, 0.5, 0.5),
        jd.Sung("ら", 70, 1.0, 0.5),
        jd.Sung("ら", 71, 2.0, 0.5),  # a .5 s rest inside
        jd.Sung("ら", 72, 2.6, 0.5),
        jd.Sung("ら", 69, 5.0, 0.5),
    ]  # a .1 s rest stays
    spans = [(0.2, 3.1), (4.7, 5.5)]
    P = jd.pieces(ns, spans, 0.35)
    assert P.groups == [[0, 1], [2, 3], [4]] and P.owner == [0, 0, 1]
    assert P.spans[0] == (0.2, 1.5) and P.spans[1] == (2.0, 3.1)
    assert P.cuts[0] == pytest.approx(1.5 + 0.15) and P.cuts[1] == pytest.approx((3.1 + 4.7) / 2)
    assert jd.pieces(ns, spans, 0).groups == [[0, 1, 2, 3], [4]]


def test_a_partial_retake_is_a_choice_only_where_it_sang_and_never_the_base():
    good, bad = np.zeros((4, 5)), np.zeros((4, 5))
    good[:, 2] = bad[:, 2] = 1
    good[:, 4] = bad[:, 4] = 10
    bad[2:, 2] = 0  # a's second phrase unsung
    rows = {"a": bad, "r": good.copy()}
    rows["r"][:2, 2] = 0  # the retake left its first phrase silent (did not sing it)
    base, pick = asm.choose(rows, [[0, 1], [2, 3]], have={"a": None, "r": {1}})
    assert base == "a" and pick == ["a", "r"]
    assert asm.costs(rows, [[0, 1], [2, 3]], pick) == [0, 0]


def test_naturalness_breaks_a_tie_between_takes_of_a_phrase():
    r = np.zeros((4, 5))
    r[:, 2] = 1
    r[:, 4] = 10
    rows, groups = {"a": r, "b": r.copy()}, [[0, 1], [2, 3]]
    base, pick = asm.choose(rows, groups, natural={"a": [4.0, 3.0], "b": [2.0, 3.8]}, margin=0.45)
    assert base == "a" and pick == ["a", "b"]
    base, pick = asm.choose(rows, groups, natural={"a": [4.0, 3.0], "b": [2.0, 3.2]}, margin=0.45)
    assert pick == ["a", "a"]  # .2 better is not clearly better


def test_naturalness_scores_only_the_phrases_a_take_sang(tmp_path):
    from hinase_toki._audio import write_wav

    ns = line(8, dur=0.5)
    write_wav(tmp_path / "a.wav", tone(ns, 7), SR)
    segs = [(0.25, 2.75), (3.75, 6.25)]
    got = nt.phrases({"a": tmp_path / "a.wav"}, segs, {"a": {1}}, score=lambda c: len(c) / 16000)
    assert got["a"][0] is None and got["a"][1] == pytest.approx(2.5, abs=0.01)
    assert nt.mean([None, 3.0, 4.0]) == 3.5 and nt.wanted(False) is False


def test_listening_scores_none_where_a_take_did_not_sing():
    got = ls.score({"r": [None, "らら"]}, ["らら", "らら"], normalize=lambda x: x)
    assert got["r"]["phrases"] == [None, 0.0] and got["r"]["misheard"] == 0.0


def _cover_with(tmp_path, monkeypatch, takes: str, off, more: str = ""):
    """A stand-in cover of three 4-note phrases; off(tag, seed, note, voice) -> semitones that take sings it off
    (None: unsung); more: more of song.yaml. Returns the report, the sing calls (tag, phrases, seeds, steps) and the
    spec."""
    from hinase_toki._audio import write_wav

    score = tmp_path / "s.txt"
    rows = [("ら", "A4", 1), ("ら", "B4", 1), ("ら", "C#5", 1), ("ら", "A4", 2), ("-", "0", 2)] * 3
    score.write_text("".join(f"{a} {b} {c}\n" for a, b, c in rows), encoding="utf-8")
    (tmp_path / "m.mid").write_bytes(b"")
    (tmp_path / "song.yaml").write_text(
        f"name: t\nscore: s.txt\ntempo: 120\nmidi: m.mid\nmelody_track: 1\ntakes: {takes}\n{more}", encoding="utf-8"
    )
    s = sp.load(tmp_path / "song.yaml")
    calls = []

    def fake_sing(voice, sc, tempo, folder, seeds, jobs, threads, tag="s", runner=None, phrases=None):
        folder.mkdir(parents=True, exist_ok=True)
        notes = jd.sung_notes(en.read_score(sc), 60 / tempo)
        spans = jd.phrase_spans(en.read_score(sc), 60 / tempo, breaths=voice["breaths"])  # as sing-exact sings
        keep = [
            i
            for i, n in enumerate(notes)
            if phrases is None or any(spans[p - 1][0] - 0.02 <= n.start < spans[p - 1][1] for p in phrases)
        ]
        calls.append((tag, phrases, list(seeds), voice["steps"]))
        out = {}
        for k in seeds:
            o = [off(tag, k, i, en.read_score(sc)) for i in keep]
            sung = [i for i, x in zip(keep, o) if x is not None]
            y = tone([notes[i] for i in sung], 24, off=[x for x in o if x is not None], seed=k)
            out[k] = folder / f"{tag}{k}.wav"
            write_wav(out[k], y, SR)
        return out

    monkeypatch.setattr(tk, "sing", fake_sing)
    monkeypatch.setattr(mx, "band", lambda midi, track, cache=None: (np.zeros(24 * SR),) * 2)
    monkeypatch.setattr(bd, "fluidsynth", lambda: None)
    monkeypatch.setattr(rn, "to_mp3", lambda w, *a, **k: w)
    monkeypatch.setattr(nt, "wanted", lambda setting: False)
    return rn.build(s, listen=False), calls, s


def test_retakes_go_after_what_is_still_wrong_and_sing_less_than_whole_takes(tmp_path, monkeypatch):
    wrong = {("a", 1): 5, ("a", 2): 6, ("a", 3): 7, ("b", 4): 4}  # phrase 2: a different note off in each take
    off = lambda tag, k, i, ns: 1.2 if wrong.get((tag, k)) == i else 0  # noqa: E731
    r, calls, s = _cover_with(
        tmp_path, monkeypatch, "{seeds: [1, 2, 3], again: [4], retake: {rounds: 2, seeds: 2}}", off
    )
    assert [c[:2] for c in calls] == [
        ("a", None),
        ("b", [2]),
        ("r1-", [2]),
    ]  # nothing left wrong after the first retake
    assert r["notes"]["over_semitone"] == 0 and r["pick"][1].startswith("r1-")
    assert r["sung_phrases"] == 3 * 3 + 1 + 2 and r["whole_takes_equal"] == 4.0 and r["fixed"] == [] and r["kept"] == []
    assert set(r["timing"]) == {"takes", "again", "retake1"}
    rep = (s.work / "report_v1.md").read_text(encoding="utf-8")
    assert (
        "retake 1: phrases [2]" in rep
        and "4.0 times the whole song" in rep
        and "band: synth" in rep
        and "time taken" in rep
    )


def test_the_phrases_are_numbered_by_the_song_s_breaths(tmp_path, monkeypatch):
    real, asked = jd.phrase_spans, []

    def spans(notes, beat, *a, **kw):
        asked.append(kw.get("breaths", "auto"))
        return real(notes, beat, *a, **kw)

    monkeypatch.setattr(jd, "phrase_spans", spans)
    off = lambda tag, k, i, ns: 1.2 if (tag, k, i) == ("a", 1, 5) else 0  # noqa: E731  phrase 2 off in one take
    r, calls, s = _cover_with(tmp_path, monkeypatch, "{seeds: [1, 2]}", off, "voice: {breaths: none}\n")
    assert s.voice["breaths"] == "none" and set(asked) == {"none"}  # the retakes, pieces and listening
    assert ("b", [2]) in [c[:2] for c in calls] and r["notes"]["over_semitone"] == 0


def test_note_faults_add_up_to_the_phrase_faults():
    rng = np.random.default_rng(5)
    r = np.column_stack(
        [
            rng.uniform(0, 1.5, 40),
            rng.normal(0, 1, 40),
            rng.uniform(0, 1, 40),
            rng.normal(-8, 6, 40),
            rng.normal(4, 3, 40),
        ]
    )
    idx = [1, 4, 9, 30, 31]
    assert jd.note_faults(r)[idx].sum() == pytest.approx(jd.faults(r, idx)) and jd.faults(r) == pytest.approx(
        jd.note_faults(r).sum()
    )
    assert jd.faults(r, []) == 0


def test_a_note_wrong_in_most_takes_is_systematic_and_one_wrong_once_is_random():
    good = np.array([[0, 0, 1, 0, 10]] * 3, float)
    rows = {k: good.copy() for k in ("a", "b", "c", "d")}
    for k in ("a", "b", "c"):
        rows[k][0, :2] = 0.8
    rows["d"][1, 2] = 0  # unsung once
    assert asm.classify(rows, [0, 1, 2], None, 0) == ({0}, {1})
    assert asm.classify(rows, [0, 1, 2], {"a": {1}, "b": {1}, "c": {1}}, 0) == (set(), {1})  # one take cannot tell
    assert asm.classify(rows, [], None, 0) == (set(), set())


def test_a_round_that_helps_less_than_a_fifth_stops_the_phrase():
    assert asm.stuck(2.0, 1.7) and not asm.stuck(2.0, 1.5)
    assert asm.stuck(0.4, 0.35) and not asm.stuck(0.4, 0.3)  # at least .1 off a small one


def test_systematic_offsets_get_a_score_fix_and_one_more_take_not_new_seeds(tmp_path, monkeypatch):
    def off(tag, k, i, ns):  # phrase 2's note 5: 1.3 off in every seed, less as the score detunes it
        sung = [n for n in ns if n.midi is not None and n.lyric not in ("", "AP")]
        return 1.3 + sung[i].expr.get("cents", 0) / 100 if i == 5 else 0

    r, calls, s = _cover_with(
        tmp_path, monkeypatch, "{seeds: [1, 2], again: [11, 12], retake: {rounds: 2, seeds: 2}}", off
    )
    assert [c[:3] for c in calls] == [
        ("a", None, [1, 2]),
        ("b", [2], [11, 12]),
        ("f", [2], [11]),
    ]  # no new seeds for it
    assert (
        r["fixed"] == [2] and "cents" in (s.work / "score_3.txt").read_text(encoding="utf-8") and r["pick"][1] == "f11"
    )
    assert r["notes"]["within_third"] == 1.0 and "again after the score fix: phrases [2]" in (
        s.work / "report_v1.md"
    ).read_text(encoding="utf-8")


def test_a_phrase_whose_only_faults_are_unsung_in_every_take_is_not_sung_again(tmp_path, monkeypatch):
    off = lambda tag, k, i, ns: None if i == 9 else 0  # noqa: E731  phrase 3's second note never sung
    r, calls, s = _cover_with(tmp_path, monkeypatch, "{seeds: [1, 2], again: [11], retake: {rounds: 2, seeds: 2}}", off)
    assert not any(c[0] in ("f", "r1-", "r2-") for c in calls)
    assert r["kept"] == [3] and r["listen_here"][0]["phrase"] == 3 and r["listen_here"][0]["every_take"]
    assert "the same fault in every take" in (s.work / "report_v1.md").read_text(encoding="utf-8")


def test_a_phrase_the_again_round_mends_is_not_left_for_a_listen(tmp_path, monkeypatch):
    def off(
        tag, k, i, ns
    ):  # phrase 3: note 9 a semitone off until the habit detunes it, note 10 unsung in the first takes
        sung = [n for n in ns if n.midi is not None and n.lyric not in ("", "AP")]
        if i == 10 and tag == "a":
            return None
        return 1.0 + sung[i].expr.get("cents", 0) / 100 if i == 9 else 0

    r, calls, s = _cover_with(
        tmp_path, monkeypatch, "{seeds: [1, 2], again: [11, 12], retake: {rounds: 2, seeds: 2}}", off
    )
    assert (
        ("b", [3]) in [c[:2] for c in calls] and r["kept"] == [] and not any(i["every_take"] for i in r["listen_here"])
    )


def test_probe_takes_find_the_habit_and_are_never_chosen(tmp_path, monkeypatch):
    off = lambda tag, k, i, ns: 0.5 if i == 1 and tag == "p" else 0  # noqa: E731
    r, calls, s = _cover_with(tmp_path, monkeypatch, "{probe: {seeds: [1, 2], steps: 10}, again: [11, 12, 13]}", off)
    assert calls[0] == ("p", None, [1, 2], 10) and calls[1] == ("b", None, [11, 12, 13], 40)
    assert r["habit_notes"] == 1 and not any(k.startswith("p") for k in r["pick"]) and set(r["probe"]) == {"p1", "p2"}
    assert (
        set(r["takes"]) == {"b11", "b12", "b13"}
        and r["sung_phrases"] == 3 * 3
        and r["probe_phrases"] == 3 * 2
        and "probe" in r["timing"]
    )
    assert r["whole_takes_equal"] == 3.0 and "probe phrases apart 6 (steps 10)" in (s.work / "report_v1.md").read_text(
        encoding="utf-8"
    )
    assert "probe takes" in (s.work / "report_v1.md").read_text(encoding="utf-8")


def test_without_probe_the_cover_runs_as_before(tmp_path, monkeypatch):
    r, calls, s = _cover_with(tmp_path, monkeypatch, "{seeds: [1, 2], again: [3]}", lambda tag, k, i, ns: 0)
    assert [c[:3] for c in calls] == [("a", None, [1, 2])] and r["probe"] is None and set(r["takes"]) == {"a1", "a2"}
    assert sorted(f.name for f in (s.work / "takes").glob("*.wav")) == ["a1.wav", "a2.wav"]


def test_spec_reads_the_probe(tmp_path):
    (tmp_path / "song.yaml").write_text("score: s.txt\ntempo: 120\ntakes: {probe: {steps: 8}}\n", encoding="utf-8")
    assert sp.load(tmp_path / "song.yaml").takes["probe"] == {"seeds": [1, 2], "steps": 8}
    (tmp_path / "song.yaml").write_text("score: s.txt\ntempo: 120\n", encoding="utf-8")
    assert sp.load(tmp_path / "song.yaml").takes["probe"] is None
    for text, msg in [
        ("takes: {probe: {step: 8}}", "takes.probe"),
        ("takes: {probe: {seeds: []}}", "seeds"),
        ("takes: {probe: {}, again: []}", "takes.again"),
        ("takes: {share: 0}", "takes.share"),
    ]:
        (tmp_path / "song.yaml").write_text(f"score: s.txt\ntempo: 120\n{text}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            sp.load(tmp_path / "song.yaml")


def test_spec_reads_retake_band_and_judge_settings(tmp_path):
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\ntakes: {retake: {rounds: 1}}\n"
        "band: {source: audio, audio: inst.wav, offset: 1.5}\njudge: {naturalness: false}\n",
        encoding="utf-8",
    )
    s = sp.load(tmp_path / "song.yaml")
    assert s.takes["retake"] == {"rounds": 1, "seeds": 4, "over": 0.6} and s.takes["seeds"] == [1, 2, 3]
    assert s.band["audio"] == tmp_path / "inst.wav" and s.band["offset"] == 1.5 and s.judge["naturalness"] is False
    for text, msg in [
        ("takes: {retake: {round: 1}}", "takes.retake"),
        ("band: {source: tape}", "band.source"),
        ("band: {source: audio}", "band.audio"),
    ]:
        (tmp_path / "song.yaml").write_text(f"score: s.txt\ntempo: 120\n{text}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            sp.load(tmp_path / "song.yaml")


def test_two_versions_side_by_side_and_a_blind_ab_of_their_phrases(tmp_path):
    from hinase_toki.song import compare as cp

    (tmp_path / "song.yaml").write_text("name: t\nscore: s.txt\ntempo: 120\n", encoding="utf-8")
    s = sp.load(tmp_path / "song.yaml")
    s.work.mkdir()
    spans = [[0.5, 2.0], [3.0, 4.5], [5.5, 7.0]]
    a = {
        "version": "v1",
        "notes": {"within_half": 0.98, "rough": 9, "faults": 8.0},
        "naturalness": 3.1,
        "clarity": 0.9,
        "spans": spans,
        "listen_here": [{"at": "0:03.0"}],
        "mix": "x.mp3",
    }
    b = {**a, "version": "v2", "notes": {"within_half": 0.99, "rough": 4, "faults": 3.0}, "naturalness": 3.4}
    for r in (a, b):
        (s.work / f"report_{r['version']}.json").write_text(json.dumps(r), encoding="utf-8")
    t = cp.table(cp.report(s, "v1"), cp.report(s, "v2"))
    assert "| rough notes | 9 | 4 | B |" in t and "| clarity (STOI) | 0.9 | 0.9 |  |" in t
    assert cp.phrases_to_hear(a, b, 2) == [0, 1]
    tone_a, tone_b = np.full((8 * SR, 2), 0.1), np.full((8 * SR, 2), 0.3)
    wav, key = cp.ab(s, a, b, 3, audio=lambda r: tone_a if r["version"] == "v1" else tone_b, match=False)
    k = json.loads(key.read_text(encoding="utf-8"))
    assert [p["at"] for p in k] == ["0:00.5", "0:03.0", "0:05.5"] and {p["first"] for p in k} <= {"v1", "v2"}
    with wave.open(str(wav)) as w:
        y = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2) / 32767
    first = y[int(0.5 * SR), 0]  # the middle of pair 1's first clip
    assert first == pytest.approx(0.1 if k[0]["first"] == "v1" else 0.3, abs=0.01)


def test_a_note_rough_in_most_takes_gets_less_breathiness_and_only_that_note():
    notes = [en.Note("ら", 69, 1), en.Note("", None, 1), en.Note("ら", 71, 1, {"br": -5}), en.Note("ら", 72, 1)]
    clean, rough = np.zeros((3, 5)), np.zeros((3, 5))
    clean[:, 4] = rough[:, 4] = 10
    rough[1, 4] = rough[2, 4] = 1  # notes 2 and 3 rough in this take
    other = clean.copy()
    other[1, 4] = 1  # note 2 rough here too, note 3 not
    n = ar.smooth_rough(notes, [rough, other, clean], cut=-15, share=0.5)
    assert n == 1 and notes[2].expr["br"] == -20 and "br" not in notes[0].expr and "br" not in notes[3].expr
    assert ar.smooth_rough(notes, [rough, other], cut=-15, share=0.5, limit=-30) == 2 and notes[2].expr["br"] == -30


def test_a_recognisers_small_differences_do_not_move_the_choice():
    r = np.zeros((4, 5))
    r[:, 2] = 1
    r[:, 4] = 10
    rows, groups = {"a": r, "b": r.copy()}, [[0, 1, 2, 3]]
    assert asm.choose(rows, groups, {"a": [0.5], "b": [0.4]}, weight=0.6, floor=0.15)[1] == ["a"]  # .1 apart: noise
    assert asm.choose(rows, groups, {"a": [0.5], "b": [0.2]}, weight=0.6, floor=0.15)[1] == ["b"]  # .3 apart: heard


def test_the_band_comes_down_until_the_voice_is_clear_in_it():
    rng = np.random.default_rng(6)
    ns = line(8, dur=0.5)
    v = tone(ns, 7)
    band = rng.standard_normal(len(v)) * 0.3
    s = {**sp.MIX, "reverb": 0, "loudness": -16.0, "level": 2.0, "clarity": 0.8, "band_floor": -12.0}
    st, down, c = mx.mix_clear(v, band, band.copy(), s)
    plain = jd.clarity(mx.voice_chain(v), mx.mix(v, band, band.copy(), s).mean(1), SR)
    assert plain < 0.8 and down < 0 and (c >= 0.8 or down == -12.0) and c > plain
    st, down, c = mx.mix_clear(v, band, band.copy(), {**s, "clarity": None})
    assert down == 0 and c == pytest.approx(plain)


def test_misheard_phrases_alone_are_not_sung_again_and_a_phrase_seeds_cannot_fix_is_left(tmp_path, monkeypatch):
    score = tmp_path / "s.txt"
    rows = [("ら", "A4", 1), ("ら", "B4", 1), ("ら", "C#5", 1), ("ら", "A4", 2), ("-", "0", 2)] * 3
    score.write_text("".join(f"{a} {b} {c}\n" for a, b, c in rows), encoding="utf-8")
    (tmp_path / "m.mid").write_bytes(b"")
    (tmp_path / "song.yaml").write_text(
        "name: t\nscore: s.txt\ntempo: 120\nmidi: m.mid\nmelody_track: 1\n"
        "takes: {seeds: [1, 2], again: [], retake: {rounds: 3, seeds: 2}}\n",
        encoding="utf-8",
    )
    s = sp.load(tmp_path / "song.yaml")
    calls = []

    def fake_sing(voice, sc, tempo, folder, seeds, jobs, threads, tag="s", runner=None, phrases=None):
        from hinase_toki._audio import write_wav

        folder.mkdir(parents=True, exist_ok=True)
        notes = jd.sung_notes(en.read_score(sc), 60 / tempo)
        spans = jd.phrase_spans(en.read_score(sc), 60 / tempo)
        keep = [
            i
            for i, n in enumerate(notes)
            if phrases is None or any(spans[p - 1][0] - 0.02 <= n.start < spans[p - 1][1] for p in phrases)
        ]
        calls.append((tag, phrases))
        out = {}
        for k in seeds:
            off = [1.2 if i == 5 else 0 for i in range(len(notes))]  # every seed sings phrase 2 off
            write_wav(
                folder / f"{tag}{k}.wav", tone([notes[i] for i in keep], 24, off=[off[i] for i in keep], seed=k), SR
            )
            out[k] = folder / f"{tag}{k}.wav"
        return out

    monkeypatch.setattr(tk, "sing", fake_sing)
    monkeypatch.setattr(
        rn,
        "hear",
        lambda s, wavs, segs, texts, sang=None: {k: {"phrases": [0.4] * len(segs), "misheard": 0.4} for k in wavs},
    )
    monkeypatch.setattr(mx, "band", lambda midi, track, cache=None: (np.zeros(24 * SR),) * 2)
    monkeypatch.setattr(bd, "fluidsynth", lambda: None)
    monkeypatch.setattr(rn, "to_mp3", lambda w, *a, **k: w)
    monkeypatch.setattr(nt, "wanted", lambda setting: False)
    rn.build(s, listen=True)
    calls = [c for c in calls if c[0] != "h"]  # the harmony part is sung apart (harmony_part)
    assert calls == [("a", None), ("r1-", [2])]  # phrases 1 and 3, misheard but in tune: left alone


def test_parts_torchaudio_dropped_stand_in_and_what_is_there_stays(tmp_path, monkeypatch):
    import importlib
    import sys

    pkg = tmp_path / "oldaudio"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "real.py").write_text("y = 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    nt.old_torchaudio("oldaudio")
    real = importlib.import_module("oldaudio.real")
    gone = importlib.import_module("oldaudio.sox_effects")
    top = importlib.import_module("oldaudio")
    assert real.y == 2 and top.set_audio_backend("sox") is None and top.get_audio_backend() == "soundfile"
    with pytest.raises(NotImplementedError, match="apply_effects_tensor"):
        gone.apply_effects_tensor(1)


def test_a_retake_is_judged_by_the_best_any_take_sang_not_by_the_one_chosen():
    good, bad = np.zeros((4, 5)), np.zeros((4, 5))
    good[:, 2] = bad[:, 2] = 1
    good[:, 4] = bad[:, 4] = 10
    bad[2:, 2] = 0  # notes 3 and 4 off in "a"
    rows, groups, owner = {"a": bad, "b": good}, [[0, 1], [2, 3]], [0, 1]
    assert asm.best_faults(rows, groups, owner, {"b": {0}}) == {0: 0.0, 1: 2.0}  # "b" sang phrase 1 only
    assert asm.best_faults(rows, groups, owner, {}) == {0: 0.0, 1: 0.0}


def test_a_rough_note_whose_consonant_is_breath_now_gets_less_breathiness_too():
    notes = [en.Note("さ", 69, 1), en.Note("ら", 71, 1)]  # br now reaches vowels only (#38)
    rough = np.zeros((2, 5))
    rough[:, 4] = 1
    assert ar.smooth_rough(notes, [rough], cut=-15, share=0.5) == 2
    assert notes[0].expr["br"] == -15 and notes[1].expr["br"] == -15


def test_voice_eq_shapes_only_the_voice_band_by_band():
    rng = np.random.default_rng(6)
    v = rng.standard_normal(3 * SR) * 0.1
    quiet = np.zeros(3 * SR)
    base = {**sp.MIX, "reverb": 0, "loudness": -16.0, "voice_eq": [], "presence": 0.0}
    assert sp.MIX["voice_eq"]  # the forward voice is the default (2026-12-01)
    plain = mx.mix(v, quiet, quiet.copy(), base)
    shaped = mx.mix(v, quiet, quiet.copy(), {**base, "voice_eq": [["peak", 190, -4, 0.9], ["highshelf", 6000, 3, 0.7]]})

    def db(st, a, b):  # a band against 800-1200 Hz, left channel
        X = np.abs(np.fft.rfft(st[:, 0])) ** 2
        f = np.fft.rfftfreq(len(st), 1 / SR)
        return 10 * np.log10(X[(f > a) & (f < b)].sum() / X[(f > 800) & (f < 1200)].sum())

    assert db(shaped, 150, 240) - db(plain, 150, 240) < -2.5  # the body cut
    assert db(shaped, 8000, 14000) - db(plain, 8000, 14000) > 2.5  # the air
    assert abs(db(shaped, 1500, 2500) - db(plain, 1500, 2500)) < 1  # the middle stays


def test_attack_and_hold_reach_the_renderer(tmp_path):
    score = tmp_path / "s.txt"
    score.write_text("ら A4 1\n", encoding="utf-8")
    args = tk.command({**sp.VOICE, "attack": 0.08, "hold": 0.5}, score, 120, tmp_path / "o.wav", 7)
    assert args[args.index("--attack") + 1] == "0.08" and args[args.index("--hold") + 1] == "0.5"
    default = tk.command(sp.VOICE, score, 120, tmp_path / "o.wav", 7)  # attack .08 by default since 2026-12-03
    assert default[default.index("--attack") + 1] == "0.08"
    assert "--attack" not in tk.command({**sp.VOICE, "attack": None}, score, 120, tmp_path / "o.wav", 7)


# ---------------------------------------------------------------- tidy (step 0)
from hinase_toki.song import tidy as td  # noqa: E402

TIDY_DICT = {"か": ["k", "a"], "ら": ["r", "a"], "さ": ["s", "a"], "あ": ["a"], "ん": ["N"]}


def tidy_read(text, prev="a"):
    return en.kana_phonemes(TIDY_DICT, text, prev)


def _beats(ns):
    return sum(n.beats for n in ns)


def test_tidy_joins_a_short_inner_rest_to_the_note_before():
    ns = [en.Note("か", 69, 2), en.Note("", None, 0.12), en.Note("ら", 69, 2)]  # beat .25 s: rest .03 s
    out, info = td.tidy(ns, 0.25, tidy_read)
    assert [n.lyric for n in out] == ["か", "ら"] and out[0].beats == pytest.approx(2.12)
    assert _beats(out) == pytest.approx(_beats(ns)) and info["legato"] == 1


def test_tidy_lends_time_to_a_note_too_short_for_its_vowel_and_the_next_consonant():
    ns = [en.Note("か", 69, 4), en.Note("ら", 69, 0.2), en.Note("さ", 69, 4)]  # ら .05 s, needs .04 + .05
    out, info = td.tidy(ns, 0.25, tidy_read)
    need = en.MIN_VOWEL + en.MIN_DUR["s"]
    assert out[1].beats * 0.25 >= need - 1e-9 and info["borrowed"] == 1
    assert _beats(out) == pytest.approx(_beats(ns))
    assert all(abs(a.beats - b.beats) * 0.25 <= 0.04 + 1e-9 for a, b in zip(out, ns))


def test_tidy_reports_what_it_cannot_fix_and_leaves_it():
    need = (en.MIN_VOWEL + en.MIN_DUR["r"]) / 0.25  # each neighbour exactly at its need
    ns = [
        en.Note("か", 69, need),
        en.Note("ら", 69, 0.08),
        en.Note("ら", 69, en.MIN_VOWEL / 0.25),
        en.Note("", None, 4),
    ]
    out, info = td.tidy(ns, 0.25, tidy_read)
    assert [n.beats for n in out] == [n.beats for n in ns] and info["borrowed"] == 0
    assert info["short"] == [pytest.approx(need * 0.25)]


def test_tidy_leaves_a_slow_score_alone(tmp_path):
    ns = [
        en.Note("か", 69, 2, {"br": -3}),
        en.Note("", None, 1),
        en.Note("ら", 71, 2),
        en.Note("ー", 71, 1),
        en.Note("", None, 4),
    ]
    out, info = td.tidy(ns, 0.25, tidy_read)
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    en.write_score(a, ns)
    en.write_score(b, out)
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8") and info == {
        "legato": 0,
        "borrowed": 0,
        "short": [],
    }


def test_tidy_does_not_cross_a_phrase_boundary_or_lend_from_a_hold():
    ns = [
        en.Note("か", 69, 4),
        en.Note("", None, 1.2),
        en.Note("ら", 69, 0.08),
        en.Note("ー", 69, 4),
        en.Note("", None, 4),
    ]
    out, info = td.tidy(ns, 0.25, tidy_read, split=1.0)
    assert [n.beats for n in out] == [n.beats for n in ns]  # か is a phrase away, ー never lends
    assert info["short"] == [pytest.approx(5.2 * 0.25)]


def test_check_names_an_unreadable_lyric_and_one_with_no_vowel():
    ns = [en.Note("か", 69, 1), en.Note("", None, 1), en.Note("ぬ", 69, 1), en.Note("っ", 69, 1)]
    got = td.check(ns, tidy_read)
    assert len(got) == 1 and "3" in got[0] and "ぬ" in got[0]


def test_check_names_the_score_line(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("tempo: 120\n# verse\nか A4 1\n\n- 0 1\nぬ A4 1\n", encoding="utf-8")
    assert td.note_lines(f) == [3, 5, 6]
    got = td.check(en.read_score(f), tidy_read, td.note_lines(f))
    assert len(got) == 1 and got[0].startswith("line 6 (ぬ)")


def test_spec_reads_tidy_and_false_turns_it_off(tmp_path):
    (tmp_path / "s.txt").write_text("か A4 1\n", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("score: s.txt\ntempo: 120\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("score: s.txt\ntempo: 120\ntidy: false\n", encoding="utf-8")
    (tmp_path / "c.yaml").write_text("score: s.txt\ntempo: 120\ntidy: {foo: 1}\n", encoding="utf-8")
    (tmp_path / "d.yaml").write_text("score: s.txt\ntempo: 120\ntidy: {legato: 0.08}\n", encoding="utf-8")
    assert sp.load(tmp_path / "a.yaml").tidy == {"legato": 0.06, "borrow": 0.04}
    assert sp.load(tmp_path / "b.yaml").tidy is None
    assert sp.load(tmp_path / "d.yaml").tidy == {"legato": 0.08, "borrow": 0.04}
    with pytest.raises(ValueError, match="foo"):
        sp.load(tmp_path / "c.yaml")


def test_auto_naturalness_is_on_where_its_packages_are(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    have = {"torch", "s3prl"}
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name in have else (None if name in ("torch", "s3prl") else real(name, *a)),
    )
    assert nt.wanted("auto") is True
    have.discard("s3prl")
    assert nt.wanted("auto") is False
    assert nt.wanted(False) is False


def test_a_sokuon_note_is_silent_by_design_not_a_fault():
    from hinase_toki.song import judge as jd

    sr = 44100
    t = np.arange(int(sr * 1.2)) / sr
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y[int(0.4 * sr) : int(0.8 * sr)] = 0  # っ: nothing sung
    notes = [jd.Sung("き", 69, 0.0, 0.4), jd.Sung("っ", 69, 0.4, 0.4), jd.Sung("と", 69, 0.8, 0.4)]
    rows = jd.analyse(y, sr, notes)
    assert len(rows) == 3 and jd.note_faults(rows)[1] == 0  # kept in place, no fault
    loud = jd.analyse(y, sr, [jd.Sung("き", 69, 0.0, 0.4), jd.Sung("あ", 69, 0.4, 0.4), jd.Sung("と", 69, 0.8, 0.4)])
    assert jd.note_faults(loud)[1] >= 1  # a vowel there would be unsung
    assert jd.is_closure("っ") and jd.is_closure("ッ") and not jd.is_closure("きっ") and not jd.is_closure("")


def test_a_take_is_sung_again_when_its_model_files_change(tmp_path):
    from hinase_toki.song import takes as tk

    m = tmp_path / "onnx_x"
    (m / "acoustic").mkdir(parents=True)
    (m / "acoustic" / "a.onnx").write_bytes(b"1")
    score = tmp_path / "s.txt"
    score.write_text("ら A4 1\n", encoding="utf-8")
    voice = {**sp.VOICE, "timbre": str(m)}
    one = tk.recipe(voice, score, 120, 1)
    assert one == tk.recipe(voice, score, 120, 1) and "timbre" in one["models"]
    (m / "acoustic" / "a.onnx").write_bytes(b"22")  # the export replaced under the same name
    assert tk.recipe(voice, score, 120, 1) != one


def test_a_take_sings_with_the_coreml_vocoder_and_falls_back_to_the_cpu(tmp_path, monkeypatch):
    import subprocess
    from hinase_toki.song import takes

    monkeypatch.delenv("TOKI_COREML", raising=False)
    monkeypatch.setattr(takes.sys, "platform", "darwin")
    assert takes.coreml_default() == "vocoder"
    monkeypatch.setenv("TOKI_COREML", "off")
    assert takes.coreml_default() == ""
    monkeypatch.delenv("TOKI_COREML")
    calls = []

    def fake(cmd, **kw):
        calls.append(kw["env"]["TOKI_COREML"])
        return subprocess.CompletedProcess(cmd, 1 if len(calls) == 1 else 0)

    monkeypatch.setattr(takes.subprocess, "run", fake)
    monkeypatch.setattr(takes.envs, "python", lambda env: "python")  # no project venv on CI
    monkeypatch.setenv("AI_COVER_QUIET", "1")
    takes._run(["-m", "x"], tmp_path / "log", 2)
    assert calls == ["vocoder", "off"]  # CoreML failed: once more on the CPU
    calls.clear()
    monkeypatch.setattr(
        takes.subprocess, "run", lambda cmd, **kw: calls.append(1) or subprocess.CompletedProcess(cmd, 1)
    )
    with pytest.raises(subprocess.CalledProcessError):
        takes._run(["-m", "x"], tmp_path / "log", 2)
    assert len(calls) == 2


def test_listening_here_without_torch_uses_faster_whisper(tmp_path, monkeypatch):
    import sys
    import types
    from hinase_toki.song import listen as ls
    from hinase_toki._audio import write_wav

    monkeypatch.setitem(sys.modules, "whisper", None)  # no openai-whisper / torch: ImportError
    heard = []

    class Seg:
        text = "あ"

    class Model:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, x, **k):
            heard.append(len(x))
            return [Seg()], None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(ls, "_MODELS", {})
    w = tmp_path / "a.wav"
    write_wav(w, np.zeros(44100 * 2, np.float32) + 0.1, 44100)
    out = ls.transcribe_here({"a": w, "b": w}, [(0, 0.5), (1, 1.5)], sang={"b": {1}})
    assert out == {"a": ["あ", "あ"], "b": [None, "あ"]} and len(heard) == 3


def test_a_note_whispered_on_purpose_is_not_a_fault():
    from hinase_toki.song import judge as jd
    from hinase_toki.song import _en as en

    ns = jd.sung_notes([en.Note("く", 69, 1, {"voi": -30.0}), en.Note("て", 69, 1)], 0.5)
    assert ns[0].whisper and not ns[1].whisper
    y = np.zeros(44100 * 2, np.float32)  # silence: the second note is unsung, the first is not judged
    rows = jd.analyse(y, 44100, ns)
    assert jd.faults(rows[:1]) == 0 and jd.faults(rows[1:]) > 0


def test_reports_can_be_korean():
    from hinase_toki.song import _ko

    ko = _ko.to_ko("## Mix\n- Mix: `a/takes/b.wav`\n- clarity (STOI) 0.8 (before 0.7)")
    assert ko == "## 믹스\n- 믹스: `a/takes/b.wav`\n- 명료도(STOI) 0.8 (이전 0.7)"
