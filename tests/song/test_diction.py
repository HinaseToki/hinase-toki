"""The words and the levels of a take measured (hinase_toki.song.diction), in `toki check`, and through the mix."""

import json
import types

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki._audio import SR, write_wav
from hinase_toki.song import audit as au
from hinase_toki.song import backing_mix as bm
from hinase_toki.song import diction as dc
from hinase_toki.song import mix as mx

N = toki.Note
BEAT = 0.25  # s: the notes of these takes are a quarter second long (tempo 240)


def _vowel(seconds, level=0.2, midi=57):
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    return level * sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 12))


def _take(lyrics, heads, levels=None, per=BEAT):
    """A take of one note per lyric: a vowel tone, the last `len(head)` samples before each note replaced by its
    consonant's sound (`heads`: lyric -> samples, or a number: the vowel before it turned down by that many dB).
    Returns (audio, score)."""
    levels = levels or [0.0] * len(lyrics)
    y = np.concatenate([_vowel(per) * 10 ** (lv / 20) for lv in levels])
    for k, ly in enumerate(lyrics):
        head, at = heads.get(ly), int(k * per * SR)
        if head is None or not k:
            continue
        if np.isscalar(head):
            n = int(0.04 * SR)
            fade = np.zeros(n)
            edge = int(0.005 * SR)
            fade[:edge], fade[-edge:] = np.linspace(1, 0, edge), np.linspace(0, 1, edge)
            y[at - n : at] *= 10 ** (-float(head) / 20) + (1 - 10 ** (-float(head) / 20)) * fade
        else:
            y[at - len(head) : at] = head
    return y.astype(np.float32), toki.Score([N(ly, 57, 1) for ly in lyrics], 240)


def _stop(closure=0.03, burst_db=-12.0, seed=1):
    """A silent closure, then 10 ms of noise above 2 kHz at burst_db against the vowel's level."""
    rng = np.random.default_rng(seed)
    noise = np.diff(rng.standard_normal(int(0.01 * SR) + 1))
    noise *= np.sqrt(np.mean(_vowel(0.1) ** 2)) / np.sqrt(np.mean(noise**2)) * 10 ** (burst_db / 20)
    hush = 1e-4 * rng.standard_normal(int(closure * SR))  # a closure is quiet, not digital silence
    return np.concatenate([hush, noise])


def _hiss(seconds=0.06, db=-10.0, seed=2):
    rng = np.random.default_rng(seed)
    noise = np.diff(rng.standard_normal(int(seconds * SR) + 1), 2)[: int(seconds * SR)]
    return noise * np.sqrt(np.mean(_vowel(0.1) ** 2)) / np.sqrt(np.mean(noise**2)) * 10 ** (db / 20)


# ---------------------------------------------------------------- the words
def test_each_kind_of_consonant_is_measured_against_the_vowel_after_it():
    lyrics = ["あ", "か", "た", "さ", "な", "ら", "ま", "し"]
    heads = {"か": _stop(), "た": _stop(seed=3), "さ": _hiss(), "し": _hiss(seed=4), "な": 6.0, "ま": 6.0, "ら": 5.0}
    y, score = _take(lyrics, heads)
    rows = {r["at"]: r for r in dc.consonants(y, score)}
    assert [rows[round(k * BEAT, 3)]["kind"] for k in range(1, 8)] == [
        "plosive",
        "plosive",
        "fricative",
        "nasal",
        "flap",
        "nasal",
        "fricative",
    ]
    k = rows[0.25]
    assert k["dip"] > 25 and k["burst"] == pytest.approx(-12.0, abs=3.0) and k["clear"] > 0.9  # silence, then a burst
    assert rows[0.75]["burst"] == pytest.approx(-10.0, abs=3.0) and 40 <= rows[0.75]["ms"] <= 80  # 60 ms of noise
    assert rows[1.0]["dip"] == pytest.approx(6.0, abs=1.0) and "burst" not in rows[1.0]
    assert rows[1.25]["dip"] == pytest.approx(5.0, abs=1.0)
    rep = dc.diction(y, score)
    assert (
        rep["consonants"] == 7
        and rep["timed"] == "sound"
        and set(rep["kinds"]) == {"plosive", "fricative", "nasal", "flap"}
    )
    assert rep["kinds"]["nasal"] == {
        "n": 2,
        "ms": rep["kinds"]["nasal"]["ms"],
        "dip": pytest.approx(6.0, abs=1.0),
        "clear": 1.0,
    }
    assert rep["clarity"] > 0.9 and rep["cuts"] == {"onsets": 0, "releases": 0}


def test_a_take_whose_consonants_do_not_stand_out_scores_lower():
    lyrics = ["あ", "な", "ら", "ま", "の", "る", "あ", "あ"]  # る あ: another vowel; あ あ: the same one again
    blurred, score = _take(lyrics, {})  # one unbroken tone: no syllable starts
    spoken, _ = _take(lyrics, {"な": 6.0, "ら": 6.0, "ま": 6.0, "の": 6.0, "る": 6.0, "あ": 4.0})
    a, b = dc.diction(blurred, score), dc.diction(spoken, score)
    assert a["clarity"] < 0.1 and b["clarity"] > 0.9
    assert a["kinds"]["nasal"]["dip"] < 1.0 and b["kinds"]["nasal"]["dip"] == pytest.approx(6.0, abs=1.0)
    assert a["kinds"]["repeat"]["n"] == 1 and b["kinds"]["repeat"]["dip"] == pytest.approx(4.0, abs=1.0)  # あ あ


def test_with_the_songs_plan_the_lengths_are_the_phonemes_own():
    from hinase_toki._audio import FT
    from hinase_toki._voice import PAD

    y, score = _take(["あ", "な", "さ"], {"な": 6.0, "さ": _hiss(0.06)})
    frames = lambda s: int(round(s / FT))  # noqa: E731
    durs = [frames(PAD), frames(0.25) - 4, 4, frames(0.25) - 5, 5, frames(0.25), frames(PAD)]
    phrase = types.SimpleNamespace(start=0.0, phonemes=["SP", "a", "n", "a", "s", "a", "SP"], durations=durs, _plan=1)
    rep = dc.diction(y, score, plan=types.SimpleNamespace(phrases=[phrase]))
    assert rep["timed"] == "plan"
    assert rep["kinds"]["nasal"]["ms"] == round(4 * FT * 1000) and rep["kinds"]["fricative"]["ms"] == round(
        5 * FT * 1000
    )
    assert rep["kinds"]["nasal"]["dip"] == pytest.approx(6.0, abs=1.5)


def test_a_chopped_onset_and_a_chopped_release_are_counted_and_a_sung_one_is_not():
    y = np.zeros(3 * SR, np.float32)
    tone = _vowel(0.5).astype(np.float32)
    fade = int(0.02 * SR)
    soft = tone.copy()
    soft[:fade] *= np.linspace(0, 1, fade)
    soft[-fade:] *= np.linspace(1, 0, fade)
    y[int(0.5 * SR) : int(0.5 * SR) + len(tone)] = soft
    assert dc.cuts(y) == {"onsets": 0, "releases": 0}
    y[int(1.5 * SR) : int(1.5 * SR) + len(tone)] = tone  # switched on and off at full level
    assert dc.cuts(y) == {"onsets": 1, "releases": 1}
    held, score = _take(["あ", "か", "た"], {"か": _stop(), "た": _stop(seed=3)})
    assert dc.cuts(held[int(0.1 * SR) : -int(0.1 * SR)])["onsets"] <= 2  # the take's own edges only
    assert dc.cuts(np.zeros(100)) == {"onsets": 0, "releases": 0}


# ---------------------------------------------------------------- the levels
def _dynamic_take(seed=5):
    """Sixteen soft low slow notes, a rest, thirty-two loud high quick ones, each note at its own asked level plus a
    little the score did not ask."""
    rng = np.random.default_rng(seed)
    verse = [N("ら", 57, 2, dyn=round(float(-6 + rng.uniform(-2, 2)), 1)) for _ in range(16)]
    chorus = [N("ら", 69, 1, dyn=round(float(rng.uniform(-2, 2)), 1)) for _ in range(32)]
    score = toki.Score([*verse, N.rest(4), *chorus], 240)
    parts = []
    for n in score:
        got = n.expr.get("dyn", 0.0) + rng.uniform(-0.3, 0.3)
        parts.append(_vowel(n.beats * BEAT, 0.2 * 10 ** (got / 20), n.midi or 57) * (n.midi is not None))
    return np.concatenate(parts).astype(np.float32), score


def test_evenness_reads_the_spread_the_sections_and_how_the_take_follows_the_score():
    y, score = _dynamic_take()
    rep = dc.evenness(y, score, sections=[(0, 32, "soft"), (32, 68, "out")])
    asked = np.array(list(dc.asked_levels(score).values()))
    assert rep["notes"] == 48 and rep["note_sd"] == pytest.approx(asked.std(), abs=0.3)
    assert rep["contrast"] == pytest.approx(6.0, abs=0.7) and rep["follows"] > 0.98
    assert rep["asked_sd"] == pytest.approx(asked.std(), abs=0.01)
    assert [s["kind"] for s in rep["sections"]] == ["soft", "out"] and rep["sections"][0]["level"] < 0
    flat = toki.Score([n.replace(dyn=None) for n in score], 240)
    none = dc.evenness(y, flat, sections=[(0, 32, "soft"), (32, 68, "out")])
    assert none["follows"] is None and none["brighter"] is None and none["note_sd"] == rep["note_sd"]
    assert dc.evenness(np.zeros(SR, np.float32), score)["notes"] == 0
    even = np.concatenate([_vowel(n.beats * BEAT, 0.2) * (n.midi is not None) for n in score]).astype(np.float32)
    assert dc.evenness(even, score, sections=[(0, 32, "soft"), (32, 68, "out")])["follows"] < 0.5


def test_brighter_is_the_tone_per_db_asked_at_one_pitch():
    from hinase_toki import _finish

    y, score = _dynamic_take()
    at, bright = 0, []
    for n in score:  # each note 0.5 dB brighter per dB it is asked louder
        size = int(n.beats * BEAT * SR)
        seg = y[at : at + size].astype(np.float64)
        bright.append(seg + (10 ** (0.5 * n.expr.get("dyn", 0.0) / 20) - 1) * _finish.shelf(seg))
        at += size
    rep = dc.evenness(np.concatenate(bright).astype(np.float32), score)
    assert rep["brighter"] == pytest.approx(0.5, abs=0.12)
    assert dc.evenness(y, score)["brighter"] == pytest.approx(0.0, abs=0.05)


def test_a_dynamics_curve_counts_in_what_is_asked():
    score = toki.Score([N("ら", 60, 4), N("ら", 60, 4, dyn=1.0)], 240)
    score.curves["dynamics"] = toki.Curve([(0.0, -3.0), (1.0, -3.0), (1.01, 2.0)], unit="dB")
    assert dc.asked_levels(score) == {0: -3.0, 1: 3.0}


# ---------------------------------------------------------------- through the mix
def test_the_voice_chain_keeps_the_dynamics_the_singing_means():
    y, score = _dynamic_take()
    parts = [(0, 32, "soft"), (32, 68, "out")]
    was = dc.evenness(y, score, sections=parts)
    mixed = mx.voice_chain(mx.polish(y))
    now = dc.evenness(mixed, score, sections=parts)
    assert now["contrast"] >= 0.8 * was["contrast"] and now["note_sd"] >= 0.8 * was["note_sd"]
    told = mx.intent(score, len(y))
    meant = dc.evenness(mx.voice_chain(mx.polish(y, intent=told), told), score, sections=parts)
    assert meant["contrast"] >= 0.9 * was["contrast"] and meant["follows"] >= now["follows"] - 0.01
    assert abs(float(np.abs(mixed).max()) - 1.0) < 1e-6  # still brought to full scale for the mix
    # toward one level, as the chain did until 17.0: the verse came up to the chorus
    flat = bm.compress(bm.level(bm.de_ess(mx.even_phrases(y))))
    assert dc.evenness(flat, score, sections=parts)["contrast"] < 0.5 * was["contrast"]
    kept = dc.compare(y, mixed, score)["kept"]
    assert kept["note_sd"] >= 0.8 and kept["contrast"] is not None


def test_ride_reads_the_slow_level_and_intent_the_scores():
    y, score = _dynamic_take()
    slow = bm.ride(y)
    assert len(slow) == len(y)
    verse, chorus = slow[int(1.0 * SR) : int(6.0 * SR)].mean(), slow[int(11.0 * SR) : int(16.0 * SR)].mean()
    assert chorus - verse == pytest.approx(6.0, abs=1.2)
    assert not bm.ride(np.zeros(SR, np.float32)).any() and len(bm.ride(np.zeros(10, np.float32))) == 10
    told = mx.intent(score, len(y))
    asked = dc.asked_levels(score)
    at = int((3 * 2 * BEAT + 0.25) * SR)  # inside the fourth note
    assert told[at] == pytest.approx(asked[3] - np.median(list(asked.values())), abs=0.05)
    assert not mx.intent(toki.Score([N("ら", 60, 1)], 120), 1000).any()  # a score that asks nothing
    late = mx.intent(score, len(y), offset=1.0)
    assert late[at + SR] == pytest.approx(told[at], abs=0.05)
    even = bm.riding(y, lambda x: x * 0.5)
    assert np.allclose(even, y * 0.5, atol=1e-4)  # what the work does not change comes back as it went in


def test_a_song_is_mixed_around_the_levels_its_performed_score_asks(tmp_path):
    from hinase_toki.song import _run_finish as rf
    from hinase_toki.song import spec as sp

    y, score = _dynamic_take()
    score.save(tmp_path / "s.txt")
    head = "score: s.txt\ntempo: 240\nband: {source: none}\n"
    (tmp_path / "song.yaml").write_text(head, encoding="utf-8")
    s = sp.load(tmp_path / "song.yaml")
    assert s.mix["levels"] == "score"
    meant = rf.meant_levels(s, tmp_path / "s.txt", len(y))
    assert meant is not None and np.allclose(meant, mx.intent(score, len(y)))
    flat = toki.Score([n.replace(dyn=None) for n in score], 240)  # sung plain: nothing asked, the voice's own level
    flat.save(tmp_path / "flat.txt")
    assert rf.meant_levels(s, tmp_path / "flat.txt", len(y)) is None
    (tmp_path / "song.yaml").write_text(head + "mix: {levels: voice}\n", encoding="utf-8")
    assert rf.meant_levels(sp.load(tmp_path / "song.yaml"), tmp_path / "s.txt", len(y)) is None  # as in 17.0
    (tmp_path / "song.yaml").write_text(head + "mix: {levels: loud}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mix.levels"):
        sp.load(tmp_path / "song.yaml")


def test_the_hall_steps_back_under_the_words():
    burst = np.concatenate([_vowel(0.4), np.zeros(int(0.03 * SR))])  # notes with closures of 30 ms between them
    v = np.concatenate([burst] * 8 + [np.zeros(SR)]).astype(np.float32)
    nothing = np.zeros(len(v))
    s = {
        "level": 1.0,
        "reverb": 0.3,
        "dip": 0.0,
        "wide": 0.0,
        "duck": 0.0,
        "loudness": -16.0,
        "ceiling": -1.0,
        "band_reverb": 0.0,
    }

    def closure(mix):
        mono = mix.mean(1)
        env = dc._env(mono, SR)[0]
        gaps = [env[int((k * 0.43 + 0.405) * 1000) : int((k * 0.43 + 0.425) * 1000)].min() for k in range(2, 7)]
        return float(np.percentile(env, 95) - np.mean(gaps))

    ducked, open_ = mx.mix(v, nothing, nothing, s), mx.mix(v, nothing, nothing, {**s, "reverb_duck": 0.0})
    assert closure(ducked) > closure(open_) + 2.0  # the closures are deeper with the hall stepped back
    tail = lambda m: float(np.abs(m[-int(0.7 * SR) : -int(0.3 * SR)]).mean())  # noqa: E731
    assert tail(ducked) > 0.7 * tail(open_)  # and it is back after the last word


# ---------------------------------------------------------------- toki check
def test_the_audit_reports_diction_and_dynamics(tmp_path, monkeypatch, capsys):
    lyrics = ["あ", "な", "ら", "か", "さ", "ま", "あ", "あ"]
    y, score = _take(lyrics, {"な": 6.0, "ら": 5.0, "か": _stop(), "さ": _hiss(), "ま": 1.0, "あ": 3.0})
    rep = au.audit(y, score)
    assert rep["diction"]["consonants"] == 7 and 0 < rep["diction"]["clarity"] < 1
    assert rep["dynamics"]["notes"] == 8 and rep["dynamics"]["follows"] is None
    json.dumps(rep)  # the whole report is plain data
    wav = write_wav(tmp_path / "take.wav", y)
    score.save(tmp_path / "take.txt")
    monkeypatch.setattr("sys.argv", ["toki check", str(wav), str(tmp_path / "take.txt"), "--chain"])
    au.main()
    out = capsys.readouterr().out
    assert "diction: clarity" in out and "nasal" in out and "plosive" in out and "cut onsets: 0, cut releases: 0" in out
    assert "dynamics: the notes' levels spread" in out and "after the mix's voice chain:" in out and "kept:" in out
    monkeypatch.setattr("sys.argv", ["toki check", str(wav), str(tmp_path / "take.txt"), "--chain", "--json"])
    au.main()
    told = json.loads(capsys.readouterr().out)
    assert set(told["chain"]) == {"after", "kept"} and told["diction"]["kinds"]["plosive"]["n"] == 1


def test_a_performed_take_is_measured_against_what_its_score_asks(performer):
    line = [N(ly, 60 + i % 5, 0.5) for i, ly in enumerate("かならとあくわてなすぼあらか")]
    song = performer.sing(toki.Score([*line, N.rest(2), *line], 120), feel="lead")
    score = song.plan.performance.score
    rep = au.audit(song.audio, score, plan=song.plan)
    assert rep["diction"]["timed"] == "plan" and rep["diction"]["cuts"] == {"onsets": 0, "releases": 0}
    assert rep["dynamics"]["follows"] > 0.9
    said = dc.lines(rep["diction"], rep["dynamics"])
    assert any("the take follows it" in ln for ln in said) and any(ln.startswith("diction:") for ln in said)


def test_a_note_asked_to_be_soft_is_not_faulted_as_too_quiet():
    levels = [0.0, 0.0, -24.0, 0.0, 0.0, 0.0]
    y = np.concatenate([_vowel(0.5) * 10 ** (lv / 20) for lv in levels]).astype(np.float32)
    notes = [N("ら", 57, 2) for _ in levels]
    assert au.audit(y, toki.Score(notes, 240))["notes"]["quiet"] == 1
    notes[2] = notes[2].replace(dyn=-20.0)
    rep = au.audit(y, toki.Score(notes, 240))
    assert rep["notes"]["quiet"] == 0 and rep["bad_notes"] == []
    notes[2] = notes[2].replace(dyn=-2.0)  # asked a little under, sung far under: still a fault
    assert au.audit(y, toki.Score(notes, 240))["notes"]["quiet"] == 1


def test_refine_reports_the_words_and_the_levels_of_the_take_it_kept(performer):
    line = [N(ly, 60 + i % 5, 0.5) for i, ly in enumerate("かならとあくわてなすぼあらか")]
    got = au.refine(performer, toki.Score([*line, N.rest(2), *line], 120), feel="lead", seeds=())
    rep = got.report
    assert rep["diction"]["timed"] == "plan" and rep["diction"]["consonants"] > 10
    assert rep["dynamics"]["follows"] > 0.9 and rep["dynamics"]["asked_sd"] > 1.0  # against the performed score
    assert all("fit" in n.expr and "art" in n.expr for n in got.score if n.midi is not None)
