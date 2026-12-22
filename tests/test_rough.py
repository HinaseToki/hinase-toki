"""Rough voices: only the vowels asked for are touched, the same seed gives the same sound, and each kind does to
a tone what it says (measured by hinase_toki.song.human)."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _rough
from hinase_toki._audio import HOP, SR
from hinase_toki.song import human

N = toki.Note
F0 = 330.0


def _voice_like(seconds=1.2, f0=F0):
    """A tone with twenty harmonics falling off and a little noise: enough of a voice to measure."""
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * k * f0 * t + k) / k**1.2 for k in range(1, 21))
    rng = np.random.default_rng(0)
    return (0.1 * y + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def _amount(y, kind, value, lo=0.0, hi=1.0):
    frames = len(y) // HOP
    row = np.zeros(frames)
    row[int(lo * frames) : int(hi * frames)] = value
    return {kind: row}


def _made(kind, value=1.0, seed=3):
    y = _voice_like()
    out = _rough.apply(y, np.full(len(y) // HOP, F0), _amount(y, kind, value), seed=seed)
    return y, out, human.roughness(out, 0.2, 1.0, f0=F0)


def test_nothing_asked_nothing_touched_and_only_the_frames_asked_for_change():
    y = _voice_like()
    f0 = np.full(len(y) // HOP, F0)
    assert _rough.apply(y, f0, {}) is y and _rough.apply(y, f0, _amount(y, "growl", 0.0)) is y
    out = _rough.apply(y, f0, _amount(y, "growl", 1.0, 0.5, 0.75))
    a, b = int(0.5 * len(y)), int(0.75 * len(y))
    assert np.array_equal(out[: a - 2 * HOP], y[: a - 2 * HOP]) and np.array_equal(out[b + 2 * HOP :], y[b + 2 * HOP :])
    assert not np.allclose(out[a:b], y[a:b], atol=1e-3) and out.dtype == y.dtype and len(out) == len(y)


def test_the_same_seed_is_the_same_sound_and_another_seed_another():
    one, two, other = _made("hoarse", seed=3)[1], _made("hoarse", seed=3)[1], _made("hoarse", seed=4)[1]
    assert np.array_equal(one, two) and not np.array_equal(one, other)


def test_each_kind_does_what_it_says():
    clean = human.roughness(_voice_like(), 0.2, 1.0, f0=F0)
    assert clean["jitter"] < human.ROUGH["jitter_clean"] and clean["shimmer"] < human.ROUGH["shimmer_clean"]
    assert clean["hnr"] > human.ROUGH["hnr_clean"]
    hoarse, breathy, growl = _made("hoarse")[2], _made("breathy")[2], _made("growl")[2]
    # hoarse: cycle-to-cycle jitter and shimmer well past what a clean voice has
    assert hoarse["jitter"] > 2 * human.ROUGH["jitter_clean"] and hoarse["shimmer"] > 2 * human.ROUGH["shimmer_clean"]
    # breathy: noise between the harmonics; the period stays far steadier than a hoarse voice's
    assert breathy["hnr"] < clean["hnr"] - 5 and breathy["jitter"] < hoarse["jitter"]
    # growl: sub-harmonics halfway between the harmonics and a rough modulation of the level
    assert growl["sub"] > clean["sub"] + 15 and growl["modulation"] > 5 * clean["modulation"] + 0.05
    scream = _made("scream")[2]
    assert scream["hnr"] < breathy["hnr"] and scream["sub"] > clean["sub"] + 15


def test_shout_drives_the_harmonics_and_is_brighter_and_a_little_louder():
    y, out, got = _made("shout")
    spec = lambda x: np.abs(np.fft.rfft(x[int(0.2 * SR) : int(1.0 * SR)])) ** 2  # noqa: E731
    f = np.fft.rfftfreq(int(1.0 * SR) - int(0.2 * SR), 1 / SR)
    top = lambda x: spec(x)[(f > 3000) & (f < 8000)].sum() / spec(x)[f < 1500].sum()  # noqa: E731
    assert top(out) > 1.3 * top(y)
    rms = lambda x: float(np.sqrt(np.mean(x[int(0.2 * SR) : int(1.0 * SR)] ** 2)))  # noqa: E731
    assert 1.1 < rms(out) / rms(y) < 1.6
    assert got["hnr"] > 15  # harmonics, not noise: the words stay


def test_fry_is_pulses_far_under_the_pitch_at_the_edges_of_a_note():
    y = _voice_like(1.6)
    frames = len(y) // HOP
    amount = _rough.fry_edges(np.ones(frames), [(0, frames)])
    assert amount[0] == 1.0 and amount[frames // 2] == 0.0 and amount[-1] == 1.0  # the start and the end only
    out = _rough.apply(y, np.full(frames, F0), {"fry": amount}, seed=1)
    middle = slice(int(0.5 * SR), int(1.0 * SR))
    assert np.array_equal(out[middle], y[middle])
    env = np.abs(out[: int(0.08 * SR)])
    k = int(SR / 400)
    env = np.convolve(env, np.ones(k) / k, "same")
    assert env.max() > 4 * np.percentile(env, 20)  # pulses with gaps between them, not a tone
    short = _rough.fry_edges(np.ones(12), [(0, 12)])
    assert short.min() == 1.0  # a note too short for a start and an end: all of it


def test_levels_stay_what_they_were():
    for kind in ("breathy", "hoarse", "growl", "scream"):
        y, out, _ = _made(kind)
        a, b = int(0.2 * SR), int(1.0 * SR)
        ratio = float(np.sqrt(np.mean(out[a:b] ** 2)) / np.sqrt(np.mean(y[a:b] ** 2)))
        assert 0.8 < ratio < 1.35, (kind, ratio)
        assert np.abs(out).max() < 4 * np.abs(y).max()


def test_a_kind_is_a_name_or_its_number_and_the_score_reads_and_writes_the_name(tmp_path):
    assert [_rough.code(k) for k in _rough.TYPES] == [1, 2, 3, 4, 5, 6] and _rough.name(4.0) == "growl"
    with pytest.raises(ValueError, match="one of breathy"):
        _rough.code("loud")
    n = N("か", "A4", 1, rough=0.6, rough_type="growl")
    assert n.expr["rough_type"] == 4.0 and N("か", "A4", 1, rough_type=4) == N("か", "A4", 1, rough_type="growl")
    with pytest.raises(toki.ScoreError, match="rough_type"):
        N("か", "A4", 1, rough_type="loud")
    toki.Score([n, N("ら", "A4", 1, rough=0.2)], 120).save(tmp_path / "s.txt")
    text = (tmp_path / "s.txt").read_text(encoding="utf-8")
    assert "rough=0.6 rough_type=growl" in text
    assert list(toki.Score.load(tmp_path / "s.txt")) == [n, N("ら", "A4", 1, rough=0.2)]
    (tmp_path / "bad.txt").write_text("tempo: 120\nか A4 1 rough_type=loud\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match="line 2"):
        toki.Score.load(tmp_path / "bad.txt")
    project = toki.Score([n], 120)
    project.curves["roughness"] = toki.Curve([(0.0, 0.3)])
    project.save(tmp_path / "p.toki.yaml")
    back = toki.Score.load(tmp_path / "p.toki.yaml")
    assert list(back) == [n] and back.curves["roughness"] == project.curves["roughness"]


def test_a_rough_note_changes_its_vowel_and_leaves_the_rest_of_the_song(voice):
    assert {"rough", "rough_type", "roughness"} <= voice.info.controls
    notes = [N("か", "A4", 2), N("ら", "C5", 2), N.rest(2), N("と", "A4", 2)]
    clean = voice.sing(toki.Score(notes, 120))
    rough = voice.sing(toki.Score([notes[0], notes[1].replace(rough=0.8, rough_type="growl"), *notes[2:]], 120))
    assert np.array_equal(rough.phrases[1].wav, clean.phrases[1].wav)  # the other phrase: sample for sample
    a, b = (int((0.3 + t) * SR) for t in (0.0, 0.9))  # か, in the same phrase as the rough ら
    assert np.array_equal(rough.phrases[0].wav[a:b], clean.phrases[0].wav[a:b])
    c, d = (int((0.3 + t) * SR) for t in (1.3, 1.9))
    assert not np.allclose(rough.phrases[0].wav[c:d], clean.phrases[0].wav[c:d], atol=1e-3)
    again = voice.sing(toki.Score([notes[0], notes[1].replace(rough=0.8, rough_type="growl"), *notes[2:]], 120))
    assert np.array_equal(again.audio, rough.audio)
    none = voice.sing(toki.Score([notes[0], notes[1].replace(rough=0.0), *notes[2:]], 120))
    assert np.array_equal(none.audio, clean.audio)


def test_a_roughness_curve_is_rough_on_the_vowels_it_covers(voice):
    notes = [N("か", "A4", 2), N.rest(2), N("ら", "C5", 2)]
    clean = voice.sing(toki.Score(notes, 120))
    score = toki.Score(notes, 120)
    score.curves["roughness"] = toki.Curve([(1.9, 0.0), (2.0, 0.7), (4.0, 0.7)], interp="step")
    rough = voice.sing(score)
    assert np.array_equal(rough.phrases[0].wav, clean.phrases[0].wav)  # before the curve begins
    assert not np.allclose(rough.phrases[1].wav, clean.phrases[1].wav, atol=1e-3)
    amounts = voice._engine.roughness(rough.plan.phrases[1]._plan)
    assert amounts == {}  # the engine's own lanes are the plan's: asked through the plan's voice
    from hinase_toki import plan as _plan

    got = _plan._voice_for(voice._engine, rough.plan.phrases[1], rough.plan).roughness(rough.plan.phrases[1]._plan)
    assert got["hoarse"].max() == pytest.approx(0.7) and got["growl"].max() == 0.0
    ph, durs = rough.plan.phrases[1]._plan.ph, rough.plan.phrases[1]._plan.durs
    pos = 0
    for p, d in zip(ph, durs):
        if p in ("SP", "AP", "r"):
            assert got["hoarse"][pos : pos + d].max() == 0.0  # rests, breaths and consonants: never
        pos += d


def test_rough_len_keeps_the_rough_voice_to_the_note_s_first_seconds(voice):
    from hinase_toki._audio import FT
    from hinase_toki._text import SUNG

    notes = [N("か", "A4", 2, rough=0.8, rough_len=0.3), N("ら", "A4", 2, rough=0.8), N.rest(2)]
    quiet = toki.SingOptions(breaths="none")
    pl = voice.plan(toki.Score(notes, 120), options=quiet).phrases[0]._plan
    got = voice._engine.roughness(pl)["hoarse"]
    all_along = toki.Score([notes[0].replace(rough_len=None), *notes[1:]], 120)
    whole = voice._engine.roughness(voice.plan(all_along, options=quiet).phrases[0]._plan)
    spans, pos = {}, 0
    for p, d, k in zip(pl.ph, pl.durs, pl.ph_note):
        if p in SUNG:
            spans[k] = (pos, pos + d)
        pos += d
    (a, b), (c, d) = spans[1], spans[2]
    t = (np.arange(a, b)) * FT - a * FT
    assert np.allclose(got[a:b][t <= 0.3 - 0.04 - FT], whole["hoarse"][a:b][t <= 0.3 - 0.04 - FT])  # as rough as asked
    assert got[a:b][t <= 0.2].max() == pytest.approx(0.8, abs=0.01)
    assert np.all(got[a:b][t >= 0.3] == 0)  # then clean
    eased = got[a:b][(t > 0.26) & (t < 0.3)]
    assert len(eased) >= 2 and np.all(np.diff(eased) < 0) and 0 < eased[-1] < eased[0] < 0.8  # over 40 ms, no step
    assert np.array_equal(got[c:d], whole["hoarse"][c:d])  # the note beside it is rough all along
    # sung: the note's later part is the clean take's, its start is not
    clean = voice.sing(toki.Score([notes[0].replace(rough=None, rough_len=None), *notes[1:]], 120), options=quiet)
    short = voice.sing(toki.Score(notes, 120), options=quiet)
    lo, hi = (a + int(0.1 / FT)) * HOP, (a + int(0.2 / FT)) * HOP
    late = slice((a + int(0.4 / FT)) * HOP, (b - 2) * HOP)
    assert not np.allclose(short.phrases[0].wav[lo:hi], clean.phrases[0].wav[lo:hi], atol=1e-3)
    assert np.allclose(short.phrases[0].wav[late], clean.phrases[0].wav[late], atol=1e-4)


def test_a_rough_len_of_zero_is_no_rough_voice_and_no_key_changes_nothing(voice, monkeypatch):
    from hinase_toki import _voice
    from hinase_toki._curves import phoneme_curve

    notes = [N("か", "A4", 2, rough=0.8, rough_len=0), N.rest(2)]
    assert voice._engine.roughness(voice.plan(toki.Score(notes, 120)).phrases[0]._plan) == {}
    # no key: the window is never made, and the rough voice is the notes' `rough` on their vowels, all along
    keyless = [
        N("か", "A4", 2, rough=0.8),
        N("ら", "A4", 2, rough=0.5, rough_type="growl"),
        N("と", "A4", 2),
        N.rest(2),
    ]
    pl = voice.plan(toki.Score(keyless, 120)).phrases[0]._plan

    def never(*a, **k):
        raise AssertionError("read without its key")

    monkeypatch.setattr(_voice, "head_window", never)
    got = voice._engine.roughness(pl)
    whole = phoneme_curve(pl.ph, pl.durs, pl.ph_note, pl.notes, "rough", True)
    kind = np.concatenate([np.full(d, pl.notes[k].lyric) for d, k in zip(pl.durs, pl.ph_note)])
    assert np.array_equal(got["hoarse"], np.where(kind == "か", whole, 0.0)) and got["hoarse"].max() == 0.8
    assert np.array_equal(got["growl"], np.where(kind == "ら", whole, 0.0)) and got["growl"].max() == 0.5
    assert not any(got[k].any() for k in got if k not in ("hoarse", "growl"))
    # and a rough_len longer than the note is the same as none
    long = [keyless[0].replace(rough_len=99), *keyless[1:]]
    monkeypatch.undo()
    same = voice._engine.roughness(voice.plan(toki.Score(long, 120)).phrases[0]._plan)
    assert all(np.array_equal(same[k], got[k]) for k in got)
