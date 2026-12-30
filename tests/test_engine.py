"""The engine: pure steps, and a whole render with stand-in graphs."""

import json

import numpy as np
import pytest

import _en as en

FT = en.FT


# ---------------------------------------------------------------- score
def test_score_lines_carry_expression(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("か A4 1 vib=0.4 dyn=-3\n- 0 0.5\nぜ C5 0.25 br=2 cents=-20 scoop=1\n", encoding="utf-8")
    rows = en.read_score(f)
    assert [(n.lyric, n.midi, n.beats) for n in rows] == [("か", 69, 1.0), ("", None, 0.5), ("ぜ", 72, 0.25)]
    assert rows[0].expr == {"vib": 0.4, "dyn": -3.0} and rows[2].expr == {"br": 2.0, "cents": -20.0, "scoop": 1.0}


def test_unknown_expression_is_named_in_the_error(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("か A4 1 wobble=1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1.*wobble"):
        en.read_score(f)


def _notes(*rows):
    return [en.Note(l, m, b) for l, m, b in rows]


def test_phrases_keep_expression_and_breathe():
    ns = _notes(("か", 69, 1), ("", None, 0.5), ("ぜ", 71, 1), ("", None, 2), ("に", 69, 1))
    ns[0].expr["dyn"] = -2.0
    segs, total = en.phrases(ns, beat=0.5)
    assert len(segs) == 2 and total == 5.5
    assert segs[0][1][1].lyric == "か" and segs[0][1][1].expr == {"dyn": -2.0}
    assert segs[0][1][0].lyric == "AP"


def test_long_phrase_is_cut_at_an_inner_rest_near_its_middle():
    rows = []
    for k in range(40):
        rows.append(("ら", 69, 1))
        if k % 10 == 9:
            rows.append(("", None, 0.4))
    segs, _ = en.phrases(_notes(*rows), beat=0.5, max_seconds=12)
    assert len(segs) > 1
    for start, notes in segs:
        assert sum(n.beats for n in notes) * 0.5 <= 12.5
    # nothing sung is lost or moved
    onsets = []
    for start, notes in segs:
        t = start
        for n in notes:
            if n.midi is not None:
                onsets.append(round(t, 6))
            t += n.beats
    want, t = [], 0.0
    for l, m, b in rows:
        if m is not None:
            want.append(round(t, 6))
        t += b
    assert onsets == want


def test_phrase_without_rests_is_left_whole():
    segs, _ = en.phrases(_notes(*[("ら", 69, 1)] * 60), beat=0.5, max_seconds=12)
    assert len(segs) == 1


# ---------------------------------------------------------------- durations
def test_every_phoneme_keeps_a_frame_when_there_is_room():
    d = en.scale_durations([100.0, 0.01], 10)
    assert sum(d) == 10 and min(d) >= 1
    d = en.scale_durations([0.001, 50.0, 0.001, 0.001], 6)
    assert sum(d) == 6 and min(d) >= 1
    assert sum(en.scale_durations([1, 1, 1], 2)) == 2 and min(en.scale_durations([1, 1, 1], 2)) >= 0


def test_vowel_keeps_its_share_of_a_short_note_when_asked():
    """A 0.18 s note whose next consonant came out long (here 12 of 15 frames): with vowel_share the vowel gets
    at least that share of the word back from the consonant; without it nothing changes."""
    ph, words = ["a", "s", "o"], [["a", "s"], ["o"]]
    d = [3, 12, 10]
    assert en.clamp_durations(ph, d, words) == en.clamp_durations(ph, d, words, vowel_share=None)
    out = en.clamp_durations(ph, d, words, vowel_share=0.46)
    assert sum(out[:2]) == 15 and out[0] >= 0.46 * 15 and out[1] >= round(en.MIN_DUR["s"] / FT)
    assert out[2] == 10


def test_vowel_share_never_takes_a_consonant_below_its_minimum():
    ph, words = ["a", "k"], [["a", "k"]]
    out = en.clamp_durations(ph, [2, 5], words, vowel_share=0.9)
    assert out[1] >= round(en.MIN_DUR["k"] / FT) and sum(out) == 7


# ---------------------------------------------------------------- pitch
def test_note_off_by_half_a_semitone_is_centred_and_vibrato_kept():
    n = 100
    vib = 0.2 * np.sin(2 * np.pi * 5.5 * np.arange(n) * FT)
    out = en.center_notes((69 + 0.5 + vib)[None].astype("float32"), [n], [69])
    core = out[0, 30:80]
    assert abs(np.median(core) - 69) < 0.12 and core.std() > 0.1


def test_long_flat_note_gets_a_late_vibrato_and_a_short_one_does_not():
    long, short = 100, 30  # 1.16 s, 0.35 s
    p = np.full((1, long + short), 69, "float32")
    out = en.add_vibrato(p, [long, short], [en.Note("ら", 69, 1), en.Note("ら", 69, 1)])
    assert abs(out[0, :20] - 69).max() < 0.02 and out[0, 45:85].std() > 0.05
    assert abs(out[0, long:] - 69).max() < 1e-6


def test_vibrato_the_model_already_sings_is_left_alone():
    n = 120
    p = (69 + 0.3 * np.sin(2 * np.pi * 5.5 * np.arange(n) * FT))[None].astype("float32")
    assert np.allclose(en.add_vibrato(p, [n], [en.Note("ら", 69, 1)]), p)


def test_expression_vibrato_depth_zero_turns_it_off_and_a_value_sets_it():
    p = np.full((1, 100), 69, "float32")
    assert np.allclose(en.add_vibrato(p, [100], [en.Note("ら", 69, 1, {"vib": 0.0})]), p)
    deep = en.add_vibrato(p, [100], [en.Note("ら", 69, 1, {"vib": 0.6})])
    assert 0.45 < abs(deep[0] - 69).max() <= 0.61


def test_detune_scoop_and_fall_shape_the_note():
    p = np.full((1, 100), 69, "float32")
    out = en.shape_pitch(p, [100], [en.Note("ら", 69, 1, {"cents": 30, "scoop": 2, "fall": 1})])
    assert out[0, 0] < 68 and abs(out[0, 50] - 69.3) < 0.02 and out[0, -1] < 69


def test_attack_brings_a_late_note_onto_its_pitch_in_time_and_leaves_the_rest_alone():
    k = int(0.25 / FT)  # the model reaches the note a quarter second late
    p = np.full((1, 200), 69, "float32")
    p[0, :100] = 67
    p[0, 100 : 100 + k] = np.linspace(67.2, 68.8, k)
    p[0, 100 + k :] += 0.1 * np.sin(np.arange(100 - k) / 3)  # its own small movement in the steady part
    notes = [en.Note("ら", 67, 1), en.Note("い", 69, 1)]
    out = en.steady_notes(p, [100, 100], notes, attack=0.08, hold=None)
    t = np.arange(100) * FT
    dev = 69 - out[0, 100:]
    assert abs(out[0, 100] - p[0, 100]) < 1e-6  # the glide still starts where the model started it
    assert (dev[t >= 0.08] <= 0.3 + 1e-6).all()  # on the note (within .3) after the attack
    assert np.allclose(out[0, 100 + k :], p[0, 100 + k :])  # the steady part and the first note: untouched
    assert np.allclose(out[0, :100], p[0, :100])
    assert np.abs(np.diff(out[0, 100:])).max() < 0.6  # no jump
    assert np.allclose(en.steady_notes(p, [100, 100], notes, attack=None, hold=None), p)


def test_hold_keeps_a_phrase_end_from_falling_into_the_rest_and_only_there():
    p = np.full((1, 200), 69, "float32")
    p[0, 70:120] = np.linspace(69, 65, 50)  # falls from the note's last .35 s into the rest
    p[0, 120:] = 65
    notes = [en.Note("ら", 69, 1), en.Note("", None, 1)]
    out = en.steady_notes(p, [100, 100], notes, attack=None, hold=0.5)
    fall = 69 - out[0, 70:120]  # (the release: up to .3 s into the rest)
    assert fall.max() < 0.5 + 0.25 * 3.5 + 1e-3  # at most a quarter of the fall past half a semitone
    assert (fall <= 69 - p[0, 70:120] + 1e-6).all()  # only ever raised
    assert np.allclose(out[0, :60], p[0, :60])
    inner = [en.Note("ら", 69, 1), en.Note("い", 65, 1)]  # a note that falls into the next note: a melody, kept
    assert np.allclose(en.steady_notes(p, [100, 100], inner, attack=None, hold=0.5), p)


CURVE_PH, CURVE_DURS, CURVE_OWN = ["SP", "r", "a", "k", "a", "SP"], [5, 3, 6, 3, 6, 5], [0, 1, 1, 2, 2, 3]


def _curve_notes(**expr):
    return [
        en.Note("", None, 1),
        en.Note("ら", 69, 1, dict(expr.get("ra", {}))),
        en.Note("か", 69, 1, dict(expr.get("ka", {}))),
        en.Note("", None, 1),
    ]


def test_breath_reaches_the_notes_own_vowel_and_no_consonant():
    br = en.phoneme_curve(CURVE_PH, CURVE_DURS, CURVE_OWN, _curve_notes(ra={"br": -10}), "br", vowels_only=True, ramp=0)
    assert len(br) == 28 and (br[8:14] == -10).all() and (br[:8] == 0).all() and (br[14:] == 0).all()


def test_dynamics_follow_the_note_a_consonant_belongs_to():
    dyn = en.phoneme_curve(CURVE_PH, CURVE_DURS, CURVE_OWN, _curve_notes(ka={"dyn": -6}), "dyn", ramp=0)
    assert (dyn[14:23] == -6).all() and (dyn[:14] == 0).all() and (dyn[23:] == 0).all()


def test_dynamics_gain_follows_the_notes_smoothly():
    db = en.phoneme_curve(
        ["a", "a"], [50, 50], [0, 1], [en.Note("ら", 69, 1, {"dyn": -6}), en.Note("ら", 69, 1)], "dyn"
    )
    g = en.dynamics_gain(db)
    assert abs(g[10] - 10 ** (-6 / 20)) < 0.02 and abs(g[-10] - 1) < 0.02
    assert np.abs(np.diff(g)).max() < 0.05 and len(g) == 100 * 512


# ---------------------------------------------------------------- a whole render with stand-in graphs
class FakeSession:
    """Answers like the exported graphs: the pitch asked for, a quiet breath, a tone for the waveform."""

    calls = []

    def __init__(self, path):
        self.kind = path.name.split(".")[0]

    def run(self, _, f):
        FakeSession.calls.append((self.kind, f))
        if self.kind == "linguistic":
            n = f["tokens"].shape[1]
            return [np.zeros((1, n, 4), "float32"), np.zeros((1, n), bool)]
        if self.kind == "dur":
            return [np.ones((1, f["ph_midi"].shape[1]), "float32")]
        if self.kind == "pitch":
            return [f["pitch"] + 0.6]  # sung 60 cents sharp
        if self.kind == "variance":
            return [np.full(f["pitch"].shape, -20, "float32")] * 3
        if self.kind == "acoustic":
            return [np.zeros((1, f["f0"].shape[1], 128), "float32")]
        n = f["f0"].shape[1] * 512
        hz = np.repeat(f["f0"][0], 512)
        return [(0.3 * np.sin(2 * np.pi * np.cumsum(hz) / 44100))[None].astype("float32")]


@pytest.fixture
def voice(tmp_path):
    for d, names in (
        ("acoustic", ["acoustic.onnx"]),
        ("vocoder", ["vocoder.onnx"]),
        (
            "variance",
            ["linguistic.x.linguistic.onnx", "dur.x.dur.onnx", "pitch.x.pitch.onnx", "variance.x.variance.onnx"],
        ),
    ):
        (tmp_path / d).mkdir()
        for n in names:
            (tmp_path / d / n).write_bytes(b"")
    ids = {p: i for i, p in enumerate(["AP", "SP", "cl", "N", "a", "k", "z", "e", "r", "t", "o"])}
    (tmp_path / "acoustic" / "x.phonemes.json").write_text(json.dumps(ids), encoding="utf-8")
    (tmp_path / "acoustic" / "dictionary-ja.txt").write_text(
        "か\tk a\nぜ\tz e\nら\tr a\nと\tt o\nあ\ta\n", encoding="utf-8"
    )
    FakeSession.calls = []
    return en.Voice(tmp_path, session=FakeSession)


def test_render_places_phrases_at_their_times(voice):
    ns = _notes(("", None, 4), ("か", 69, 2), ("", None, 4), ("ぜ", 72, 2))
    out = en.render(voice, ns, tempo=120)
    sr, y = en.SR, np.abs(out.audio)
    assert y[: int(1.3 * sr)].max() < 1e-4 < 0.1 < y[int(2.1 * sr) : int(2.9 * sr)].max()
    assert y[int(3.6 * sr) : int(4.4 * sr)].max() < 1e-4 and y[int(5.1 * sr) : int(5.9 * sr)].max() > 0.1
    assert [round(p.start, 3) for p in out.phrases] == [
        pytest.approx(2.0 - 0.35, abs=1e-3),
        pytest.approx(5.0 - 0.35, abs=1e-3),
    ]


def test_render_with_attack_and_hold_sings_the_same_notes(voice):
    ns = _notes(("", None, 2), ("か", 69, 2), ("ら", 72, 2), ("", None, 4))
    plain = en.render(voice, ns, tempo=120, options=en.Options(vibrato=False))
    held = en.render(voice, ns, tempo=120, options=en.Options(vibrato=False, attack=0.08, hold=0.5))
    assert len(held.audio) == len(plain.audio) and np.isfinite(held.audio).all()


def test_hold_late_keeps_the_vibrato_too_and_changes_nothing_without_hold(voice):
    """The old order put the hold on a line that had its vibrato, and cut the vibrato's lower half; the hold
    knows a vibrato from a fall now, so the order no longer matters to it."""
    ns = _notes(("", None, 2), ("か", 69, 2), ("ら", 72, 4), ("", None, 4))
    f0 = lambda o: [f for k, f in FakeSession.calls if k == "acoustic"][-1]["f0"][0].copy()
    en.render(voice, ns, tempo=120, options=en.Options(hold=0.0))
    first = f0(None)
    en.render(voice, ns, tempo=120, options=en.Options(hold=0.0, hold_late=True))
    late = f0(None)
    assert first.shape == late.shape and np.abs(1200 * np.log2(first / late)).max() < 5
    en.render(voice, ns, tempo=120, options=en.Options())
    plain = f0(None)
    en.render(voice, ns, tempo=120, options=en.Options(hold_late=True))
    assert np.allclose(plain, f0(None))  # without attack/hold the order changes nothing


def test_render_sings_in_tune_even_if_the_model_is_sharp(voice):
    out = en.render(voice, _notes(("か", 69, 4)), tempo=120, options=en.Options(vibrato=False))
    f0 = [f for k, f in FakeSession.calls if k == "acoustic"][0]["f0"][0]
    mid = f0[len(f0) // 2]
    assert abs(1200 * np.log2(mid / 440)) < 10
    assert out.phrases[0].ph[:3] == ["SP", "AP", "k"]


def test_small_tsu_long_mark_and_unknown_kana(voice):
    assert voice.kana_phonemes("らっ") == ["r", "a", "cl"]
    assert voice.kana_phonemes("かー") == ["k", "a", "a"]
    assert voice.kana_phonemes("ー", prev_vowel="o") == ["o"]
    with pytest.raises(ValueError, match="ぬ"):
        voice.kana_phonemes("ぬ")


def test_breath_expression_reaches_the_acoustic_model(voice):
    ns = _notes(("ら", 69, 2), ("ら", 69, 2))
    ns[1].expr["br"] = 5.0
    en.render(voice, ns, tempo=60)
    f = [f for k, f in FakeSession.calls if k == "acoustic"][0]
    b = f["breathiness"][0]
    assert b.max() == pytest.approx(-15, abs=0.1) and np.median(b[: len(b) // 3]) == pytest.approx(-20, abs=0.1)


def test_seed_is_given_before_the_graphs_load(tmp_path, voice, monkeypatch):
    seen = []
    monkeypatch.setattr("hinase_toki._voice._set_seed", lambda s: seen.append(s))
    en.Voice(voice.dir, session=FakeSession, seed=7)
    assert seen == [7]


def _fake_voice_dir(root, acoustic_bin0=0.0):
    for d, names in (
        ("acoustic", ["acoustic.onnx"]),
        ("vocoder", ["vocoder.onnx"]),
        (
            "variance",
            ["linguistic.x.linguistic.onnx", "dur.x.dur.onnx", "pitch.x.pitch.onnx", "variance.x.variance.onnx"],
        ),
    ):
        (root / d).mkdir(parents=True)
        for n in names:
            (root / d / n).write_bytes(b"")
    ids = {p: i for i, p in enumerate(["AP", "SP", "cl", "N", "a", "k", "z", "e", "r", "t", "o"])}
    (root / "acoustic" / "x.phonemes.json").write_text(json.dumps(ids), encoding="utf-8")
    (root / "acoustic" / "dictionary-ja.txt").write_text(
        "か\tk a\nぜ\tz e\nら\tr a\nと\tt o\nあ\ta\n", encoding="utf-8"
    )
    return root


class TaggedSession(FakeSession):
    """FakeSession that also says which voice folder it belongs to; its acoustic graph can answer a set level."""

    bin0 = {}

    def __init__(self, path):
        super().__init__(path)
        self.owner = path.parent.parent.name

    def run(self, _, f):
        FakeSession.calls.append((f"{self.owner}:{self.kind}", f))
        if self.kind == "pitch" and self.owner == "melody":
            return [f["pitch"] - 0.4]
        if self.kind == "acoustic":
            m = np.zeros((1, f["f0"].shape[1], 128), "float32")
            m[..., 0] = TaggedSession.bin0.get(self.owner, 0.0)
            return [m]
        out = super().run(_, f)
        FakeSession.calls.pop()  # recorded once, under its tagged name
        return out


def test_a_song_without_notes_says_so(voice):
    with pytest.raises(ValueError, match="no notes"):
        en.render(voice, _notes(("", None, 4)), tempo=120)


# ---------------------------------------------------------------- tools on top of it
# ---------------------------------------------------------------- controls an export may offer
def _with_controls(voice):
    (voice.dir / "acoustic" / "dsconfig.yaml").write_text(
        "use_key_shift_embed: true\nuse_speed_embed: true\nuse_tension_embed: true\nuse_energy_embed: false\n",
        encoding="utf-8",
    )
    (voice.dir / "variance" / "dsconfig.yaml").write_text(
        "predict_energy: true\npredict_breathiness: true\npredict_voicing: true\npredict_tension: true\n",
        encoding="utf-8",
    )

    class Four(FakeSession):
        def run(self, n, f):
            out = super().run(n, f)
            return out + [np.zeros_like(out[0])] if self.kind == "variance" else out

    return en.Voice(voice.dir, session=Four)


def test_gender_and_tension_reach_a_model_that_has_them(voice):
    v = _with_controls(voice)
    ns = _notes(("ら", 69, 2), ("ら", 69, 2))
    ns[1].expr.update(gen=0.5, ten=3.0)
    en.render(v, ns, tempo=60)
    calls = dict(FakeSession.calls)
    f = calls["acoustic"]
    assert f["gender"][0].max() == pytest.approx(0.5) and f["gender"][0][0] == 0
    assert f["tension"][0].max() == pytest.approx(3.0) and (f["velocity"] == 1).all()
    assert calls["variance"]["retake"].shape[2] == 4 and "tension" in calls["variance"]


def test_controls_the_model_lacks_are_not_sent_and_reported_once(voice, caplog):
    ns = _notes(("ら", 69, 2), ("ら", 69, 2))
    ns[0].expr["gen"] = ns[1].expr["gen"] = 0.5
    en.render(voice, ns, tempo=60)
    f = [f for k, f in FakeSession.calls if k == "acoustic"][0]
    assert "gender" not in f and "tension" not in f
    assert sum("gen" in r.getMessage() for r in caplog.records) == 1


def test_fast_notes_get_the_speed_input_long_ones_keep_one():
    nf = [round(0.1 / en.FT), round(0.5 / en.FT), round(0.05 / en.FT)]
    v = en.fast_velocity(nf, 1.6)[0]
    assert v.shape == (sum(nf),)
    assert v[0] == pytest.approx(min(1.6, en.FAST_NOTE / (nf[0] * en.FT)))
    assert v[nf[0]] == 1.0 and v[-1] == pytest.approx(1.6)


def test_voice_run_adds_up_time_per_graph(voice):
    en.render(voice, _notes(("か", 69, 2)), tempo=120)
    assert set(voice.timing) >= {"linguistic", "dur", "pitch", "variance", "acoustic", "vocoder"}
    assert all(t >= 0 for t in voice.timing.values())


def test_r_h_z_j_f_keep_an_audible_length():
    for c, sec in (("r", 0.03), ("h", 0.05), ("z", 0.05), ("j", 0.05), ("f", 0.05)):
        d = en.clamp_durations(["a", c, "a"], [30, 1, 30], [["a", c], ["a"]])
        assert d[1] >= max(1, round(sec / en.FT)), c


def test_breath_smoothing_never_spills_into_a_consonant():
    br = en.phoneme_curve(CURVE_PH, CURVE_DURS, CURVE_OWN, _curve_notes(ra={"br": -10}), "br", vowels_only=True)
    assert (br[5:8] == 0).all() and (br[14:17] == 0).all() and br[8:14].min() < -5


def test_sing_phrase_is_plan_then_voice(voice):
    ns = _notes(("か", 69, 2), ("ら", 72, 2))
    a = voice.sing_phrase(ns, 0.5, en.Options())
    p = voice.plan_phrase(ns, 0.5, en.Options())
    b = voice.voice_phrase(p, en.Options())
    assert np.array_equal(a.wav, b.wav) and a.ph == b.ph == p.ph and a.durs == p.durs


def test_a_kept_plan_is_voiced_again_without_the_variance_graphs(voice):
    p = voice.plan_phrase(_notes(("か", 69, 2)), 0.5, en.Options())
    FakeSession.calls = []
    voice.voice_phrase(p, en.Options())
    assert [k for k, _ in FakeSession.calls] == ["acoustic", "vocoder"]


def test_each_voice_loads_its_graphs_with_its_own_seed(tmp_path, monkeypatch):
    """The seed is process-wide: voices made one after another must not all sing with the last one's."""
    seeds = []
    monkeypatch.setattr("hinase_toki._voice._set_seed", seeds.append)
    made = []

    class Rec(FakeSession):
        def __init__(self, path):
            super().__init__(path)
            made.append((path.parent.parent.name, seeds[-1]))

    a = en.Voice(_fake_voice_dir(tmp_path / "a"), session=Rec, seed=1)
    b = en.Voice(_fake_voice_dir(tmp_path / "b"), session=Rec, seed=2)
    a.sing_phrase(_notes(("か", 69, 2)), 0.5, en.Options(vibrato=False))
    b.sing_phrase(_notes(("か", 69, 2)), 0.5, en.Options(vibrato=False))
    assert {s for v, s in made if v == "a"} == {1} and {s for v, s in made if v == "b"} == {2}


def test_a_long_phrase_is_cut_only_in_a_real_pause():
    beat = 60 / 185  # 0.32 s a beat
    sing = lambda n: [("か", 69, 0.5)] * n  # noqa: E731
    gap, pause = [("", None, 0.1)], [("", None, 1.0)]  # 0.03 s and 0.32 s
    ns = _notes(*sing(10), *pause, *sing(30), *gap, *sing(36))  # the gap is at the middle, the pause is not
    segs, _ = en.phrases(ns, beat, split=1.5, max_seconds=12.0)
    assert len(segs) == 2
    first = segs[0][1]
    assert sum(1 for n in first if n.midi is not None) == 10  # cut at the pause, not at the gap in the middle
    old = en.CUT_PAUSE
    try:
        en.CUT_PAUSE = 10.0  # no pause long enough: the longest one
        segs, _ = en.phrases(ns, beat, split=1.5, max_seconds=12.0)
        assert sum(1 for n in segs[0][1] if n.midi is not None) == 10
    finally:
        en.CUT_PAUSE = old


def test_a_phrase_release_ends_where_the_next_phrase_begins(tmp_path):
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession)
    y = np.ones(10000, np.float32)
    en.end_cut(y, 6000, fade=1000)
    assert y[4999] == 1 and 0 < y[5500] < 1 and not y[6000:].any()
    en.end_cut(y, 20000)  # past the end: nothing to do
    assert v is not None


def test_a_retake_of_some_phrases_keeps_their_level_in_the_whole_song(tmp_path):
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession)
    ns = _notes(("か", 69, 2), ("", None, 2), ("か", 72, 2), ("", None, 2), ("か", 74, 2))
    whole = en.render(v, ns, 120, en.Options(vibrato=False))
    part = en.render(v, ns, 120, en.Options(vibrato=False), only={2})
    segs, _ = en.phrases(ns, 0.5)
    a = int(segs[1][0] * 0.5 * en.SR)
    b = a + int(sum(n.beats for n in segs[1][1]) * 0.5 * en.SR)
    assert np.allclose(whole.audio[a:b], part.audio[a:b], atol=1e-6)  # no per-file normalising


def test_high_held_notes_get_vowels_less_breathy_and_voiced_consonants_and_short_notes_untouched():
    ph = ["SP", "a", "k", "a", "k", "a", "SP"]
    durs = [10, 40, 5, 40, 5, 10, 10]
    ph_note = [0, 1, 2, 2, 3, 3, 4]
    notes = _notes(("", None, 1), ("あ", 69, 1), ("か", 76, 1), ("か", 76, 0.2), ("", None, 1))
    nf = [10, 45, 45, 15, 10]
    breath = np.zeros((1, sum(durs)), np.float32)
    voicing = np.full((1, sum(durs)), -10.0, np.float32)
    voicing[0, 55:95] = -30.0  # the high long vowel nearly devoiced
    b, v = en.high_notes(ph, durs, ph_note, notes, nf, breath, voicing, high=74, br=-6.0, floor=2.0)
    assert (b[0, 55:95] == -6).all() and (v[0, 55:95] >= -12.0 - 1e-6).all()  # the long high vowel
    assert (b[0, 10:55] == 0).all() and (b[0, 95:100] == 0).all()  # the low note and the consonant before it
    assert (b[0, 100:110] == 0).all()  # a high but short note (0.2 beats)
    o = en.Options()
    assert o.high is None  # off unless asked for


def test_vowel_breath_moves_every_sung_vowel_and_leaves_consonants_and_silence():
    ph = ["SP", "k", "a", "s", "N", "AP"]
    durs = [10, 5, 30, 6, 20, 10]
    b = en.vowel_breath(ph, durs, np.zeros((1, sum(durs)), np.float32), -3.0)
    assert (b[0, 15:45] == -3).all() and (b[0, 51:71] == -3).all()  # a and ん
    assert (b[0, :15] == 0).all() and (b[0, 45:51] == 0).all() and (b[0, 71:] == 0).all()
    assert en.Options().vowel_br is None and "vowel_br" in en.PHRASE_KEYS


def test_high_treatment_by_note_or_by_phrase():
    ph = ["SP", "a", "k", "a", "SP"]
    durs = [10, 20, 5, 20, 10]
    ph_note = [0, 1, 2, 2, 3]
    nf = [10, 25, 20, 10]
    b0, v0 = np.zeros((1, 65), np.float32), np.zeros((1, 65), np.float32)
    marked = _notes(("", None, 1), ("あ", 60, 1), ("か", 60, 0.2), ("", None, 1))
    marked[2].expr["high"] = 1.0  # a low, short note marked by hand
    b, _ = en.high_notes(ph, durs, ph_note, marked, nf, b0, v0, high=None)
    assert (b[0, 35:55] == -6).all() and (b[0, 10:35] == 0).all()
    off = _notes(("", None, 1), ("あ", 80, 2), ("か", 80, 2), ("", None, 1))
    off[1].expr["high"] = 0.0  # high=0: never, whatever the rule says
    b, _ = en.high_notes(ph, durs, ph_note, off, [10, 45, 45, 10], b0, v0, high=74)
    assert (b[0, 10:30] == 0).all() and (b[0, 35:55] == -6).all()
    song = _notes(("か", 69, 2), ("", None, 2), ("か", 72, 2), ("", None, 2), ("か", 74, 2))
    out = en.mark_high(song, 0.5, {2})
    assert [n.expr.get("high") for n in out] == [None, None, 1.0, None, None]
    assert en.read_score is not None and "high" in en.EXPRESSION


def test_hold_before_vibrato_keeps_the_vibratos_lower_half_on_a_phrase_end():
    # the pitch shaping runs steady_notes (hold) before add_vibrato: a held phrase end keeps a whole vibrato
    import inspect

    src = inspect.getsource(en.Voice.shape)
    assert src.index("steady_notes(") < src.index("add_vibrato(") and src.index("steady_notes(") < src.index(
        "sing_long("
    )
    p = np.full((1, 200), 69, "float32")
    notes = [en.Note("ら", 69, 1, {"vib": 0.3}), en.Note("", None, 1)]
    out = en.add_vibrato(en.steady_notes(p, [100, 100], notes, attack=None, hold=0.0), [100, 100], notes)
    assert out[0, :100].min() < 69 - 0.25 and out[0, :100].max() > 69 + 0.25


# ---------------------------------------------------------------- candidates for the sound (off by default)
def test_floor_release_lets_a_vowel_before_a_rest_fade_and_leaves_the_rest_alone():
    ph, durs = ["k", "a", "SP", "a", "SP"], [4, 20, 10, 20, 10]
    v = np.full((1, sum(durs)), -10.0)
    v[0, 14:24] = np.linspace(-10, -40, 10)  # the first vowel fades out before the rest
    v[0, 44:54] = np.linspace(-10, -40, 10)
    plain = en.floor_vowels(ph, durs, v, 4.0)
    assert np.allclose(en.floor_vowels(ph, durs, v, 4.0, None), plain)
    out = en.floor_vowels(ph, durs, v, 4.0, release=0.3)
    assert (plain[0, 14:24] >= -14 - 1e-6).all()  # held up without release
    assert np.isclose(out[0, 23], v[0, 23])  # the last frame back on the model's own curve
    assert np.allclose(out[0, 4:18], plain[0, 4:18])  # before the release share: as before
    assert (np.diff(out[0, 18:24]) <= 1e-6).all()  # and down from there, no step up


def test_vibrato_jitter_drifts_within_bounds_and_is_off_by_default():
    notes = _notes(("あ", 69, 2))
    p = np.full((1, 150), 69.0, "float32")
    plain = en.add_vibrato(p, [150], notes)
    assert np.allclose(en.add_vibrato(p, [150], notes, jitter=False), plain)
    a = en.add_vibrato(p, [150], notes, jitter=True)
    b = en.add_vibrato(p, [150], notes, jitter=True)
    assert np.allclose(a, b) and not np.allclose(a, plain)  # the same note always sings the same
    assert np.abs(a - 69).max() <= 0.13 * 1.15 + 1e-4
    long = en.sing_long(p, [150], notes, jitter=True)
    assert np.isfinite(long).all() and np.abs(long - 69).max() <= 0.25 * 1.15 + 0.5 + 1e-4


def test_gate_soft_eases_an_inner_rest_to_the_same_floor():
    ph, durs = ["a", "SP", "a"], [40, 60, 40]
    wav = np.ones(sum(durs) * en.HOP, "float32")
    hard, soft = en.gate(wav, ph, durs), en.gate(wav, ph, durs, soft=True)
    a = 40 * en.HOP
    mid = a + 30 * en.HOP
    assert np.isclose(hard[mid], 0.08) and np.isclose(soft[mid], 0.08)
    s = a + int(0.15 * en.SR)
    assert (
        np.abs(np.diff(soft[s - 10 : s + int(0.12 * en.SR)])).max()
        < np.abs(np.diff(hard[s - 10 : s + int(0.04 * en.SR)])).max()
    )


def test_options_gate_off_and_dyn_timbre(voice):
    ns = _notes(("か", 69, 2), ("", None, 2), ("ら", 72, 2))
    beat = 0.5
    gated = voice.sing_phrase(ns, beat, en.Options(vibrato=False))
    raw = voice.sing_phrase(ns, beat, en.Options(vibrato=False, gate=False))
    assert len(raw.wav) == len(gated.wav) and np.abs(raw.wav).sum() > np.abs(gated.wav).sum()
    loud = [en.Note("か", 69, 2, {"dyn": 3.0}), en.Note("ら", 72, 2)]
    FakeSession.calls.clear()
    voice.sing_phrase(loud, beat, en.Options(vibrato=False, floor=None))
    base = [f for k, f in FakeSession.calls if k == "acoustic"][-1]
    voice.sing_phrase(loud, beat, en.Options(vibrato=False, floor=None, dyn_timbre=0.5))
    more = [f for k, f in FakeSession.calls if k == "acoustic"][-1]
    dv, db = more["voicing"] - base["voicing"], more["breathiness"] - base["breathiness"]
    assert dv.max() == pytest.approx(1.5, abs=1e-3) and db.min() == pytest.approx(-1.5, abs=1e-3)
    assert dv.min() >= -1e-6 and db.max() <= 1e-6  # only up / only down, and only where dyn is


def test_center_min_leaves_short_notes_on_the_models_line():
    p = np.full((1, 40), 69.6, "float32")  # two notes, both sung 60 cents sharp
    out = en.center_notes(p, [10, 30], [69, 69], 0.35, shortest=20)
    assert np.allclose(out[0, :10], 69.6)  # the short one is left as sung
    assert abs(float(np.median(out[0, 18:34])) - 69) < 0.05  # the long one is moved onto the score
    assert np.allclose(
        en.center_notes(p, [10, 30], [69, 69], 0.35), en.center_notes(p, [10, 30], [69, 69], 0.35, shortest=6)
    )


def test_options_center_min_reaches_center_notes(voice):
    ns = _notes(("か", 69, 0.25), ("ら", 69, 2))
    FakeSession.calls.clear()
    voice.sing_phrase(ns, 0.5, en.Options(vibrato=False))
    all_ = [f for k, f in FakeSession.calls if k == "acoustic"][-1]["f0"][0].copy()
    voice.sing_phrase(ns, 0.5, en.Options(vibrato=False, center_min=0.3))
    some = [f for k, f in FakeSession.calls if k == "acoustic"][-1]["f0"][0]
    assert not np.allclose(all_, some)  # the .125 s note keeps the model's (sharp) pitch


def test_voi_whispers_a_notes_vowel_after_the_floor(voice):
    ns = [en.Note("か", 69, 2), en.Note("か", 69, 2, {"voi": -30.0}), en.Note("ら", 69, 2)]
    FakeSession.calls.clear()
    voice.sing_phrase(_notes(("か", 69, 2), ("か", 69, 2), ("ら", 69, 2)), 0.5, en.Options(vibrato=False))
    base = [f for k, f in FakeSession.calls if k == "acoustic"][-1]["voicing"]
    voice.sing_phrase(ns, 0.5, en.Options(vibrato=False))
    got = [f for k, f in FakeSession.calls if k == "acoustic"][-1]["voicing"]
    d = got - base
    assert d.min() == pytest.approx(-30, abs=1e-3) and d.max() <= 1e-6  # only down, on く's vowel
    assert (d < -1).sum() < len(d[0]) / 2


def test_flat_takes_a_long_notes_sag_out_and_keeps_its_vibrato():
    n = 300
    t = np.arange(n) * FT
    sag = -1.5 * np.exp(-(((t - 1.8) / 0.35) ** 2))  # the model lets the note sink halfway
    vib = 0.2 * np.sin(2 * np.pi * 5.5 * t)
    p = (81 + sag + vib)[None].astype("float32")
    notes = [en.Note("あ", 81, 8, {"flat": 1.0})]
    out = en.flatten_notes(p, [n], notes)
    mid = slice(int(0.3 / FT), int(3.0 / FT))
    slow = lambda x: np.convolve(x, np.ones(35) / 35, "valid")  # noqa: E731
    assert slow(p[0, mid]).min() < 80 and slow(out[0, mid]).min() > 80.6
    assert np.std(out[0, mid] - slow_pad(out[0], mid)) > 0.1  # the vibrato is still there
    assert np.allclose(en.flatten_notes(p, [n], [en.Note("あ", 81, 8)]), p)


def slow_pad(x, sl):
    k = 35
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(x)][sl]


def test_a_small_vowel_without_a_pair_is_sung_as_that_vowel():
    from hinase_toki._text import kana_phonemes

    d = {"い": ["i"], "う": ["u"], "し": ["sh", "i"], "じ": ["j", "i"]}
    assert kana_phonemes(d, "いぇ") == ["i", "e"] and kana_phonemes(d, "うォ") == ["u", "o"]
    assert kana_phonemes(d, "しぇ") == ["sh", "e"] and kana_phonemes(d, "じぇ") == ["j", "e"]
    d.update({"ぇ": ["e"], "ェ": ["e"]})  # the voice's dictionary has the small vowels on their own
    assert kana_phonemes(d, "しぇ") == ["sh", "e"] and kana_phonemes(d, "いぇ") == ["i", "e"]


def test_the_bundled_dictionary_is_the_default_voice_s():
    from importlib.resources import files

    from hinase_toki._text import read_dictionary

    d = read_dictionary(files("hinase_toki") / "data" / "dictionary-ja.txt")
    known = {"AP", "N", "SP", "a", "b", "ch", "cl", "d", "e", "f", "g", "h", "i", "j", "k", "m", "n", "o", "p", "r"}
    known |= {"s", "sh", "t", "ts", "u", "wa", "ya", "yo", "yu", "z"}  # toki-1.4's phoneme set
    assert {p for ph in d.values() for p in ph} <= known
