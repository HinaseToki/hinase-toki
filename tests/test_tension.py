"""A voice's own tension predictor (toki.json "tension") and the tension the performance asks of it."""

import json

import numpy as np
import pytest

import hinase_toki as toki
from fakes import TOKI_JSON, StandIn, make_voice_dir
from hinase_toki import perform
from hinase_toki.errors import NotAVoice
from hinase_toki.voice import Voice

N = toki.Note


class WithTension(StandIn):
    """The stand-in graphs and a tension predictor (its linguistic graph in phoneme mode) that answers 1."""

    def run(self, _, f):
        if self.kind == "tenling":
            StandIn.calls.append((self.kind, f))
            n = f["tokens"].shape[1]
            return [np.zeros((1, n, 4), "float32"), np.zeros((1, n), bool)]
        if self.kind == "tenvar":
            StandIn.calls.append((self.kind, f))
            return [np.ones(f["pitch"].shape, "float32")]
        return super().run(_, f)


def _tension_voice(root, bias=0.5, ids=None, **mapping):
    d = make_voice_dir(root, {**TOKI_JSON, "tension": {"folder": "tension", "bias": bias, **mapping}})
    (d / "acoustic" / "dsconfig.yaml").write_text("use_tension_embed: true\n", encoding="utf-8")
    (d / "tension").mkdir()
    for name in ("tenling.x.linguistic.onnx", "tenvar.x.variance.onnx"):
        (d / "tension" / name).write_bytes(b"")
    known = json.loads((d / "acoustic" / "x.phonemes.json").read_text(encoding="utf-8"))
    (d / "tension" / "x.phonemes.json").write_text(json.dumps(ids or known), encoding="utf-8")
    return d


def _score():
    return toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(1)], 120)


def test_a_voice_without_a_predictor_runs_none_and_sends_no_tension(voice):
    song = voice.sing(_score())
    kinds = [k for k, _ in StandIn.calls]
    assert "tenling" not in kinds and "tenvar" not in kinds
    assert all("tension" not in f for k, f in StandIn.calls if k == "acoustic")
    assert all("tension" not in ph.curves for ph in song.plan.phrases)


def test_a_declared_predictor_runs_on_the_voices_lengths_and_pitch_and_its_bias_is_added(tmp_path):
    StandIn.calls = []
    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)
    v.sing(toki.Score([N("か", 69, 2), N("ら", 71, 2, ten=3.0), N.rest(1)], 120))
    calls = dict(StandIn.calls)
    ling, ten, var, ac = calls["tenling"], calls["tenvar"], calls["variance"], calls["acoustic"]
    assert set(ling) == {"tokens", "ph_dur"} and (ling["ph_dur"] == var["ph_dur"]).all()
    assert (ten["pitch"] == var["pitch"]).all() and ten["retake"].shape == (*var["pitch"].shape, 1)
    t = ac["tension"][0]
    assert t.min() == pytest.approx(1.5) and t.max() == pytest.approx(4.5)  # 1 predicted, 0.5 bias, the note's 3
    assert np.abs(np.diff(t)).max() < 0.2  # the note's own tension moves over several frames, no step


def test_a_tension_curve_is_added_to_the_tension_the_voice_takes(tmp_path):
    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)
    score = toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(1)], 120)
    StandIn.calls = []
    v.sing(score)
    plain = dict(StandIn.calls)["acoustic"]["tension"][0]
    score.curves["tension"] = toki.Curve([(0.0, 2.0)], unit="logit")  # an OpenUtau TENC of 40
    StandIn.calls = []
    v.sing(score)
    added = dict(StandIn.calls)["acoustic"]["tension"][0] - plain
    assert set(np.round(added, 4)) == {0.0, 2.0} and (added[-50:] == 2.0).all()  # from the song's start on


def test_a_predictor_with_other_phonemes_is_refused(tmp_path):
    with pytest.raises(NotAVoice, match="phonemes"):
        Voice(_tension_voice(tmp_path / "v", ids={"a": 0}), _session=WithTension)


def _sections_score():
    line = [N("ら", 64 + (i % 3), 1) for i in range(8)] + [N.rest(2)]
    return toki.Score(line * 4, 120)


SECTIONS = [
    {"from": 0, "to": 10, "kind": "soft", "level": -8},
    {"from": 10, "to": 20, "kind": "mid", "level": -5},
    {"from": 20, "to": 30, "kind": "out", "level": -2},
    {"from": 30, "to": 40, "kind": "out", "level": 0},
]


def _feel(dynamics):
    return perform.Feel("lead", elements={"dynamics": dynamics}, sections=SECTIONS)


def _ten_by_section(dynamics, controls, tension=None, done=None):
    done = done or perform.perform(_sections_score(), _feel(dynamics), controls=controls, tension=tension)
    out, beat = [[] for _ in SECTIONS], 0.0
    for n in done.score:
        if n.midi is not None:
            out[int(beat // 10)].append(n.expr.get("ten", 0.0))
        beat += n.beats
    return [float(np.mean(x)) for x in out]


def test_tension_follows_the_asked_level_and_is_none_without_dynamics_or_a_voice_that_takes_it():
    controls = {"ten", "dyn", "br", "voi"}
    ten = _ten_by_section(0.8, controls)
    assert ten[0] < ten[1] < 0 and all(a <= b for a, b in zip(ten, ten[1:]))  # softer asked, less tense
    assert ten == [-3.5, -0.8, 0.0, 0.0]  # every note of a line the line's mean ten, in tenths
    assert ten[3] == 0.0  # sung out: the voice's own tension, nothing over it (docs/performance.md)
    each = _ten_by_section(0.8, controls, {"slew": 0.0})  # each note's own value: the notes under the middle
    assert each == [-3.5375, -0.75, 0.0, 0.0]  # the means the lines' values above are the tenths of
    assert max(ten) <= perform.TENSION_MOST and min(ten) >= -perform.TENSION_UNDER
    assert _ten_by_section(0.0, controls) == [0.0] * 4
    assert _ten_by_section(0.8, {"dyn", "br", "voi"}) == [0.0] * 4  # 1.5 takes no tension: none is written


def test_a_soft_note_reaches_further_under_than_a_loud_one_over():
    big = {"per_db": 100.0, "slew": 0.0}  # every note at its limit, and each note's own value (no mean, no slew)
    done = perform.perform(_sections_score(), _feel(1.0), controls={"ten"}, tension=big)
    ten = [n.expr.get("ten", 0.0) for n in done.score if n.midi is not None]
    assert min(ten) == -perform.TENSION_UNDER and max(ten) == perform.TENSION_MOST == 0.0
    assert perform.TENSION_UNDER > perform.TENSION_MOST  # the soft side carries the tone (docs/performance.md)
    up = perform.perform(_sections_score(), _feel(1.0), controls={"ten"}, tension={**big, "over": 2.0})
    ten = [n.expr.get("ten", 0.0) for n in up.score if n.midi is not None]
    assert min(ten) == -perform.TENSION_UNDER and max(ten) == 2.0  # a voice that says how far over: that far
    even = perform.perform(_sections_score(), _feel(1.0), controls={"ten"}, tension={"per_db": 100.0, "over": 2.0})
    ten = [n.expr.get("ten", 0.0) for n in even.score if n.midi is not None]
    assert -perform.TENSION_UNDER <= min(ten) < max(ten) <= 2.0  # made even over the lines: still inside the two


def test_a_voice_may_carry_its_own_tension_mapping(tmp_path):
    own = {"per_db": 0.5, "over": 1.0, "under": 2.0}
    ten = _ten_by_section(0.8, {"ten"}, own)
    assert ten[0] < 0 < ten[3] and max(ten) <= 1.0 and min(ten) >= -2.0
    assert _ten_by_section(0.8, {"ten"}, {"per_db": 0.5}) != _ten_by_section(0.8, {"ten"})  # each key on its own
    v = Voice(_tension_voice(tmp_path / "v", **own), _session=WithTension)
    assert v._engine.ten_map == own
    assert _ten_by_section(0.8, None, done=v.perform(_sections_score(), _feel(0.8))) == ten  # toki.json: the same
    plain = Voice(_tension_voice(tmp_path / "w"), _session=WithTension)
    assert plain._engine.ten_map == {}  # a voice that says nothing: the engine's
    assert _ten_by_section(0.8, None, done=plain.perform(_sections_score(), _feel(0.8))) == _ten_by_section(
        0.8, {"ten"}
    )


# ---------------------------------------------------------------- the limits: the trained range, and how fast
def _fed(tmp_path, ten, bias=0.5, person=False, **entry):
    """The tension the acoustic graph is given for two notes, the second with this ten (the predictor answers 1):
    written by the engine (as the performance marks what it writes), or by a person."""
    StandIn.calls = []
    root = tmp_path / f"v{len(list(tmp_path.iterdir()))}"
    v = Voice(_tension_voice(root, bias=bias, **entry), feel="plain", _session=WithTension)
    note = N("ら", 71, 2, ten=ten)
    v.sing(toki.Score([N("か", 69, 2), note if person else note._by_engine({"ten"}), N.rest(1)], 120))
    return dict(StandIn.calls)["acoustic"]["tension"][0]


def test_the_engines_ten_never_takes_the_tension_out_of_the_range_the_voice_was_trained_on(tmp_path):
    from hinase_toki import _limits, _voice

    assert _voice.TEN_RANGE == (-4.0, 2.5)  # where toki.json names none: Toki 1.6's (docs/voices.md)
    assert _voice.TEN_RANGE is _limits.TRAINED["tension"]  # one range: the warning's and the limit's
    up = _fed(tmp_path, 3.0)  # 1 predicted + 0.5 bias = 1.5, and the note asks 3 more
    assert up.min() == np.float32(1.5) and up.max() == np.float32(2.5)  # cut at the top of the range, not 4.5
    down = _fed(tmp_path, -9.0)
    assert down.max() == np.float32(1.5) and down.min() == np.float32(-4.0)  # and at the bottom, not -7.5
    inside = _fed(tmp_path, -3.0)
    assert inside.min() == np.float32(-1.5)  # inside the range: the plain sum
    own = _fed(tmp_path, -9.0, range=[-2.0, 2.0])
    assert own.min() == np.float32(-2.0)  # the voice's own range
    assert _fed(tmp_path, 3.0, range=[-2.0, 2.0]).max() == np.float32(2.0)
    free = _fed(tmp_path, -9.0, range=None)
    assert free.min() == np.float32(-7.5)  # "range": null: no limit


def test_a_ten_a_person_wrote_is_sung_as_written_and_warned_about_against_the_voices_own_range(tmp_path, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        assert _fed(tmp_path, 3.0).max() == np.float32(2.5)  # the engine's: cut, and nothing to say
        assert not [r for r in caplog.records if "trained" in r.getMessage()]
        assert _fed(tmp_path, 3.0, person=True).max() == np.float32(4.5)  # a person's: the plain sum
        assert _fed(tmp_path, -9.0, person=True).min() == np.float32(-7.5)
        said = [r.getMessage() for r in caplog.records if "trained" in r.getMessage()]
        assert len(said) == 2 and all("-4 to 2.5" in m and "sung as written" in m for m in said)
        caplog.clear()
        assert _fed(tmp_path, 1.0, person=True, range=[-2.0, 2.0]).max() == np.float32(2.5)
        said = [r.getMessage() for r in caplog.records if "trained" in r.getMessage()]
        assert len(said) == 1 and "(-2 to 2)" in said[0]  # held against the range the voice names
        caplog.clear()
        assert _fed(tmp_path, 1.0, person=True).max() == np.float32(2.5)  # inside the engine's own range: quiet
        assert not [r for r in caplog.records if "trained" in r.getMessage()]


def test_a_persons_ten_beside_the_engines_each_keeps_its_own_rule(tmp_path):
    StandIn.calls = []
    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)
    rows = [N("か", 69, 4, ten=-9.0)._by_engine({"ten"}), N.rest(2), N("ら", 71, 4, ten=-9.0), N.rest(1)]
    v.sing(toki.Score(rows, 120))
    fed = [c["tension"][0] for name, c in StandIn.calls if name == "acoustic"]
    assert [float(x.min()) for x in fed] == pytest.approx(
        [-4.0, -7.5], abs=1e-5
    )  # the engine's cut at the range, the person's as written
    StandIn.calls = []
    v.sing(toki.Score([rows[0], rows[2], N.rest(1)], 120))  # in one phrase, side by side
    one = dict(StandIn.calls)["acoustic"]["tension"][0]
    assert one.min() == pytest.approx(-7.5, abs=1e-5) and (one[: len(one) // 3] >= -4.0 - 1e-5).all()


def test_the_engines_ten_and_a_persons_of_the_same_size_are_two_phrases_to_the_phrase_cache(tmp_path):
    from hinase_toki import plan as _plan

    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)
    keys = []
    for person in (True, False):
        note = N("ら", 71, 2, ten=-9.0)
        plan = v.plan(toki.Score([N("か", 69, 2), note if person else note._by_engine({"ten"}), N.rest(1)], 120))
        keys.append(_plan.phrase_key(v._engine, plan.phrases[0], plan))
    assert keys[0] != keys[1]  # one is sung as written, one inside the range: not the same take


def test_a_song_tells_its_takes_that_every_ten_in_their_score_is_the_engines(tmp_path, caplog):
    """toki song and toki cover sing from a .txt, which keeps no mark: --engine-ten says whose the ten is."""
    import logging
    from dataclasses import replace

    from hinase_toki.song import _en as en
    from hinase_toki.song import parts as pt
    from hinase_toki.song import sing_exact
    from hinase_toki.song import spec as sp
    from hinase_toki.song import takes as tk

    score = tmp_path / "s.txt"
    score.write_text("tempo: 120\nか A4 2\nら B4 2 ten=-9\n- 0 1\n", encoding="utf-8")
    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)._engine
    for flag, low in ((False, -7.5), (True, -4.0)):  # a person's: as written; the engine's: inside the range
        StandIn.calls = []
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hinase_toki"):
            sing_exact.render(tmp_path / "v", score, 120, tmp_path / "o.wav", en.Options(), voice=v, engine_ten=flag)
        assert dict(StandIn.calls)["acoustic"]["tension"][0].min() == pytest.approx(low, abs=1e-5)
        assert bool([r for r in caplog.records if "trained" in r.getMessage()]) is not flag  # and only a person's
    args = tk.command({**sp.VOICE, "timbre": str(tmp_path / "v"), "engine_ten": True}, score, 120, tmp_path / "o", 1)
    assert "--engine-ten" in args
    assert "--engine-ten" not in tk.command({**sp.VOICE, "timbre": str(tmp_path / "v")}, score, 120, tmp_path / "o", 1)
    notes = en.read_score(score)
    marked = [replace(n, auto=n.auto | {"ten"}) if "ten" in n.expr else n for n in notes]
    cache = pt.PhraseCache(tmp_path / "cache")
    assert cache.key(v, notes, 0.5, en.Options()) != cache.key(v, marked, 0.5, en.Options())  # two takes, two files


def test_a_tension_mapping_that_is_no_number_or_under_zero_is_refused_by_name(tmp_path):
    for i, (key, bad) in enumerate(
        [("slew", float("nan")), ("slew", -1.0), ("under", -2.0), ("per_db", -0.5), ("over", "much"), ("over", True)]
    ):
        with pytest.raises(NotAVoice, match=f'"{key}" is a number, 0 or more'):
            Voice(_tension_voice(tmp_path / f"v{i}", **{key: bad}), _session=WithTension)
        with pytest.raises(ValueError, match=f"tension: {key} is a number, 0 or more"):
            perform.perform(_sections_score(), _feel(0.8), controls={"ten"}, tension={key: bad})
    with pytest.raises(ValueError, match="tension: slew is a number") as e:
        perform.perform(_sections_score(), _feel(0.8), controls={"ten"}, tension={"slew": float("inf")})
    assert "convert" not in str(e.value)
    with pytest.raises(ValueError, match="unknown key 'sleww'"):
        perform.perform(_sections_score(), _feel(0.8), controls={"ten"}, tension={"sleww": 1.0})
    for i, bad in enumerate((["low", "high"], [None, 2.0], [float("nan"), 1.0], [True, 2.0])):
        with pytest.raises(NotAVoice, match="range"):  # a range of things that are no numbers: no bare ValueError
            Voice(_tension_voice(tmp_path / f"r{i}", range=bad), _session=WithTension)
    free = perform.perform(_sections_score(), _feel(0.8), controls={"ten"}, tension={"slew": None})
    zero = perform.perform(_sections_score(), _feel(0.8), controls={"ten"}, tension={"slew": 0})
    assert [n.expr for n in free.score] == [n.expr for n in zero.score]  # None or 0: no limit


def test_the_voices_own_tension_is_never_changed_where_it_lies_outside_the_range():
    from hinase_toki._voice import within

    own = np.array([[5.0, 5.0, 5.0, -6.0, -6.0, -6.0, 1.0, 1.0, 1.0]], np.float32)  # over, under, inside (-4, 2.5)
    ten = np.array([[0.0, 2.0, -1.0, 0.0, -2.0, 1.0, 0.0, 9.0, -9.0]], np.float32)
    got = within(own, ten, (-4.0, 2.5))
    #        as it is; not pushed further over; brought nearer; as it is; not further under; nearer; as it is; cut; cut
    assert got.tolist() == [[5.0, 5.0, 4.0, -6.0, -6.0, -5.0, 1.0, 2.5, -4.0]] and got.dtype == np.float32
    assert within(own, ten, None).tolist() == (own + ten).tolist()
    nothing = np.zeros_like(own)
    assert within(own, nothing, (-4.0, 2.5)).tobytes() == own.tobytes()  # no ten: the predictor's curve, bit for bit


def test_a_tension_range_that_is_no_range_is_refused(tmp_path):
    for i, bad in enumerate(([1.0, -1.0], [1.0], "wide", 3)):
        with pytest.raises(NotAVoice, match="range"):
            Voice(_tension_voice(tmp_path / f"v{i}", range=bad), _session=WithTension)
    v = Voice(_tension_voice(tmp_path / "ok", range=[-3, 2]), _session=WithTension)
    assert v._engine.ten_range == (-3.0, 2.0)
    assert Voice(_tension_voice(tmp_path / "none", range=None), _session=WithTension)._engine.ten_range is None


def test_a_voice_that_takes_tension_without_a_tension_entry_has_no_range(voice):
    assert voice._engine.ten_range is None  # the range belongs to the "tension" entry: no entry, the plain sum


def _settled(asks, beats, tension=None, own=(), sections=None):
    """The engine's limits on a row of notes whose levels ask these ten (None: a rest; own: rows whose ten is the
    score's), at 120 beats a minute: what each note has after them. What a level asks is first held inside under
    and over, as the engine writes it."""
    rows = [
        N.rest(b) if t is None else N("ら", 64, b, **({"ten": t} if i in own else {}))
        for i, (t, b) in enumerate(zip(asks, beats))
    ]
    eng = perform._Engine(toki.Score(rows, 120), perform.Feel("lead", sections=sections), 1, {"ten"}, tension)
    eng.find_parts()
    eng.find_lines()
    _, under, over = eng.tension
    wrote = [None if t is None else t if i in own else float(np.clip(t, -under, over)) for i, t in enumerate(asks)]
    done = [n if t is None or i in own or not t else n.replace(ten=t) for i, (n, t) in enumerate(zip(rows, wrote))]
    new = eng.settled(done, {})
    return [None if t is None else new.get(i, t) for i, t in enumerate(wrote)]


def test_neighbouring_notes_ten_differs_by_at_most_the_slew_times_the_time_between_their_starts(monkeypatch):
    assert perform.TENSION_SLEW == 8.0  # logit per second (docs/performance.md)
    monkeypatch.setattr(perform, "TENSION_LINES", False)  # the limit alone, on each note's own value
    # notes of 0.5 s: 4.0 between neighbours at most. A step of 6 is spread over the notes on both sides of it
    assert _settled([0, 0, -6, -6, -6, 0], [1] * 6) == [0, -1.0, -5.0, -6, -5.0, -1.0]
    # notes of 0.25 s: 2.0 at most. One note that stands out comes halfway to the others, and they to it
    assert _settled([0, 0, -6, 0, 0], [0.5] * 5) == [-1.0, -2.0, -4.0, -2.0, -1.0]
    # fast notes that swing between two levels (0.125 s: 1.0 at most) still swing, by exactly the limit
    assert _settled([0, -6] * 4, [0.25] * 8) == [-2.5, -3.5] * 4
    # a rest's time counts: 0.5 s of note and 0.5 s of rest allow 8, so a step of 6 over it is kept
    assert _settled([-6, None, 0], [1, 1, 1]) == [-6, None, 0]
    assert _settled([-6, None, 0], [0.5, 0.25, 1]) == [-4.5, None, -1.5]  # 0.375 s: 3.0 at most
    # the allowed difference is counted in whole tenths, rounded down: 0.125 s at slew 5 is 0.625, so 0.6
    assert _settled([0, -1], [0.25, 0.25], {"slew": 5.0}) == [-0.2, -0.8]
    # a half tenth goes up, toward the voice's own tension
    assert _settled([0, -0.5], [1, 1], {"slew": 0.1}) == [-0.2, -0.2]
    # a note whose ten the score wrote is left alone and left out: its neighbours are each other's
    assert _settled([0, 3.0, -6, -6], [0.5] * 4, own={1}) == [-1.0, 3.0, -5.0, -6]
    # no limit: a voice's "slew": 0 (or null)
    assert _settled([0, -6] * 4, [0.25] * 8, {"slew": 0.0}) == [0, -6] * 4


def test_every_note_of_a_line_gets_the_lines_mean_ten_before_the_limit():
    assert perform.TENSION_LINES is True
    # fast notes that swing between two levels: the ten of the line's mean level, no swing left
    assert _settled([0, -6] * 4, [0.25] * 8) == [-3.0] * 8
    # the mean is weighted by the notes' seconds
    assert _settled([0, -6], [1, 3]) == [-4.5, -4.5]
    # two lines 0.125 s apart (notes of 0.25 s: 2.0 at most; over the rest 0.375 s: 3.0): each its own mean, and
    # the step between them spread over the notes on both sides, within the limit
    got = _settled([-6, -6, -6, None, 0, 0, 0], [0.5, 0.5, 0.5, 0.25, 0.5, 0.5, 0.5])
    assert got == [-6, -5.5, -4.5, None, -1.5, -0.5, 0]
    # a line that runs through two parts of the song: each part's own mean, then the limit
    parts = [{"from": 0, "to": 2, "kind": "soft"}, {"from": 2, "to": 4, "kind": "out"}]
    got = _settled([-6, -4, -6, -4, 0, 0, 0, 0], [0.5] * 8, sections=parts)
    assert got == [-5.0, -5.0, -4.5, -3.5, -1.5, -0.5, 0, 0]
    # the mean is of the notes' ten as written, inside under and over: -20 asked is 6 under, 8 asked is nothing
    # over, so the line gets -3 (the mean of the levels asked, -6, was tried: it cost words; docs/performance.md)
    assert _settled([-20, 8], [1, 1]) == [-3.0, -3.0]
    assert _settled([10, -6], [1, 1]) == [-3.0, -3.0]
    assert _settled([10, -6], [1, 3], {"over": 2.0}) == [-4.0, -4.0]  # (2 * 1 - 6 * 3) / 4
    # the mean is rounded to the tenth: (0 * 1 - 1 * 2) / 3 = -0.667
    assert _settled([0, -1], [1, 2]) == [-0.7, -0.7]
    # a note with its own ten is no part of the mean
    assert _settled([0, 3.0, -6], [0.5] * 3, own={1}) == [-3.0, 3.0, -3.0]
    # no limit asked ("slew": 0): no mean either, each note's own value as before
    assert _settled([0, -6] * 4, [0.25] * 8, {"slew": 0.0}) == [0, -6] * 4


def _fast():
    line = [N("ら", 62 + (i * 5) % 7, 0.5) for i in range(11)] + [N.rest(0.5)]
    return toki.Score(line * 6, 160)  # 0.1875 s a note, 0.375 s from a line's last note to the next line


def _sung_ten(score, done):
    return [(score.time_at(b), n.expr.get("ten", 0.0)) for b, n in zip(_starts(score), done) if n.midi is not None]


def test_a_performance_keeps_to_the_slew_on_every_pair_of_neighbours_and_stays_inside_under_and_over(monkeypatch):
    score = _fast()
    for lines in (True, False):
        monkeypatch.setattr(perform, "TENSION_LINES", lines)
        for seed in (1, 2, 3):
            free = perform.perform(score, "lead", seed=seed, controls={"ten"}, tension={"slew": 0.0}).score
            raw = [t for _, t in _sung_ten(score, free)]
            assert max(abs(b - a) for a, b in zip(raw, raw[1:])) > 4.0  # without a limit neighbours swing
            assert min(raw) == -perform.TENSION_UNDER and max(raw) == 0.0
            for slew in (None, 4.0, 20.0):
                mapping = {} if slew is None else {"slew": slew}
                done = perform.perform(score, "lead", seed=seed, controls={"ten"}, tension=mapping).score
                sung = _sung_ten(score, done)
                pairs = [
                    (abs(y - x), int(10 * (slew or perform.TENSION_SLEW) * (t - s) + 1e-9) / 10)
                    for (s, x), (t, y) in zip(sung, sung[1:])
                ]
                assert all(d <= allowed + 1e-9 for d, allowed in pairs)
                assert min(raw) <= min(t for _, t in sung) and max(t for _, t in sung) <= max(raw)
                if lines and slew == 20.0:  # one part, 7.5 allowed between lines: every line one value, the mean
                    for k in range(6):  # of its notes' own values (all as long as each other), in tenths
                        mine = {t for _, t in sung[11 * k : 11 * k + 11]}
                        assert mine == {round(sum(round(10 * t) for t in raw[11 * k : 11 * k + 11]) / 11) / 10}
                elif (
                    not lines and slew != 20.0
                ):  # each note's own value: the limit is what holds them, and it is reached
                    assert any(d == pytest.approx(allowed) for d, allowed in pairs)


def test_a_ten_written_on_a_note_in_a_feel_file_is_kept_and_left_out_of_the_mean_and_the_limit():
    score = _fast()
    base = perform.perform(score, "lead", seed=2, controls={"ten"})
    rows = list(base.score)
    line = [i for i, n in enumerate(rows) if n.midi is not None][:11]
    assert len({rows[i].expr.get("ten", 0.0) for i in line}) <= 2 and all(
        "ten" in rows[i]._auto for i in line if "ten" in rows[i].expr
    )
    at = round(_starts(score)[line[3]], 4)
    for pin in (2.0, -6.0, 0.0):
        feel = perform.Feel("lead", notes=[{"beat": at, "ten": pin}])
        done = perform.perform(score, feel, seed=2, controls={"ten"})
        got = list(done.score)
        assert got[line[3]].expr.get("ten", 0.0) == pin  # as the person asked, not the line's mean
        assert "ten" not in got[line[3]]._auto  # and a person's still: sung as written
        assert "ten" in done.pinned[line[3]]
        free = perform.perform(score, feel, seed=2, controls={"ten"}, tension={"slew": 0.0})
        raw = [round(10 * list(free.score)[i].expr.get("ten", 0.0)) for i in line if i != line[3]]
        others = {got[i].expr.get("ten", 0.0) for i in line if i != line[3]}
        if len(others) == 1:  # the others: the mean of their own values, the pinned note no part of it
            assert others == {round(sum(raw) / len(raw)) / 10}
        assert all("ten" in got[i]._auto for i in line if i != line[3] and "ten" in got[i].expr)  # the engine's


def _starts(score):
    out, at = [], 0.0
    for n in score:
        out.append(at)
        at += n.beats
    return out


def test_the_slew_is_part_of_a_voices_own_mapping_and_a_voice_without_tension_gets_none(tmp_path):
    v = Voice(_tension_voice(tmp_path / "v", slew=3.0), _session=WithTension)
    assert v._engine.ten_map == {"slew": 3.0}
    assert Voice(_tension_voice(tmp_path / "w", slew=None), _session=WithTension)._engine.ten_map == {"slew": 0.0}
    done = perform.perform(_sections_score(), _feel(0.8), controls={"dyn", "br", "voi"})
    assert not any("ten" in n.expr for n in done.score)  # Toki 1.5: nothing written, nothing to limit
