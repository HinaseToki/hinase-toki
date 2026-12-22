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


def _tension_voice(root, bias=0.5, ids=None):
    d = make_voice_dir(root, {**TOKI_JSON, "tension": {"folder": "tension", "bias": bias}})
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


def _ten_by_section(dynamics, controls):
    done = perform.perform(
        _sections_score(), perform.Feel("lead", elements={"dynamics": dynamics}, sections=SECTIONS), controls=controls
    )
    out, beat = [[] for _ in SECTIONS], 0.0
    for n in done.score:
        if n.midi is not None:
            out[int(beat // 10)].append(n.expr.get("ten", 0.0))
        beat += n.beats
    return [float(np.mean(x)) for x in out]


def test_tension_follows_the_asked_level_and_is_none_without_dynamics_or_a_voice_that_takes_it():
    controls = {"ten", "dyn", "br", "voi"}
    ten = _ten_by_section(0.8, controls)
    assert ten[0] < 0 < ten[3] and all(a < b for a, b in zip(ten, ten[1:]))  # louder asked, more tense
    assert max(abs(x) for x in ten) <= perform.TENSION_MOST
    assert _ten_by_section(0.0, controls) == [0.0] * 4
    assert _ten_by_section(0.8, {"dyn", "br", "voi"}) == [0.0] * 4  # 1.5 takes no tension: none is written


def test_a_tension_curve_may_scale_or_replace_the_tension_the_voice_sings(tmp_path):
    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)
    score = toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(1)], 120)
    for mode, want in (("replace", -2.0), ("scale", 1.5 * 0.5)):  # the stand-in sings 1 + its bias of 0.5
        score.curves["tension"] = toki.Curve([(0.0, -2.0 if mode == "replace" else 0.5)], mode=mode, unit="logit")
        StandIn.calls = []
        v.sing(score)
        got = dict(StandIn.calls)["acoustic"]["tension"][0]
        assert got[-50:] == pytest.approx(want), mode


def test_tension_out_of_the_trained_range_is_sung_as_written_with_one_warning(tmp_path, caplog):
    import logging

    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), feel="plain", _session=WithTension)
    inside = toki.Score([N("か", 69, 2), N("ら", 71, 2, ten=1.0), N.rest(1)], 120)  # 1 + 0.5 + 1: the top, 2.5
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        v.sing(inside)
    assert not [r for r in caplog.records if "trained" in r.getMessage()]
    over = toki.Score([N("か", 69, 2, ten=-6.5), N("ら", 71, 2, ten=3.0), N.rest(1)], 120)
    StandIn.calls = []
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        v.sing(over)
    said = [r.getMessage() for r in caplog.records if "trained" in r.getMessage()]
    assert len(said) == 1 and said[0].startswith("tension reaches -5.0 to 4.5 logit") and "-4 to 2.5" in said[0]
    t = dict(StandIn.calls)["acoustic"]["tension"][0]
    assert t.min() == pytest.approx(-5.0) and t.max() == pytest.approx(4.5)  # a score is never clamped
