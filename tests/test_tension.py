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
    assert ten[3] == 0.0  # sung out: the voice's own tension, nothing over it (docs/performance.md)
    assert max(ten) <= perform.TENSION_MOST and min(ten) >= -perform.TENSION_UNDER
    assert _ten_by_section(0.0, controls) == [0.0] * 4
    assert _ten_by_section(0.8, {"dyn", "br", "voi"}) == [0.0] * 4  # 1.5 takes no tension: none is written


def test_a_soft_note_reaches_further_under_than_a_loud_one_over():
    big = {"per_db": 100.0}  # every note at its limit
    done = perform.perform(_sections_score(), _feel(1.0), controls={"ten"}, tension=big)
    ten = [n.expr.get("ten", 0.0) for n in done.score if n.midi is not None]
    assert min(ten) == -perform.TENSION_UNDER and max(ten) == perform.TENSION_MOST == 0.0
    assert perform.TENSION_UNDER > perform.TENSION_MOST  # the soft side carries the tone (docs/performance.md)
    up = perform.perform(_sections_score(), _feel(1.0), controls={"ten"}, tension={**big, "over": 2.0})
    ten = [n.expr.get("ten", 0.0) for n in up.score if n.midi is not None]
    assert min(ten) == -perform.TENSION_UNDER and max(ten) == 2.0  # a voice that says how far over: that far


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
