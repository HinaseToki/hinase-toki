"""The tension curve lane in its other modes, and tension outside the range the voices were trained on."""

import logging
import re

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn
from hinase_toki.voice import Voice
from test_tension import WithTension, _tension_voice

N = toki.Note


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


class Margins(WithTension):
    """A tension predictor that answers as Toki 1.6 does: about -7.8 and +7.3 logit in the silent margins of a
    phrase, 1 where it sings."""

    def run(self, _, f):
        if self.kind == "tenvar":
            StandIn.calls.append((self.kind, f))
            out = np.ones(f["pitch"].shape, "float32")
            out[0, :8], out[0, -8:] = -7.83, 7.28  # where no note's tension ramps to
            return [out]
        return super().run(_, f)


def test_the_voice_s_own_tension_in_the_silent_margins_hides_no_note(tmp_path, caplog):
    v = Voice(_tension_voice(tmp_path / "v", bias=0.0), feel="plain", _session=Margins)
    plain = toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(1)], 120)
    StandIn.calls = []
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        v.sing(plain)
    t = dict(StandIn.calls)["acoustic"]["tension"][0]
    assert t.min() < -7 and t.max() > 7 and not caplog.records  # outside by itself, in the margins: not said
    over = toki.Score([N("か", 69, 2, ten=3.0), N("ら", 71, 2, ten=3.0), N.rest(1)], 120)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        v.sing(over)
    said = [r.getMessage() for r in caplog.records if "trained" in r.getMessage()]
    assert len(said) == 1, said
    low, high = (float(x) for x in re.match(r"tension reaches (\S+) to (\S+) logit", said[0]).groups())
    assert high == 4.0 and 1.0 <= low <= 4.0  # what the notes got (1 + 3), not the margins' -7.8 and 7.3
