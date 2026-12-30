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
    said = [r for r in caplog.records if "trained" in r.getMessage()]
    assert t.min() < -7 and t.max() > 7 and not said  # outside by itself, in the margins: not said
    over = toki.Score([N("か", 69, 2, ten=3.0), N("ら", 71, 2, ten=3.0), N.rest(1)], 120)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        v.sing(over)
    said = [r.getMessage() for r in caplog.records if "trained" in r.getMessage()]
    assert len(said) == 1, said
    low, high = (float(x) for x in re.match(r"tension reaches (\S+) to (\S+) logit", said[0]).groups())
    assert high == 4.0 and 1.0 <= low <= 4.0  # what the notes got (1 + 3), not the margins' -7.8 and 7.3


def test_the_range_warning_is_one_line_naming_the_first_phrase_however_many_sing_at_once(tmp_path, caplog, monkeypatch):
    """Phrases sung side by side all reached the check before one of them had said its line."""
    import time

    from fakes import TOKI_JSON, make_voice_dir
    from hinase_toki import _limits
    from test_seeds import NoisySession

    v = Voice(make_voice_dir(tmp_path / "v", {**TOKI_JSON, "noise_inputs": True}), feel="plain", _session=NoisySession)
    notes = [n for _ in range(8) for n in (N("か", 60, 1, br=30.0), N("ら", 62, 1, voi=20.0), N.rest(2))]
    notes[0] = notes[0].replace(br=None)  # the first phrase leaves the range in its voicing only
    plan = v.plan(toki.Score(notes, 120))
    beyond = _limits.beyond

    def slow(*args, **kwargs):  # every phrase is still looking when the next one starts
        time.sleep(0.02)
        return beyond(*args, **kwargs)

    monkeypatch.setattr(_limits, "beyond", slow)
    lines = {}
    cache = tmp_path / "cache"  # filled by the first render with it: then no model runs between the checks
    for workers, kept in ((1, None), (4, None), (1, cache), (4, cache), (8, cache)):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hinase_toki"):
            song = v.render(plan, workers=workers, cache=kept)
        lines[workers, song.reused] = sorted(r.getMessage() for r in caplog.records if "trained" in r.getMessage())
    assert set(lines) == {(1, 0), (4, 0), (4, 8), (8, 8)}
    one = lines[1, 0]
    assert len(one) == 2 and "in phrase 2" in one[0] and "in phrase 1" in one[1]  # breathiness, then voicing
    assert all(said == one for said in lines.values()), lines


def test_a_performance_saved_and_sung_again_is_warned_of_no_more_than_from_memory(tmp_path, caplog):
    """The mark of what the performance wrote was lost in the file: its own ten was then warned of as a person's."""
    v = Voice(_tension_voice(tmp_path / "v", bias=0.5), _session=WithTension)
    one = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 1), N("な", 65, 0.5), N("て", 67, 0.5), N("あ", 69, 3)]
    two = [N("す", 67, 0.5), N("く", 69, 0.5), N("わ", 71, 1), N("ぼ", 64, 1), N("か", 72, 0.5), N("ぜ", 74, 3.5)]
    score = toki.Score([*one, N.rest(2), *two, N.rest(2), *one, N.rest(2), *two, N.rest(2)], 120)
    plain = tmp_path / "plain.toki.yaml"
    score.save(plain)
    assert "auto" not in plain.read_text(encoding="utf-8")  # a score nobody performed is written as before
    wrote = 0
    for feel in ("lead:1", "rock:1", "shout:1", "bright:1", "husky:1"):
        done = v.perform(score, feel).score
        f = tmp_path / "performed.toki.yaml"
        done.save(f)
        back = toki.Score.load(f)
        assert list(back) == list(done) and [n._auto & {"br", "voi", "ten"} for n in back] == [
            n._auto & {"br", "voi", "ten"} for n in done
        ]
        wrote += sum("ten" in n._auto for n in back)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hinase_toki"):
            v.sing(back, feel="plain")
        assert not [r.getMessage() for r in caplog.records if "trained" in r.getMessage()], feel
        # what a person then writes in the file is theirs again: the key is taken out of the list
        i = next(i for i, n in enumerate(back) if n.midi == 69)
        rows = list(back)
        rows[i] = rows[i].replace(ten=3.0)
        assert "ten" not in rows[i]._auto
        back._with(rows).save(f)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hinase_toki"):
            v.sing(toki.Score.load(f), feel="plain")
        assert len([r for r in caplog.records if "trained" in r.getMessage()]) == 1, feel
    assert wrote  # the performance did write tension here


def test_a_file_s_auto_is_a_list_of_keys(tmp_path):
    f = tmp_path / "s.toki.yaml"
    f.write_text("tempo: 120\nnotes:\n  - [か, A4, 1, {ten: -1, vib: 0.3, auto: [ten, vib, br]}]\n", encoding="utf-8")
    (note,) = toki.Score.load(f)
    assert note._auto == {"ten"} and dict(note.expr) == {"ten": -1.0, "vib": 0.3}  # only br, voi, ten; only if set
    f.write_text("tempo: 120\nnotes:\n  - [か, A4, 1, {ten: -1, auto: ten}]\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match=r"notes\[0\]: auto: 'ten'"):
        toki.Score.load(f)


def test_a_note_keeps_who_wrote_it_and_how_long_it_was_written():
    """The engine's mark and the written length are kept through each other's changes."""
    n = toki.Note("か", "A4", 1.0, ten=-1.0)._by_engine(["ten"])
    late = n.replace(beats=0.9)._as_written(1.0)
    for m in (late, toki.Note._from_engine(late._engine()), late.replace(dyn=1.0)):
        assert m._auto == {"ten"} and m._written == 1.0
    assert late._as_written(1.5)._auto == {"ten"} and late._as_written(1.5)._written == 1.5
    assert late.replace(ten=2.0)._auto == frozenset() and late.replace(ten=2.0)._written == 1.0
    assert late._engine().auto == {"ten"} and late._engine().written == 1.0
