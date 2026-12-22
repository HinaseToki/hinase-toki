"""The engine's own work in a render stays cheap (tools/bench_speed.py on the stand-in voice)."""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _finish, _render, _rough, _voice

TOOL = Path(__file__).resolve().parents[1] / "tools" / "bench_speed.py"


def _tool():
    spec = importlib.util.spec_from_file_location("bench_speed", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_speed"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_post_steps_are_timed_where_the_engine_calls_them_and_put_back(tmp_path):
    bench = _tool()
    was = (_finish.apply, _rough.apply, _voice.gate, _voice.dynamics_gain, _render.place)
    voice = bench.stand_in(tmp_path / "v")
    got = bench.measure(voice, bench.score(2), feel="rock:1", repeats=1)
    assert (_finish.apply, _rough.apply, _voice.gate, _voice.dynamics_gain, _render.place) == was
    assert {"finish", "dynamics", "rough", "gate", "place"} <= set(got["post_s"])  # this manner asks for them all
    assert {"acoustic", "vocoder"} <= set(got["model_s"]) and got["sung_seconds"] > 8
    assert got["post_total_s"] == sum(got["post_s"].values()) <= got["total_s"]
    plain = bench.measure(voice, bench.score(2), feel="plain", repeats=1)
    assert "rough" not in plain["post_s"] and "finish" not in plain["post_s"]  # nothing asked: not run


def test_timing_changes_no_sample(tmp_path):
    bench = _tool()
    voice = bench.stand_in(tmp_path / "v")
    score = voice.perform(bench.score(2), "rock:1").score
    plain = voice.sing(score, feel="plain")
    with bench.timed() as spent:
        timed = voice.sing(score, feel="plain")
    assert (plain.audio == timed.audio).all() and spent["rough"] > 0


def test_the_engine_s_own_work_stays_under_the_limits(tmp_path):
    """Counted in a fixed piece of numpy work timed beside it, so a slow machine is not a slow engine. All the
    render's time outside the graphs is counted, not only the steps the tool names: today about 1 unit per second
    of audio (nearly all of it the rough voice and the finish), of which about 0.02 outside the named steps. Both
    limits are several times that."""
    bench = _tool()
    voice = bench.stand_in(tmp_path / "v")
    got = bench.measure(voice, bench.score(4), feel="rock:1", repeats=3)
    assert got["units_per_second"] < bench.OWN_LIMIT, got
    assert got["other_units_per_second"] < bench.OTHER_LIMIT, got
    assert got["own_s"] >= got["post_total_s"] and got["own_s"] <= got["total_s"]
    assert got["other_s"] == pytest.approx(got["own_s"] - got["post_total_s"])
    assert bench.unit() > 0


@pytest.mark.parametrize("where", ["roughness", "_ranges"])
def test_a_cost_added_outside_the_named_steps_fails_the_limit(tmp_path, monkeypatch, where):
    """`Voice.roughness` is called between two timed steps and the range check before the graphs: time lost in
    either is in none of the named steps, and still counts."""
    bench = _tool()
    voice = bench.stand_in(tmp_path / "v")
    real, wait = getattr(_voice.Voice, where), 5 * bench.unit()

    def slow(self, *a, **k):
        time.sleep(wait)  # per phrase: 20 units over the 4 phrases, about 1.1 per second of audio
        return real(self, *a, **k)

    monkeypatch.setattr(_voice.Voice, where, slow)
    got = bench.measure(voice, bench.score(4), feel="rock:1", repeats=1)
    assert got["other_s"] > 3.9 * wait and got["own_s"] > got["post_total_s"] + 3.9 * wait
    assert got["other_units_per_second"] > bench.OTHER_LIMIT, got


def test_a_named_step_that_got_several_times_slower_fails_the_limit(tmp_path, monkeypatch):
    bench = _tool()
    voice = bench.stand_in(tmp_path / "v")
    real = _rough.apply

    def slow(*a, **k):
        t = time.perf_counter()
        out = real(*a, **k)
        time.sleep(19 * (time.perf_counter() - t))
        return out

    monkeypatch.setattr(_rough, "apply", slow)
    got = bench.measure(voice, bench.score(2), feel="rock:1", repeats=1)
    assert got["units_per_second"] > bench.OWN_LIMIT, got


def test_the_tail_fade_costs_nothing_to_speak_of(tmp_path):
    bench = _tool()
    voice = bench.stand_in(tmp_path / "v")
    plan = voice.plan(bench.score(4), feel="plain", options=toki.SingOptions(tail=True))
    with bench.timed() as spent:
        song = voice.render(plan)
    assert spent["place"] < 0.05 * max(len(song.audio) / 44100, 1.0)  # under 5 % of real time, with margin
    assert np.isfinite(song.audio).all()


def test_the_tool_runs_from_the_command_line(capsys):
    import json

    bench = _tool()
    assert bench.main(["--repeats", "1", "--lines", "2"]) == 0
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert row["voice"] == "stand-in" and row["post_share"] > 0 and row["unit_s"] > 0
