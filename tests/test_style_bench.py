"""tools/style_bench.py: the pass rule and the statuses on made-up numbers, the bench, the calibration and the
offline check on the stand-in voice (no model), and the two bench scores."""

import importlib.util
import json
import math
import types
from pathlib import Path

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn
from hinase_toki import _measure as ms
from hinase_toki._audio import HOP, SR, write_wav

ROOT = Path(__file__).resolve().parents[1]
N = toki.Note


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _tool("style_bench")


def _score():
    return toki.Score(
        [N("か", "A4", 1), N("ぜ", "C5", 3), N.rest(1), N("ら", "B4", 1), N("と", "G4", 2), N.rest(1)], tempo=120
    )


# ---------------------------------------------------------------- the pass rule
def test_a_threshold_is_the_largest_of_the_target_the_audible_step_and_three_times_the_noise():
    assert sb.threshold({"measure": "presence", "min": 2.5}) == (2.5, np.inf)
    assert sb.threshold({"measure": "presence", "min": 1.0}) == (1.5, np.inf)  # the audible step of a band level
    assert sb.threshold({"measure": "presence", "min": 2.5}, noise=1.2) == pytest.approx((3.6, np.inf))
    assert sb.threshold({"measure": "h1h2", "max": -1.0}) == (-np.inf, -2.0)
    assert sb.threshold({"measure": "h1h2", "max": -2.5}, noise=1.0) == (-np.inf, -3.0)
    assert sb.threshold({"measure": "presence", "min": -3.0, "max": -1.0}) == (-3.0, -1.5)  # the near edge only
    assert sb.threshold({"measure": "presence", "min": -1.5, "max": 1.5}, noise=2.0) == (-1.5, 1.5)  # "within"
    assert sb.threshold({"measure": "hnr", "min": 15.0, "abs": True}, noise=9.0) == (15.0, np.inf)  # as written
    assert sb.threshold({"measure": "gesture_gain", "min": 0.6, "max": 1.2}) == (0.6, 1.2)  # no step is known


def test_a_target_passes_when_every_seed_moves_the_same_way_and_the_median_is_in_range():
    assert sb.passes([3.0, 2.6, 4.0], 2.5, np.inf)
    assert not sb.passes([3.0, 2.6, -0.1], 2.5, np.inf)  # one seed the other way
    assert not sb.passes([3.0, 2.0, 2.2], 2.5, np.inf)  # the median short
    assert sb.passes([0.5, -0.4, 0.1], -1.5, 1.5)  # within: the sign is free
    assert sb.passes([16.0, 17.0, 15.5], 15.0, np.inf, relative=False)
    assert not sb.passes([3.0, float("nan"), 4.0], 2.5, np.inf) and not sb.passes([], 0, 1)


def test_the_statuses():
    t = {"measure": "presence", "min": 2.5, "control": "pres", "guard": "cer"}
    assert sb.status(t, [3.0, 2.8, 3.5]) == "met"
    assert sb.status(t, [0.4, 0.2, 0.3]) == "below_noise"  # under the audible step
    assert sb.status(t, [2.0, 2.1, 2.2], noise=0.8) == "below_noise"  # under 3 x the paired noise
    assert sb.status(t, [2.0, 2.1, 2.2]) == "missed"
    assert sb.status(t, [2.0, 2.1, 2.2], at_limit=["pres"]) == "at_bound(pres)"
    assert sb.status(t, [2.0, 2.1, 2.2], at_limit=["pres"], tripped=["cer"]) == "guard(cer)"
    assert sb.status(t, [2.0, 2.1, 2.2], tripped=["clicks"]) == "missed"  # another target's guard
    within = {"measure": "presence", "min": -1.5, "max": 1.5}
    assert sb.status(within, [0.1, -0.2, 0.0], noise=1.0) == "met"
    assert sb.status(within, [2.0, 2.2, 2.1]) == "missed"
    high = {"measure": "hnr", "min": 15.0, "abs": True}
    assert sb.status(high, [16.0, 18.0, 15.2]) == "met" and sb.status(high, [1.0, 2.0, 1.5]) == "missed"
    assert sb.status(t, [float("nan")] * 3) == "missed"


def test_a_measure_is_read_by_name_out_of_a_result():
    result = {"presence": 2.0, "harm": [1.0, 2.0, 3.0], "gesture": {"scoop": {"gain": 0.8}}, "vib": True}
    assert sb.get(result, "presence") == 2.0 and sb.get(result, "harm.2") == 3.0
    assert sb.get(result, "gesture.scoop.gain") == 0.8
    assert np.isnan(sb.get(result, "harm.9")) and np.isnan(sb.get(result, "none")) and np.isnan(sb.get(result, "harm"))


def test_a_targets_file_is_read_and_checked(tmp_path):
    good = tmp_path / "t.yaml"
    good.write_text(
        "- {measure: presence, min: 2.5, must: true, control: pres}\n- {measure: hnr, min: 15, abs: true}\n"
    )
    assert sb.load_targets(good)[0] == {"measure": "presence", "min": 2.5, "must": True, "control": "pres"}
    bad = tmp_path / "bad.yaml"
    bad.write_text("- {measure: presence, least: 2.5}\n")
    with pytest.raises(SystemExit, match="unknown key least"):
        sb.load_targets(bad)
    bad.write_text("presence: 2.5\n")
    with pytest.raises(SystemExit, match="a list"):
        sb.load_targets(bad)


# ---------------------------------------------------------------- telling styles apart
def _points(centre, seed, count=3, spread=0.3):
    rng = np.random.default_rng(seed)
    return [np.asarray(centre, float) + spread * rng.standard_normal(len(centre)) for _ in range(count)]


def test_styles_that_lie_apart_are_named_and_styles_that_lie_together_are_not():
    k = len(sb.IDENTITY)
    a, b, c = np.zeros(k), np.zeros(k), np.zeros(k)
    a[0], b[4], c[9] = 4.0, 4.0, -4.0
    train = {"bright": _points(a, 1), "sweet": _points(b, 2), "close": _points(c, 3)}
    test = {"bright": _points(a, 4), "sweet": _points(b, 5), "close": _points(c, 6)}
    got = sb.identification(train, test)
    assert got["passed"] and all(s["right"] == 1.0 and s["taken_for"] == [] for s in got["styles"].values())
    assert sb.identify(a, sb.centroids(train)) == "bright"
    same = sb.identification(
        {"one": _points(a, 1), "two": _points(a, 2)}, {"one": _points(a, 7, 6), "two": _points(a, 8, 6)}
    )
    assert not same["passed"] and min(s["right"] for s in same["styles"].values()) < sb.ENOUGH
    assert not sb.identification({}, {})["passed"]


def test_a_take_is_a_point_in_units_of_the_seed_band_and_the_quick_check_counts_audible_differences():
    one = {"presence": 3.0, "h1h2": -2.5, "harm": [0.0, 1.0, 2.0, 0.5], "noise": [0, 0, 0, 0]}
    point = sb.vector(one, {"presence": 0.5})
    assert point[sb.IDENTITY.index("presence")] == 6.0 and point[sb.IDENTITY.index("h1h2")] == -2.5
    assert point[sb.IDENTITY.index("harm.2")] == 2.0 and point[sb.IDENTITY.index("hnr")] == 0.0  # not read: no change
    two = {"presence": 0.0, "h1h2": 0.0, "harm": [0.0, 1.0, 0.0, 0.5], "noise": [0, 0, 0, 0]}
    assert sb.differs(one, two) == 3 and sb.differs(one, one) == 0


# ---------------------------------------------------------------- the bench on the stand-in voice
def test_the_bench_sings_plain_and_styled_and_gives_every_target_a_status(performer, capsys):
    targets = [
        {"measure": "presence", "min": 2.5, "must": True, "control": "pres"},
        {"measure": "presence", "min": -1.5, "max": 1.5},
        {"measure": "vib_share", "min": 0.0, "abs": True},
    ]
    got = sb.bench(performer, _score(), "lead", seeds=(1, 2), targets=targets, at_limit=["pres"])
    rows = {(r["measure"], r["abs"]): r for r in got["rows"]}
    assert len(got["pairs"]) == 2 and len(rows[("presence", False)]["got"]) == 2
    # the stand-in sings a sine at the pitch asked whatever the manner: no change of tone to find
    assert [r["status"] for r in got["rows"]] == ["below_noise", "met", "met"]
    assert got["passed"] is False and got["calibrated"] is False
    assert got["guards"]["pitch_cents"] is True and got["guards"]["true_peak"] is True
    assert got["guards"]["cer"] is None and got["guards"]["mos"] is None  # not measured: said so, not "ok"
    lines = sb.table(got)
    assert lines[1].startswith("presence *") and "below_noise" in lines[1] and "2.5.." in lines[1]
    assert any("not measured yet" in line for line in lines) and lines[-1] == "not passed"
    free = sb.bench(performer, _score(), "lead", seeds=(1,))  # no targets: every measure listed, no verdict
    assert [r["measure"] for r in free["rows"]] == list(sb.IDENTITY) and free["passed"] is None
    assert {r["status"] for r in free["rows"]} == {"-"}


def test_the_styled_take_is_measured_against_what_the_performance_asked(performer):
    got = sb.pair(performer, _score(), "lead", 1)
    assert got["paired"]["notes"] == 4 == len(got["styled"]["notes"])
    held = got["styled"]["notes"][1]  # 1.5 s: the manner gives it a vibrato, which the stand-in sings
    assert held["vib_asked"] is True and held["vib"] is True
    assert got["styled"]["take"]["vib_recall"] == 1.0
    assert got["paired"]["vib_cents"] > 5.0  # deeper than the gentle vibrato the voice gives a long note by itself
    assert got["plain"]["notes"][0]["vib"] is False  # half a second of a drifting pitch is not a vibrato
    scoops = got["paired"]["gesture"].get("scoop")
    assert scoops and scoops["gain"] == pytest.approx(1.0, abs=0.15) and scoops["r"] > 0.9
    plain = sb.pair(performer, _score(), "plain", 1)["paired"]  # plain against itself: nothing moves
    assert plain["presence"] == 0.0 and plain["level"] == 0.0 and plain["gesture"] == {}


def test_the_bench_measures_after_the_mix_when_asked(performer):
    pytest.importorskip("scipy")
    dry = sb.pair(performer, _score(), "lead", 1)
    wet = sb.pair(performer, _score(), "lead", 1, mix=True)
    assert wet["plain"]["take"]["loudness"] != dry["plain"]["take"]["loudness"]  # the chain ends at full scale
    assert wet["paired"]["notes"] == 4


def test_true_peak_reads_between_the_samples():
    t = np.arange(4096) / SR
    y = np.sin(2 * np.pi * (SR / 4) * t + np.pi / 4)  # every sample at 0.707 of a full-scale sine
    assert 20 * np.log10(np.abs(y).max()) == pytest.approx(-3.01, abs=0.01)
    assert sb.true_peak(y) == pytest.approx(0.0, abs=0.1)
    assert sb.true_peak(np.zeros(64)) == -120.0


def test_bench_a_feels_get_its_three_parts_and_a_feel_with_its_own_keeps_them():
    feel = sb.with_sections("lead:0.8", sb.SECTIONS_A)
    assert [s["kind"] for s in feel.sections] == ["soft", "mid", "out"] and feel.strength == 0.8
    own = sb.with_sections({"feel": "lead", "sections": [{"from": 0, "to": 8, "kind": "out"}]}, sb.SECTIONS_A)
    assert len(own.sections) == 1
    assert sb.with_sections("plain", sb.SECTIONS_A).sections is None and sb.with_sections("lead", None) == "lead"


# ---------------------------------------------------------------- calibration
def test_the_calibration_plan_names_every_render_and_what_cannot_be_made(performer):
    steps = sb.plan_of(performer)
    names = [s["step"] for s in steps]
    assert names[:6] == ["plain_seed1", "plain_seed2", "plain_seed3", "plain_seed4", "plain_seed5", "timing_only"]
    assert names[6:] == [f[0] for f in sb.FACTORS] + ["high_c6"]
    skipped = {s["step"]: s["skip"] for s in steps if s["skip"]}
    assert "no `shift`" in skipped["shift-300"] and "takes no `ten`" in skipped["ten-3"]
    assert "high_shift" in skipped["high_c6"] and "br+3" not in skipped


def test_calibration_is_made_one_render_at_a_time_and_goes_on_where_it_stopped(performer, tmp_path):
    out = tmp_path / "data" / "calibration.json"
    said = []
    first = sb.calibrate(performer, out, score=_score(), only=["plain_seed1", "plain_seed2"], log=said.append)
    assert said == ["plain_seed1: measured", "plain_seed2: measured"] and first["status"].startswith("partial: ")
    assert json.loads(out.read_text(encoding="utf-8"))["seed_band"]["presence"] is not None
    StandIn.calls = []
    done = sb.calibrate(performer, out, score=_score(), log=said.append)
    assert done["status"] == "measured" and "plain_seed1: measured" not in said[2:]
    assert done["steps"]["shift-300"] == {"skipped": "this engine has no `shift` on a note yet"}
    assert done["steps"]["br+3"]["paired"]["presence"] is not None and "br+3" in done["response"]
    assert done["paired_noise"]["presence"] >= 0 and len(done["seed_band"]) > 10
    StandIn.calls = []
    again = sb.calibrate(performer, out, score=_score(), log=said.append)
    assert again == done and StandIn.calls == []  # all there: nothing is sung again


@pytest.mark.parametrize(("voice", "tension"), [("toki-1.5", False), ("toki-1.6", True)])
def test_the_stored_calibrations_are_whole_and_the_bench_uses_them(voice, tension):
    stored = json.loads((ROOT / "docs" / "data" / f"calibration_{voice}.json").read_text(encoding="utf-8"))
    assert (stored["voice"], stored["status"], stored["bench"]) == (voice, "measured", "tests/data/bench_a.toki.yaml")
    skipped = {name for name, step in stored["steps"].items() if "skipped" in step}
    assert skipped == {"shift-300", "shift+150", "shift+300", "high_c6"} | (set() if tension else {"ten-3"})
    assert set(stored["response"]) == set(stored["steps"]) - skipped - {f"plain_seed{i}" for i in range(1, 6)} - {
        "timing_only"
    }
    for band in ("seed_band", "paired_noise"):
        assert all(math.isfinite(v) and v >= 0 for v in stored[band].values())
        assert {"presence", "h1h2", "hnr", "noise_hi", "level", "vib_cents"} <= set(stored[band])
    assert stored["response"]["br+3"]["noise_hi"] > 3 * stored["paired_noise"]["noise_hi"]
    noise = sb.load_calibration(types.SimpleNamespace(info=types.SimpleNamespace(name=voice)))
    assert noise is not None


def test_a_calibration_that_is_not_measured_is_not_used(performer, monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "DATA", tmp_path)
    assert sb.load_calibration(performer) is None
    (tmp_path / "calibration_toki-test.json").write_text(json.dumps(sb.stub("toki-test")), encoding="utf-8")
    assert sb.load_calibration(performer) is None
    measured = {**sb.stub("toki-test"), "status": "measured", "paired_noise": {"presence": 1.0}}
    (tmp_path / "calibration_toki-test.json").write_text(json.dumps(measured), encoding="utf-8")
    got = sb.bench(
        performer,
        _score(),
        "lead",
        (1,),
        targets=[{"measure": "presence", "min": 2.5}],
        calibration=sb.load_calibration(performer),
    )
    assert got["calibrated"] and got["rows"][0]["wanted"] == [3.0, None] and got["rows"][0]["noise"] == 1.0


# ---------------------------------------------------------------- without a model
def _sung(score, bright=1.0):
    """A take of the score made here: harmonics under a tract-like slope, each note on its pitch."""
    y = np.zeros(int(score.seconds * SR) + SR // 10)
    at = 0.0
    for n in score:
        a, e = int(score.time_at(at) * SR), int(score.time_at(at + n.beats) * SR)
        at += n.beats
        if n.midi is None:
            continue
        hz = 440 * 2 ** ((n.midi - 69) / 12)
        t = np.arange(e - a) / SR
        tone = sum(np.sin(2 * np.pi * k * hz * t) / k ** (2.0 / bright) for k in range(1, int(8000 / hz)))
        y[a:e] = 0.1 * tone * np.clip(t / 0.02, 0, 1) * np.clip((t[-1] - t) / 0.03, 0, 1)
    return y.astype(np.float32)


def test_the_offline_check_reads_what_tilt_and_the_shout_kind_do_to_a_stored_take():
    score = _score()
    got = sb.offline(_sung(score), score)
    assert got["notes"] == 4 and set(got) == {"notes", "before", "tilt+3", "shout0.4", "shout0.8"}
    assert got["tilt+3"]["presence"] == pytest.approx(3.0, abs=0.7) and got["tilt+3"]["centroid"] > 0
    assert got["tilt+3"]["harm"][0] == pytest.approx(0.0, abs=0.7)  # under the shelf: left alone
    assert (
        got["shout0.8"]["presence"] != 0.0 and abs(got["shout0.8"]["presence"]) > abs(got["shout0.4"]["presence"]) * 0.5
    )


def test_the_ablation_sings_each_factor_alone_against_plain(performer):
    said = []
    got = sb.ablate(performer, _score(), log=said.append)
    assert list(got) == ["tilt+3", "gen-0.10", "vowel_br-8", "rough_shout0.8"] == [s.split(":")[0] for s in said]
    assert got["tilt+3"]["air"] is not None and got["vowel_br-8"]["presence"] is not None
    assert got["gen-0.10"] == {"skipped": "this voice takes no `gen`"}  # the stand-in has no gender input
    assert said[1] == "gen-0.10: skipped: this voice takes no `gen`"


# ---------------------------------------------------------------- the command
def test_the_command_says_what_it_needs_and_lists_the_calibration(voice_dir, capsys, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="--voice"):
        sb.main(["lead"])
    from hinase_toki.voice import Voice

    monkeypatch.setattr(sb.toki, "load", lambda name: Voice(name, _session=StandIn))
    with pytest.raises(SystemExit, match="a way of singing"):
        sb.main(["--voice", str(voice_dir)])
    assert sb.main(["--calibrate", "--list", "--voice", str(voice_dir)]) == 0
    listed = capsys.readouterr().out
    assert "plain_seed1" in listed and "[skipped: this engine has no `shift` on a note yet]" in listed
    with pytest.raises(SystemExit, match="--out"):
        sb.main(["--calibrate", "--voice", str(voice_dir)])
    score = tmp_path / "s.toki.yaml"
    _score().save(score)
    assert sb.main(["lead", "--voice", str(voice_dir), "--seeds", "1", "--score", str(score)]) == 0
    assert "guards: " in capsys.readouterr().out
    targets = tmp_path / "t.yaml"
    targets.write_text("- {measure: presence, min: 2.5, must: true}\n")
    args = [
        "lead",
        "--voice",
        str(voice_dir),
        "--seeds",
        "1",
        "--score",
        str(score),
        "--targets",
        str(targets),
        "--json",
    ]
    assert sb.main(args) == 1  # a must target missed
    assert json.loads(capsys.readouterr().out)["rows"][0]["status"] == "below_noise"
    out = tmp_path / "ablation.json"
    assert sb.main(["--ablate", str(score), "--beats", "0:5", "--voice", str(voice_dir), "--out", str(out)]) == 0
    assert set(json.loads(out.read_text(encoding="utf-8"))) == {"tilt+3", "gen-0.10", "vowel_br-8", "rough_shout0.8"}


def test_the_offline_command_reads_a_wav_and_its_score(tmp_path, capsys):
    score = tmp_path / "s.toki.yaml"
    _score().save(score)
    wav = write_wav(tmp_path / "take.wav", _sung(_score()))
    with pytest.raises(SystemExit, match="--score"):
        sb.main(["--offline", str(wav)])
    assert sb.main(["--offline", str(wav), "--score", str(score)]) == 0
    assert json.loads(capsys.readouterr().out)["tilt+3"]["presence"] > 2.0


# ---------------------------------------------------------------- the bench scores
VOWEL = {"あ": "a", "い": "i", "う": "u", "え": "e", "お": "o"}
ONSET = {
    "は": "h", "な": "n", "が": "g", "ゆ": "y", "め": "m", "で": "d", "ちゃ": "ch", "ふ": "f", "る": "r", "か": "k",
    "す": "s", "つ": "ts", "と": "t", "し": "sh", "ず": "z", "じ": "j", "ん": "N", "わ": "w",
}  # fmt: skip
CLASSES = {
    "unvoiced stop": {"k", "t"}, "voiced stop": {"g", "d"}, "fricative": {"s", "sh", "h", "f"},
    "voiced fricative": {"z"}, "affricate": {"ts", "ch", "j"}, "nasal": {"n", "m", "N"}, "flap": {"r"},
    "glide": {"y", "w"},
}  # fmt: skip


def _rows(score):
    out, beat = [], 0.0
    for n in score:
        out.append((n, score.time_at(beat), score.time_at(beat + n.beats)))
        beat += n.beats
    return out


def test_bench_a_holds_what_the_measures_need():
    score = toki.Score.load(sb.BENCH_A)
    rows = _rows(score)
    sung = [(n, a, e) for n, a, e in rows if n.midi is not None]
    assert 22 <= score.seconds <= 27
    assert min(n.midi for n, _, _ in sung) == 57 and max(n.midi for n, _, _ in sung) == 74  # A3-D5
    third = len(rows) // 3  # one line three times
    assert [(n.lyric, n.midi, n.beats) for n, _, _ in rows[:third]] == [
        (n.lyric, n.midi, n.beats) for n, _, _ in rows[third : 2 * third]
    ]
    assert rows[third][1] == pytest.approx(sb.SECTIONS_A[1]["from"] * 0.5) and score.seconds == pytest.approx(24.0)
    line = sung[: len(sung) // 3]
    assert sum(e - a >= 0.9 for _, a, e in line) == 4  # four held notes
    leaps = [abs(b[0].midi - a[0].midi) for a, b in zip(line, line[1:]) if b[1] == pytest.approx(a[2])]
    assert sum(leap in (8, 9) for leap in leaps) == 2  # two leaps of a sixth
    run = [e - a for _, a, e in line if e - a == pytest.approx(0.2)]
    assert len(run) == 8  # a run of 0.2 s notes
    starts = sum(
        1 for i, (n, _, _) in enumerate(rows[:third]) if n.midi is not None and (i == 0 or rows[i - 1][0].midi is None)
    )
    assert starts == 3  # three line starts after rests
    onsets = {ONSET[n.lyric] for n, _, _ in line}
    assert all(onsets & members for members in CLASSES.values()), onsets


def test_bench_b_holds_every_vowel_in_three_registers():
    score = toki.Score.load(sb.BENCH_B)
    sung = [(n, a, e) for n, a, e in _rows(score) if n.midi is not None]
    assert 22 <= score.seconds <= 27 and len(sung) == 15
    assert min(n.midi for n, _, _ in sung) == 55 and max(n.midi for n, _, _ in sung) == 81  # G3-A5
    assert all(e - a >= 0.9 for _, a, e in sung)
    for k, (lo, hi) in enumerate([(55, 62), (64, 72), (74, 81)]):
        part = sung[5 * k : 5 * k + 5]
        assert [VOWEL[n.lyric] for n, _, _ in part] == list("aiueo") and all(lo <= n.midi <= hi for n, _, _ in part)
    by_vowel = {v: {n.midi for n, _, _ in sung if VOWEL[n.lyric] == v} for v in "aiueo"}
    assert all(len(pitches) == 3 for pitches in by_vowel.values())  # what the formant measure lays together


# ---------------------------------------------------------------- what the reviews found
def _held():
    return toki.Score(
        [N("か", "A4", 1), N("ぜ", "C5", 3), N.rest(1), N("ら", "B4", 3), N("と", "G4", 3), N.rest(1)], tempo=120
    )


def test_the_true_peak_guard_reads_the_take_before_the_mix(performer):
    pytest.importorskip("scipy")
    targets = [{"measure": "presence", "min": -1.5, "max": 1.5, "must": True}]
    dry = sb.bench(performer, _score(), "lead", seeds=(1,), targets=targets)
    wet = sb.bench(performer, _score(), "lead", seeds=(1,), targets=targets, mix=True)
    mixed = wet["pairs"][0]["guards"]
    assert sb.true_peak(sb.mixed(performer.sing(_score(), seed=1, feel="plain").audio)) > -0.1  # the chain's own end
    assert mixed["true_peak"] == dry["pairs"][0]["guards"]["true_peak"] and mixed["true_peak"]["ok"] is True
    assert wet["guards"]["true_peak"] is True and "true_peak ok" in "\n".join(sb.table(wet))


def test_a_measure_whose_seed_band_is_nothing_does_not_decide_alone():
    bands = {"presence": 0.5, "vib_share": 0.0}
    point = sb.vector({"presence": 6.0, "vib_share": 0.25}, bands)
    assert point[sb.IDENTITY.index("presence")] == 12.0
    assert point[sb.IDENTITY.index("vib_share")] == pytest.approx(0.25 / sb.LEAST_BAND)
    assert sb.band_of("h1h2", {"h1h2": 0.0}) == pytest.approx(sb.audible("h1h2") / 10)  # a tenth of what is heard
    assert sb.band_of("h1h2", {"h1h2": 0.9}) == 0.9 and sb.band_of("h1h2", None) == 1.0

    def takes(presence, shares):
        return [sb.vector({"presence": presence, "vib_share": s}, bands) for s in shares]

    train = {"bright": takes(6.0, (0.25, 0.25)), "dark": takes(-6.0, (0.375, 0.375))}
    test = {"bright": takes(6.0, (0.375, 0.375, 0.375)), "dark": takes(-6.0, (0.25, 0.25, 0.25))}
    got = sb.identification(train, test)  # 12 dB of presence apart, one held note of eight the other way
    assert got["passed"] and all(s["right"] == 1.0 for s in got["styles"].values())


def test_the_calibration_keeps_no_noise_for_the_styled_takes_own_numbers(performer, tmp_path):
    steps = ["plain_seed1", "plain_seed2", "timing_only"]
    data = sb.calibrate(performer, tmp_path / "c.json", score=_held(), only=steps, log=lambda s: None)
    plain = data["steps"]["plain_seed1"]["take"]
    assert plain["vib_share"] > 0.5  # the stand-in gives its long notes a vibrato: the plain take's own number
    noise = data["paired_noise"]
    assert not set(ms_own()) & set(noise) and not set(ms_own()) & set(data["steps"]["timing_only"]["paired"])
    assert noise["vib_share"] == 0.0 and noise["scoop_share"] == 0.0  # changes against plain, as every other
    assert noise["vib_rate"] < 0.5 < plain["vib_rate"]  # how far the rate moves, not the rate
    for target in ({"measure": "vib_share", "min": 0.2}, {"measure": "vib_rate", "min": 1.5}):
        lo, _hi = sb.threshold(target, float(noise.get(target["measure"], 0.0)))
        assert lo == target["min"]
    # a target on one of the styled take's own numbers is taken as written, whatever noise is handed in
    own = {"measure": "vib_recall", "min": 0.8}
    assert sb.threshold(own, noise=5.0) == (0.8, np.inf) and sb.status(own, [1.0, 1.0, 0.9], noise=5.0) == "met"
    assert sb.status(own, [0.5, 0.5, 0.5], noise=5.0) == "missed"


def ms_own():
    from hinase_toki import _measure as ms

    return ms.OWN


def test_late_is_read_against_the_written_score(performer):
    score = toki.Score(
        [
            N("か", "A4", 1),
            N("ぜ", "C5", 3),
            N("す", "D5", 2),
            N.rest(1),
            N("ら", "B4", 1),
            N("と", "G4", 2),
            N.rest(1),
        ],
        tempo=120,
    )
    from hinase_toki import _measure as ms

    plain = performer.sing(score, seed=1, feel="plain")
    moved = performer.sing(score, seed=1, feel=dict(sb.TIMING_ONLY))
    was = [1000 * (n.vowel - n.start) for n in ms.spans(score, plain.plan)]
    sung = ms.spans(sb._performed(moved, score), moved.plan)
    now = [1000 * (n.vowel - w.start) for n, w in zip(sung, ms.spans(score))]  # against where it was written
    assert max(abs(a - b) for a, b in zip(now, was)) > 8.0  # the performance moved notes inside the lines
    blind = [1000 * (n.vowel - n.start) for n in sung]  # against its own moved note: the move is not seen
    assert max(abs(a - b) for a, b in zip(blind, was)) < max(abs(a - b) for a, b in zip(now, was))
    got = sb.pair(performer, score, dict(sb.TIMING_ONLY), 1)
    assert [n["late"] for n in got["styled"]["notes"]] == pytest.approx(now, abs=0.1)
    assert [n["late"] for n in got["plain"]["notes"]] == pytest.approx(was, abs=0.1)
    assert got["paired"]["onset_sd"] == pytest.approx(float(np.std(now) - np.std(was)), abs=0.1)
    assert got["paired"]["onset_sd"] > 1.0


def test_a_note_made_rough_is_named_to_the_meter(performer):
    from hinase_toki import _measure as ms

    score = toki.Score([N("か", "A4", 2), N("ぜ", "C5", 2).replace(rough=0.6), N.rest(1)], tempo=120)
    song = performer.sing(score, seed=1, feel="plain")
    asked = ms.asked_of(score, song.plan, song.plan, len(song.audio) / SR)
    assert asked == {1: {"rough": True}}
    got = ms.measure(song.audio, song.plan, None, score, asked=asked)
    assert [n["placed"] for n in got["notes"]] == [[], ["rough"]]


def test_both_revisions_drops_are_asked_of_the_meter_and_a_note_can_hold_a_scoop_as_well(performer):
    from hinase_toki import _measure as ms

    plain = toki.Score([N("ら", "A4", 2), N.rest(1)] * 3, tempo=120)
    says = [{"fall": 3.0}, {"drop": 300, "drop_ms": 200}, {"drop": 300, "drop_ms": 200, "scoop": 1.0}]
    line = [n.replace(**says[i // 2]) if n.midi is not None else n for i, n in enumerate(plain)]
    score = toki.Score(line, tempo=120)
    song, base = (performer.sing(s, seed=1, feel="plain") for s in (score, plain))
    seconds = len(song.audio) / SR
    asked = ms.asked_of(score, song.plan, base.plan, seconds)
    kinds = [[g["kind"] for g in ms.gestures(asked[i])] for i in (0, 2, 4)]
    assert kinds == [["drop"], ["drop"], ["scoop", "drop"]]
    for i in (2, 4):  # the pitch the engine was asked to drop by, at the note's very end
        assert ms.gestures(asked[i])[-1]["cents"].min() == pytest.approx(-300, abs=30)
    styled = ms.measure(song.audio, song.plan, None, score, asked=asked)
    theirs = ms.measure(base.audio, base.plan, None, plain)
    got = ms.paired(styled, theirs)["gesture"]
    assert got["drop"]["notes"] == 3 and got["scoop"]["notes"] == 1
    assert got["drop"]["gain"] == pytest.approx(1.0, abs=0.15)  # the stand-in sings what it is asked
    assert styled["notes"][2]["placed"] == ["drop", "scoop"]
    worst, unread = sb.pitch_off(styled["notes"], theirs["notes"])
    assert worst <= 30.0 and unread == 0  # neither gesture is a pitch that is off


def test_the_crest_after_the_mix_is_the_takes_and_the_changes(performer):
    from hinase_toki import _measure as ms

    got = sb.pair(performer, _score(), "rock@2", 1)
    song = performer.sing(_score(), seed=1, feel="rock@2")
    want = ms.crest(sb.mixed(song.audio), ms.spans(song.plan.performance.score, song.plan))
    one, two = got["styled"]["take"]["crest_mix"], got["plain"]["take"]["crest_mix"]
    assert one == pytest.approx(want, abs=1e-6) and got["paired"]["crest_mix"] == pytest.approx(one - two)
    assert sb.known("crest_mix", True) and sb.known("crest_mix", False) and sb.known("am_x", False)


def test_every_target_of_a_style_is_a_measure_the_bench_knows(tmp_path):
    import yaml

    from hinase_toki import styles

    for name, style in styles.STYLES.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump([dict(t) for t in style["targets"]]), encoding="utf-8")
        assert len(sb.load_targets(path)) == len(style["targets"])


def test_a_targets_file_with_a_name_or_a_number_that_is_none_is_refused(tmp_path):
    bad = tmp_path / "bad.yaml"
    for text, said in (
        ("- {measure: presense, min: 2.5}\n", "presense: no such measure"),
        ("- {measure: harm.7, min: 1}\n", "harm.7: no such measure"),
        ("- {measure: formant, min: 3, abs: true}\n", "formant: no such measure of a take"),
        ("- {measure: presence, min: loud}\n", "min: loud is not a number"),
        ("- {measure: presence, max: [1]}\n", "max: .* is not a number"),
        ("- {measure: presence, min: 3, max: 1}\n", "min 3.* is over max 1"),
        ("- {measure: presence, min: 1, must: 3}\n", "must: 3 is not true or false"),
    ):
        bad.write_text(text)
        with pytest.raises(SystemExit, match=said):
            sb.load_targets(bad)
    good = tmp_path / "good.yaml"
    good.write_text(
        "- {measure: harm.2, min: 1.5}\n- {measure: gesture.scoop.gain, min: 0.6}\n- {measure: vib_recall, min: 1}\n"
        "- {measure: hnr, min: 15, abs: true}\n- {measure: noise.3, max: -40, abs: true}\n"
        "- {measure: level_range_x, min: 1.2}\n- {measure: formant, min: 3}\n"
    )
    assert len(sb.load_targets(good)) == 7
    for name in sb.IDENTITY:
        assert sb.known(name, False), name


def test_the_command_refuses_what_it_cannot_read_by_name(voice_dir, tmp_path, monkeypatch, capsys):
    from hinase_toki.voice import Voice

    monkeypatch.setattr(sb.toki, "load", lambda name: Voice(name, _session=StandIn))
    score = tmp_path / "s.toki.yaml"
    _score().save(score)
    for seeds in ("", ",", "1,two", "1.5", "0", "-2"):
        with pytest.raises(SystemExit, match="--seeds"):
            sb.main(["lead", "--voice", str(voice_dir), "--score", str(score), "--seeds", seeds])
    out = tmp_path / "c.json"
    with pytest.raises(SystemExit, match="plain_seed9: no such step .*plain_seed1"):
        sb.main(["--calibrate", "--voice", str(voice_dir), "--out", str(out), "--step", "plain_seed9"])
    assert not out.exists()
    out.write_text('{"voice": "toki-test", "steps": {"plain_seed1": {"take": {"pres', encoding="utf-8")
    with pytest.raises(SystemExit, match="c.json: not a calibration file"):
        sb.main(["--calibrate", "--voice", str(voice_dir), "--out", str(out), "--step", "plain_seed1"])
    assert out.read_text(encoding="utf-8").endswith('{"pres')  # left as it is: nothing is written over it
    for beats in ("four", "2", "8:2", ":", "400:800"):
        with pytest.raises(SystemExit, match="--beats"):
            sb.main(["--ablate", str(score), "--beats", beats, "--voice", str(voice_dir)])
    with pytest.raises(SystemExit, match="--identify: two or more"):
        sb.main(["--identify", "", "--voice", str(voice_dir)])
    gone = str(tmp_path / "none.yaml")
    for flag in ("--score", "--targets", "--ablate"):
        with pytest.raises(SystemExit, match=f"{flag}: no such file"):
            sb.main(["lead", "--voice", str(voice_dir), flag, gone])
    with pytest.raises(SystemExit, match="--offline: no such file"):
        sb.main(["--offline", str(tmp_path / "none.wav"), "--score", str(score)])
    for count in (0, 100):
        write_wav(tmp_path / "short.wav", np.zeros(count, np.float32))
        with pytest.raises(SystemExit, match="--offline: .*too short"):
            sb.main(["--offline", str(tmp_path / "short.wav"), "--score", str(score)])
    write_wav(tmp_path / "silent.wav", np.zeros(SR // 5, np.float32))  # no vowel in it: read, nothing to say
    assert sb.main(["--offline", str(tmp_path / "silent.wav"), "--score", str(score)]) == 0
    capsys.readouterr()


def test_a_calibration_file_is_written_whole_or_not_at_all(performer, tmp_path, monkeypatch):
    out = tmp_path / "data" / "c.json"
    sb.calibrate(performer, out, score=_score(), only=["plain_seed1"], log=lambda s: None)
    before = out.read_text(encoding="utf-8")
    assert [p.name for p in out.parent.iterdir()] == ["c.json"]  # nothing left beside it

    def stopped(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(sb.os, "replace", stopped)  # the run is stopped while the next step is written
    with pytest.raises(KeyboardInterrupt):
        sb.calibrate(performer, out, score=_score(), only=["plain_seed2"], log=lambda s: None)
    assert out.read_text(encoding="utf-8") == before and json.loads(before)["steps"].keys() == {"plain_seed1"}
    assert [p.name for p in out.parent.iterdir()] == ["c.json"]
    monkeypatch.setattr(sb, "DATA", tmp_path)
    (tmp_path / "calibration_toki-test.json").write_text('{"status": "measured", "paired_n', encoding="utf-8")
    with pytest.raises(SystemExit, match="calibration_toki-test.json: not a calibration file"):
        sb.load_calibration(performer)


# ---------------------------------------------------------------- the guards and the pass decision
def _pair(presence=3.0, **tripped):
    """What `pair` gives, made up: the change of presence and the guards (those named with their `ok`)."""
    names = ("pitch_cents", "pitch_read", "high_ok", "clicks", "leaks", "ceiling_gain", "true_peak", "cer", "bad_notes")
    held = {name: {"value": 0, "ok": tripped.get(name, None if name == "cer" else True)} for name in names}
    return {"styled": {"take": {}}, "plain": {"take": {}}, "paired": {"presence": presence}, "guards": held}


def test_the_bench_passes_only_with_every_must_target_met_and_no_guard_tripped(monkeypatch):
    must = [{"measure": "presence", "min": 2.5, "must": True}, {"measure": "presence", "min": 40.0}]
    made = iter(())

    def bench(*pairs, targets=must):
        nonlocal made
        made = iter(pairs)
        return sb.bench(None, None, "lead", seeds=range(1, len(pairs) + 1), targets=targets)

    monkeypatch.setattr(sb, "pair", lambda *a, **k: next(made))
    good = bench(_pair(), _pair(3.5))
    assert [r["status"] for r in good["rows"]] == ["met", "missed"]
    assert good["passed"] is True and sb.table(good)[-1].startswith("passed")  # a target that is no must may miss
    assert bench(_pair(), _pair(0.5))["passed"] is False  # a must target missed on the median
    assert bench(_pair(), _pair(-3.0), _pair())["passed"] is False  # one seed the other way
    for name in ("pitch_cents", "pitch_read", "high_ok", "clicks", "leaks", "ceiling_gain", "true_peak", "bad_notes"):
        got = bench(_pair(), _pair(**{name: False}))  # tripped on one seed of two
        assert got["guards"][name] is False and got["passed"] is False, name
        assert [r["status"] for r in got["rows"]][0] == "met" and sb.table(got)[-1] == "not passed"
        assert f"{name} TRIPPED" in "\n".join(sb.table(got))
    assert bench(_pair(), _pair(leaks=False), targets=None)["passed"] is None  # no targets: no verdict


def test_a_guard_that_was_not_measured_is_said_to_be_not_measured(monkeypatch, capsys):
    made = iter([_pair(), _pair(bad_notes=None)])
    monkeypatch.setattr(sb, "pair", lambda *a, **k: next(made))
    got = sb.bench(None, None, "lead", seeds=(1, 2), targets=[{"measure": "presence", "min": 2.5, "must": True}])
    assert got["guards"]["cer"] is None and got["guards"]["bad_notes"] is None and got["guards"]["leaks"] is True
    assert got["passed"] is True  # what could not be measured is not held against the style
    lines = "\n".join(sb.table(got))
    assert "cer not measured" in lines and "bad_notes not measured" in lines and "leaks ok" in lines
    assert "cer ok" not in lines and "bad_notes ok" not in lines
    assert "bad_notes: not measured without the [song] extra" in lines and "they need models" in lines
    shown = json.loads(sb._dump({k: v for k, v in got.items() if k != "pairs"}))["guards"]
    assert shown["cer"] is None and shown["bad_notes"] is None and shown["leaks"] is True


def _sides(off=0.0, gain=1.0, clicks=0, leaks=0, high=float("nan"), peak=0.5, notes=2):
    """A styled take and its plain one as `guards` is handed them, made up."""
    from types import SimpleNamespace

    def side(off, gain, clicks, leaks, high, peak):
        song = SimpleNamespace(gain=gain, plan=None)
        rows = [{"index": i, "off": 0.0, "dur": 0.5, "trace": np.zeros(40)} for i in range(notes)]
        rows[-1] = {**rows[-1], "off": off, "trace": np.full(40, off)}
        got = {"notes": rows, "take": {"high_ok": high, "clicks": clicks, "leaks": leaks}}
        return {"song": song, "audio": np.full(64, peak, np.float32), "score": None}, got

    mine, styled = side(off, gain, clicks, leaks, high, peak)
    base, plain = side(0.0, 1.0, 0, 0, float("nan"), 0.5)
    return mine, base, styled, plain


GUARDS = [
    ("pitch_cents", {"off": 51.0}, {"off": 49.0}),
    ("pitch_cents", {"off": -80.0}, {"off": -49.0}),
    ("pitch_read", {"off": float("nan")}, {}),
    ("high_ok", {"high": 0.5}, {"high": 1.0}),
    ("high_ok", {"high": 0.0}, {}),
    ("clicks", {"clicks": 1}, {}),
    ("leaks", {"leaks": 2}, {}),
    ("ceiling_gain", {"gain": 0.85}, {"gain": 0.9}),
    ("true_peak", {"peak": 1.0}, {"peak": 0.98}),
]


@pytest.mark.parametrize("name, trips, holds", GUARDS)
def test_each_guard_trips_on_what_it_guards_against_and_on_nothing_else(monkeypatch, name, trips, holds):
    monkeypatch.setattr(sb, "_audit", lambda mine, base: {})
    measured = {"pitch_cents", "pitch_read", "high_ok", "clicks", "leaks", "ceiling_gain", "true_peak"}
    clean = sb.guards(*_sides(**holds))
    assert {k for k, g in clean.items() if g["ok"] is True} == measured, clean
    assert clean["cer"]["ok"] is None and clean["mos"]["ok"] is None and "not measured" in clean["cer"]["note"]
    got = sb.guards(*_sides(**trips))
    assert {k for k, g in got.items() if g["ok"] is False} == {name}, got


def test_without_the_song_extra_the_audit_guards_are_not_measured_and_a_note_not_sung_still_trips(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_audit(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "hinase_toki.song" and "audit" in (fromlist or ()):
            raise ImportError("no scipy here")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_audit)
    got = sb.guards(*_sides(off=float("nan")))
    for name in ("squeaks", "sung_breaths", "bad_notes"):
        assert got[name]["ok"] is None and "[song] extra" in got[name]["note"]
    assert got["pitch_read"] == {"value": 1, "ok": False}  # the note plain sings and the styled take does not


def _voiced(curve, level=0.1):
    """Six harmonics on a pitch curve (midi, a value a sample)."""
    phase = 2 * np.pi * np.cumsum(440.0 * 2.0 ** ((curve - 69.0) / 12.0)) / SR
    return level * sum(np.sin(k * phase) / k for k in range(1, 7))


@pytest.mark.parametrize("dur, cents, over", [(0.3, 300, 0.2), (0.4, 300, 0.2), (0.3, 200, 0.12)])
def test_the_pitch_guard_takes_out_the_gesture_that_was_asked(dur, cents, over):
    """A drop asked on a short line end lies inside the note's steady part: sung as asked it is no pitch off."""
    from hinase_toki import _measure as ms
    from hinase_toki._audio import HOP

    def take(drop, sharp=0.0):
        n = int(dur * SR)
        t = np.arange(n) / SR
        asked = np.full(n, 64.0) - drop / 100 * 0.5 * (1 - np.cos(np.pi * np.clip((t - (dur - over)) / over, 0, 1)))
        rest = np.zeros(int(0.15 * SR))
        y = _voiced(asked + sharp / 100) * np.clip(t / 0.01, 0, 1) * np.clip((dur - t) / 0.03, 0, 1)
        guide = np.concatenate([rest, 440.0 * 2.0 ** ((asked - 69.0) / 12.0), rest])[HOP // 2 :: HOP]
        span = ms.Span(0, 0.15, 0.15 + dur, 64, "a", 0.15, True, True, 0.0, "a", 0.15 + dur, None)
        at = (int(0.15 * SR / ms.THOP) + np.arange(int(dur * SR / ms.THOP) + 1) + 0.5) * ms.THOP / SR - 0.15
        curve = -drop * 0.5 * (1 - np.cos(np.pi * np.clip((at - (dur - over)) / over, 0, 1)))
        want = {0: {"gesture": {"kind": "drop", "cents": curve, "anchor": "end"}}} if drop else None
        y = np.concatenate([rest, y, rest]).astype(np.float32)
        return ms.measure(y, None, guide, None, notes=[span], asked=want)["notes"]

    plain, styled = take(0), take(cents)
    worst, unread = sb.pitch_off(styled, plain)
    assert worst <= 15.0 and unread == 0  # sung exactly as asked
    bare = [{**styled[0], "gesture": None}]
    if (dur, cents) == (0.3, 300):  # the same take without its gesture named: the drop reads as a pitch that is off
        assert sb.pitch_off(bare, plain)[0] > 50.0
    worst, _ = sb.pitch_off(take(cents, sharp=80.0), plain)  # the gesture taken out, a pitch that is off stays
    assert worst == pytest.approx(80.0, abs=15.0)


# ---------------------------------------------------------------- files and arguments that are not what they say
def test_a_calibration_file_of_another_voice_is_not_continued(performer, tmp_path):
    out = tmp_path / "calibration_toki-1.5.json"
    before = (ROOT / "docs" / "data" / "calibration_toki-1.5.json").read_text(encoding="utf-8")
    out.write_text(before, encoding="utf-8")
    StandIn.calls = []
    with pytest.raises(SystemExit, match="the calibration of voice 'toki-1.5', not of 'toki-test'"):
        sb.calibrate(performer, out, score=_score(), only=["plain_seed1"], log=lambda s: None)
    assert out.read_text(encoding="utf-8") == before and StandIn.calls == []  # nothing sung, nothing written
    out.write_text('{"voice": "toki-test", "status": "x", "steps": {"plain_seed1": 5}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="not a calibration file"):  # a step that is no step
        sb.calibrate(performer, out, score=_score(), only=["plain_seed1"], log=lambda s: None)


TARGETS = [
    ("- {measure: presence, must: true}\n", "presence: a target has a min, a max or both"),
    ("- {measure: presence}\n", "a min, a max or both"),
    ("[]\n", "a list of .*one or more"),
    ("\n", "a list of"),
    ("- {measure: presence, min: .nan, must: true}\n", "min: nan is not a number"),
    ("- {measure: presence, max: .inf}\n", "max: inf is not a number"),
    ("- {measure: harm.\u00b2, min: 1}\n", "no such measure"),
    ("- {measure: presence, min: 1\n", "not a targets file that can be read"),
]


@pytest.mark.parametrize("text, said", TARGETS)
def test_a_targets_file_that_asks_nothing_or_cannot_be_read_is_refused(tmp_path, text, said):
    path = tmp_path / "t.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match=said):
        sb.load_targets(path)
    path.write_bytes(b"\xff\xfe- {measure: presence, min: 1}")
    with pytest.raises(SystemExit, match="not a targets file that can be read"):
        sb.load_targets(path)


def test_a_number_is_a_number_in_the_digits_0_to_9():
    for seeds in ("\u00b2", "1,\u00b2", "\u2460"):
        with pytest.raises(SystemExit, match="--seeds"):
            sb.seeds_of(seeds)
    assert sb.seeds_of(" 1 , 2 ") == [1, 2]
    assert not sb.known("harm.\u00b2", False) and sb.known("harm.2", False)
    assert (
        np.isnan(sb.get({"harm": [1.0, 2.0, 3.0]}, "harm.\u00b2"))
        and sb.get({"harm": [1.0, 2.0, 3.0]}, "harm.2") == 3.0
    )


def test_the_command_ends_with_a_message_and_not_with_a_traceback(voice_dir, tmp_path, monkeypatch, capsys):
    from hinase_toki.voice import Voice

    loaded = []
    monkeypatch.setattr(sb.toki, "load", lambda name: loaded.append(name) or Voice(name, _session=StandIn))
    score = tmp_path / "s.toki.yaml"
    _score().save(score)
    common = ["--voice", str(voice_dir), "--score", str(score)]
    with pytest.raises(SystemExit, match="--seeds"):
        sb.main(["lead", *common, "--seeds", "\u00b2"])
    with pytest.raises(SystemExit, match="feel: one of .*not 'nosuchfeel'"):
        sb.main(["nosuchfeel", *common, "--seeds", "1"])
    targets = tmp_path / "t.yaml"
    for text, said in (("- {measure: presence, min: 1\n", "not a targets file"), ("[]\n", "one or more")):
        targets.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit, match=said):
            sb.main(["lead", *common, "--seeds", "1", "--targets", str(targets)])
    assert loaded == []  # each said before a model is loaded
    (tmp_path / "junk.wav").write_bytes(b"not a wav at all")
    with pytest.raises(SystemExit, match="--offline: .*junk.wav: not a wav that can be read"):
        sb.main(["--offline", str(tmp_path / "junk.wav"), "--score", str(score)])
    bad = tmp_path / "bad.toki.yaml"
    bad.write_text("notes: [\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="bad.toki.yaml"):
        sb.main(["lead", "--voice", str(voice_dir), "--score", str(bad), "--seeds", "1"])
    out = tmp_path / "new" / "folder" / "ablation.json"  # a folder that is not there yet is made
    assert sb.main(["--ablate", str(score), "--voice", str(voice_dir), "--out", str(out)]) == 0
    assert set(json.loads(out.read_text(encoding="utf-8"))) == {"tilt+3", "gen-0.10", "vowel_br-8", "rough_shout0.8"}
    (tmp_path / "file").write_text("x", encoding="utf-8")
    StandIn.calls = []
    with pytest.raises(SystemExit, match="--out: .*its folder cannot be made"):
        sb.main(["--ablate", str(score), "--voice", str(voice_dir), "--out", str(tmp_path / "file" / "a.json")])
    assert StandIn.calls == []  # said before anything is sung
    capsys.readouterr()


def test_a_take_of_bench_a_is_read_offline_when_its_score_is_named(tmp_path, capsys):
    score = toki.Score.load(sb.BENCH_A)
    wav = write_wav(tmp_path / "take.wav", _sung(score))
    for path in (sb.BENCH_A, Path(sb.BENCH_A).resolve()):
        assert sb.main(["--offline", str(wav), "--score", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["notes"] == sum(n.midi is not None for n in score) > 40
    with pytest.raises(SystemExit, match="--offline: --score SCORE"):
        sb.main(["--offline", str(wav)])


# ---------------------------------------------------------------- what the bench does with what it is given
def _made(*pairs):
    made = iter(pairs)
    return lambda *a, **k: next(made)


def test_an_abs_target_reads_the_styled_takes_own_number_and_a_change_reads_the_paired_one(monkeypatch):
    one = {**_pair(0.25), "styled": {"take": {"presence": 6.0}}}
    two = {**_pair(0.5), "styled": {"take": {"presence": 7.0}}}
    monkeypatch.setattr(sb, "pair", _made(one, two))
    targets = [{"measure": "presence", "min": 5.0, "abs": True}, {"measure": "presence", "min": 5.0}]
    own, change = sb.bench(None, None, "lead", seeds=(1, 2), targets=targets)["rows"]
    assert own["got"] == [6.0, 7.0] and own["status"] == "met" and own["abs"] is True
    assert change["got"] == [0.25, 0.5] and change["status"] == "below_noise"


def test_a_guard_the_run_itself_found_tripped_explains_a_missed_target(monkeypatch):
    target = [{"measure": "presence", "min": 4.0, "guard": "clicks", "control": "pres"}]
    monkeypatch.setattr(sb, "pair", _made(_pair(2.0), _pair(2.0, clicks=False)))
    got = sb.bench(None, None, "lead", seeds=(1, 2), targets=target)
    assert got["guards"]["clicks"] is False and got["rows"][0]["status"] == "guard(clicks)"
    monkeypatch.setattr(sb, "pair", _made(_pair(2.0), _pair(2.0, leaks=False)))  # another guard: no reason
    assert sb.bench(None, None, "lead", seeds=(1, 2), targets=target)["rows"][0]["status"] == "missed"
    monkeypatch.setattr(sb, "pair", _made(_pair(2.0), _pair(2.0)))
    known = sb.bench(None, None, "lead", seeds=(1, 2), targets=target, tripped=["clicks"], at_limit=["pres"])
    assert known["rows"][0]["status"] == "guard(clicks)"  # a guard known to trip is named before the limit
    monkeypatch.setattr(sb, "pair", _made(_pair(2.0), _pair(2.0)))
    assert sb.bench(None, None, "lead", seeds=(1, 2), targets=target, at_limit=["pres"])["rows"][0]["status"] == (
        "at_bound(pres)"
    )


@pytest.fixture
def command(voice_dir, tmp_path, monkeypatch):
    """The command on the stand-in voice with `bench` looked at: (run, the arguments `bench` was called with)."""
    from hinase_toki.voice import Voice

    monkeypatch.setattr(sb.toki, "load", lambda name: Voice(name, _session=StandIn))
    monkeypatch.setattr(sb, "DATA", tmp_path / "data")
    seen = []

    def bench(voice, score, feel, seeds, **more):
        seen.append({"score": score, "feel": feel, "seeds": list(seeds), **more})
        return {"rows": [], "guards": {}, "pairs": [], "passed": None, "calibrated": False}

    monkeypatch.setattr(sb, "bench", bench)
    return (lambda *args: sb.main([*args, "--voice", str(voice_dir)])), seen


def test_the_command_gives_bench_a_its_three_parts_and_another_score_none(command, tmp_path, capsys):
    run, seen = command
    assert run("lead") == 0
    assert seen[-1]["feel"].manner == "lead" and seen[-1]["feel"].sections == sb.SECTIONS_A
    assert len(seen[-1]["score"]) == len(toki.Score.load(sb.BENCH_A)) and seen[-1]["seeds"] == [1, 2, 3]
    other = tmp_path / "s.toki.yaml"
    _score().save(other)
    assert run("lead", "--score", str(other), "--seeds", "4,7") == 0
    assert seen[-1]["feel"] == "lead" and seen[-1]["seeds"] == [4, 7]  # no parts are known of another score
    capsys.readouterr()


def test_the_command_hands_on_the_mix_the_limits_the_guards_and_the_voices_calibration(command, tmp_path, capsys):
    run, seen = command
    assert run("lead") == 0
    assert seen[-1]["mix"] is False and seen[-1]["at_limit"] == [] and seen[-1]["tripped"] == []
    assert seen[-1]["calibration"] is None and seen[-1]["targets"] is None  # no file of this voice
    stored = {**sb.stub("toki-test"), "status": "measured", "paired_noise": {"presence": 0.5}, "seed_band": {"low": 2}}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "calibration_toki-test.json").write_text(json.dumps(stored), encoding="utf-8")
    targets = tmp_path / "t.yaml"
    targets.write_text("- {measure: presence, min: 2.5}\n", encoding="utf-8")
    assert run("lead", "--mix", "--at-limit", "pres,gen", "--tripped", "cer", "--targets", str(targets)) == 0
    assert seen[-1]["mix"] is True and seen[-1]["at_limit"] == ["pres", "gen"] and seen[-1]["tripped"] == ["cer"]
    assert seen[-1]["calibration"] == stored and seen[-1]["targets"] == [{"measure": "presence", "min": 2.5}]
    capsys.readouterr()


def test_a_calibration_file_that_says_another_voice_is_not_read_for_this_one(performer, monkeypatch, tmp_path):
    """The file is found by its name: one copied or renamed by hand would give its bands to this voice."""
    monkeypatch.setattr(sb, "DATA", tmp_path)
    other = {**sb.stub("toki-1.5"), "status": "measured", "paired_noise": {"presence": 9.0}}
    (tmp_path / "calibration_toki-test.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(SystemExit, match="the calibration of voice 'toki-1.5', not of 'toki-test'"):
        sb.load_calibration(performer)
    (tmp_path / "calibration_toki-test.json").write_text(json.dumps({**other, "voice": "toki-test"}), encoding="utf-8")
    assert sb.load_calibration(performer)["paired_noise"] == {"presence": 9.0}


# ---------------------------------------------------------------- telling styles apart: which takes, which bands
def test_the_styles_are_learnt_on_two_seeds_of_bench_a_and_tested_on_takes_not_learnt_from(monkeypatch):
    sung, bands_seen = [], []
    a, b = len(toki.Score.load(sb.BENCH_A)), len(toki.Score.load(sb.BENCH_B))

    def take(voice, score, feel, seed, **more):
        return {"bench": "A" if len(score) == a else "B", "seed": seed}

    def pair(voice, score, feel, seed, plain=None, **more):
        name = feel if isinstance(feel, str) else feel.manner
        sections = None if isinstance(feel, str) else feel.sections
        sung.append((plain["bench"], seed, name, sections is not None))
        learnt = plain["bench"] == "A" and seed in (1, 2)
        # learnt: lead up, sweet down. Held out: both sing as lead does: sweet is taken for lead there
        return {"paired": {"presence": 6.0 if name == "lead" or not learnt else -6.0}}

    def vector(result, bands=None):
        bands_seen.append(bands)
        return real(result, bands)

    real = sb.vector
    assert a != b
    monkeypatch.setattr(sb, "take", take)
    monkeypatch.setattr(sb, "pair", pair)
    monkeypatch.setattr(sb, "vector", vector)
    bands = {"presence": 0.5}
    got = sb.identify_styles(None, ["lead", "sweet"], {"seed_band": bands})
    assert [s[:2] for s in sung[::2]] == [("A", 1), ("A", 2), ("A", 3), ("B", 1), ("B", 2)]
    assert {s[3] for s in sung if s[0] == "A"} == {True} and {s[3] for s in sung if s[0] == "B"} == {False}
    assert got["styles"]["lead"] == {"right": 1.0, "taken_for": [], "takes": 3}
    assert got["styles"]["sweet"] == {"right": 0.0, "taken_for": ["lead"], "takes": 3}  # none of them learnt from
    assert got["passed"] is False
    assert len(bands_seen) == 10 and all(seen is bands for seen in bands_seen)  # every take in the voice's bands
    assert sb.identify_styles(None, ["lead", "sweet"], None)["passed"] is False and bands_seen[-1] is None


def test_the_seed_bands_decide_what_a_take_is_taken_for():
    """A measure that scatters widely from seed to seed says little: in its band's units it lies near."""
    lead = {"presence": 3.0, "low": 0.0}
    sweet = {"presence": 0.0, "low": 3.0}
    take = {"presence": 2.0, "low": 2.5}  # nearer sweet as written; presence is the steadier measure
    for bands, name in (
        (None, "sweet"),
        ({"presence": 0.2, "low": 3.0}, "lead"),
        ({"presence": 3.0, "low": 0.2}, "sweet"),
    ):
        centres = {"lead": sb.vector(lead, bands), "sweet": sb.vector(sweet, bands)}
        assert sb.identify(sb.vector(take, bands), centres) == name, bands


def test_the_identify_command_passes_or_fails_with_what_was_found(command, monkeypatch, tmp_path, capsys):
    run, _ = command
    stored = {**sb.stub("toki-test"), "status": "measured", "seed_band": {"presence": 0.5}}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "calibration_toki-test.json").write_text(json.dumps(stored), encoding="utf-8")
    asked = []

    def found(passed):
        def identify_styles(voice, feels, calibration=None):
            asked.append((list(feels), calibration))
            return {"styles": {}, "passed": passed}

        return identify_styles

    monkeypatch.setattr(sb, "identify_styles", found(True))
    assert run("--identify", "lead, sweet") == 0
    monkeypatch.setattr(sb, "identify_styles", found(False))
    assert run("--identify", "lead,sweet") == 1
    assert asked == [(["lead", "sweet"], stored)] * 2
    assert json.loads(capsys.readouterr().out.split("}\n{")[0] + "}")["passed"] is True
    with pytest.raises(SystemExit, match="feel: one of .*not 'nosuch'"):  # said before anything is sung
        run("--identify", "lead,nosuch")
    assert len(asked) == 2


# ---------------------------------------------------------------- the audit's guards
@pytest.mark.parametrize(
    "name, mine, base, ok",
    [
        ("squeaks", {"squeaks": [3]}, {}, False),
        ("squeaks", {}, {"squeaks": [3]}, True),  # the plain take's own: not the style's
        ("sung_breaths", {"sung_breaths": [1, 2]}, {}, False),
        ("sung_breaths", {}, {"sung_breaths": [1]}, True),
        ("bad_notes", {"bad_notes": [4, 5]}, {"bad_notes": [4]}, False),  # more than plain sings badly
        ("bad_notes", {"bad_notes": [4]}, {"bad_notes": [4]}, True),
        ("bad_notes", {}, {"bad_notes": [4]}, True),
    ],
)
def test_the_audits_guards_trip_on_what_they_guard_against_and_on_nothing_else(monkeypatch, name, mine, base, ok):
    pytest.importorskip("scipy")
    from hinase_toki.song import audit

    empty = {"squeaks": [], "sung_breaths": [], "bad_notes": []}
    found = {"mine": {**empty, **mine}, "base": {**empty, **base}}
    monkeypatch.setattr(audit, "audit", lambda audio, score, plan=None: found[audio])
    takes = [{"audio": who, "score": None, "song": type("Song", (), {"plan": None})()} for who in ("mine", "base")]
    got = sb._audit(*takes)
    assert {k: g["ok"] for k, g in got.items()} == {k: (ok if k == name else True) for k in empty}
    assert got[name]["value"] == len(found["mine"][name])


# ---------------------------------------------------------------- the calibration: what is sung, what is kept
def test_the_seed_band_is_the_spread_over_every_plain_seed(performer):
    data = sb.stub("toki-test")
    for seed, value in zip(sb.CALIBRATION_SEEDS, (1.0, 2.0, 3.0, 6.0, 8.0)):
        data["steps"][f"plain_seed{seed}"] = {"take": {"presence": value, "low": 1.0, "air": None}}
    sb._summarise(data, performer)
    assert data["seed_band"] == {"presence": round(float(np.std([1.0, 2.0, 3.0, 6.0, 8.0])), 4), "low": 0.0}
    assert data["seed_band"]["presence"] == pytest.approx(2.6077, abs=1e-4)
    one = sb.stub("toki-test")
    one["steps"]["plain_seed1"] = {"take": {"presence": 1.0}}
    sb._summarise(one, performer)
    assert one["seed_band"] is None  # one seed has no spread


def test_each_calibration_step_sings_what_it_is_named_for(performer, tmp_path, monkeypatch):
    sung = []
    real = sb.pair

    def pair(voice, score, feel, seed, **more):
        sung.append((feel, seed, [dict(n.expr) for n in score if n.midi is not None]))
        return real(voice, score, feel, seed, **more)

    monkeypatch.setattr(sb, "pair", pair)
    steps = ["timing_only", "br+3", "br-3", "voi-3"]
    done = sb.calibrate(performer, tmp_path / "c.json", score=_score(), only=steps, log=lambda _: None)
    by_step = dict(zip(steps, sung))
    assert len(sung) == len(steps) and {s[1] for s in sung} == {1}
    assert by_step["timing_only"][0] == sb.TIMING_ONLY and by_step["timing_only"][2] == [{}] * 4  # the score as it is
    for name, key, value in (("br+3", "br", 3.0), ("br-3", "br", -3.0), ("voi-3", "voi", -3.0)):
        assert by_step[name][0] == "plain", name  # the factor alone, on the plain voice
        assert by_step[name][2] == [{key: value}] * 4, name  # on every sung note
    assert done["steps"]["timing_only"]["paired"]["late"] is not None
    assert set(done["response"]) == {"br+3", "br-3", "voi-3"}


def test_the_ablation_sings_each_factor_and_no_other(performer, monkeypatch):
    sung = []
    real = sb.take

    def take(voice, score, feel, seed, **more):
        sung.append((feel, [dict(n.expr) for n in score if n.midi is not None], more.get("options")))
        return real(voice, score, feel, seed, **more)

    monkeypatch.setattr(sb, "take", take)
    sb.ablate(performer, _score(), log=lambda _: None)
    assert [s[0] for s in sung] == ["plain"] * 4  # plain, then the three factors this voice takes
    assert sung[0][1] == [{}] * 4 and sung[0][2] is None
    assert sung[1][1] == [{"tilt": 3.0}] * 4 and sung[1][2] is None
    assert sung[2][1] == [{}] * 4 and sung[2][2].vowel_br == -8.0
    assert sung[3][1] == [{"rough": 0.8, "rough_type": sb._rough.code("shout")}] * 4 and sung[3][2] is None


# ---------------------------------------------------------------- more that ends with a message
def test_a_target_too_large_to_be_a_number_a_seed_too_large_and_a_score_that_is_no_text_are_refused(
    voice_dir, tmp_path, monkeypatch
):
    from hinase_toki.voice import Voice

    loaded = []
    monkeypatch.setattr(sb.toki, "load", lambda name: loaded.append(name) or Voice(name, _session=StandIn))
    targets = tmp_path / "t.yaml"
    for key in ("min", "max"):
        targets.write_text(f"- {{measure: presence, {key}: 1{'0' * 400}}}\n", encoding="utf-8")
        with pytest.raises(SystemExit, match=f"presence: {key}: 10+ is not a number"):
            sb.load_targets(targets)
    targets.write_text(f"- {{measure: presence, min: 1{'0' * 30}}}\n", encoding="utf-8")
    assert sb.load_targets(targets)[0]["min"] == 10**30  # a whole number a float holds is one
    score = tmp_path / "s.toki.yaml"
    _score().save(score)
    common = ["lead", "--voice", str(voice_dir), "--score", str(score)]
    for seeds in ("9" * 30, "1,1000000000", "0"):
        with pytest.raises(SystemExit, match="--seeds: whole numbers from 1 to 999999999"):
            sb.main([*common, "--seeds", seeds])
    assert sb.seeds_of("1, 999999999") == [1, 999999999]
    binary = tmp_path / "b.toki.yaml"
    binary.write_bytes(bytes(range(256)))
    with pytest.raises(SystemExit, match="--score: .*b.toki.yaml: not a score that can be read"):
        sb.main(["lead", "--voice", str(voice_dir), "--score", str(binary), "--seeds", "1"])
    assert loaded == []  # each said before a model is loaded
    wav = write_wav(tmp_path / "take.wav", np.zeros(SR, np.float32))
    with pytest.raises(SystemExit, match="--score: .*b.toki.yaml: not a score that can be read"):
        sb.main(["--offline", str(wav), "--score", str(binary)])
    with pytest.raises(SystemExit, match="--ablate: .*b.toki.yaml: not a score that can be read"):
        sb.main(["--ablate", str(binary), "--voice", str(voice_dir)])


def test_a_vibrato_rate_no_voice_sings_does_not_end_the_bench(performer):
    """A score may carry any `vib_rate`: the meter finds no vibrato at 400 Hz, and says so."""
    score = toki.Score(
        [N("か", "A4", 1), N("ぜ", "C5", 3, vib=0.4, vib_rate=400), N.rest(1), N("ら", "B4", 1)], tempo=120
    )
    got = sb.pair(performer, score, "lead", 1)
    assert got["styled"]["notes"][1]["vib_asked"] is True and got["styled"]["notes"][1]["vib"] is False


def test_the_pitch_guard_passes_over_a_note_both_takes_whisper_and_not_over_one_that_is_lost():
    def take(seed, whispered, voiced=True):
        t = np.arange(SR) / SR
        breath = 0.05 * np.random.default_rng(seed).standard_normal(SR)
        tone = 0.3 * sum(np.sin(2 * np.pi * 440 * k * t) / k for k in range(1, 9)) if voiced else 0.0 * t
        rows = [
            ms.Span(0, 0.0, 1.0, 69, "か", 0.0, True, False, 0.0),
            ms.Span(1, 1.0, 2.0, 69, "す", 1.0, False, True, 0.0, whispered=whispered),
        ]
        guide = np.full(2 * SR // HOP + 2, 440.0)
        return ms.measure(np.r_[tone, breath], None, guide, None, notes=rows)["notes"]

    worst, unread = sb.pitch_off(take(1, True), take(2, True))
    assert worst < 1.0 and unread == 0
    assert sb.pitch_off(take(1, True, voiced=False), take(2, True))[1] == 1  # a note plain sings and this one lost
