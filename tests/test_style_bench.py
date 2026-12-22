"""tools/style_bench.py: the pass rule and the statuses on made-up numbers, the bench, the calibration and the
offline check on the stand-in voice (no model), and the two bench scores."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn
from hinase_toki._audio import SR, write_wav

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
    assert got["guards"]["cer"] is True  # not measured: not held against the style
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


def test_the_calibration_tables_in_the_docs_say_that_nothing_is_measured_yet():
    for voice in ("toki-1.5", "toki-1.6"):
        stored = json.loads((ROOT / "docs" / "data" / f"calibration_{voice}.json").read_text(encoding="utf-8"))
        assert stored == sb.stub(voice) and stored["status"] == "not measured"
        assert stored["seed_band"] is None and stored["paired_noise"] is None and stored["response"] is None
    assert "not yet measured" in (ROOT / "docs" / "data" / "README.md").read_text(encoding="utf-8")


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
    asked = sb.asked_of(score, song.plan, song.plan, len(song.audio) / SR)
    assert asked == {1: {"rough": True}}
    got = ms.measure(song.audio, song.plan, None, score, asked=asked)
    assert [n["placed"] for n in got["notes"]] == [[], ["rough"]]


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
