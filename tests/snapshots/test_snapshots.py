"""Snapshots that need no model: what the engine decides and writes, kept in tests/snapshots/data/.

A change anywhere under the voice (the performance, the plan, what the acoustic graph is given, the files written)
fails here, case by case, with the values that moved. A change made on purpose writes the snapshots again:

    TOKI_SNAPSHOTS=update pytest tests/snapshots

and says so in the CHANGELOG (under "Sound changes" when a take sounds different: CONTRIBUTING.md).

Every case runs on stand-in graphs (tests/fakes.py, tests/song/song_fakes.py) and made-up scores. Numbers computed in
floating point are compared within float noise (the platforms' maths libraries differ in the last bits); the bytes
of a written file are compared exactly, but for the curves of a baked project (see `_baked_differences`).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import hinase_toki as toki
from fakes import TOKI_JSON, StandIn, make_voice_dir
from hinase_toki import openutau, perform, styles
from hinase_toki.plan import _voice_for
from hinase_toki.voice import Voice, _controls

DATA = Path(__file__).parent / "data"
UPDATE = os.environ.get("TOKI_SNAPSHOTS") == "update"
N = toki.Note
MANNERS = ("auto", *perform.MANNERS)
SEEDS = (1, 7)
DOUBLE = (1e-7, 1e-9)  # relative, absolute: a Python float
SINGLE = (1e-5, 1e-4)  # a float32 array (what the graphs are given)


# ---------------------------------------------------------------- the scores (made up)
def song() -> toki.Score:
    """Four lines in two parts, a long rest between them: steps, leaps, held ends, a breath, short notes."""
    a = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 0.5), N("あ", 65, 0.5), N("わ", 72, 2), N.rest(1)]
    b = [N("て", 67, 1), N("な", 65, 0.5), N("す", 64, 0.5), N("ぼ", 62, 1), N("く", 60, 3), N.rest(1)]
    c = [N("な", 69, 0.5), N("く", 71, 0.5), N("て", 72, 1), N("か", 74, 1), N("ぜ", 76, 2), N.breath(0.5)]
    d = [N("あ", 74, 1), N("ら", 72, 0.5), N("わ", 71, 0.5), N("と", 69, 1), N("す", 67, 4)]
    return toki.Score([*a, *b, N.rest(4), *c, *d], 120)


def short() -> toki.Score:
    """Two phrases, with written expression on a few notes (the stand-in voices' kana)."""
    notes = [
        N("か", "A4", 1),
        N("ぜ", "C5", 1, dyn=-3),
        N("ら", "B4", 2, vib=0.4),
        N.rest(1),
        N("と", "G4", 1, br=4),
        N("あ", "A4", 2),
    ]
    return toki.Score(notes, 110)


def bold() -> toki.Score:
    """The short score with wide gender, breath, voicing, dynamics and velocity: a baked lane then moves by more than
    the steps a last-bit difference can move it (`_baked_differences`)."""
    notes = [
        N("か", "A4", 1, gen=0.4, br=8),
        N("ぜ", "C5", 1, gen=-0.4, br=-6, dyn=-6),
        N("ら", "B4", 2, gen=0.2, br=10, voi=-6, vel=1.3),
        N.rest(1),
        N("と", "G4", 1, gen=-0.3, br=6),
        N("あ", "A4", 2, br=-8),
    ]
    return toki.Score(notes, 110)


def edited() -> toki.Score:
    """A project with everything a file can hold: expression, phonemes, a tempo map, curves, seeds, settings."""
    s = toki.Score(
        [
            N("か", "A4", 1, dyn=-2.5, vib=0.3, vib_rate=5.5, vib_delay=0.2, vib_in=0.1, vib_out=0.1),
            N("ぜ", "C5", 0.5, phonemes=["z", "e"], ph_len=[0.05, None]),
            N.rest(0.5),
            N.breath(0.5),
            N("ら", "B4", 1.5, scoop=0.3, br=3, rough=0.4, rough_type="growl"),
            N("と", "G4", 1, cents=-20, gen=0.2, vel=1.2),
            N("あ", "A4", 2, fall=0.5, port=0.1),
        ],
        tempo=[(0, 110), (4, 96)],
    )
    s.curves["pitch"] = toki.Curve([(0.5, 0), (0.9, 40), (1.3, 0)], unit="cents")
    s.curves["dynamics"] = toki.Curve([(0.0, 0), (3.0, -6)], unit="dB", interp="smooth")
    s.curves["velocity"] = toki.Curve([(1.0, 1.0), (2.0, 1.3)], mode="scale")
    s.phrase_seeds = {1: 9}
    s.meta = {"voice": "toki-1.5", "seed": 3, "options": {"vowel_br": -6}, "time_signatures": [[0, 4, 4]]}
    return s


# ---------------------------------------------------------------- stand-in voices
class Tensed(StandIn):
    """The stand-in graphs and a tension predictor (as Toki 1.6 has) that answers a slow rise."""

    def run(self, _, f):
        if self.kind == "tenling":
            n = f["tokens"].shape[1]
            return [np.zeros((1, n, 4), "float32"), np.zeros((1, n), bool)]
        if self.kind == "tenvar":
            return [np.linspace(-1, 1, f["pitch"].shape[1], dtype="float32")[None]]
        return super().run(_, f)


ACOUSTIC_15 = "use_key_shift_embed: true\nuse_speed_embed: true\nuse_tension_embed: false\n"


def voice_15(root: Path) -> Voice:
    """Flagged as Toki 1.5 is: gender and velocity, no tension."""
    d = make_voice_dir(root, {**TOKI_JSON, "name": "toki-1.5", "noise_inputs": True})
    (d / "acoustic" / "dsconfig.yaml").write_text(ACOUSTIC_15, encoding="utf-8")
    return Voice(d, _session=StandIn)


def voice_16(root: Path) -> Voice:
    """Flagged as Toki 1.6 is: Toki 1.5's inputs, tension, and a tension predictor with a bias."""
    d = make_voice_dir(
        root, {**TOKI_JSON, "name": "toki-1.6", "noise_inputs": True, "tension": {"folder": "tension", "bias": 1.9}}
    )
    (d / "acoustic" / "dsconfig.yaml").write_text(
        ACOUSTIC_15.replace("tension_embed: false", "tension_embed: true"), encoding="utf-8"
    )
    (d / "tension").mkdir()
    for name in ("tenling.x.linguistic.onnx", "tenvar.x.variance.onnx"):
        (d / "tension" / name).write_bytes(b"")
    (d / "tension" / "x.phonemes.json").write_bytes((d / "acoustic" / "x.phonemes.json").read_bytes())
    return Voice(d, _session=Tensed)


# ---------------------------------------------------------------- what is kept
def _value(x: Any) -> Any:
    """Plain data for JSON: arrays tagged as such (compared as float32), everything else as it is."""
    if isinstance(x, np.ndarray):
        return {"array": [round(float(v), 6) for v in x.ravel()], "shape": list(x.shape)}
    if isinstance(x, dict):
        return {str(k): _value(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_value(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _score(s: toki.Score) -> dict[str, Any]:
    return {
        "tempo": s.tempo,
        "notes": [[n.lyric, n.midi, n.beats, dict(sorted(n.expr.items())), n.phonemes, n.ph_len] for n in s],
        "curves": {k: [c.unit, c.mode, c.interp, c.points] for k, c in sorted(s.curves.items())},
    }


def performed(manner: str, seed: int, singer: styles.Singer | None = None) -> dict[str, Any]:
    """The song performed for a voice that takes everything Toki 1.6 takes (tension and gender included)."""
    controls = _controls({"use_key_shift_embed": True, "use_speed_embed": True, "use_tension_embed": True})
    done = perform.perform(song(), None if manner == "auto" else manner, seed=seed, controls=controls, singer=singer)
    return {"line": done.line, "feel": done.as_mapping(), "score": _score(done.score)}


PARTS = [
    {"from": 0, "to": 2.5, "kind": "soft"},  # the first line runs through two parts: the ten's step is spread
    {"from": 2.5, "to": 17, "kind": "out"},
    {"from": 17, "to": 22.5, "kind": "soft"},
    {"from": 22.5, "to": 29.5, "kind": "out"},
]


def performed_in_parts(seed: int) -> dict[str, Any]:
    """The song in soft and sung-out parts, for a voice that takes tension: the notes' ten (the lines' mean level,
    held inside under and over, limited in how fast it moves) is in no other snapshot."""
    controls = _controls({"use_key_shift_embed": True, "use_speed_embed": True, "use_tension_embed": True})
    done = perform.perform(song(), perform.Feel("lead", sections=PARTS), seed=seed, controls=controls)
    return {"line": done.line, "feel": done.as_mapping(), "score": _score(done.score)}


def _plan(p: toki.Plan) -> dict[str, Any]:
    return {
        "tempo": p.tempo,
        "phrases": [
            {
                "index": ph.index,
                "start": ph.start,
                "seed": ph.seed,
                "phonemes": ph.phonemes,
                "durations": ph.durations,
                "pitch": np.asarray(ph.pitch),
                "curves": {k: np.asarray(v) for k, v in sorted(ph.curves.items())},
            }
            for ph in p.phrases
        ],
    }


def planned(root: Path) -> dict[str, Any]:
    """plan.make on the song tests' stand-in graphs (they sing 60 cents sharp)."""
    from song_fakes import FakeSession, _fake_voice_dir

    d = _fake_voice_dir(root)
    (d / "toki.json").write_text(json.dumps(TOKI_JSON), encoding="utf-8")
    v = Voice(d, _session=FakeSession)
    sc = toki.Score(
        [N("か", 69, 1), N("ぜ", 72, 1), N("ら", 71, 2, vib=0.4), N.rest(1), N("と", 67, 1), N("あ", 69, 3)], 100
    )
    return {"plain": _plan(v.plan(sc, feel="plain")), "lead": _plan(v.plan(sc, feel="lead", seed=2))}


def conditions(v: Voice, feel: str = "lead") -> dict[str, Any]:
    """What the acoustic graph is given for each phrase of the short score, performed in the manner lead."""
    plan = v.plan(short(), feel=feel, seed=2)
    out = []
    for p in plan.phrases:
        feeds, dyn = _voice_for(v._engine, p, plan).conditions(p._plan, plan.options)
        out.append({"feeds": {k: np.asarray(a) for k, a in sorted(feeds.items())}, "dyn": np.asarray(dyn)})
    return {"performance": plan.performance.line if plan.performance else "", "phrases": out}


# ---------------------------------------------------------------- comparing
def _differences(got: Any, want: Any, where: str = "") -> list[str]:
    if isinstance(want, dict) and "array" in want and set(want) == {"array", "shape"}:
        if not isinstance(got, dict) or got.get("shape") != want["shape"]:
            return [f"{where}: shape {got.get('shape') if isinstance(got, dict) else got} != {want['shape']}"]
        a, b = np.asarray(got["array"]), np.asarray(want["array"])
        bad = ~np.isclose(a, b, rtol=SINGLE[0], atol=SINGLE[1])
        if bad.any():
            i = int(np.argmax(bad))
            return [f"{where}: {int(bad.sum())} of {len(b)} values moved (first [{i}]: {a[i]:g} != {b[i]:g})"]
        return []
    if isinstance(want, dict) and isinstance(got, dict):
        if set(got) != set(want):
            return [f"{where}: keys {sorted(set(got) ^ set(want))} added or gone"]
        return [d for k in want for d in _differences(got[k], want[k], f"{where}.{k}")]
    if isinstance(want, list) and isinstance(got, list):
        if len(got) != len(want):
            return [f"{where}: {len(got)} items != {len(want)}"]
        return [d for i, (g, w) in enumerate(zip(got, want)) for d in _differences(g, w, f"{where}[{i}]")]
    if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        ok = math.isclose(got, want, rel_tol=DOUBLE[0], abs_tol=DOUBLE[1])
        return [] if ok else [f"{where}: {got!r} != {want!r}"]
    return [] if got == want and type(got) is type(want) else [f"{where}: {got!r} != {want!r}"]


def check_data(name: str, made: Any) -> None:
    got = json.loads(json.dumps(_value(made), ensure_ascii=False))
    path = DATA / f"{name}.json"
    if UPDATE or not path.exists():
        path.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if not UPDATE:
            pytest.fail(f"{path.name} was missing and is written now: look at it, commit it")
        return
    want = json.loads(path.read_text(encoding="utf-8"))
    moved = _differences(got, want, name)
    assert not moved, f"{len(moved)} differences (TOKI_SNAPSHOTS=update writes them):\n" + "\n".join(moved[:20])


def _baked_differences(got: str, want: str) -> list[str]:
    """Two baked projects compared with their curves as OpenUtau samples them (every 5 ticks): a curve's points are
    the ones a line cannot skip (openutau._thin) over values rounded to whole steps, so a last-bit difference in
    the maths can keep another point or move a value by a step. Everything else must be the same."""
    a, b = yaml.safe_load(got), yaml.safe_load(want)
    out = []
    for i, (pa, pb) in enumerate(zip(a["voice_parts"], b["voice_parts"])):
        ca, cb = ({c["abbr"]: c for c in p.pop("curves")} for p in (pa, pb))
        if set(ca) != set(cb):
            out.append(f"part {i}: curves {sorted(ca)} != {sorted(cb)}")
        for abbr in sorted(set(ca) & set(cb)):
            x = np.arange(0, max(ca[abbr]["xs"][-1], cb[abbr]["xs"][-1]) + 1, openutau.PITCH_TICKS)
            ya, yb = (np.interp(x, c[abbr]["xs"], c[abbr]["ys"]) for c in (ca, cb))
            if np.abs(ya - yb).max() > 2:  # each within half a step of its samples, a sample a step off at most
                at = int(np.argmax(np.abs(ya - yb)))
                out.append(f"part {i} {abbr}: tick {x[at]}: {ya[at]:g} != {yb[at]:g}")
    return out + ([] if a == b else ["the project besides its curves"])


def check_bytes(name: str, written: Path, same: Callable[[str, str], list[str]] | None = None) -> None:
    """The file as written, byte for byte, or (same) as that function compares two texts."""
    path = DATA / name
    if UPDATE or not path.exists():
        path.write_bytes(written.read_bytes())
        if not UPDATE:
            pytest.fail(f"{path.name} was missing and is written now: look at it, commit it")
        return
    raw, kept = written.read_bytes(), path.read_bytes()  # bytes: read as text, CRLF and LF would be the same file
    if raw == kept:
        return
    got, want = raw.decode("utf-8"), kept.decode("utf-8")
    if same is not None and got.replace("\r\n", "\n") != want.replace("\r\n", "\n"):
        moved = same(got, want)
        assert not moved, f"{name} differs (TOKI_SNAPSHOTS=update writes it):\n" + "\n".join(moved[:20])
        return
    rows = [(i, g, w) for i, (g, w) in enumerate(zip(got.splitlines(), want.splitlines()), 1) if g != w]
    first = f"line {rows[0][0]}: {rows[0][1]!r} != {rows[0][2]!r}" if rows else "the lengths differ"
    if got.replace("\r\n", "\n") == want.replace("\r\n", "\n"):
        first = "the line ends differ (CRLF and LF)"
    pytest.fail(f"{name} differs (TOKI_SNAPSHOTS=update writes it): {first}")


# ---------------------------------------------------------------- the cases
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("manner", MANNERS)
def test_the_performance(manner, seed):
    check_data(f"perform_{manner}_{seed}", performed(manner, seed))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("style", styles.STYLES)
def test_the_performance_in_a_style(style, seed):
    """Revision 2, for Toki 1.6 as its defaults are."""
    check_data(f"perform_{style}@2_{seed}", performed(f"{style}@2", seed, styles.Singer("toki-1.6", 0.46)))


def test_a_change_of_the_automatic_strength_is_caught(monkeypatch):
    want = json.loads((DATA / "perform_auto_1.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(perform, "AUTO_STRENGTH", perform.AUTO_STRENGTH + 0.05)
    got = json.loads(json.dumps(_value(performed("auto", 1)), ensure_ascii=False))
    assert _differences(got, want, "perform_auto_1")


@pytest.mark.parametrize("seed", SEEDS)
def test_the_performance_in_soft_and_sung_out_parts(seed):
    check_data(f"perform_parts_{seed}", performed_in_parts(seed))


@pytest.mark.parametrize("name, value", [("TENSION_SLEW", 4.0), ("TENSION_UNDER", 5.0), ("TENSION_LINES", False)])
def test_a_change_of_how_tension_follows_the_parts_is_caught(monkeypatch, name, value):
    want = json.loads((DATA / "perform_parts_1.json").read_text(encoding="utf-8"))
    assert any("ten" in n[3] for n in want["score"]["notes"] if len(n) > 3)
    monkeypatch.setattr(perform, name, value)
    got = json.loads(json.dumps(_value(performed_in_parts(1)), ensure_ascii=False))
    assert _differences(got, want, "perform_parts_1")


def test_the_plan(tmp_path):
    check_data("plan", planned(tmp_path / "voice"))


@pytest.mark.parametrize("make", [voice_15, voice_16], ids=["toki-1.5", "toki-1.6"])
def test_what_the_acoustic_graph_is_given(tmp_path, make):
    v = make(tmp_path / "voice")
    check_data(f"conditions_{v.info.name}", conditions(v))


@pytest.mark.parametrize("make", [voice_15, voice_16], ids=["toki-1.5", "toki-1.6"])
def test_what_the_acoustic_graph_is_given_in_a_style(tmp_path, make):
    v = make(tmp_path / "voice")
    check_data(f"conditions_{v.info.name}_rev2", conditions(v, "shout@2"))


@pytest.mark.parametrize("suffix", [".txt", ".toki.yaml", ".ustx"])
def test_the_bytes_a_score_saves(tmp_path, suffix):
    out = tmp_path / f"edited{suffix}"
    edited().save(out)
    check_bytes(f"save{suffix}", out)


BAKES = {"plain": (short, "plain"), "lead": (short, "lead"), "bold": (bold, "plain")}


def baked(tmp_path: Path, case: str) -> tuple[Path, dict[str, Any]]:
    score, feel = BAKES[case]
    out = tmp_path / f"{score.__name__}.ustx"  # the project is named after its file
    return out, openutau.bake(voice_15(tmp_path / "voice"), score(), out, seed=2, feel=feel)


@pytest.mark.parametrize("case", BAKES)
def test_the_bytes_bake_writes(tmp_path, case):
    out, report = baked(tmp_path, case)
    check_bytes(f"bake_{case}.ustx", out, _baked_differences)
    said = {k: v for k, v in report.items() if k != "path"}
    said["curves"] = sorted(said["curves"])  # how many points each kept: see _baked_differences
    check_data(f"bake_{case}", said)


@pytest.mark.parametrize("name, by", [("GENDER_RANGE", 1.8), ("BREATH_STEP", 1.04)])
def test_a_change_of_a_baked_lanes_scale_is_caught(monkeypatch, tmp_path, name, by):
    monkeypatch.setattr(openutau, name, getattr(openutau, name) * by)
    out, _ = baked(tmp_path, "bold")
    assert _baked_differences(out.read_text(encoding="utf-8"), (DATA / "bake_bold.ustx").read_text(encoding="utf-8"))
