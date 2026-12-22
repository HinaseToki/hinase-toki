"""`toki style check`: a style measured on a song of one's own, one plain and one styled render with the same seed.

What is measured is the meter's (hinase_toki._measure), what is wanted the style's own `targets`
(hinase_toki.styles). A single seed says less than the style bench (tools/style_bench.py) does with three, and one
song less than the bench scores: a target met here is a sign, not a proof. Nothing here hears how a take sounds.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from . import perform, styles
from ._audio import SR
from .errors import ScoreError
from .score import Score

NOT_MEASURED = ("cer", "mos")  # the guards that need a recogniser or a judge


def meter() -> Any:
    """The meter (hinase_toki._measure). A version without it says so before anything is sung."""
    try:
        return importlib.import_module("hinase_toki._measure")
    except ModuleNotFoundError as e:
        if e.name != "hinase_toki._measure":
            raise
        raise ScoreError("toki style check needs the meter (hinase_toki._measure), which this version lacks") from None


def wanted(feel: Any) -> perform.Feel:
    """The feel to check: a style, that is a manner by name at revision 2."""
    got = perform.Feel.parse(feel)
    if got.manner is None or got.manner == "plain":
        raise ScoreError(f"toki style check: name a style ({', '.join(f'{k}@2' for k in styles.STYLES)})")
    if got.rev < styles.REV:
        raise ScoreError(f"toki style check: {got.manner} is revision 1, which has no targets: --feel {got.manner}@2")
    return got


def asked(score: Score) -> dict[int, dict[str, Any]]:
    """What a performed score asks of its notes that the meter reads a note by: its vibrato and that it is rough.
    (The pitch asked of a gesture is the bench's to work out: the targets on gestures are not measured here.)"""
    out: dict[int, dict[str, Any]] = {}
    for i, n in enumerate(score):
        want: dict[str, Any] = {}
        if n.expr.get("vib", 0) > 0:
            want["vib"] = {"rate": n.expr.get("vib_rate")}
        if n.expr.get("rough", 0) > 0:
            want["rough"] = True
        if want:
            out[i] = want
    return out


def read(result: Mapping[str, Any], name: str) -> float:
    """A measure by its name (`presence`; `gesture.drop.gain`: inside a mapping; `harm.2`: a band), nan where the
    meter does not have it."""
    at: Any = result
    for part in name.split("."):
        if isinstance(at, Mapping):
            at = at.get(part)
        elif isinstance(at, (list, tuple)) and part.isdigit() and int(part) < len(at):
            at = at[int(part)]
        else:
            at = None
    if isinstance(at, bool) or not isinstance(at, (int, float, np.floating, np.integer)):
        return float("nan")
    return float(at)


STILL = 0.02  # a note whose level swings by less than this (a share) is still: what a ratio to it is read against


def swing(styled: Mapping[str, Any], plain: Mapping[str, Any]) -> float:
    """How many times as much the level swings on the notes made rough as on the same notes sung plain (`am_x`; the
    median over them), nan where none was. The meter gives the two swings (`am`), and their difference."""
    theirs = {n["index"]: n for n in plain["notes"]}
    got = [
        float(n["am"]) / max(float(theirs[n["index"]]["am"]), STILL)
        for n in styled["notes"]
        if "rough" in n.get("placed", ()) and n["index"] in theirs
    ]
    got = [x for x in got if x == x]
    return float(np.median(got)) if got else float("nan")


def rows(targets: Sequence[Mapping[str, Any]], styled: Any, change: Any) -> list[dict[str, Any]]:
    """Every target with what was got: `met`, `missed` or `not measured`."""
    out = []
    for t in targets:
        got = read(styled["take"] if t.get("abs") else change, str(t["measure"]))
        lo, hi = t.get("min"), t.get("max")
        if got != got:
            said = "not measured"
        else:
            inside = (lo is None or got >= lo) and (hi is None or got <= hi)
            said = "met" if inside else "missed"
        out.append(
            {
                "measure": t["measure"],
                "abs": bool(t.get("abs")),
                "must": bool(t.get("must")),
                "min": lo,
                "max": hi,
                "got": None if got != got else round(got, 3),
                "status": said,
                "control": t.get("control"),
            }
        )
    return out


def check(
    voice: Any,
    score: Score,
    feel: perform.Feel,
    *,
    seed: int = 1,
    lyrics: str | None = None,
    meter: Any,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The score sung plain and in the style, one after the other, and the style's targets on the difference.
    meter: what `meter()` gives."""
    ms = meter
    say = log or (lambda _m: None)
    singer = styles.Singer(voice.info.name)
    assert feel.manner is not None
    style = styles.resolved(feel.manner, feel.style, singer)
    say("singing it plain")
    plain = voice.sing(score, feel="plain", seed=seed, lyrics=lyrics)
    say(f"singing it {feel.manner}@{feel.rev}")
    song = voice.sing(score, feel=feel, seed=seed, lyrics=lyrics)
    done = song.plan.performance
    say(done.line)
    one = ms.measure(song.audio, song.plan, None, done.score, asked=asked(done.score), grid=score)
    two = ms.measure(plain.audio, plain.plan, None, score, grid=score)
    change = {"am_x": swing(one, two), **ms.paired(one, two)}
    guards = {k: read(one["take"], k) for k in ("clicks", "leaks", "high_ok")}
    return {
        "style": feel.manner,
        "strength": done.strength,
        "voice": voice.info.name,
        "seed": seed,
        "seconds": round(len(song.audio) / SR, 1),
        "targets": rows(style.get("targets", ()), one, change),
        "guards": {k: None if v != v else v for k, v in guards.items()},
        "not_measured": list(NOT_MEASURED),
    }


def table(got: Mapping[str, Any]) -> list[str]:
    """The result as lines."""
    out = [
        f"{got['style']}@{styles.REV} at {got['strength']:g} against plain: {got['voice']}, seed {got['seed']}, "
        f"{got['seconds']:g} s",
        f"{'measure':<22}{'wanted':>14}{'got':>10}  status",
    ]
    for r in got["targets"]:
        lo, hi = ("" if r[k] is None else f"{r[k]:g}" for k in ("min", "max"))
        name = f"{r['measure']}{' (its own)' if r['abs'] else ''}{' *' if r['must'] else ''}"
        number = "-" if r["got"] is None else f"{r['got']:.2f}"
        more = f" ({r['control']} moves it)" if r["status"] == "missed" and r["control"] else ""
        out.append(f"{name:<22}{f'{lo}..{hi}':>14}{number:>10}  {r['status']}{more}")
    said = ", ".join(f"{k} {'-' if v is None else f'{v:g}'}" for k, v in got["guards"].items())
    return [
        *out,
        f"guards: {said}; words ({got['not_measured'][0]}) and naturalness ({got['not_measured'][1]}) are not measured",
        "* a target the style must meet. One seed on one song: a sign, not a proof; the style bench sings three",
    ]
