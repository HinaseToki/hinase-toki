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


def mixed(audio: Any) -> Any:
    """A take after the mix's voice chain (`song.mix.polish`, `song.mix.voice_chain`: it ends at full scale). Needs
    the [song] extra (ImportError without it)."""
    from .song import mix

    return mix.voice_chain(mix.polish(np.asarray(audio, np.float32)))


def after_mix(
    styled: Mapping[str, Any],
    plain: Mapping[str, Any],
    change: Mapping[str, Any],
    mine: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    meter: Any,
) -> dict[str, Any]:
    """`crest_mix` (dB: the crest factor of a take after the mix's voice chain) put into both takes' numbers, and
    the change with it. styled, plain: what the meter read of the takes; change: of the two against each other;
    mine, base: the takes themselves ({"song", "score"}). nan without the [song] extra."""
    for result, take in ((styled, mine), (plain, base)):
        if "crest_mix" in result["take"]:  # one plain take serves many styled ones
            continue
        try:
            audio = mixed(take["song"].audio)
        except ImportError:
            result["take"]["crest_mix"] = float("nan")
        else:
            result["take"]["crest_mix"] = meter.crest(audio, meter.spans(take["score"], take["song"].plan))
    return {**change, "crest_mix": styled["take"]["crest_mix"] - plain["take"]["crest_mix"]}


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
    seconds = max(len(song.audio), len(plain.audio)) / SR
    asked = ms.asked_of(done.score, song.plan, plain.plan, seconds)
    one = ms.measure(song.audio, song.plan, None, done.score, asked=asked, grid=score)
    two = ms.measure(plain.audio, plain.plan, None, score, grid=score)
    if len(one["notes"]) == len(two["notes"]):  # the same notes in the same order: matched one to one
        for a, b in zip(one["notes"], two["notes"]):
            a["index"] = b["index"]
    mine, base = {"song": song, "score": done.score}, {"song": plain, "score": score}
    change = after_mix(one, two, ms.paired(one, two), mine, base, meter=ms)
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
