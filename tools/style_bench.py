"""The style bench: a way of singing measured against the plain voice, on the same score and seed.

    python tools/style_bench.py shout --voice VOICE                       # bench A, seeds 1,2,3
    python tools/style_bench.py shout:0.5 --voice VOICE --seeds 1,2 --score tests/data/bench_b.toki.yaml
    python tools/style_bench.py shout --voice VOICE --mix                 # the same takes after the mix's voice chain
    python tools/style_bench.py shout --voice VOICE --targets shout.yaml  # each target with a status
    python tools/style_bench.py --identify lead,sweet,shout --voice VOICE # can the styles be told apart?
    python tools/style_bench.py --calibrate --voice VOICE --out docs/data/calibration_toki-1.6.json
    python tools/style_bench.py --calibrate --voice VOICE --list          # the renders it would make, none made
    python tools/style_bench.py --offline take.wav --score take.toki.yaml # tilt and the shout kind on a stored take
    python tools/style_bench.py --ablate song.toki.yaml --voice VOICE --beats 32:64 --out ablation.json

VOICE is a voice folder or a name `hinase_toki.load` knows. Every render is one take after another, never two
at once.

It sings the score plain and styled with the same seed, measures both (hinase_toki._measure) and prints, for every
measure or every target, what was wanted, what each seed gave, the paired noise and a status:

    met                  every seed moved the same way and the median is past the threshold
    at_bound(control)    missed, and the control that moves it is at its limit (--at-limit)
    guard(name)          missed, and what would meet it trips a guard (--tripped, or a guard this run found)
    below_noise          missed: the change is under 3 x the paired noise (or under the smallest audible step)
    missed               missed, and nothing above explains it

The run passes (exit code 0) when every must target is met and no guard that was measured is tripped; a guard
that was not measured (words and naturalness need models, squeaks, sung breaths and bad notes the [song] extra)
is printed as "not measured". The pitch guard takes out the gesture asked of a note before it holds the note's
pitch against the plain take's.

A threshold is the largest of the target's own value, the smallest audible step (`AUDIBLE`) and 3 x the paired
noise of the calibration (docs/data/calibration_<voice>.json; 0 until it is measured).

A targets file is a YAML list:

    - {measure: presence, min: 2.5, must: true, control: pres}
    - {measure: h1h2, max: -2.0, guard: cer}
    - {measure: hnr, min: 15, abs: true}          # abs: the styled take's own number, not the change
    - {measure: harm.2, min: 1.5}                 # a band of `harm` or `noise`; gesture.scoop.gain likewise

A target has a `min`, a `max` or both. A target without `abs` is a change, styled less plain (`late`,
`vib_share`, `scoop_share`, `vib_rate` as well);
`vib_recall` and `high_ok` are the styled take's own numbers either way. A measure a style places on some notes
(`vib_cents`, `scoop`, `sub`, `am`) is read on the notes it was asked of; `late` on the line starts, against the
score as it was written.

The mix (`--mix`) is `song.mix.polish` and `song.mix.voice_chain`; the post pass's steps need several takes of a
line and are not part of it. The voice chain ends at full scale whatever goes in, so the true-peak guard is read
on the take before the mix (after it the peak is the chain's, the same for plain). Needs the [song] extra.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import hinase_toki as toki
from hinase_toki import _finish, _rough
from hinase_toki import _measure as ms
from hinase_toki._audio import HOP, SR, read_wav

ROOT = Path(__file__).resolve().parents[1]
BENCH_A = ROOT / "tests" / "data" / "bench_a.toki.yaml"
BENCH_B = ROOT / "tests" / "data" / "bench_b.toki.yaml"
DATA = ROOT / "docs" / "data"
# bench A is one line three times: sung soft, then mid, then out (beats)
SECTIONS_A = [
    {"from": 0, "to": 16, "kind": "soft"},
    {"from": 16, "to": 32, "kind": "mid"},
    {"from": 32, "to": 48, "kind": "out"},
]
# the smallest step that is heard, by measure (dB, %, ms, cents); a measure not named has none
AUDIBLE = {
    "presence": 1.5, "low": 1.5, "air": 1.5, "noise_hi": 1.5, "sibilance": 1.5, "harm": 1.5, "noise": 1.5,
    "level": 1.5, "h1h2": 2.0, "h1a3": 2.0, "hnr": 2.0, "formant": 3.0, "attack": 10.0, "release": 10.0,
    "late": 10.0, "onset_sd": 10.0, "vib_cents": 10.0, "level_range": 2.0,
}  # fmt: skip
# what a take is told apart by (section 4.5 of the plan): the paired measures, each in units of its seed band
IDENTITY = (
    "presence", "low", "air", "noise_hi", "h1h2", "h1a3", "hnr", "cpp", "attack", "release", "level", "scoop",
    "late", "vib_cents", "level_sd", "level_range", "loudness", "crest", "sibilance", "vib_share", "scoop_share",
    "formant", "harm.0", "harm.1", "harm.2", "harm.3", "noise.2", "noise.3",
)  # fmt: skip
LEAST_BAND = 0.1  # the least seed band of a measure no audible step is known of (a share: one note in ten)
ENOUGH = 0.8  # the share of held-out takes a style has to be named on
RUNNING = 40.0  # cents between two values of the pitch (5.8 ms): faster is a way between notes, not a gesture
STATUS = ("met", "at_bound", "guard", "below_noise", "missed")


# ---------------------------------------------------------------- targets and their status
def get(result: Mapping[str, Any], name: str) -> float:
    """A measure by name out of a result: `presence`, `harm.2` (a band), `gesture.scoop.gain`."""
    at: Any = result
    for part in name.split("."):
        if isinstance(at, Mapping):
            at = at.get(part)
        elif isinstance(at, (list, tuple)) and _whole(part) and int(part) < len(at):
            at = at[int(part)]
        else:
            at = None
        if at is None:
            return float("nan")
    return float(at) if isinstance(at, (int, float, np.floating, np.integer)) else float("nan")


def _whole(text: str) -> bool:
    """Whether text is a whole number in the digits 0-9 (`str.isdigit` takes "²" as well, `int` does not)."""
    return text.isascii() and text.isdigit()


def audible(name: str) -> float:
    return AUDIBLE.get(name.split(".")[0], 0.0)


def own(target: Mapping[str, Any]) -> bool:
    """Whether a target is on the styled take's own number: it says so (`abs`), or the measure is one that has no
    change against plain (`vib_recall`, `high_ok`)."""
    return bool(target.get("abs")) or str(target["measure"]) in ms.OWN


def threshold(target: Mapping[str, Any], noise: float = 0.0) -> tuple[float, float]:
    """(lowest, highest) value that meets a target. A change that has to leave zero has to leave it by the
    target's own value, the smallest audible step and 3 x the paired noise, whichever is largest; a target whose
    range holds zero ("within 1.5 dB") and one on the take's own number (`own`) are taken as written."""
    lo = float(target["min"]) if target.get("min") is not None else -np.inf
    hi = float(target["max"]) if target.get("max") is not None else np.inf
    if own(target) or lo <= 0.0 <= hi:
        return lo, hi
    least = max(audible(str(target["measure"])), 3.0 * abs(noise))
    return (max(lo, least), hi) if lo > 0 else (lo, min(hi, -least))


def passes(values: Sequence[float], lo: float, hi: float, relative: bool = True) -> bool:
    """The pass rule: every seed's value has the same sign (a change; not asked of an absolute value) and the
    median lies in lo..hi."""
    got = np.asarray(values, float)
    if not len(got) or not np.isfinite(got).all():
        return False
    same = bool((got > 0).all() or (got < 0).all()) or lo <= 0.0 <= hi
    return (same or not relative) and lo <= float(np.median(got)) <= hi


def status(
    target: Mapping[str, Any],
    values: Sequence[float],
    noise: float = 0.0,
    at_limit: Sequence[str] = (),
    tripped: Sequence[str] = (),
) -> str:
    """A target's status from its values (one a seed): see the module's notes. at_limit: the controls that stand
    at their limit. tripped: the guards that are tripped (or would be by more of the control)."""
    lo, hi = threshold(target, noise)
    relative = not own(target)
    if passes(values, lo, hi, relative):
        return "met"
    got = np.asarray(values, float)
    middle = float(np.median(got)) if len(got) and np.isfinite(got).all() else float("nan")
    least = max(audible(str(target["measure"])), 3.0 * abs(noise))
    if relative and not lo <= 0.0 <= hi and np.isfinite(middle) and abs(middle) < least:
        return "below_noise"
    if target.get("guard") and target["guard"] in tripped:
        return f"guard({target['guard']})"
    if target.get("control") and target["control"] in at_limit:
        return f"at_bound({target['control']})"
    return "missed"


def load_targets(path: str | Path) -> list[dict[str, Any]]:
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as err:
        raise SystemExit(f"{path}: not a targets file that can be read ({' '.join(str(err).split())})") from None
    if not isinstance(raw, list) or not raw or not all(isinstance(t, dict) and "measure" in t for t in raw):
        raise SystemExit(f"{path}: a targets file is a list of {{measure: ..., min: ..., max: ...}}, one or more")
    keys = {"measure", "min", "max", "must", "abs", "control", "guard"}
    for t in raw:
        name = t["measure"]
        if set(t) - keys:
            raise SystemExit(f"{path}: {name}: unknown key {sorted(set(t) - keys)[0]} ({', '.join(sorted(keys))})")
        for key in ("must", "abs"):
            if not isinstance(t.get(key, False), bool):
                raise SystemExit(f"{path}: {name}: {key}: {t[key]!r} is not true or false")
        for key in ("min", "max"):
            if t.get(key) is not None and not _number(t[key]):
                raise SystemExit(f"{path}: {name}: {key}: {str(t[key])[:40]} is not a number")
        if t.get("min") is None and t.get("max") is None:  # any value would meet it
            raise SystemExit(f"{path}: {name}: a target has a min, a max or both")
        if t.get("min") is not None and t.get("max") is not None and t["min"] > t["max"]:
            raise SystemExit(f"{path}: {name}: min {t['min']} is over max {t['max']}")
        if not isinstance(name, str) or not known(name, bool(t.get("abs"))):
            of = " of a take (abs)" if t.get("abs") else ""
            raise SystemExit(
                f"{path}: {name}: no such measure{of}; the measures: {', '.join(names(bool(t.get('abs'))))}"
            )
    return raw


def _number(value: Any) -> bool:
    """Whether a target's min or max is a number a value can be held against: finite, and no whole number too
    large to be one (YAML reads a long row of digits as a whole number of any size)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except OverflowError:
        return False


def names(of_take: bool) -> list[str]:
    """The measures a target can name: of a take (`abs`), or of a styled take against the plain one."""
    if of_take:
        return sorted({*ms.TAKE, "harm.N", "noise.N"})
    more = ("level_range_x", "formant", "formant_pitches", "gesture_gain", "gesture_r", "gesture.KIND.gain")
    return sorted({*ms.PAIRED, *ms.TAKE_CHANGES, *ms.OWN, *more, "gesture.KIND.r", "harm.N", "noise.N"})


def known(name: str, of_take: bool) -> bool:
    """Whether a target can name this measure (`names`; N: a band of `BANDS`, KIND: a kind of gesture)."""
    parts = name.split(".")
    if parts[0] in ("harm", "noise"):
        return len(parts) == 2 and _whole(parts[1]) and int(parts[1]) < len(ms.BANDS)
    if parts[0] == "gesture":
        return not of_take and len(parts) == 3 and bool(parts[1]) and parts[2] in ("gain", "r", "notes")
    return len(parts) == 1 and name in names(of_take)


# ---------------------------------------------------------------- telling styles apart
def band_of(name: str, bands: Mapping[str, float] | None) -> float:
    """The seed band a measure is divided by: 1 where none is known; never under a tenth of its audible step
    (`LEAST_BAND` where it has none). A band of nothing (a share that is the same on every plain seed) would
    make that one measure decide alone."""
    band = (bands or {}).get(name)
    if band is None or not np.isfinite(band):
        return 1.0
    return max(float(band), audible(name) / 10 or LEAST_BAND)


def vector(result: Mapping[str, Any], bands: Mapping[str, float] | None = None) -> np.ndarray:
    """A take as a point: its paired measures (`IDENTITY`), each divided by its seed band (`band_of`). A measure
    that could not be read counts as no change."""
    out = np.array([get(result, k) / band_of(k, bands) for k in IDENTITY])
    return np.where(np.isfinite(out), out, 0.0)


def centroids(train: Mapping[str, Sequence[np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.mean(np.stack(list(points)), axis=0) for name, points in train.items() if len(points)}


def identify(point: np.ndarray, centres: Mapping[str, np.ndarray]) -> str:
    """The style whose centre lies nearest."""
    return min(centres, key=lambda name: float(np.linalg.norm(point - centres[name])))


def identification(
    train: Mapping[str, Sequence[np.ndarray]], test: Mapping[str, Sequence[np.ndarray]]
) -> dict[str, Any]:
    """Each style's share of held-out takes that the nearest centre of the training takes names right, what the
    others were taken for, and `passed` (every style at `ENOUGH` or more)."""
    centres = centroids(train)
    styles: dict[str, Any] = {}
    for name, points in test.items():
        named = [identify(p, centres) for p in points]
        styles[name] = {
            "right": sum(n == name for n in named) / len(named) if named else float("nan"),
            "taken_for": sorted({n for n in named if n != name}),
            "takes": len(named),
        }
    return {"styles": styles, "passed": bool(styles) and all(s["right"] >= ENOUGH for s in styles.values())}


def differs(one: Mapping[str, Any], two: Mapping[str, Any]) -> int:
    """The quick check: on how many measures two styles' changes lie an audible step or more apart."""
    return sum(abs(get(one, k) - get(two, k)) >= audible(k) > 0 for k in IDENTITY)


# ---------------------------------------------------------------- singing and measuring
def mixed(audio: np.ndarray) -> np.ndarray:
    """The take after the mix's voice chain (`song.mix.polish`, `song.mix.voice_chain`: it ends at full scale)."""
    from hinase_toki.song import mix

    out: np.ndarray = mix.voice_chain(mix.polish(np.asarray(audio, np.float32)))
    return out


def true_peak(y: np.ndarray) -> float:
    """The peak between the samples (four times oversampled), dB re full scale."""
    y = np.asarray(y, float)
    if not len(y) or not np.any(y):
        return -120.0
    spec = np.fft.rfft(y)
    up = np.fft.irfft(np.concatenate([spec, np.zeros(3 * len(y) // 2 + 1)]), 4 * len(y)) * 4
    return float(20 * np.log10(np.abs(up).max()))


def _performed(song: Any, score: Any) -> Any:
    """The score as it was sung: the performance's, when the take was performed."""
    done = getattr(song.plan, "performance", None)
    return getattr(done, "score", None) or score


def asked_of(score: Any, plan: Any, plain_plan: Any, seconds: float) -> dict[int, dict[str, Any]]:
    """What a performed score asks that the meter reads against: by a note's place, its vibrato (`vib`, the rate),
    that it was made rough (`rough`) and its gesture (a scoop at its start, a drop at its end): the pitch asked of
    the styled take less the plain take's, over the 0.3 s the gesture lies in, where neither pitch runs from one
    note to the next (there the two takes differ by when they change notes, and a pitch read over 23 ms says
    little)."""
    styled, plain = ms.plan_f0(plan, seconds), ms.plan_f0(plain_plan, seconds)
    theirs = ms.spans(score, plain_plan)
    out: dict[int, dict[str, Any]] = {}
    for k, n in enumerate(ms.spans(score, plan)):
        expr = score[n.index].expr
        want: dict[str, Any] = {}
        if expr.get("vib", 0) > 0:
            want["vib"] = {"rate": float(expr["vib_rate"]) if expr.get("vib_rate") else None}
        if expr.get("rough", 0) > 0:
            want["rough"] = True
        kind = "scoop" if expr.get("scoop", 0) > 0 else "drop" if expr.get("fall", 0) > 0 else None
        if kind and k < len(theirs):
            count = int((n.end - n.start) * SR / ms.THOP) + 1
            at = (int(n.start * SR / ms.THOP) + np.arange(count) + 0.5) * ms.THOP / SR  # where the trace is read
            mine = np.interp(at * SR / HOP - 0.5, np.arange(len(styled)), styled)
            base = np.interp(at - n.start + theirs[k].start, (np.arange(len(plain)) + 0.5) * HOP / SR, plain)
            with np.errstate(divide="ignore", invalid="ignore"):
                cents = np.where((mine > 0) & (base > 0), 1200 * np.log2(mine / np.maximum(base, 1e-9)), 0.0)
            inside = at - n.start <= 0.3 if kind == "scoop" else n.end - at <= 0.3
            for hz in (mine, base):  # not where either pitch runs (the way in from the note before)
                with np.errstate(divide="ignore", invalid="ignore"):
                    line = np.where(hz > 0, 1200 * np.log2(np.maximum(hz, 1e-9)), np.nan)
                step = np.abs(np.diff(line, prepend=line[:1]))
                inside &= np.maximum(step, np.r_[step[1:], step[-1:]]) <= RUNNING
            want["gesture"] = {"kind": kind, "cents": np.where(inside, cents, 0.0)}
            if kind == "drop":
                want["gesture"]["anchor"] = "end"
        if want:
            out[n.index] = want
    return out


def take(voice: Any, score: Any, feel: Any, seed: int, *, mix: bool = False, options: Any = None) -> dict[str, Any]:
    """One take sung: {"song", "audio" (after the mix when asked), "dry" (before it), "score" (as sung),
    "written" (as it was given)}."""
    song = voice.sing(score, seed=seed, feel=feel, options=options)
    return {
        "song": song,
        "audio": mixed(song.audio) if mix else song.audio,
        "dry": song.audio,
        "score": _performed(song, score),
        "written": score,
    }


def measured(got: Mapping[str, Any], asked: Mapping[int, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """What the meter reads of a take (`take`): against the plan, the score as sung and, for `late`, as written."""
    return ms.measure(got["audio"], got["song"].plan, None, got["score"], asked=asked, grid=got["written"])


def pair(voice: Any, score: Any, feel: Any, seed: int, *, mix: bool = False, plain: Any = None) -> dict[str, Any]:
    """The styled take against the plain take of one seed: {"styled", "plain" (what `measure` gives), "paired",
    "guards"}. plain: the plain take, when it was sung already (`take`)."""
    base = plain or take(voice, score, "plain", seed, mix=mix)
    mine = take(voice, score, feel, seed, mix=mix)
    seconds = max(len(mine["audio"]), len(base["audio"])) / SR
    asked = asked_of(mine["score"], mine["song"].plan, base["song"].plan, seconds)
    styled = measured(mine, asked)
    plainly = base.get("measured") or measured(base)
    base["measured"] = plainly
    if len(styled["notes"]) == len(plainly["notes"]):  # the same notes in the same order: matched one to one
        for a, b in zip(styled["notes"], plainly["notes"]):
            a["index"] = b["index"]
    return {
        "styled": styled,
        "plain": plainly,
        "paired": ms.paired(styled, plainly),
        "guards": guards(mine, base, styled, plainly),
    }


def steady_off(note: Mapping[str, Any]) -> float:
    """A note's pitch on its steady part (cents from the note; `off`) with the gesture asked of it taken out: the
    median over 30-90 % of the note of what was sung less the curve asked (a drop asked on a short line end lies
    inside that stretch, and is no pitch that is off)."""
    off = float(note["off"])
    want = note.get("gesture")
    if not np.isfinite(off) or not isinstance(want, Mapping) or want.get("cents") is None:
        return off
    trace, curve = np.asarray(note["trace"], float), np.asarray(want["cents"], float)
    k = min(len(trace), len(curve))
    asked = np.zeros(len(trace))
    if want.get("anchor") == "end":
        asked[len(trace) - k :] = curve[len(curve) - k :]
    else:
        asked[:k] = curve[:k]
    t = (np.arange(len(trace)) + 0.5) * ms.THOP / SR
    body = (t >= 0.3 * note["dur"]) & (t <= 0.9 * note["dur"]) & np.isfinite(trace)
    if not body.any():
        return off
    return off - float(np.median(trace[body])) + float(np.median((trace - asked)[body]))


def pitch_off(styled: Sequence[Mapping[str, Any]], plain: Sequence[Mapping[str, Any]]) -> tuple[float, int]:
    """(the furthest a styled note's steady pitch lies from the plain take's same note, cents, the gesture asked
    taken out; how many notes the plain take's pitch is read on and the styled take's is not: not sung)."""
    theirs = {n["index"]: n for n in plain}
    both = [(steady_off(n), float(theirs[n["index"]]["off"])) for n in styled if n["index"] in theirs]
    away = [abs(a - b) for a, b in both if np.isfinite(a) and np.isfinite(b)]
    return (max(away) if away else 0.0), sum(1 for a, b in both if np.isfinite(b) and not np.isfinite(a))


def guards(mine: Mapping[str, Any], base: Mapping[str, Any], styled: Any, plain: Any) -> dict[str, Any]:
    """The guards that need no model: each {"value", "ok"}; `ok` None: not measured. Words (CER) and naturalness
    (SingMOS) need a recogniser and a judge and are named as not measured. The pitch is held against the plain
    take's with the gesture asked taken out (`pitch_off`); a note plain sings and the styled take does not
    trips `pitch_read`. The true peak is the take's before the mix: the mix's
    voice chain ends at full scale whatever goes in."""
    worst, unread = pitch_off(styled["notes"], plain["notes"])
    gain = 20 * np.log10(max(mine["song"].gain, 1e-9) / max(base["song"].gain, 1e-9))
    peak = true_peak(mine.get("dry", mine["audio"]))
    high = styled["take"]["high_ok"]
    out: dict[str, Any] = {
        "pitch_cents": {"value": round(worst, 1), "ok": worst <= 50.0},
        "pitch_read": {"value": unread, "ok": unread == 0},
        "high_ok": {"value": None if np.isnan(high) else high, "ok": bool(np.isnan(high) or high == 1.0)},
        "clicks": {"value": styled["take"]["clicks"], "ok": styled["take"]["clicks"] == 0},
        "leaks": {"value": styled["take"]["leaks"], "ok": styled["take"]["leaks"] == 0},
        "ceiling_gain": {"value": round(float(gain), 2), "ok": bool(gain >= -1.0)},
        "true_peak": {"value": round(peak, 2), "ok": bool(peak < -0.1)},
        "cer": {"value": None, "ok": None, "note": "not measured: needs the recognisers"},
        "mos": {"value": None, "ok": None, "note": "not measured: needs the judge"},
    }
    out.update(_audit(mine, base))
    return out


def _audit(mine: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """Squeaks, sung breaths and bad notes (hinase_toki.song.audit; the [song] extra)."""
    try:
        from hinase_toki.song import audit
    except ImportError:
        note = "not measured: needs the [song] extra"
        return {k: {"value": None, "ok": None, "note": note} for k in ("squeaks", "sung_breaths", "bad_notes")}
    got = audit.audit(mine["audio"], mine["score"], plan=mine["song"].plan)
    was = audit.audit(base["audio"], base["score"], plan=base["song"].plan)
    return {
        "squeaks": {"value": len(got["squeaks"]), "ok": not got["squeaks"]},
        "sung_breaths": {"value": len(got["sung_breaths"]), "ok": not got["sung_breaths"]},
        "bad_notes": {"value": len(got["bad_notes"]), "ok": len(got["bad_notes"]) <= len(was["bad_notes"])},
    }


def bench(
    voice: Any,
    score: Any,
    feel: Any,
    seeds: Sequence[int] = (1, 2, 3),
    *,
    mix: bool = False,
    targets: Sequence[Mapping[str, Any]] | None = None,
    calibration: Mapping[str, Any] | None = None,
    at_limit: Sequence[str] = (),
    tripped: Sequence[str] = (),
) -> dict[str, Any]:
    """A way of singing against the plain voice over the seeds: {"rows": [a target or measure with its values
    and status], "guards": {name: ok over every seed; None: not measured}, "pairs": [what `pair` gives, a seed],
    "passed" (every must target met and no guard tripped; None without targets)}."""
    pairs = [pair(voice, score, feel, int(seed), mix=mix) for seed in seeds]
    noise = dict((calibration or {}).get("paired_noise") or {})
    band = dict((calibration or {}).get("seed_band") or {})
    held: dict[str, bool | None] = {}
    for name in pairs[0]["guards"]:  # tripped on any seed: False; not measured on any: None
        oks = [p["guards"][name]["ok"] for p in pairs]
        held[name] = False if any(ok is False for ok in oks) else None if any(ok is None for ok in oks) else True
    failed = [*tripped, *[name for name, ok in held.items() if ok is False]]
    wanted = list(targets) if targets else [{"measure": name} for name in IDENTITY]
    rows = []
    for t in wanted:
        name = str(t["measure"])
        values = [get(p["styled"]["take"] if t.get("abs") else p["paired"], name) for p in pairs]
        lo, hi = threshold(t, float(noise.get(name, 0.0)))
        rows.append(
            {
                "measure": name,
                "abs": bool(t.get("abs")),
                "must": bool(t.get("must")),
                "wanted": [None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi],
                "got": [round(v, 3) for v in values],
                "median": round(float(np.median(values)), 3) if np.isfinite(values).all() else None,
                "noise": noise.get(name),
                "seed_band": band.get(name),
                "status": status(t, values, float(noise.get(name, 0.0)), at_limit, failed) if targets else "-",
            }
        )
    passed = None
    if targets:
        passed = all(r["status"] == "met" for r in rows if r["must"]) and all(ok is not False for ok in held.values())
    return {"rows": rows, "guards": held, "pairs": pairs, "passed": passed, "calibrated": bool(noise)}


def table(result: Mapping[str, Any]) -> list[str]:
    """The bench's result as lines."""

    def num(v: Any) -> str:
        return "-" if v is None else f"{v:+.2f}" if isinstance(v, float) else str(v)

    out = [f"{'measure':<16}{'wanted':>16}  {'got, a seed':<28}{'median':>8}{'noise':>7}{'band':>7}  status"]
    for r in result["rows"]:
        lo, hi = r["wanted"]
        wanted = (
            "" if lo is None and hi is None else f"{'' if lo is None else f'{lo:g}'}..{'' if hi is None else f'{hi:g}'}"
        )
        name = r["measure"] + (" (abs)" if r["abs"] else "") + (" *" if r["must"] else "")
        got = " ".join(f"{v:+.2f}" for v in r["got"])
        out.append(
            f"{name:<16}{wanted:>16}  {got:<28}{num(r['median']):>8}{num(r['noise']):>7}{num(r['seed_band']):>7}"
            f"  {r['status']}"
        )
    said = {True: "ok", False: "TRIPPED", None: "not measured"}
    out.append("guards: " + ", ".join(f"{k} {said[ok]}" for k, ok in result["guards"].items()))
    unmeasured = {k for k, ok in result["guards"].items() if ok is None}
    if unmeasured & {"cer", "mos"}:
        out.append("        words (cer) and naturalness (mos) are not measured here: they need models")
    if unmeasured - {"cer", "mos"}:
        out.append(f"        {', '.join(sorted(unmeasured - {'cer', 'mos'}))}: not measured without the [song] extra")
    if not result["calibrated"]:
        out.append("noise bands: not measured yet (--calibrate): thresholds are the targets' and the audible steps")
    if result["passed"] is not None:
        out.append("passed: every must target met and no measured guard tripped" if result["passed"] else "not passed")
    return out


def identify_styles(voice: Any, feels: Sequence[str], calibration: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Section 4.5: the centres from seeds 1 and 2 on bench A, tested on seed 3 of bench A and seeds 1 and 2 of
    bench B."""
    bands = (calibration or {}).get("seed_band")
    a, b = toki.Score.load(BENCH_A), toki.Score.load(BENCH_B)
    train: dict[str, list[np.ndarray]] = {f: [] for f in feels}
    test: dict[str, list[np.ndarray]] = {f: [] for f in feels}
    for score, seeds, into, sections in (
        (a, (1, 2), train, SECTIONS_A),
        (a, (3,), test, SECTIONS_A),
        (b, (1, 2), test, None),
    ):
        for seed in seeds:
            plain = take(voice, score, "plain", seed)
            for name in feels:
                got = pair(voice, score, with_sections(name, sections), seed, plain=plain)
                into[name].append(vector(got["paired"], bands))
    return identification(train, test)


def with_sections(feel: Any, sections: Sequence[Mapping[str, Any]] | None) -> Any:
    """The feel with the song's parts given (bench A: soft, mid, out), when it does not name its own."""
    from hinase_toki import perform

    if sections is None:
        return feel
    parsed = perform.Feel.parse(feel)
    if parsed.sections is None and parsed.manner != "plain":
        parsed.sections = [dict(s) for s in sections]
    return parsed


# ---------------------------------------------------------------- calibration
FACTORS = (
    ("br+3", "br", 3.0), ("br-3", "br", -3.0), ("voi-3", "voi", -3.0), ("gen+0.08", "gen", 0.08),
    ("gen-0.08", "gen", -0.08), ("gen+0.2", "gen", 0.2), ("vel1.2", "vel", 1.2), ("ten-3", "ten", -3.0),
    ("shift-300", "shift", -300.0), ("shift+150", "shift", 150.0), ("shift+300", "shift", 300.0),
)  # fmt: skip
CALIBRATION_SEEDS = (1, 2, 3, 4, 5)
TIMING_ONLY = {"feel": "plain", "elements": {"timing": 0.4}}
NOT_MEASURED = "not measured"


def plan_of(voice: Any) -> list[dict[str, Any]]:
    """The calibration's renders for a voice, in order (section 4.3 of the plan): {"step", "what", "skip"
    (why it cannot be made with this engine or voice, else None)}."""
    from hinase_toki import _score

    controls = set(getattr(voice.info, "controls", ()) or ())
    steps: list[dict[str, Any]] = [
        {"step": f"plain_seed{s}", "what": f"plain, seed {s}, bench A", "skip": None} for s in CALIBRATION_SEEDS
    ]
    steps.append(
        {"step": "timing_only", "what": "timing only against plain, seed 1 (the paired null band)", "skip": None}
    )
    for name, key, value in FACTORS:
        skip = None
        if key not in _score.EXPRESSION:
            skip = f"this engine has no `{key}` on a note yet"
        elif key not in controls:
            skip = f"this voice takes no `{key}`"
        steps.append({"step": name, "what": f"every sung note {key} {value:+g}, seed 1, bench A", "skip": skip})
    steps.append(
        {
            "step": "high_c6",
            "what": "one take at C6-D6 with high_shift 84 (Toki 1.5)",
            "skip": "this engine has no high_shift option yet",
        }
    )
    return steps


def stub(voice: str) -> dict[str, Any]:
    """A calibration file before anything is measured."""
    return {
        "voice": voice,
        "status": NOT_MEASURED,
        "note": "No render has been made. Fill with: tools/style_bench.py --calibrate --voice VOICE --out THIS_FILE",
        "bench": "tests/data/bench_a.toki.yaml",
        "steps": {},
        "seed_band": None,
        "paired_noise": None,
        "response": None,
    }


def _numbers(result: Mapping[str, Any]) -> dict[str, float | None]:
    """The measures of a result (a take's or a pair's) the calibration keeps, by name: none of the styled take's
    own numbers (`ms.OWN`), which are no change against plain and have no noise or response as one."""
    keep = sorted(
        {*IDENTITY, *ms.NOTE_MEDIANS, "follows_res", "rest_noise", "onset_sd", "vib_rate", "vib_delay", "lvib"}
        - set(ms.OWN)
    )
    out = {}
    for k in keep:
        v = get(result, k)
        out[k] = round(v, 4) if np.isfinite(v) else None
    return out


def _with_factor(score: Any, key: str, value: float) -> Any:
    notes = [n.replace(**{key: value}) if n.midi is not None and n.lyric not in ("", "AP") else n for n in score]
    return score._with(notes)


def calibrate(
    voice: Any, out: str | Path, *, score: Any = None, only: Sequence[str] | None = None, log: Any = print
) -> dict[str, Any]:
    """Makes the calibration's renders that the file `out` does not hold yet, one after another, and writes the
    file after each (so that a run that is stopped goes on where it was). only: these steps. Returns the file's
    content: `steps` (each take's or pair's measures), `seed_band` (each measure's spread over the plain seeds:
    sd), `paired_noise` (its change from timing alone) and `response` (its change per factor)."""
    path = Path(out)
    known_steps = [s["step"] for s in plan_of(voice)]
    for name in only or ():
        if name not in known_steps:
            raise SystemExit(f"{name}: no such step of the calibration; the steps: {', '.join(known_steps)}")
    data = _stored(path) if path.exists() else stub(str(voice.info.name))
    if data.get("voice") != str(voice.info.name):  # its bands would be given to the other voice
        raise SystemExit(
            f"{path}: the calibration of voice {data.get('voice')!r}, not of {voice.info.name!r}: "
            "give this voice its own file (--out)"
        )
    data.pop("note", None)
    score = score if score is not None else toki.Score.load(BENCH_A)
    plain: dict[str, Any] | None = None
    for step in plan_of(voice):
        name = step["step"]
        if only and name not in only:
            continue
        if name in data["steps"] and "skipped" not in data["steps"][name]:
            continue
        if step["skip"]:
            data["steps"][name] = {"skipped": step["skip"]}
        elif name.startswith("plain_seed"):
            got = take(voice, score, "plain", int(name[len("plain_seed") :]))
            data["steps"][name] = {"take": _numbers(measured(got)["take"])}
        else:
            plain = plain or take(voice, score, "plain", 1)
            if name == "timing_only":
                got = pair(voice, score, dict(TIMING_ONLY), 1, plain=plain)
            else:
                _, key, value = next(f for f in FACTORS if f[0] == name)
                got = pair(voice, _with_factor(score, key, value), "plain", 1, plain=plain)
            data["steps"][name] = {"paired": _numbers(got["paired"])}
        log(f"{name}: {'skipped: ' + step['skip'] if step['skip'] else 'measured'}")
        _summarise(data, voice)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")  # written beside it, then put in its place: whole or not at all
        try:
            part.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    return data


def _stored(path: Path) -> dict[str, Any]:
    """A calibration file's content; SystemExit when it is not one (it is left as it is)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise SystemExit(
            f"{path}: not a calibration file that can be read ({err}); move it away to start again"
        ) from None
    steps = data.get("steps", {}) if isinstance(data, dict) else None
    if not isinstance(steps, dict) or not all(isinstance(s, dict) for s in steps.values()) or "status" not in data:
        raise SystemExit(
            f"{path}: not a calibration file (no `status` and `steps`); move it away to start again"
        ) from None
    data.setdefault("steps", {})
    return data


def _summarise(data: dict[str, Any], voice: Any) -> None:
    steps = data["steps"]
    seeds = [steps[f"plain_seed{s}"]["take"] for s in CALIBRATION_SEEDS if "take" in steps.get(f"plain_seed{s}", {})]
    if len(seeds) >= 2:
        data["seed_band"] = {
            k: round(float(np.std([s[k] for s in seeds])), 4) for k in seeds[0] if all(s[k] is not None for s in seeds)
        }
    if "paired" in steps.get("timing_only", {}):  # every one a change against plain (`_numbers` keeps no other)
        data["paired_noise"] = {k: abs(v) for k, v in steps["timing_only"]["paired"].items() if v is not None}
    response = {f[0]: steps[f[0]]["paired"] for f in FACTORS if "paired" in steps.get(f[0], {})}
    data["response"] = response or None
    todo = [s["step"] for s in plan_of(voice) if s["step"] not in steps]
    data["status"] = "measured" if not todo else f"partial: {len(todo)} of {len(plan_of(voice))} steps left"


def load_calibration(voice: Any) -> dict[str, Any] | None:
    """The voice's calibration from docs/data, when it has been measured (even partly). A file under this voice's
    name that says it is another voice's is refused: its bands and noise would be given to this one."""
    path = DATA / f"calibration_{voice.info.name}.json"
    if not path.exists():
        return None
    data = _stored(path)
    if data.get("voice") != str(voice.info.name):
        raise SystemExit(
            f"{path}: the calibration of voice {data.get('voice')!r}, not of {voice.info.name!r}: "
            "move it away, or measure this voice's own (--calibrate)"
        )
    return None if data.get("status") == NOT_MEASURED else data


# ---------------------------------------------------------------- a stored take, without a model
def offline(wav: np.ndarray, score: Any) -> dict[str, Any]:
    """What `_finish`'s tilt (+3 dB) and `_rough`'s shout kind (0.4 and 0.8) do to a stored take, by the meter:
    for each, the change of presence, of the harmonic and noise bands, of H1-H2, of the level and of the spectral
    centroid (Hz) on the sung vowels. The pitch is read from the take beside the score's notes; no model runs."""
    y = np.asarray(wav, np.float32).reshape(-1)
    notes = ms.spans(score)
    guide = ms.score_f0(notes, len(y) / SR)
    sung, _share, _level = ms.track(y, guide)
    at = (np.arange(len(guide)) + 0.5) * HOP / ms.THOP - 0.5
    ok = np.isfinite(sung)
    f0 = np.where(guide > 0, np.interp(at, np.flatnonzero(ok), sung[ok]) if ok.any() else guide, 0.0)
    vowels = (f0 > 0).astype(float)[: len(y) // HOP]

    def centroid(x: np.ndarray) -> float:
        on = np.repeat(vowels > 0, HOP)[: len(x)]
        if not on.any():
            return float("nan")  # no vowel in the take (it is shorter than the score's first note)
        spec = np.abs(np.fft.rfft(np.asarray(x, float)[: len(on)][on])) ** 2
        f = np.fft.rfftfreq(int(on.sum()), 1 / SR)
        return float((f * spec).sum() / max(spec.sum(), 1e-20))

    cases = {
        "tilt+3": (y + (10 ** (3.0 / 20) - 1.0) * _finish.shelf(y)).astype(np.float32),  # as _finish.apply adds it
        "shout0.4": _rough.apply(y, f0, {"shout": 0.4 * vowels}, seed=1),
        "shout0.8": _rough.apply(y, f0, {"shout": 0.8 * vowels}, seed=1),
    }
    before = ms.measure(y, None, f0, score)
    out: dict[str, Any] = {
        "notes": len(notes),
        "before": {**_numbers(before["take"]), "centroid": round(centroid(y), 1)},
    }
    for name, changed in cases.items():
        got = ms.paired(ms.measure(changed, None, f0, score), before)
        out[name] = {
            **{k: round(get(got, k), 2) for k in ("presence", "h1h2", "level", "noise_hi", "air")},
            "harm": [round(v, 2) for v in got["harm"]],
            "noise": [round(v, 2) for v in got["noise"]],
            "centroid": round(centroid(changed) - centroid(y), 1),
        }
    return out


ABLATION = (
    ("tilt+3", {"tilt": 3.0}, None),
    ("gen-0.10", {"gen": -0.10}, None),
    ("vowel_br-8", {}, {"vowel_br": -8.0}),
    ("rough_shout0.8", {"rough": 0.8, "rough_type": _rough.code("shout")}, None),
)


def ablate(voice: Any, score: Any, seed: int = 1, log: Any = print) -> dict[str, Any]:
    """The shout cover's four factors one at a time on a score, each against the plain take of the same seed:
    {factor: the paired measures}. Four short renders and the plain one."""
    controls = set(getattr(voice.info, "controls", ()) or ())
    plain = take(voice, score, "plain", seed)
    plain["measured"] = measured(plain)
    out: dict[str, Any] = {}
    for name, expr, options in ABLATION:
        missing = sorted(set(expr) - controls)
        if missing:
            out[name] = {"skipped": f"this voice takes no `{missing[0]}`"}
            log(f"{name}: skipped: {out[name]['skipped']}")
            continue
        notes = [n.replace(**expr) if expr and n.midi is not None and n.lyric not in ("", "AP") else n for n in score]
        mine = take(voice, score._with(notes), "plain", seed, options=toki.SingOptions(**options) if options else None)
        styled = measured(mine)
        out[name] = _numbers(ms.paired(styled, plain["measured"]))
        log(f"{name}: measured")
    return out


# ---------------------------------------------------------------- the command
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("feel", nargs="?", help="the way of singing to measure: a manner, manner:strength or a feel file")
    ap.add_argument("--voice", help="a voice folder, or a voice's name")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--score", type=Path, help="the score sung (default: bench A)")
    ap.add_argument("--mix", action="store_true", help="measure after the mix's voice chain ([song] extra)")
    ap.add_argument("--targets", type=Path, help="a targets file (YAML): each target gets a status")
    ap.add_argument("--at-limit", default="", help="controls that stand at their limit, comma separated")
    ap.add_argument("--tripped", default="", help="guards known to trip, comma separated")
    ap.add_argument("--identify", metavar="FEELS", help="tell these ways of singing apart (comma separated)")
    ap.add_argument("--calibrate", action="store_true", help="make the calibration's renders, one after another")
    ap.add_argument("--list", action="store_true", help="with --calibrate: only say which renders it would make")
    ap.add_argument("--step", action="append", help="with --calibrate: only this step (may be given again)")
    ap.add_argument("--offline", type=Path, metavar="WAV", help="a stored take: tilt and the shout kind, no model")
    ap.add_argument("--ablate", type=Path, metavar="SCORE", help="the shout cover's factors one at a time on a score")
    ap.add_argument("--beats", help="with --ablate: only these beats of the score, FROM:TO")
    ap.add_argument("--out", type=Path, help="where --calibrate and --ablate write (JSON)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    return ap


def _dump(result: Any) -> str:
    def plain(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return [plain(x) for x in v.tolist()]
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else round(float(v), 4)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, Mapping):
            return {str(k): plain(x) for k, x in v.items() if k != "trace"}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v

    return json.dumps(plain(result), ensure_ascii=False, indent=1)


def _slice(score: Any, beats: str | None) -> Any:
    if not beats:
        return score
    lo, _, hi = beats.partition(":")
    try:
        first, last = float(lo), float(hi)
    except ValueError:
        first, last = 0.0, 0.0
    if not first < last:
        raise SystemExit(f"--beats: FROM:TO in beats, FROM under TO (32:64), not {beats!r}")
    at, keep = 0.0, []
    for n in score:
        if first <= at < last:
            keep.append(n)
        at += n.beats
    return score._with(keep)


MOST_SEED = 999_999_999  # the engine adds to a seed for a phrase sung again, and its runtime takes no more than 64 bits


def seeds_of(text: str) -> list[int]:
    """`--seeds`: whole numbers from 1 (to `MOST_SEED`), separated by commas."""
    parts = [s.strip() for s in text.split(",") if s.strip()]
    if not parts or not all(_whole(s) and len(s) <= 9 and 1 <= int(s) <= MOST_SEED for s in parts):
        raise SystemExit(f"--seeds: whole numbers from 1 to {MOST_SEED} separated by commas (1,2,3), not {text[:60]!r}")
    return [int(s) for s in parts]


def load_score(path: str | Path, flag: str = "--score") -> Any:
    """A score file read; what is no text (not UTF-8) or cannot be opened ends with a message that names it."""
    try:
        return toki.Score.load(path)
    except (OSError, UnicodeError) as err:
        raise SystemExit(f"{flag}: {path}: not a score that can be read ({err})") from None


def _there(a: argparse.Namespace) -> None:
    """Every file named is there (said before a model is loaded)."""
    for flag, path in (
        ("--score", a.score),
        ("--targets", a.targets),
        ("--offline", a.offline),
        ("--ablate", a.ablate),
    ):
        if path is not None and not Path(path).is_file():
            raise SystemExit(f"{flag}: no such file: {path}")


def _special(a: argparse.Namespace, voice: Any) -> int | None:
    """The commands that are not the bench itself; None when it is the bench that was asked."""
    if a.calibrate:
        if a.list:
            for s in plan_of(voice):
                print(f"{s['step']:<14}{s['what']}" + (f"  [skipped: {s['skip']}]" if s["skip"] else ""))
            return 0
        if not a.out:
            raise SystemExit("--calibrate: --out FILE (docs/data/calibration_<voice>.json)")
        print(f"status: {calibrate(voice, a.out, only=a.step)['status']}")
        return 0
    if a.ablate:
        part = _slice(load_score(a.ablate, "--ablate"), a.beats)
        if not ms.spans(part):
            raise SystemExit(f"--beats: no sung note in beats {a.beats} of {a.ablate}")
        got = ablate(voice, part)
        if a.out:
            a.out.write_text(_dump(got) + "\n", encoding="utf-8")
        print(_dump(got))
        return 0
    if a.identify is not None:
        feels = [f.strip() for f in a.identify.split(",") if f.strip()]
        if len(feels) < 2:
            raise SystemExit("--identify: two or more ways of singing, comma separated (lead,sweet,shout)")
        got = identify_styles(voice, feels, load_calibration(voice))
        print(_dump(got))
        return 0 if got["passed"] else 1
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """The command; what the engine refuses by name (a score, a voice, a way of singing) ends it with that
    message, not with a traceback."""
    from hinase_toki.errors import TokiError

    try:
        return _main(_parser().parse_args(argv))
    except TokiError as err:
        raise SystemExit(str(err)) from None


def _offline(a: argparse.Namespace) -> int:
    if a.score is None:
        raise SystemExit("--offline: --score SCORE, the score the take was sung from")
    try:
        audio, sr = read_wav(a.offline)
    except (OSError, EOFError, ValueError, wave.Error) as err:
        raise SystemExit(f"--offline: {a.offline}: not a wav that can be read ({err})") from None
    if sr != SR:
        raise SystemExit(f"--offline: a {SR} Hz take, not {sr}")
    if len(audio) < SR // 10:
        raise SystemExit(f"--offline: {a.offline} is too short to measure ({len(audio)} samples)")
    print(_dump(offline(audio, load_score(a.score))))
    return 0


def _before(a: argparse.Namespace) -> None:
    """What can be refused before a model is loaded: where the ablation writes, a way of singing the engine
    does not know, a score that cannot be read."""
    if a.ablate:
        _slice(toki.Score([]), a.beats) if a.beats else None
        if a.out:
            try:
                a.out.parent.mkdir(parents=True, exist_ok=True)
            except OSError as err:
                raise SystemExit(f"--out: {a.out}: its folder cannot be made ({err})") from None
    elif not a.calibrate:
        from hinase_toki import perform

        asked = [a.feel] if a.identify is None else [f.strip() for f in a.identify.split(",") if f.strip()]
        for feel in asked:
            if feel:
                perform.Feel.parse(feel)
        if a.identify is None and a.score is not None:
            load_score(a.score)


def _main(a: argparse.Namespace) -> int:
    _there(a)
    if a.offline:
        return _offline(a)
    if not a.voice:
        raise SystemExit("--voice VOICE: a voice folder or a voice's name")
    seeds = seeds_of(a.seeds)
    targets = load_targets(a.targets) if a.targets else None
    _before(a)
    voice = toki.load(a.voice)
    done = _special(a, voice)
    if done is not None:
        return done
    if not a.feel:
        raise SystemExit("a way of singing to measure: python tools/style_bench.py lead --voice VOICE")
    path = a.score or BENCH_A
    score = load_score(path)
    feel = with_sections(a.feel, SECTIONS_A if path.resolve() == BENCH_A else None)
    result = bench(
        voice,
        score,
        feel,
        seeds,
        mix=a.mix,
        targets=targets,
        calibration=load_calibration(voice),
        at_limit=[s for s in a.at_limit.split(",") if s],
        tripped=[s for s in a.tripped.split(",") if s],
    )
    if a.json:
        print(_dump({k: v for k, v in result.items() if k != "pairs"}))
    else:
        print("\n".join(table(result)))
    return 0 if result["passed"] is not False else 1


if __name__ == "__main__":
    sys.exit(main())
