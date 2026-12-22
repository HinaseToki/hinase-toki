"""Where the time of singing goes: the model's graphs against everything the engine does itself.

python tools/bench_speed.py [--voice NAME|DIR] [--feel rock:1] [--repeats 3] [--max-post-share 0.03]
                            [--max-own-share 0.1]

A render's time is the graphs' (`model_s`: what `Voice.run` spends inside them) and the engine's own (`own_s`:
all the rest of `Voice.render`, wherever it is spent). Of the engine's own time the steps after the vocoder are
also timed one by one (`post_s`); `other_s` is what is left: the curves the graphs are given, the checks, the
cache, the mix.

Without --voice it sings with the stand-in graphs of the test suite (tests/fakes.py), which answer at once: what
is left is the engine's own work, in seconds per second of audio, and in `units`: the same time counted in a
fixed piece of numpy work timed on the same machine at the same moment (`unit`), so that a slow or busy machine
does not read as a slow engine. That number counts the whole of `own_s`, so a cost added anywhere in the render
(in a listed step or not) shows in it; the test suite holds it under `OWN_LIMIT`, and the part of it outside the
listed steps under `OTHER_LIMIT` (tests/test_speed.py), and needs no model.

With --voice the same score is sung by a real voice and each post step is also given as a share of the whole
render; --max-post-share makes the tool fail (exit 1) when the post steps together take more than that share,
--max-own-share when the engine's own time does.

Steps timed (each one where `Voice.voice_phrase` and `place` call it; a step a version does not have is left out):
finish (a note's level, tone and consonants), tone, dynamics (the dyn gain), rough, gate, place.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

import hinase_toki as toki
from hinase_toki._audio import SR

# (name, module, function): timed where the engine looks them up
STEPS = (
    ("finish", "hinase_toki._finish", "apply"),
    ("tone", "hinase_toki._tone", "apply"),
    ("dynamics", "hinase_toki._voice", "dynamics_gain"),
    ("rough", "hinase_toki._rough", "apply"),
    ("gate", "hinase_toki._voice", "gate"),
    ("place", "hinase_toki._render", "place"),
)
OWN_LIMIT = 5.0  # units of the engine's own time per second of audio sung by the stand-in voice, at most
# and of that, outside the steps timed one by one (today about 0.02: the curves, the checks, the mix): a cost added
# there is small beside a rough voice's, so it is held on its own
OTHER_LIMIT = 0.3

N = toki.Note


def score(lines: int = 4) -> toki.Score:
    """`lines` lines of 6 s each (steps, a leap to a held note), with a rest between: all the stand-in voice reads."""
    one = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 1), N("な", 65, 0.5), N("て", 67, 0.5), N("あ", 69, 3)]
    two = [N("す", 67, 0.5), N("く", 69, 0.5), N("わ", 71, 1), N("ぼ", 64, 1), N("か", 72, 0.5), N("ぜ", 74, 3.5)]
    notes: list[toki.Note] = []
    for k in range(lines):
        notes += [*(one if k % 2 == 0 else two), N.rest(2)]
    return toki.Score(notes, 120)


def unit(repeats: int = 5) -> float:
    """Seconds this machine takes now for a fixed piece of work (the FFTs of about 23 s of audio): the measure the
    engine's steps are counted in."""
    x = np.random.default_rng(0).standard_normal((2000, 2048)).astype(np.float32)
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        np.fft.irfft(np.fft.rfft(x, axis=1) * 0.5, axis=1)
        best = min(best, time.perf_counter() - t)
    return best


@contextmanager
def timed() -> Iterator[dict[str, float]]:
    """The seconds spent in each of STEPS while the block runs."""
    spent: dict[str, float] = {}
    undo: list[tuple[Any, str, Any]] = []

    def wrap(name: str, f: Callable[..., Any]) -> Callable[..., Any]:
        def run(*a: Any, **k: Any) -> Any:
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                spent[name] = spent.get(name, 0.0) + time.perf_counter() - t

        return run

    try:
        for name, module, attr in STEPS:
            try:
                mod = importlib.import_module(module)
            except ImportError:
                continue
            undo.append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, wrap(name, getattr(mod, attr)))
        yield spent
    finally:
        for mod, attr, was in undo:
            setattr(mod, attr, was)


def measure(voice: toki.Voice, written: toki.Score, *, feel: Any = "rock:1", repeats: int = 3) -> dict[str, Any]:
    """`written` performed and sung `repeats` times: the fastest run's seconds in the graphs, in everything else
    the engine does (`own_s`) and, of that, in each post step."""
    done = voice.perform(written, feel)
    plan = voice.plan(done.score, feel="plain")
    best: dict[str, Any] | None = None
    for _ in range(max(1, repeats)):
        one = unit()
        voice._engine.timing.clear()
        with timed() as spent:
            t = time.perf_counter()
            song = voice.render(plan)
            total = time.perf_counter() - t
        model = dict(voice._engine.timing)  # every graph run while it sang
        post = sum(spent.values())
        own = max(total - sum(model.values()), 0.0)  # all the rest of the render, in a listed step or not
        sung = max(sum(p.seconds for p in plan), 1e-9)
        got = {
            "seconds": round(len(song.audio) / SR, 2),
            "sung_seconds": round(sung, 2),
            "total_s": total,
            "model_s": model,
            "own_s": own,
            "post_s": dict(spent),
            "post_total_s": post,
            "other_s": max(own - post, 0.0),
            "post_share": post / total if total else 0.0,
            "own_share": own / total if total else 0.0,
            "post_per_second": post / sung,
            "own_per_second": own / sung,
            "unit_s": one,
            "units_per_second": own / one / sung,
            "other_units_per_second": max(own - post, 0.0) / one / sung,
        }
        least = min(got["other_units_per_second"], best["other_units_per_second"] if best else float("inf"))
        if best is None or got["units_per_second"] < best["units_per_second"]:
            best = got
        best["other_units_per_second"] = least  # each number from the run where it was lowest
    assert best is not None
    return best


def stand_in(folder: Path, toki_json: dict[str, Any] | None = None) -> toki.Voice:
    """A voice of the test suite's stand-in graphs in `folder`."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import fakes
    from hinase_toki.voice import Voice

    return Voice(fakes.make_voice_dir(folder, toki_json or fakes.TOKI_JSON), _session=fakes.StandIn)


def _round(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return round(x, 5) if isinstance(x, float) else x


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", help="a voice by name or an export folder (default: the test suite's stand-in graphs)")
    ap.add_argument(
        "--feel", default="rock:1", help="the performance sung (default rock:1: fit, art and a rough voice)"
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lines", type=int, default=4, help="lines of 6 s in the score")
    ap.add_argument("--max-post-share", type=float, help="fail when the post steps take more of the render than this")
    ap.add_argument(
        "--max-own-share", type=float, help="fail when all the engine does itself takes more of the render than this"
    )
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        voice = toki.load(a.voice) if a.voice else stand_in(Path(tmp) / "voice")
        got = measure(voice, score(a.lines), feel=a.feel, repeats=a.repeats)
    got["voice"] = voice.info.name if a.voice else "stand-in"
    print(json.dumps(_round(got), ensure_ascii=False))
    if not a.voice and got["units_per_second"] > OWN_LIMIT:
        print(f"the engine's own work takes {got['units_per_second']:.2f} units per second (limit {OWN_LIMIT})")
        return 1
    if not a.voice and got["other_units_per_second"] > OTHER_LIMIT:
        print(
            f"outside the timed steps the engine takes {got['other_units_per_second']:.2f} units per second "
            f"(limit {OTHER_LIMIT})"
        )
        return 1
    if a.max_post_share is not None and got["post_share"] > a.max_post_share:
        print(f"the post steps take {got['post_share']:.1%} of the render (limit {a.max_post_share:.1%})")
        return 1
    if a.max_own_share is not None and got["own_share"] > a.max_own_share:
        print(f"the engine's own work takes {got['own_share']:.1%} of the render (limit {a.max_own_share:.1%})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
