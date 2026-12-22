"""What the performance engine and the rough voices do to a take, in numbers (a development tool; needs the voice
and the [song] extra).  Nothing here hears: it measures.

python tools/perform_report.py [--voice latest] [--out report.json] [--wav DIR] [score.txt]

Sings a short score (its own, or the one given) once in each manner and once in each kind of rough voice, and
prints for each: the seconds it took, `audit`'s findings (notes over a semitone off, within a third, squeaks,
faulted notes) with the guards no take may fail (`audit.guards`: sound in rests, clicks, breaths sung as notes, the
rests' noise, the peak, what the ceiling turned it down by, LUFS), how far the note starts moved (ms), the
entries, the vibrato and the spread of the levels
(hinase_toki.song.human.manner), and jitter, shimmer and harmonics-to-noise ratio of the held notes.  For the
rough kinds, sung on every note at 1.0 over the plain take: the same roughness measures and how much of the plain
take's intelligibility is left (STOI against it: a proxy for whether the words survive, not a listener).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import hinase_toki as toki
from hinase_toki import _rough, perform
from hinase_toki.song import audit, human
from hinase_toki.song import judge as jd

N = toki.Note
MANNERS = ("plain", None, "close", "lead", "sweet", "bright", "clear", "rock", "husky", "shout")


def score() -> toki.Score:
    """Four lines, 17 s: steps, a leap of a sixth to a held note, a high dense line, short notes on one pitch."""
    one = [N("あ", 60, 1), N("か", 62, 1), N("い", 64, 1), N("そ", 65, 0.5), N("ら", 67, 0.5), N("に", 69, 2)]
    two = [N("と", 67, 0.5), N("り", 69, 0.5), N("が", 71, 1), N("ひ", 64, 1), N("か", 72, 0.5), N("る", 74, 2.5)]
    high = [N(ly, m, 0.5) for ly, m in zip("きみのこえがと", (72, 74, 76, 74, 72, 74, 76))] + [
        N("ど", 77, 0.5),
        N("く", 76, 3),
    ]
    same = [N("た", 67, 0.5) for _ in range(6)] + [N("ら", 67, 0.5), N("ら", 65, 0.5), N("ら", 64, 3)]
    return toki.Score([*one, N.rest(1), *two, N.rest(2), *high, N.rest(2), *same], 110)


def held(sc: toki.Score, least: float = 0.9) -> list[tuple[float, float, int]]:
    return [(a, e, m) for _, a, e, m in human.notes(sc) if e - a >= least]


def rough_of(audio: np.ndarray, sc: toki.Score) -> dict[str, float]:
    rows = [
        human.roughness(audio, a + 0.25 * (e - a), e - 0.2 * (e - a), f0=440 * 2 ** ((m - 69) / 12))
        for a, e, m in held(sc)
    ]
    return {
        k: round(float(np.nanmean([r[k] for r in rows])), 2) for k in ("jitter", "shimmer", "hnr", "modulation", "sub")
    }


def checked(audio: np.ndarray, sc: toki.Score, plan: object, gain: float | None = None) -> dict[str, object]:
    rep = audit.audit(audio, sc, plan=plan)
    n = rep["notes"]
    return {
        **audit.guards(audio, sc, gain=gain, report=rep),  # leaks, clicks, rest noise, ceiling gain, LUFS
        "over_semitone": n.get("over_semitone"),
        "within_third": n.get("within_third"),
        "faults": n.get("faults"),
        "squeaks": len(rep["squeaks"]),
        "doubtful": len(rep["doubtful"]),
        "bad_notes": len(rep["bad_notes"]),
        "roughened": rep["roughened"],
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("score", nargs="?", type=Path)
    ap.add_argument("--voice", default="latest")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, help="the numbers as JSON")
    ap.add_argument("--wav", type=Path, help="a folder for the takes")
    a = ap.parse_args(argv)
    written = toki.Score.load(a.score) if a.score else score()
    voice = toki.load(a.voice, seed=a.seed)
    if a.wav:
        a.wav.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, object]] = {"manners": {}, "rough": {}}
    clean = None
    for manner in MANNERS:
        t = time.perf_counter()
        t0 = time.perf_counter()
        done = voice.perform(written, manner)
        took_perform = time.perf_counter() - t0
        song = voice.sing(done.score, feel="plain")
        took = time.perf_counter() - t
        name = manner or f"auto ({done.manner} at {done.strength:g})"
        if manner == "plain":
            clean = song
        got = human.manner(song.audio, done.score)
        out["manners"][name] = {
            "seconds": round(took, 1),
            "perform_ms": round(1000 * took_perform, 1),
            "audit": checked(song.audio, done.score, song.plan, song.gain),
            "timing": human.timing(written, done.score),
            **got,
            "distance": human.distance({**got, "onsets": human.timing(written, done.score)}),
            "held": rough_of(song.audio, done.score),
        }
        if a.wav:
            song.save(a.wav / f"{(manner or 'auto')}.wav")
        print(name, json.dumps(out["manners"][name], ensure_ascii=False), flush=True)
    assert clean is not None
    for kind in _rough.TYPES:
        notes = [n.replace(rough=1.0, rough_type=kind) if n.midi is not None else n for n in written]
        sc = toki.Score(notes, written.tempo)
        t = time.perf_counter()
        song = voice.sing(sc, feel="plain")
        took = time.perf_counter() - t
        size = min(len(song.audio), len(clean.audio))
        out["rough"][kind] = {
            "seconds": round(took, 1),
            "held": rough_of(song.audio, sc),
            "audit": checked(song.audio, sc, song.plan, song.gain),
            "stoi_against_plain": round(float(jd.clarity(clean.audio[:size], song.audio[:size], song.sample_rate)), 3),
        }
        if a.wav:
            song.save(a.wav / f"rough_{kind}.wav")
        print(kind, json.dumps(out["rough"][kind], ensure_ascii=False), flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    assert perform.ELEMENTS  # the engine this reports on
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
