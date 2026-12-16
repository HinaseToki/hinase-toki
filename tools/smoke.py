"""The real voice, step by step, each step checked: what the README promises, on the voice a user downloads.

python tools/smoke.py OUT_DIR [--voice latest]

Sings a short original phrase and checks: the audio is sound and as long as the score; a seed is a take (the same
seed the same samples, another seed another take, phrases side by side the same song); a plan can be edited and
predicted again (and the phrase predicted again is still shaped: the vibrato asked for is there); a retake changes
its phrase and nothing else; a pitch curve moves the melody by what it says; .toki.yaml and .ustx come back as the
score they were. Exit 1 with what failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import hinase_toki as toki

FT = 512 / 44100


def phrase() -> toki.Score:
    notes = [
        toki.Note("か", "A4", 1),
        toki.Note("ぜ", "C5", 1),
        toki.Note("が", "B4", 2, vib=0.4),
        toki.Note.rest(2),
        toki.Note("ふ", "G4", 1),
        toki.Note("い", "A4", 1),
        toki.Note("て", "E4", 2),
    ]
    return toki.Score(notes, tempo=100)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--voice", default="latest")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(("ok    " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""), flush=True)
        if not ok:
            failed.append(name)

    voice = toki.load(a.voice, providers=["CPUExecutionProvider"])
    score = phrase()
    song = voice.sing(score, seed=3)
    song.save(a.out / "sing.wav")
    level = float(np.sqrt(np.mean(song.audio**2)))
    check(
        "sing: audio at the voice's rate, as long as the score",
        song.sample_rate == 44100 and abs(song.seconds - score.seconds) < 2.5,
    )
    check(
        "sing: sound, not silence or noise at full scale",
        0.005 < level < 0.5 and float(np.abs(song.audio).max()) <= 1.0,
        f"rms {level:.3f}",
    )
    check("seed: the same seed is the same take", np.array_equal(song.audio, voice.sing(score, seed=3).audio))
    check("seed: another seed is another take", not np.array_equal(song.audio, voice.sing(score, seed=4).audio))
    if voice.info.raw.get("noise_inputs"):
        check(
            "workers: phrases side by side are the same song",
            np.array_equal(song.audio, voice.sing(score, seed=3, workers=2).audio),
        )

    plan = voice.plan(score, seed=3)
    check("plan: one plan per phrase", len(plan) == len(song.phrases) == 2)
    long_note = slice(int((0.3 + 0.35 + 1.6) / FT), int((0.3 + 0.35 + 2.3) / FT))  # the vib=0.4 note's later part
    wobble = lambda p: float(np.ptp(p.pitch[long_note]) * 100)  # noqa: E731  (cents)
    again = voice.replan(plan, keep="durations", seed=9)
    check(
        "replan: the phrase predicted again is another take",
        not np.array_equal(again.phrases[0].pitch, plan.phrases[0].pitch),
    )
    check(
        "replan: and still shaped (its vibrato is there)",
        wobble(again.phrases[0]) > 0.5 * wobble(plan.phrases[0]) > 15,
        f"{wobble(plan.phrases[0]):.0f} -> {wobble(again.phrases[0]):.0f} cents",
    )
    plan.phrases[1].pitch[:] += 1.0
    up = voice.render(plan)
    check("plan: an edited plan is what is sung", not np.array_equal(up.audio, song.audio))

    one = voice.retake(song, phrase=1, seed=21)
    cut = int((plan.phrases[1].start - 0.3) * 44100)
    check("retake: the phrase is sung again", not np.array_equal(one.audio[cut:], song.audio[cut:]))
    check("retake: every sample before it stays", np.array_equal(one.audio[: cut - 2048], song.audio[: cut - 2048]))

    bent = phrase()
    bent.curves["pitch"] = toki.Curve([(0.0, 100), (30.0, 100)], unit="cents")
    base, raised = voice.plan(score, seed=3), voice.plan(bent, seed=3)
    lift = float(np.median(raised.phrases[0].pitch[60:-60] - base.phrases[0].pitch[60:-60]))
    check("curve: +100 cents raises the melody a semitone", abs(lift - 1.0) < 0.05, f"{lift:+.2f} st")

    for name in ("song.toki.yaml", "song.ustx"):
        score.save(a.out / name)
        back = toki.Score.load(a.out / name)
        same = [(n.lyric, n.midi, round(n.beats, 3)) for n in back] == [
            (n.lyric, n.midi, round(n.beats, 3)) for n in score
        ]
        check(f"files: {name} comes back as the score it was", same and back.seconds == score.seconds)

    print(f"{len(failed)} failed" if failed else "all steps hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
