"""The real voice, step by step, each step checked: what the README promises, on the voice a user downloads.

python tools/smoke.py OUT_DIR [--voice latest]

Sings a short original phrase and checks: the audio is sound and as long as the score; a seed is a take (the same
seed the same samples, another seed another take, phrases side by side the same song); a plan can be edited and
predicted again (and the phrase predicted again is still shaped: the vibrato asked for is there); a retake changes
its phrase and nothing else; a pitch curve moves the melody by what it says; .toki.yaml and .ustx come back as the
score they were. The performance (hinase_toki.perform): the default performs and says what it chose, plain is the
voice alone, a feel file sings the same take again, a rough note changes its own vowel and nothing else, a song
sung again after an edit sings only the phrase that changed, and `toki check` finds no more wrong with the
performed take than with the plain one. Exit 1 with what failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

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


def performance(voice: toki.Voice, score: toki.Score, song: toki.Song, out: Path, check: Any) -> None:
    """The performance engine and the rough voices on the real voice (song: the score sung by default, seed 3)."""
    from hinase_toki.song import audit, human

    done = song.plan.performance
    check(
        "perform: the default is a performance and one line says so", not done.plain and "feel:" in done.line, done.line
    )
    plain = voice.sing(score, seed=3, feel="plain")
    alone = toki.load(voice.folder, providers=["CPUExecutionProvider"], feel="plain").sing(score, seed=3)
    check(
        "plain: the voice alone, whichever way it is asked for",
        np.array_equal(plain.audio, alone.audio) and not np.array_equal(plain.audio, song.audio),
    )
    path = done.save(out / "sing.feel.yaml")
    check(
        "feel file: sung from the file, the same take",
        np.array_equal(voice.sing(score, seed=3, feel=path).audio, song.audio),
    )
    notes = list(score)
    notes[2] = notes[2].replace(rough=0.8, rough_type="hoarse")  # が, two beats long, in the first phrase
    rough = voice.sing(toki.Score(notes, score.tempo), seed=3, feel="plain")
    check("rough: the other phrase is the same samples", np.array_equal(rough.phrases[1].wav, plain.phrases[1].wav))
    a, e = 2 * 0.6 + 0.3, 4 * 0.6 - 0.2  # inside が (a beat is 0.6 s)
    was, now = human.roughness(plain.audio, a, e, f0=493.9), human.roughness(rough.audio, a, e, f0=493.9)
    check(
        "rough: the note is rough (noisier, its cycles uneven)",
        now["hnr"] < was["hnr"] - 4 and now["jitter"] > 1.5 * was["jitter"],
        f"HNR {was['hnr']} -> {now['hnr']} dB, jitter {was['jitter']} -> {now['jitter']} %",
    )
    if voice.info.raw.get("noise_inputs"):
        cache = out / "phrases"
        first = voice.render(voice.plan(score, seed=3), cache=cache)
        again = voice.render(voice.plan(score, seed=3), cache=cache)
        edited = voice.render(voice.plan(toki.Score(notes, score.tempo), seed=3), cache=cache)
        check(
            "cache: sung again nothing is sung, after an edit only its phrase",
            (first.reused, again.reused, edited.reused) == (0, 2, 1) and np.array_equal(again.audio, song.audio),
            f"reused {first.reused}, {again.reused}, {edited.reused}",
        )
    old, new = audit.audit(plain.audio, score, plan=plain.plan), audit.audit(song.audio, done.score, plan=song.plan)
    count = lambda r: (len(r["squeaks"]) + len(r["bad_notes"]), r["notes"].get("over_semitone", 0))  # noqa: E731
    check(
        "check: the performed take has no more faults than the plain one",
        count(new) <= count(old),
        f"{count(old)} -> {count(new)}",
    )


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
    base, raised = voice.plan(score, seed=3, feel="plain"), voice.plan(bent, seed=3, feel="plain")  # the curve alone
    lift = float(np.median(raised.phrases[0].pitch[60:-60] - base.phrases[0].pitch[60:-60]))
    check("curve: +100 cents raises the melody a semitone", abs(lift - 1.0) < 0.05, f"{lift:+.2f} st")

    for name in ("song.toki.yaml", "song.ustx"):
        score.save(a.out / name)
        back = toki.Score.load(a.out / name)
        same = [(n.lyric, n.midi, round(n.beats, 3)) for n in back] == [
            (n.lyric, n.midi, round(n.beats, 3)) for n in score
        ]
        check(f"files: {name} comes back as the score it was", same and back.seconds == score.seconds)

    performance(voice, score, song, a.out, check)
    print(f"{len(failed)} failed" if failed else "all steps hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
