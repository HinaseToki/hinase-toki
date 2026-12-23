"""Renders a whole song from an exact-timing score (midi_cover lines --exact) with the exported ONNX
models: every phrase is sung on its own and placed at its time in the MIDI, with a breath before it.

    python -m hinase_toki.song.midi_cover lines song.mid syllables.txt score.txt --track 15 --exact
    python -m hinase_toki.song.sing_exact <onnx_dir> score.txt 100 vocal.wav     # needs onnxruntime

<onnx_dir> holds acoustic/, variance/, vocoder/ (DiffSinger scripts/export.py output). How it sings is
hinase_toki/song/engine.py; the options below are its Options. The same --seed gives the same take, another
seed another one; --phrases renders only some of them (a retake: the rest of the file is silence).

--vowel-share keeps short notes' vowels from being eaten by the next consonant.

    toki sing-exact build/tools/onnx_jamerge2d score.txt 171 vocal.wav --vowel-share 0.46
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import argparse
import json
from pathlib import Path

from .._audio import SR, write_wav
from .._score import ceiling_gain
from . import _en as en


def render(
    onnx_dir,
    score: Path,
    tempo: float,
    out: Path,
    options: en.Options | None = None,
    seed: int | None = None,
    only: set[int] | None = None,
    voice: en.Voice | None = None,
    high_phrases: set[int] | None = None,
    parts: list[dict] | None = None,
    beats_per_bar: float = 4,
    cache: Path | None = None,
    push: bool = False,
    follow: Path | None = None,
    ceiling: bool = True,
    engine_ten: bool = False,
) -> en.Song:
    from . import parts as pt

    notes = en.read_score(score)
    if engine_ten:  # a .txt keeps no mark of who wrote a value: the song says every ten in it is the performance's
        notes = [replace(n, auto=n.auto | {"ten"}) if "ten" in n.expr else n for n in notes]
    o = options or en.Options()
    beat = 60 / tempo
    if push or follow:  # how Toki sings (hinase_toki/song/style.py)
        from . import style as sy

        print("style:", sy.apply(notes, beat, follow, push), flush=True)
    if high_phrases:  # these phrases sung with the high-note treatment
        notes = en.mark_high(notes, beat, set(high_phrases), o.split, o.max_seconds, o.breaths)
    per, warns = pt.resolve(parts, notes, beat, o, beats_per_bar)
    for w in warns:
        print("parts:", w, flush=True)
    store = pt.PhraseCache(cache) if cache else None
    song = en.render(
        voice or en.Voice(onnx_dir, seed=seed),
        notes,
        tempo,
        o,
        lambda i, n, p, ns: print(
            f"phrase {i}/{n} at {p.start:.2f}s, {sum(x.midi is not None for x in ns)} notes", flush=True
        ),
        only=only or None,
        per_phrase=per,
        cache=store,
        ceiling=ceiling,
    )
    write_wav(out, song.audio, SR)
    print(
        f"wrote {out}: {len(song.audio) / SR:.1f} s, {len(song.phrases)} phrases, {song.breaths} breaths"
        + (f" ({store.sung} sung, {store.hits} from the cache)" if store else "")
    )
    if parts or cache:  # what each phrase was sung with, and what changed since last time
        rp = Path(out).with_suffix(".parts.json")
        prev = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
        rep = pt.report(song, notes, beat, o, per, warns, prev)
        if only:  # only the phrases sung now (the rest of the file is silence)
            rep["phrases"] = [x for x in rep["phrases"] if x["phrase"] in only]
        rp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"report: {rp}")
    return song


def load_parts(path: Path | None) -> tuple[list[dict], float]:
    """parts from a yaml/json file: a list, or a mapping with parts: (and beats_per_bar:), e.g. a song.yaml."""
    if not path:
        return [], 4.0
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return list(raw.get("parts") or []), float(raw.get("beats_per_bar") or 4)
    return list(raw or []), 4.0


def cover_options() -> en.Options:
    """engine.Options as a cover sings: hinase_toki/song/spec.py VOICE."""
    from . import spec as sp

    v: dict[str, Any] = sp.VOICE
    return en.Options(
        steps=v["steps"],
        vsteps=v["vsteps"],
        floor=v["floor"],
        center=v["center"],
        vowel_share=v["vowel_share"],
        attack=v["attack"],
        hold=v["hold"],
        high=v["high"],
        vowel_br=v["vowel_br"],
        breaths=v["breaths"],
    )


def in_parts(a) -> None:
    """--jobs N: the phrases dealt round to N processes (this command again with --phrases and --raw), each with a share of
    the cores; their files added up, then turned down only past the ceiling as one render would."""
    import os
    import subprocess
    import sys
    import tempfile
    import numpy as np
    from .._audio import read_wav

    notes = en.read_score(a.score)
    segs, _ = en.phrases(notes, 60 / a.tempo, a.split, a.max_seconds, a.breaths)
    jobs = max(1, min(a.jobs, len(segs)))
    groups = [[k for k in range(1, len(segs) + 1) if (k - 1) % jobs == j] for j in range(jobs)]
    argv, skip = [], 0  # every other option as given
    for x in sys.argv[1:]:
        if skip:
            skip -= 1
        elif x == "--jobs":
            skip = 1
        elif not x.startswith("--jobs="):
            argv.append(x)
    out = Path(a.out)
    with tempfile.TemporaryDirectory() as tmp:
        parts, env = [], {**os.environ, "TOKI_THREADS": str(max(1, (os.cpu_count() or 4) // jobs))}
        for j, g in enumerate(groups):
            part = Path(tmp) / f"part{j}.wav"
            cmd = [sys.executable, "-m", "hinase_toki.song.sing_exact", *[str(x) for x in argv]]
            cmd[next(i for i, x in enumerate(cmd) if i > 2 and Path(x) == Path(a.out))] = str(part)  # this part's file
            parts.append((part, subprocess.Popen(cmd + ["--phrases", ",".join(map(str, g)), "--raw"], env=env)))
        for part, proc in parts:
            if proc.wait():
                raise SystemExit(f"a part failed ({proc.returncode})")
        ys = [read_wav(part)[0] for part, _ in parts]
        n = max(len(y) for y in ys)
        mix = np.zeros(n, np.float32)
        for y in ys:
            mix[: len(y)] += y.mean(1) if y.ndim > 1 else y
    mix *= ceiling_gain(mix, any(n.expr.get("rev", 1) >= 2 for n in notes))
    write_wav(out, mix, SR)
    print(f"wrote {out}: {len(mix) / SR:.1f} s, {len(segs)} phrases in {jobs} processes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_dir")
    ap.add_argument("score", type=Path, help="midi_cover lines --exact output")
    ap.add_argument("tempo", type=float, help="the MIDI's tempo (midi_cover prints it)")
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--preset",
        choices=["cover", "engine"],
        default="cover",
        help="defaults: cover = how covers sing (hinase_toki/song/spec.py VOICE); engine = engine.Options",
    )
    ap.add_argument("--fast", action="store_true", help="20 acoustic steps (about 1.5x faster; covers sing with 40)")
    ap.add_argument(
        "--jobs", type=int, default=1, help="phrases sung in this many processes at once (each a share of the cores)"
    )
    ap.add_argument(
        "--raw", action="store_true", help=argparse.SUPPRESS
    )  # a --jobs part: no ceiling (applied to the sum)
    first = argparse.ArgumentParser(add_help=False)  # the preset alone, read first: it sets the defaults below.
    first.add_argument("--preset", choices=["cover", "engine"], default="cover")  # (ap itself would answer --help
    pre = first.parse_known_args()[0].preset  # here, before the options below are in it)
    d = en.Options() if pre == "engine" else cover_options()
    ap.add_argument("--split", type=float, default=d.split, help="rests this long (beats) separate phrases")
    ap.add_argument("--max-seconds", type=float, default=d.max_seconds, help="longer phrases are cut at an inner rest")
    ap.add_argument("--steps", type=int, default=d.steps, help="acoustic sampling steps")
    ap.add_argument("--vsteps", type=int, default=d.vsteps, help="pitch/variance sampling steps")
    ap.add_argument("--clamp", action="store_true", help="(the default now; kept for old commands)")
    ap.add_argument("--no-clamp", action="store_true", help="durations exactly as predicted, however short")
    ap.add_argument(
        "--center",
        type=float,
        default=-1 if d.center is None else d.center,
        help="notes further off (semitones) move onto the score; -1: never",
    )
    ap.add_argument("--no-vibrato", action="store_true", help="long straight notes stay straight")
    ap.add_argument(
        "--floor",
        type=float,
        default=-1 if d.floor is None else d.floor,
        help="sung vowels stay within this many dB of the phrase; -1: off",
    )
    ap.add_argument("--seed", type=int, default=None, help="the same seed gives the same take")
    ap.add_argument(
        "--vowel-share", type=float, default=d.vowel_share, help="a vowel keeps at least this share of its note (0.46)"
    )
    ap.add_argument(
        "--attack", type=float, default=d.attack, help="a note reached from the one before is on its pitch by then (s)"
    )
    ap.add_argument(
        "--hold",
        type=float,
        default=d.hold,
        help="a phrase's last note falls at most this far into the rest (semitones)",
    )
    ap.add_argument(
        "--high", type=int, default=d.high, help="high held notes from this MIDI number: less breathy, kept voiced"
    )
    ap.add_argument(
        "--vowel-br", type=float, default=d.vowel_br, help="every sung vowel this many dB less (negative) breathy"
    )
    ap.add_argument("--high-phrases", default="", help="these phrases (e.g. 3,7) with that treatment on every note")
    ap.add_argument(
        "--breaths",
        choices=list(en.BREATHS),
        default=d.breaths,
        help="where she breathes: auto (before phrases and in rests), few (rests of 0.6 s or more), none, or score",
    )
    ap.add_argument(
        "--parts",
        type=Path,
        default=None,
        help="settings for parts of the song (yaml/json, see hinase_toki/song/parts.py)",
    )
    ap.add_argument(
        "--cache", type=Path, default=None, help="phrases sung before are taken from here (only changes are sung)"
    )
    ap.add_argument("--natural", action="store_true", help="flat note starts lifted, long notes held like a singer")
    ap.add_argument("--push", action="store_true", help="a supported, forward voice (hinase_toki/song/style.py)")
    ap.add_argument(
        "--follow", type=Path, default=None, help="a reference vocal whose scoops, levels and timing feel are copied"
    )
    ap.add_argument("--phrases", default="", help="only these phrases, e.g. 3,7 (retakes)")
    ap.add_argument(
        "--engine-ten",
        action="store_true",
        help="every ten in the score is the performance's, not a person's: kept inside the tension the voice was "
        "trained on and not warned about (toki song gives this for a score whose ten it wrote itself)",
    )
    a = ap.parse_args()
    if a.fast:
        a.steps = 20
    if a.jobs > 1 and not a.phrases:
        return in_parts(a)
    o = en.Options(
        steps=a.steps,
        vsteps=a.vsteps,
        clamp=not a.no_clamp,
        split=a.split,
        max_seconds=a.max_seconds,
        center=a.center if a.center >= 0 else None,
        vibrato=not a.no_vibrato,
        floor=a.floor if a.floor >= 0 else None,
        vowel_share=a.vowel_share,
        attack=a.attack,
        hold=a.hold,
        natural=a.natural,
        high=a.high,
        vowel_br=a.vowel_br,
        breaths=a.breaths,
    )
    render(
        a.onnx_dir,
        a.score,
        a.tempo,
        a.out,
        o,
        a.seed,
        {int(x) for x in a.phrases.split(",") if x},
        high_phrases={int(x) for x in a.high_phrases.split(",") if x},
        parts=load_parts(a.parts)[0],
        beats_per_bar=load_parts(a.parts)[1],
        cache=a.cache,
        push=a.push,
        follow=a.follow,
        ceiling=not a.raw,
        engine_ten=a.engine_ten,
    )


if __name__ == "__main__":
    main()
