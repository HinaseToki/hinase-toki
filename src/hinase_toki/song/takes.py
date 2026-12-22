"""The song sung with several seeds, each in its own process (a seed is fixed when the graphs load), a few at
a time. A take is kept next to a note of how it was made and sung again only when that changes. A retake sings
only some phrases (1, 2, ... as engine.phrases counts them): the rest of its file is silence."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .._eta import Clock
from . import _paths as envs
from . import parts as pt
from . import spec as sp


def command(
    voice: dict,
    score: Path,
    tempo: float,
    out: Path,
    seed: int,
    phrases: list[int] | None = None,
    parts_file: Path | None = None,
    cache: Path | None = None,
) -> list[str]:
    v = voice
    args = [
        "-m",
        "hinase_toki.song.sing_exact",
        str(sp.model_dir(v["timbre"])),
        str(score),
        f"{tempo:g}",
        str(out),
        "--preset",
        "engine",  # every setting given here; what is left out is the engine's own
        "--seed",
        str(seed),
        "--steps",
        str(v["steps"]),
        "--vsteps",
        str(v["vsteps"]),
        "--floor",
        str(-1 if v["floor"] is None else v["floor"]),
        "--center",
        str(-1 if v["center"] is None else v["center"]),
    ]
    if v.get("vowel_share"):
        args += ["--vowel-share", str(v["vowel_share"])]
    if v.get("high_phrases"):  # parts sung with the high-note treatment
        args += ["--high-phrases", ",".join(str(int(x)) for x in v["high_phrases"])]
    if not v.get("vibrato", True):
        args += ["--no-vibrato"]
    if v.get("breaths", "auto") != "auto":  # where she breathes (spec.VOICE)
        args += ["--breaths", str(v["breaths"])]
    for k in ("attack", "hold", "high", "vowel_br"):  # late notes, falling phrase ends, high held notes, breathy vowels
        if v.get(k) is not None:
            args += [f"--{k.replace('_', '-')}", f"{v[k]:g}"]
    if v.get("engine_ten"):  # every ten in the score is the performance's (_run_prepare._perform)
        args += ["--engine-ten"]
    if phrases:
        args += ["--phrases", ",".join(str(p) for p in sorted(phrases))]
    if parts_file:  # settings for parts of the song (song.yaml parts:)
        args += ["--parts", str(parts_file)]
    if cache:  # phrases sung before with the same notes, settings, seed and voice are taken from here
        args += ["--cache", str(cache)]
    return args


MODEL_ROLES = ("timbre",)


def models(voice: dict) -> dict:
    """{role: fingerprint} of the export folders a voice sings with (file names, sizes, times): a take made with
    an export since replaced under the same name is sung again."""
    out = {}
    for role in MODEL_ROLES:
        d = sp.model_dir(voice.get(role)) if voice.get(role) else None
        if d is not None and d.is_dir():
            h = hashlib.sha256()
            for f in sorted(x for x in d.rglob("*") if x.is_file()):
                st = f.stat()
                h.update(f"{f.relative_to(d)}:{st.st_size}:{st.st_mtime_ns}".encode())
            out[role] = h.hexdigest()[:16]
    return out


def recipe(
    voice: dict, score: Path, tempo: float, seed: int, phrases: list[int] | None = None, parts: dict | None = None
) -> dict:
    r = {
        "voice": voice,
        "score": Path(score).read_text(encoding="utf-8"),
        "tempo": tempo,
        "seed": seed,
        "models": models(voice),
        "engine": pt.ENGINE,  # a take made by another version of the engine is sung again
    }
    if parts:
        r["parts"] = parts
    if phrases:
        r["phrases"] = sorted(phrases)
    return r


def sing(
    voice: dict,
    score: Path,
    tempo: float,
    folder: Path,
    seeds: list[int],
    jobs: int = 3,
    threads: int = 5,
    tag: str = "s",
    runner=None,
    phrases: list[int] | None = None,
    parts: tuple | None = None,
) -> dict[int, Path]:
    """Every seed's take in folder/<tag><seed>.wav (made only if missing or made differently); phrases: only
    these (1-based), the rest silent. A take made again (a note changed, a part's setting) sings only the phrases
    that are not as they were: the others come from folder/phrases (parts.PhraseCache)."""
    folder.mkdir(parents=True, exist_ok=True)
    run = runner or _run
    pdata, pfile = None, None
    if parts and parts[0]:  # (parts, beats_per_bar) from the song
        pdata = {"parts": list(parts[0]), "beats_per_bar": float(parts[1])}
        pfile = folder / "parts.json"
        pfile.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
    todo, out = [], {}
    for s in seeds:
        wav, note = folder / f"{tag}{s}.wav", folder / f"{tag}{s}.json"
        out[s] = wav
        want = recipe(voice, score, tempo, s, phrases, pdata)
        if wav.exists() and note.exists() and json.loads(note.read_text(encoding="utf-8")) == want:
            continue
        todo.append((s, wav, note, want))

    clock, done, lock = Clock(), [0], threading.Lock()

    def one(item):
        s, wav, note, want = item
        log = folder / f"{tag}{s}.log"
        run(command(voice, score, tempo, wav, s, phrases, pfile, cache=folder / "phrases"), log, threads)
        note.write_text(json.dumps(want, ensure_ascii=False), encoding="utf-8")
        with lock:
            done[0] += 1
            if len(todo) > 1 and done[0] < len(todo) and not os.environ.get("AI_COVER_QUIET"):
                print("  " + clock.line("take", done[0], len(todo)), flush=True)  # take 1/3, about 40 s left

    with ThreadPoolExecutor(max(1, jobs)) as ex:
        list(ex.map(one, todo))
    return out


def coreml_default() -> str:
    """TOKI_COREML for a take: the vocoder on CoreML on a Mac (3.4x faster, within -58 dB of the CPU's output,
    2026-12-02) unless TOKI_COREML says otherwise (off: the CPU)."""
    v = os.environ.get("TOKI_COREML")
    if v is not None:
        return "" if v in ("", "off", "0") else v
    return "vocoder" if sys.platform == "darwin" else ""


def _run(args: list[str], log: Path, threads: int) -> None:
    coreml = coreml_default()
    for use in [coreml, ""] if coreml else [""]:  # a CoreML failure (it has crashed in libBNNS): once more on the CPU
        extra = {"OMP_NUM_THREADS": str(threads), "TOKI_COREML": use or "off"}
        with open(log, "w", encoding="utf-8") as f:
            done = subprocess.run(
                [str(envs.python("main")), *args], env=envs.env_vars(extra), stdout=f, stderr=subprocess.STDOUT
            )
        if done.returncode == 0:
            break
    else:
        raise subprocess.CalledProcessError(done.returncode, args)
    if not os.environ.get("AI_COVER_QUIET"):
        print(f"  sang {args[5] if len(args) > 5 else ''}", flush=True)
