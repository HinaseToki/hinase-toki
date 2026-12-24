"""The ``toki`` command.

    toki sing score.txt -o vocal.wav [--voice toki-1.5] [--seed 1234] [--no-rules] [--tempo 120] [--lyrics lyrics.txt]
    toki sing song.mid [--lyrics lyrics.txt] [--track 0] -o vocal.wav    a MIDI melody (its own words, or these)
    toki sing song.ustx --track 1 -o vocal.wav                           another track of an OpenUtau project
    toki sing song.ust -o vocal.wav                                      sung exactly as written (--feel exact)
    toki sing song.ust --feel auto -o vocal.wav                          the manner chosen from the song
    toki sing song.ust --feel husky:0.6 --refine -o vocal.wav            a manner at a strength; sung, mended
    toki sing song.ust -o vocal.wav --explain                            vocal.feel.yaml: every choice, to edit
    toki sing song.ust -o vocal.wav --feel vocal.feel.yaml               sung again as edited
    toki sing song.ust --feel shout@2 -o vocal.wav                       the manner as a style (revision 2)
    toki style check song.ust --feel shout@2                             plain against the style, measured
    toki sing song.ust --feel plain -o vocal.wav                         the voice alone, as before 17.0
    toki sing song.ust --breaths none -o vocal.wav                       no breath sounds (auto, few, none, score)
    toki sing song.ust --tune hard -o vocal.wav                          sung, then autotuned onto the score
    toki tune vocal.wav --score song.ust -o tuned.wav                    any recording of one voice, autotuned
    toki tune vocal.wav --key Dm --mode hard -o tuned.wav                onto a key's notes (default: the key it fits)
    toki tracks song.mid                                                 its tracks, and the one that is sung
    toki render song.ustx -o vocal.wav [--workers 2]                     a .toki.yaml or OpenUtau project
    toki bake score.txt -o baked.ustx [--lyrics ...] [--no-rules]        the engine's singing written for OpenUtau
    toki bake score.txt -o baked.ustx --breaths none                     no breaths (AP notes) in the project
    toki bake song.ust -o baked.ustx --feel lead:0.6                     performed; says what OpenUtau cannot carry
    toki voices
    toki download toki-1.6

Song making ([song] extra), each with its own --help:

    toki cover song.mid|main.ust [more parts] [--backing inst.mp3]   a finished song from the file you have
    toki song song.yaml [--listen] [--version v2]     the whole cover pipeline (harmony, band, mix)
    toki song compare|post|check|band-mix|piano-band|profile|explain ...
    toki score midi|ust|melody ...                    scores from MIDI + lyrics, a UST, or a new melody
    toki harmony | mix | master | sing-exact ...

Exit codes: 0 done, 2 usage, 3 score or settings, 4 voice or download, 5 a missing optional dependency.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .errors import DownloadError, MissingExtra, ScoreError, TokiError, VoiceNotFound

EXIT_SCORE, EXIT_VOICE, EXIT_EXTRA = 3, 4, 5
BREATHS = ("auto", "few", "none", "score")  # where she breathes (SingOptions.breaths)
BREATHS_HELP = (
    "where she breathes: auto (before each phrase and in its rests, the default), few (only in rests of 0.6 s or "
    "more), none (no breath sounds) or score (only the breaths the score writes, AP)"
)
TUNE_MODES = ("natural", "pop", "hard")  # hinase_toki.tune.MODES
OLD_BREATHS = {"keep": "auto", "normal": "auto"}  # toki sing's earlier names (17.1 and before)
SONG_HELP = """song making (pip install "hinase-toki[song]"), each with its own --help:
  toki cover song.mid|main.ust     a finished song from the file you have (writes the song folder, runs it)
  toki check vocal.wav score.ust   a take measured against its score: squeaks, sound in rests, breaths sung as notes
  toki song song.yaml              a whole song: takes, harmony, a band from the MIDI, mix and master
  toki song explain                every song.yaml setting and its default
  toki song compare | post | check | band-mix | piano-band | profile
  toki score midi | ust | melody   a score from a MIDI and lyrics, from a UST, or a new melody
  toki harmony | mix | master | sing-exact

exit codes: 0 done, 2 usage, 3 score or settings, 4 voice or download, 5 a missing optional dependency"""


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="toki",
        description="Hinase Toki, a Japanese singing voice.",
        epilog=SONG_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--quiet", action="store_true", help="no progress on stderr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser(
        "sing",
        help="sing a score",
        description="Sing a score file (lyric NOTE beats per line).",
        epilog="example: toki sing score.txt -o vocal.wav --tempo 120 --seed 7\n"
        "the performance in detail (single elements with --set, sections, notes, --follow): docs/performance.md",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    s.add_argument("score", type=Path)
    s.add_argument("-o", "--out", type=Path, required=True, help="output .wav")
    s.add_argument("--voice", default="latest", help="voice name (latest: toki-1.6; toki-1.5) or export folder")
    s.add_argument("--tempo", type=float, help="beats per minute (default: the score's tempo line)")
    s.add_argument("--seed", type=int, help="the take (default 1)")
    s.add_argument("--lyrics", type=Path, help="the song's lyrics in kana (puts back small っ; a .mid's words)")
    s.add_argument(
        "--track", type=int,
        help="a .mid's melody track (default: the likeliest, see toki tracks) or a .ustx's track (default: the "
        "first with notes)",
    )  # fmt: skip
    s.add_argument("--no-rules", action="store_true", help="sing the score exactly as written")
    s.add_argument(
        "--mend", type=int, nargs="?", const=4, default=0, metavar="SEEDS",
        help="sing again, with up to SEEDS other seeds (4), each phrase that squeaks or sings a breath ([song])",
    )  # fmt: skip
    s.add_argument(
        "--refine", type=int, nargs="?", const=2, default=0, metavar="ROUNDS",
        help="sing, mend, then up to ROUNDS times (2) write a detune on notes still off pitch and less breathiness "
        "on rough ones, sing those phrases again and keep what helped ([song])",
    )  # fmt: skip
    s.add_argument("--keep-score", type=Path, metavar="FILE", help="the score as --refine mended it, written here")
    s.add_argument("--quiet-rests", action="store_true", help="silence whatever sounds in the score's rests ([song])")
    s.add_argument(
        "--devoice-top", type=int, metavar="MIDI",
        help="short syllables at this note or above stay voiced (72 = C5; 128: whispered at any pitch, as "
        "before 16.0); --feel exact whispers none",
    )  # fmt: skip
    s.add_argument(
        "--feel", metavar="NAME[:STRENGTH]",
        help="how it is performed: close, lead, rock, bright, sweet, clear, husky, shout or exact, with a strength "
        "0..1 (husky:0.5), as the fuller style of revision 2 with "
        "@2 (shout@2, husky:0.5@2); plain: the voice alone; auto: chosen from the song; or a .feel.yaml "
        "file (default: exact; a score with expression of its own as written)",
    )  # fmt: skip
    s.add_argument(
        "--explain", action="store_true",
        help="write OUT.feel.yaml: every choice of the performance, to edit and give back with --feel",
    )  # fmt: skip
    s.add_argument("--set", action="append", default=[], metavar="ELEMENT=VALUE", help=argparse.SUPPRESS)
    s.add_argument("--follow", type=Path, metavar="VOCAL.wav", help=argparse.SUPPRESS)
    s.add_argument("--no-cache", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--breaths", type=_breaths, metavar="|".join(BREATHS), help=BREATHS_HELP)
    s.add_argument(
        "--cut", type=float, default=0.0, metavar="S",
        help="a breath the score writes (AP) shorter than this many seconds is a rest; it does not stop the breaths "
        "--breaths auto and few take in the rests ([song])",
    )  # fmt: skip
    s.add_argument(
        "--tune", nargs="?", const="natural", choices=TUNE_MODES, metavar="|".join(TUNE_MODES),
        help="autotune the take onto the score's notes: natural (when no mode is named; slides and vibrato stay), pop "
        "or hard (the robotic effect); see toki tune",
    )  # fmt: skip
    s.add_argument("--json", action="store_true", help="print a JSON summary")
    s.add_argument("--workers", type=int, default=1, help="phrases sung side by side (the same song, sooner)")
    s.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help="no progress on stderr")
    r = sub.add_parser(
        "render",
        help="sing a project (.toki.yaml) or an OpenUtau project (.ustx)",
        description="Sing a .toki.yaml or .ustx file with the voice, seed, options and rules it names.",
        epilog="example: toki render song.ustx -o vocal.wav",
    )
    r.add_argument("project", type=Path)
    r.add_argument("-o", "--out", type=Path, required=True, help="output .wav")
    r.add_argument("--voice", help="voice name or export folder (default: the project's, else latest)")
    r.add_argument("--seed", type=int, help="the take (default: the project's, else 1)")
    r.add_argument("--no-rules", action="store_true", help="sing the notes exactly as written")
    r.add_argument("--workers", type=int, default=1, help="phrases sung side by side (the same song, sooner)")
    r.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help="no progress on stderr")
    b = sub.add_parser(
        "bake",
        help="write what the engine sings into an OpenUtau project",
        description="Plan a score with Toki's engine and write it as a .ustx OpenUtau's own renderer sings the "
        "same way: pitch, dynamics, breathiness, voicing, breaths and consonant lengths (hinase_toki.openutau).",
        epilog="example: toki bake song.ustx -o song_baked.ustx\n"
        "with --feel the report's `dropped` lists what the performance asks for that OpenUtau's renderer has no "
        "place for (tone, fit, a rough voice, tension), with the notes it is on and its size",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    b.add_argument("score", type=Path, help=".txt, .toki.yaml, .ustx or .mid (with --lyrics)")
    b.add_argument("-o", "--out", type=Path, required=True, help="output .ustx")
    b.add_argument("--voice", help="voice name or export folder (default: the project's, else latest)")
    b.add_argument("--singer", help="the OpenUtau singer the track names (HinaseToki_1.6 after `toki voicebank`)")
    b.add_argument("--tempo", type=float, help="beats per minute (default: the score's)")
    b.add_argument("--seed", type=int, help="the take the pitch is planned with (default 1)")
    b.add_argument("--lyrics", type=Path, help="the song's lyrics in kana (puts back small っ; a .mid's words)")
    b.add_argument("--track", type=int, help="a .mid's melody track or a .ustx's track (default: as toki sing)")
    b.add_argument("--no-rules", action="store_true", help="plan the score exactly as written")
    b.add_argument("--no-devoice", action="store_true", help="keep every short syllable voiced (rules but devoice)")
    b.add_argument("--breaths", type=_breaths, metavar="|".join(BREATHS), help=BREATHS_HELP + " (AP notes)")
    b.add_argument(
        "--feel", metavar="NAME[:STRENGTH]",
        help="bake a performance: a manner with a strength 0..1 (lead:0.6), at revision 2 with @2 (lead@2), or a "
        ".feel.yaml file (default: plain, "
        "the voice alone; with only --set: exact)",
    )  # fmt: skip
    b.add_argument(
        "--set", action="append", default=[], metavar="ELEMENT=VALUE",
        help="one element of the performance (vibrato=0.3; docs/performance.md); may be given more than once",
    )  # fmt: skip
    b.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help="no notes on stderr")
    c = sub.add_parser(
        "style",
        help="a style measured on your own song",
        description="check: sings the score plain and in a style with the same seed, measures both and holds what "
        "changed against the style's targets (docs/performance.md, Revision 2). One render after the other.",
        epilog="example: toki style check song.toki.yaml --feel shout@2",
    )
    c.add_argument("what", choices=["check"])
    c.add_argument("score", type=Path)
    c.add_argument("--feel", required=True, metavar="NAME[:STRENGTH]@2", help="the style (shout@2, husky:0.6@2)")
    c.add_argument("--voice", help="voice name or export folder (default: the project's, else latest)")
    c.add_argument("--tempo", type=float, help="beats per minute (default: the score's)")
    c.add_argument("--seed", type=int, help="the take (default: the project's, else 1)")
    c.add_argument("--lyrics", type=Path, help="the song's lyrics in kana (puts back small っ; a .mid's words)")
    c.add_argument("--track", type=int, help="a .mid's melody track or a .ustx's track (default: as toki sing)")
    c.add_argument("--json", action="store_true", help="print the result as JSON")
    c.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help="no notes on stderr")
    _tune_parser(sub)
    t = sub.add_parser("tracks", help="a MIDI file's tracks and the one sung by default")
    t.add_argument("midi", type=Path)
    t.add_argument("--json", action="store_true", help="print the tracks as JSON")
    sub.add_parser("voices", help="list cached and known voices")
    d = sub.add_parser("download", help="download a voice into the cache")
    d.add_argument("name")
    k = sub.add_parser(
        "voicebank",
        help="make an OpenUtau voicebank from a voice",
        description="Write a voice as a zip to drop onto OpenUtau (hinase_toki.openutau.bank). OpenUtau also needs the "
        "vocoder the report names, installed once as a .oudep.",
        epilog="example: toki voicebank toki-1.6 -o HinaseToki_1.6.zip",
    )
    k.add_argument("name", nargs="?", default="latest", help="voice name or export folder (default: latest)")
    k.add_argument("-o", "--out", type=Path, required=True, help="output .zip")
    k.add_argument("--full", action="store_true", help="keep the weights in full precision (a third larger)")
    return ap


def _tune_parser(sub: Any) -> None:
    u = sub.add_parser(
        "tune",
        help="autotune a recording of one voice",
        description="Puts the notes of a sung recording (Toki's or a person's, one voice without a band) right: onto "
        "a score, or onto the notes of a key. The voice's colour stays, and so does what has no pitch.",
        epilog="examples: toki tune vocal.wav --score song.ust -o tuned.wav\n"
        "          toki tune vocal.wav --key Dm --mode hard -o tuned.wav\n"
        "every setting: docs/autotune.md",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    u.add_argument("vocal", type=Path, help="a .wav (16, 24 or 32 bit PCM)")
    u.add_argument("-o", "--out", type=Path, required=True, help="output .wav")
    onto = u.add_mutually_exclusive_group()
    onto.add_argument("--score", type=Path, help="the notes meant: any score toki sing reads")
    onto.add_argument("--key", help='"D minor", Dm, F#, chromatic or auto (default: auto, the key it fits best)')
    u.add_argument(
        "--mode", choices=TUNE_MODES, default="natural",
        help="natural (default: slides and vibrato stay), pop (quicker, half the vibrato) or hard (the robotic effect)",
    )  # fmt: skip
    u.add_argument("--amount", type=float, help="0..1: how far each note is moved (1: all the way)")
    u.add_argument("--speed", type=float, metavar="MS", help="how long the voice's own way into a note stays (0: none)")
    u.add_argument("--vibrato", type=float, help="0..1: how much of the vibrato stays")
    u.add_argument("--offset", default="0", metavar="S|auto", help="the recording's time (s) of the score's start (0)")
    u.add_argument("--tempo", type=float, help="beats per minute (default: the score's)")
    u.add_argument("--track", type=int, help="a .mid's melody track or a .ustx's track (default: as toki sing)")
    u.add_argument("--a4", type=float, default=440.0, metavar="HZ", help="the pitch of A4 (440)")
    u.add_argument("--json", action="store_true", help="print the report as JSON, with every note")


def _breaths(text: str) -> str:
    """--breaths: one of BREATHS (keep and normal, the names in 17.1 and before, are auto)."""
    got = OLD_BREATHS.get(text, text)
    if got not in BREATHS:
        raise argparse.ArgumentTypeError(f"one of {', '.join(BREATHS)}, not {text!r}")
    return got


def _read(path: Path, lyrics: str | None, track: int | None) -> Any:
    """The score file: `lyrics` are a .mid's words, `track` the track of a .mid or a .ustx (asked of any other
    file it is refused by Score.load, not dropped)."""
    from .score import Score

    is_midi = path.suffix.lower() in (".mid", ".midi")
    return Score.load(path, lyrics=lyrics if is_midi else None, track=track)


def _check_out(out: Path) -> None:
    """Refuses an output that cannot be written before anything is sung: a folder, a path under a file, a file
    there without write permission, or a file not there yet whose folder gives none (a missing folder is made
    when the file is written).  What is there and can be written is written, whatever its folder allows:
    /dev/null, /dev/stdout, one's own file in a folder of someone else."""
    if out.is_dir():
        raise ScoreError(f"{out}: is a folder (the output is a file)")
    if out.exists():
        if not os.access(out, os.W_OK):
            raise ScoreError(f"{out}: no permission to write there")
        return
    for parent in out.parents:
        if parent.exists():
            if not parent.is_dir():
                raise ScoreError(f"{out}: {parent} is a file, not a folder")
            if not os.access(parent, os.W_OK):
                raise ScoreError(f"{out}: no permission to write there")
            break


def _load_score(a: argparse.Namespace, lyrics: str | None) -> Any:
    """The score to sing, at the tempo it will be sung at (--cut: its short rests kept silent)."""
    from .score import Score

    score = _read(a.score, lyrics, a.track)
    if a.tempo is not None:  # seconds are counted at the tempo it will be sung at
        tempo = Score([], a.tempo).tempo  # 0, less or no number: refused, not sung at the score's own tempo
        score = score._with(list(score))
        score.tempo = tempo
    if a.cut:
        from .song import feel as _feel

        score = _feel.breathe(score, "keep", a.cut)
    return score


def _project_feel(path: Path, meta: Any) -> Any:
    """The feel a project names; a .feel.yaml named by a relative path is beside the project."""
    feel = meta.get("feel")
    if isinstance(feel, str) and feel.lower().endswith((".yaml", ".yml")) and not Path(feel).is_absolute():
        return path.parent / feel
    return feel


def _perform(a: argparse.Namespace, voice: Any, score: Any, options: Any = None) -> tuple[Any, Path | None]:
    """The performance (hinase_toki.perform) and the feel file --explain wrote; one line says what was chosen."""
    from . import perform

    feel = perform.Feel.parse(a.feel if a.feel is not None else _project_feel(a.score, score.meta)).with_set(a.set)
    if a.follow:
        feel.follow = str(a.follow)
    done = voice.perform(score, feel, seed=a.seed, options=options)
    if not a.quiet and not (done.plain and not done.chosen):
        print(done.line, file=sys.stderr, flush=True)
    explained = None
    if a.explain:
        explained = done.save(a.out.with_name(a.out.stem + ".feel.yaml"))
        if not a.quiet:
            print(f"wrote {explained}: edit it and sing again with --feel {explained}", file=sys.stderr, flush=True)
    return done, explained


def _refine(a: argparse.Namespace, voice: Any, score: Any, done: Any, say: Any, **sing: Any) -> tuple[Any, Any]:
    """toki sing --refine: (the song, the refine report)."""
    from .song import audit
    from .voice import Song

    seeds = [1001 + 1000 * i for i in range(a.mend or 4)]
    got = audit.refine(voice, score, rounds=a.refine, seeds=seeds, log=say, feel=done.feel, seed=a.seed, **sing)
    refined = got.report["refine"]
    if say:
        b4, now = refined["before"], refined["after"]
        say(
            f"refine: {len(refined['changed'])} notes changed in the score, {len(refined['softened'])} eased; "
            f"within a third of a semitone {b4.get('within_third')} -> {now.get('within_third')}, "
            f"faults {b4.get('faults')} -> {now.get('faults')}"
        )
    if a.keep_score:
        kept = got.score
        if a.keep_score.suffix.lower() == ".txt" and kept.curves:  # a .txt holds no curves: on the notes
            from .song import feel as _feel

            kept = _feel.bake(kept)
        kept.save(a.keep_score)
    return Song(got.audio, voice.info.sample_rate, [], refined["seed"]), refined


def _sing(a: argparse.Namespace) -> int:
    from ._eta import Clock
    from .options import SingOptions
    from .voice import DEFAULT_SEED, load

    lyrics = a.lyrics.read_text(encoding="utf-8-sig") if a.lyrics else None
    written = _load_score(a, lyrics)
    voice = load(a.voice)
    rules: Any = False if a.no_rules else True if a.devoice_top is None else {"devoice_top": a.devoice_top}
    opts = SingOptions(breaths=a.breaths) if a.breaths else None
    done, explained = _perform(a, voice, written, opts)
    score, opts = done.score, done.sing_options(opts)  # what is sung, and what the take is measured against
    clock = Clock()

    def progress(done: int, total: int) -> None:
        if not a.quiet:
            line = clock.line("phrase", done, total)
            print(f"\r{line:<40}", end="" if done < total else "\n", file=sys.stderr, flush=True)

    say = None if a.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    refined = reused = None
    if a.refine:
        song, refined = _refine(
            a, voice, written, done, say, lyrics=lyrics, rules=rules, progress=progress, workers=a.workers, options=opts
        )
    else:
        plan = voice.plan(score, lyrics=lyrics, rules=rules, options=opts, seed=a.seed, feel="plain")  # performed above
        plan.performance = done
        clock.weights = [p.seconds for p in plan]  # a long phrase takes longer than a short one
        clock.start()
        cache = None if a.no_cache else _phrase_cache()
        song = voice.render(plan, progress=progress, workers=a.workers, cache=cache)
        song.seed = a.seed if a.seed is not None else DEFAULT_SEED
        reused = song.reused
        if say and reused:
            say(f"{reused} of {len(plan)} phrases as they were sung before, {len(plan) - reused} sung now")
    if (a.mend and not a.refine) or a.quiet_rests:
        import dataclasses

        from .song import audit

        if a.mend and not a.refine:
            song = audit.mend(voice, song, score, seeds=[1001 + 1000 * i for i in range(a.mend)], log=say)
        if a.quiet_rests:
            song = dataclasses.replace(song, audio=audit.quiet_rests(song.audio, score, song.sample_rate))
    tuned = None
    if a.tune:
        song, tuned = _tune_song(a, song, score, say)
    out = song.save(a.out)
    if a.json:
        summary = {
            "out": str(out),
            "seconds": round(song.seconds, 3),
            "seed": song.seed,
            "phrases": refined["phrases"] if refined else len(song.phrases),
            "voice": voice.info.name,
            "feel": {"manner": done.manner, "strength": done.strength, "chosen": done.chosen or None},
            **({"explain": str(explained)} if explained else {}),
            **({"reused": reused} if reused is not None else {}),
            **({"refine": refined} if refined else {}),
            **({"tune": tuned} if tuned else {}),
        }
        print(json.dumps(summary))
    return 0


def _tune_song(a: argparse.Namespace, song: Any, score: Any, say: Any) -> tuple[Any, dict[str, Any]]:
    """toki sing --tune: (the song put onto its score, the report)."""
    import dataclasses

    from . import tune

    got = tune.tune(song.audio, song.sample_rate, score=score, mode=a.tune)
    if say:
        say(_tune_line(got.report))
    return dataclasses.replace(song, audio=got.audio.astype(song.audio.dtype)), got.report


def _tune_line(r: dict[str, Any]) -> str:
    onto = f"key {r['key']}" if "key" in r else "the score"
    if not r["notes"]:
        return f"tune: nothing sung on a pitch was found ({onto})"
    off = "" if r["cents_before"] is None else f", off by {r['cents_before']} cents before, {r['cents_after']} now"
    left = f"; {r['left']} too far from the note meant, left as sung" if r["left"] else ""
    return f"tune: {r['notes']} notes onto {onto} ({r['mode']}){off}{left}"


def _tune(a: argparse.Namespace) -> int:
    from . import tune
    from ._audio import read_wav_channels

    if a.out.exists() and a.out.samefile(a.vocal):
        raise ScoreError(f"{a.out}: is the recording itself (give another name)")
    try:
        offset: float | str = a.offset if a.offset == "auto" else float(a.offset)
    except ValueError:
        raise ScoreError(f"--offset: {a.offset!r} (seconds, or auto)") from None
    if a.score is None and (a.tempo is not None or a.track is not None or offset != 0):
        raise ScoreError("--tempo, --track and --offset are about a score: give --score too")
    score = None
    if a.score is not None:
        score = _read(a.score, None, a.track)
        if a.tempo is not None:
            tempo = type(score)([], a.tempo).tempo
            score = score._with(list(score))
            score.tempo = tempo
    y, sr = read_wav_channels(a.vocal)
    got = tune.tune(
        y, sr, score=score, key=a.key, mode=a.mode, amount=a.amount, speed=a.speed, vibrato=a.vibrato, offset=offset,
        a4=a.a4,
    )  # fmt: skip
    out = got.save(a.out)
    if a.json:
        print(json.dumps({"out": str(out), **got.report, "each": got.notes}, ensure_ascii=False))
    else:
        print(_tune_line(got.report))
    return 0


def _phrase_cache() -> Path:
    """Where `toki sing` keeps the phrases it sang (a song sung again after an edit sings only what changed)."""
    from .hub import cache_dir

    return cache_dir() / "phrases"


def _render(a: argparse.Namespace) -> int:
    from .options import SingOptions
    from .score import Score
    from .voice import load

    score = Score.load(a.project)
    meta = score.meta
    voice = load(a.voice or meta.get("voice") or "latest")
    rules = False if a.no_rules else meta.get("rules", True)
    try:
        opts = SingOptions(**meta["options"]) if meta.get("options") else None
    except TypeError as e:  # a setting the project names that SingOptions does not have
        raise ScoreError(f"{a.project}: options: {e}") from None
    song = voice.sing(
        score,
        feel=_project_feel(a.project, meta),
        lyrics=meta.get("lyrics"),
        rules=rules,
        options=opts,
        seed=a.seed if a.seed is not None else meta.get("seed"),
        workers=a.workers,
    )
    print(song.save(a.out))
    return 0


def _tracks(a: argparse.Namespace) -> int:
    from .score import Score

    info = Score.midi_tracks(a.midi)
    if not info:
        raise ScoreError(f"{a.midi}: no notes")
    best = max(info, key=lambda t: (t["score"], -t["index"]))["index"]
    if a.json:
        print(json.dumps({"sung": best, "tracks": info}, ensure_ascii=False))
        return 0
    for t in info:
        mark = "*" if t["index"] == best else " "
        kind = "drums" if t["drums"] else f"{round(100 * t['solo'])}% one voice"
        span = f"{t['low']:>3}-{t['high']:<3}"
        print(
            f"{mark} {t['index']:>2}  {t['name'] or '-':<24} {t['notes']:>5} notes  {span}  {kind}, {t['words']} words"
        )
    print(f"* sung by default (--track {best})")
    return 0


def _bake(a: argparse.Namespace) -> int:
    from . import openutau
    from .options import SingOptions
    from .voice import load

    lyrics = a.lyrics.read_text(encoding="utf-8-sig") if a.lyrics else None
    score = _read(a.score, lyrics, a.track)
    meta = score.meta
    voice = load(a.voice or meta.get("voice") or "latest")
    rules: Any = False if a.no_rules else {"devoice": False} if a.no_devoice else meta.get("rules", True)
    try:
        opts = SingOptions(**meta["options"]) if meta.get("options") else None
    except TypeError as e:
        raise ScoreError(f"{a.score}: options: {e}") from None
    if a.breaths:
        opts = (opts or SingOptions()).replace(breaths=a.breaths)
    seed = a.seed if a.seed is not None else meta.get("seed")
    feel: Any = "plain"  # the voice alone, unless a performance is asked for
    if a.feel is not None or a.set:
        from . import perform

        feel = perform.Feel.parse(a.feel).with_set(a.set)
    report = openutau.bake(
        voice,
        score,
        a.out,
        tempo=a.tempo,
        lyrics=lyrics or meta.get("lyrics"),
        rules=rules,
        options=opts,
        seed=seed,
        feel=feel,
        dropped=True,
        singer=a.singer,
    )
    print(json.dumps(report, ensure_ascii=False))
    lost = {k: v for k, v in report.get("dropped", {}).items() if k != "voicing_raise"}
    if lost and not a.quiet:  # what the performance asked for and the project cannot hold
        rows = ", ".join(
            f"{k} ({v['notes']} notes, up to {v['most']:g} {v['unit']})" if "notes" in v else k for k, v in lost.items()
        )
        print(f"not carried into OpenUtau (its renderer has no place for them): {rows}", file=sys.stderr, flush=True)
    return 0


def _style(a: argparse.Namespace) -> int:
    from . import _style_check
    from .voice import load

    if a.tempo is not None and a.tempo <= 0:
        raise ScoreError(f"--tempo: {a.tempo:g} (beats per minute, over 0)")
    meter = _style_check.meter()  # asked before a voice is loaded and anything is sung
    style = _style_check.wanted(a.feel)
    lyrics = a.lyrics.read_text(encoding="utf-8-sig") if a.lyrics else None
    score = _read(a.score, lyrics, a.track)
    if a.tempo is not None:
        score = score._with(list(score))
        score.tempo = a.tempo
    meta = score.meta
    voice = load(a.voice or meta.get("voice") or "latest")
    seed = a.seed if a.seed is not None else meta.get("seed", 1)
    say = None if a.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    got = _style_check.check(voice, score, style, seed=seed, lyrics=lyrics or meta.get("lyrics"), meter=meter, log=say)
    print(json.dumps(got, ensure_ascii=False) if a.json else "\n".join(_style_check.table(got)))
    return 0


def _voices() -> int:
    from .hub import LATEST, cache_dir

    print(f"latest: {LATEST}")
    hub = cache_dir() / "hub"
    for d in sorted(hub.glob("models--*")) if hub.exists() else []:
        print("cached:", d.name.removeprefix("models--").replace("--", "/"))
    return 0


def _voicebank(a: argparse.Namespace) -> int:
    from .openutau.bank import build

    if a.out.suffix.lower() != ".zip":
        raise ScoreError(f"{a.out}: a voicebank is written as a .zip")
    print(json.dumps(build(a.name, a.out, half=not a.full), ensure_ascii=False))
    return 0


def _download(name: str) -> int:
    from .hub import fetch

    print(fetch(name))
    return 0


SONG = {  # toki song <name> -> module (each module's main reads sys.argv)
    "compare": "compare",
    "post": "post",
    "check": "measure",
    "band-mix": "band_mix",
    "profile": "profile",
    "piano-band": "piano_band",
}
SCORE = {"midi": "midi_cover", "ust": "ust_score", "melody": "auto_melody"}
TOOLS = {"harmony": "harmony", "mix": "backing_mix", "master": "master", "sing-exact": "sing_exact"}


def _explain() -> int:
    from .song import spec

    print(spec.__doc__)
    for name in ("VOICE", "TAKES", "ARRANGE", "ASSEMBLE", "MIX", "HARMONY", "STYLE", "LISTEN", "BAND", "JUDGE", "TIDY"):
        print(f"{name.lower()}: {json.dumps(getattr(spec, name), ensure_ascii=False)}")
    print(f"mix presets: {json.dumps(spec.MIX_PRESETS, ensure_ascii=False)}")
    return 0


def _song_tool(module: str, prog: str, args: list[str]) -> int:
    import importlib

    try:
        mod = importlib.import_module(f".song.{module}", __package__)
    except MissingExtra as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_EXTRA
    old = sys.argv
    sys.argv = [prog, *args]
    try:
        out = mod.main()
    except SystemExit as e:  # a tool's sys.exit("why"): the reason is said, as python would say it
        if isinstance(e.code, int) or e.code is None:
            return e.code or 0
        print(f"toki: {e.code}", file=sys.stderr)
        return EXIT_SCORE
    except (TokiError, ValueError, OSError) as e:  # a bad song.yaml, a missing file, a folder: no traceback
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_SCORE
    finally:
        sys.argv = old
    return int(out or 0)


def _dispatch(argv: list[str]) -> int | None:
    """Song-making commands, handed to their modules (None: one of the commands above)."""
    if not argv:
        return None
    head, rest = argv[0], argv[1:]
    if head == "song":
        if rest and rest[0] == "explain":
            return _explain()
        if rest and rest[0] == "run":  # the phrase-search runner, removed: one way to make a song
            print("toki: `toki song run` was removed; `toki song song.yaml` makes the song", file=sys.stderr)
            return EXIT_SCORE
        if rest and rest[0] in SONG:
            return _song_tool(SONG[rest[0]], f"toki song {rest[0]}", rest[1:])
        return _song_tool("run", "toki song", rest)
    if head == "cover":
        return _song_tool("cover", "toki cover", rest)
    if head == "check":
        return _song_tool("audit", "toki check", rest)
    if head == "score" and rest and rest[0] in SCORE:
        return _song_tool(SCORE[rest[0]], f"toki score {rest[0]}", rest[1:])
    if head in TOOLS:
        return _song_tool(TOOLS[head], f"toki {head}", rest)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    done = _dispatch(args)
    if done is not None:
        return done
    parser = _parser()
    a = parser.parse_args(args)
    if a.cmd == "sing" and a.keep_score and not a.refine:
        parser.error("--keep-score writes the score as --refine mended it: give --refine too")
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(message)s")
    try:
        if a.cmd in ("sing", "render", "bake", "tune", "voicebank"):
            _check_out(a.out)
        if a.cmd == "sing":
            return _sing(a)
        if a.cmd == "render":
            return _render(a)
        if a.cmd == "bake":
            return _bake(a)
        if a.cmd == "tracks":
            return _tracks(a)
        if a.cmd == "style":
            return _style(a)
        if a.cmd == "tune":
            return _tune(a)
        if a.cmd == "voices":
            return _voices()
        return _voicebank(a) if a.cmd == "voicebank" else _download(a.name)
    except MissingExtra as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_EXTRA
    except ScoreError as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_SCORE
    except (VoiceNotFound, DownloadError) as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_VOICE
    except (TokiError, OSError, ValueError) as e:  # no traceback for what the user can put right: a missing
        # file, a folder given as a file, a file as a folder, no permission
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_SCORE


if __name__ == "__main__":
    raise SystemExit(main())
