"""The ``toki`` command.

    toki sing score.txt -o vocal.wav [--voice toki-1.4] [--seed 1234] [--no-rules] [--tempo 120] [--lyrics lyrics.txt]
    toki voices
    toki download toki-1.4

Exit codes: 0 done, 2 usage, 3 score or settings, 4 voice or download, 5 a missing optional dependency.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from .errors import DownloadError, MissingExtra, ScoreError, TokiError, VoiceNotFound

EXIT_SCORE, EXIT_VOICE, EXIT_EXTRA = 3, 4, 5


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="toki", description="Hinase Toki, a Japanese singing voice.")
    ap.add_argument("--quiet", action="store_true", help="no progress on stderr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser(
        "sing",
        help="sing a score",
        description="Sing a score file (lyric NOTE beats per line).",
        epilog="example: toki sing score.txt -o vocal.wav --tempo 120 --seed 7",
    )
    s.add_argument("score", type=Path)
    s.add_argument("-o", "--out", type=Path, required=True, help="output .wav")
    s.add_argument("--voice", default="latest", help="voice name (toki-1.4, latest) or export folder")
    s.add_argument("--tempo", type=float, help="beats per minute (default: the score's tempo line)")
    s.add_argument("--seed", type=int, help="the take (default 1)")
    s.add_argument("--lyrics", type=Path, help="the song's lyrics in kana (puts back small っ)")
    s.add_argument("--no-rules", action="store_true", help="sing the score exactly as written")
    s.add_argument("--json", action="store_true", help="print a JSON summary")
    sub.add_parser("voices", help="list cached and known voices")
    d = sub.add_parser("download", help="download a voice into the cache")
    d.add_argument("name")
    return ap


def _sing(a: argparse.Namespace) -> int:
    from .score import Score
    from .voice import load

    score = Score.load(a.score)
    voice = load(a.voice)
    lyrics = a.lyrics.read_text(encoding="utf-8") if a.lyrics else None

    def progress(done: int, total: int) -> None:
        if not a.quiet:
            print(f"\rphrase {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)

    song = voice.sing(score, tempo=a.tempo, lyrics=lyrics, rules=not a.no_rules, seed=a.seed, progress=progress)
    out = song.save(a.out)
    if a.json:
        print(
            json.dumps(
                {
                    "out": str(out),
                    "seconds": round(song.seconds, 3),
                    "seed": song.seed,
                    "phrases": len(song.phrases),
                    "voice": voice.info.name,
                }
            )
        )
    return 0


def _voices() -> int:
    from .hub import LATEST, cache_dir

    print(f"latest: {LATEST}")
    hub = cache_dir() / "hub"
    for d in sorted(hub.glob("models--*")) if hub.exists() else []:
        print("cached:", d.name.removeprefix("models--").replace("--", "/"))
    return 0


def _download(name: str) -> int:
    from .hub import fetch

    print(fetch(name))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(message)s")
    try:
        if a.cmd == "sing":
            return _sing(a)
        if a.cmd == "voices":
            return _voices()
        return _download(a.name)
    except MissingExtra as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_EXTRA
    except ScoreError as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_SCORE
    except (VoiceNotFound, DownloadError) as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_VOICE
    except (TokiError, FileNotFoundError) as e:
        print(f"toki: {e}", file=sys.stderr)
        return EXIT_SCORE


if __name__ == "__main__":
    raise SystemExit(main())
