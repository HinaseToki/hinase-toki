"""The listening gate: a page on which a person hears a way of singing beside the plain voice, blind.

    python tools/style_listen.py shout --voice VOICE --out listen/              # sings seeds 1,2,3 of bench A
    python tools/style_listen.py shout --takes DIR --out listen/                # takes that are there already:
                                                                               #   DIR/<n>_plain.wav, DIR/<n>_styled.wav
    python tools/style_listen.py --verdict listen/answers_3fa2c1.json --key listen/listen_3fa2c1.key.json

It writes `listen_<code>.html`, the takes beside it under names that say nothing, and `listen_<code>.key.json`
(which way of singing it was and which of A and B is the styled take: not to be opened before answering). The page
needs nothing from the network. For every take it plays A and B (the plain and the styled take, in an order
drawn for each) and asks which of the two is the styled one, which way of singing it is (one of `NAMES`) and
whether it sounds processed; "Save the answers" writes `answers_<code>.json`.

The verdict (`--verdict`): a take counts when the way of singing was named right and "sounds processed" was
answered no; the way of singing passes when 2 of its takes count (of 3; a page of one take cannot pass).
"""

from __future__ import annotations

import argparse
import html
import json
import secrets
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# the ways of singing to pick from: the eight the engine names and the eight the plan adds
NAMES = (
    "lead", "sweet", "bright", "rock", "shout", "close", "clear", "husky",
    "belt", "falsetto", "soft", "whisper", "cute", "ballad", "enka", "growl",
)  # fmt: skip
NEEDED = 2  # takes that have to count, of three: a page of fewer takes passes with no fewer, one of more with
# two thirds of them

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Listening {code}</title>
<style>
body {{ font: 16px/1.5 sans-serif; max-width: 46em; margin: 2em auto; padding: 0 1em; }}
fieldset {{ margin: 1.5em 0; }} label {{ margin-right: 1.2em; }} audio {{ vertical-align: middle; width: 20em; }}
</style></head><body>
<h1>Listening {code}</h1>
<p>Each take is the same line twice: once in the plain voice, once in a way of singing. Listen to A and B, then
answer the three questions. Do not open the key file before you have saved your answers.</p>
<form id="form">
{takes}
<button type="button" id="save">Save the answers</button>
</form>
<script>
document.getElementById("save").addEventListener("click", function () {{
  var answers = [];
  document.querySelectorAll("fieldset").forEach(function (set, k) {{
    function picked(name) {{
      var el = set.querySelector('input[name="' + name + k + '"]:checked');
      return el ? el.value : null;
    }}
    answers.push({{take: k, styled: picked("styled"), name: set.querySelector("select").value || null,
      processed: picked("processed")}});
  }});
  var blob = new Blob([JSON.stringify({{code: "{code}", answers: answers}}, null, 1)], {{type: "application/json"}});
  var link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "answers_{code}.json";
  link.click();
}});
</script>
</body></html>
"""

TAKE = """<fieldset><legend>Take {number}</legend>
<p>A <audio controls preload="none" src="{a}"></audio></p>
<p>B <audio controls preload="none" src="{b}"></audio></p>
<p>Which one is the styled take?
<label><input type="radio" name="styled{k}" value="A"> A</label>
<label><input type="radio" name="styled{k}" value="B"> B</label></p>
<p>Which way of singing is it? <select><option value="">(pick one)</option>{options}</select></p>
<p>Does the styled take sound processed?
<label><input type="radio" name="processed{k}" value="yes"> yes</label>
<label><input type="radio" name="processed{k}" value="no"> no</label></p>
</fieldset>"""


def page(
    style: str,
    takes: Sequence[tuple[Path, Path]],
    out: str | Path,
    *,
    names: Sequence[str] = NAMES,
    code: str | None = None,
    seed: int | None = None,
) -> Path:
    """Writes the page for one way of singing. takes: (plain wav, styled wav) pairs. names: what to pick from
    (the style is added when it is not among them). code: the page's name (drawn when not given). seed: the
    order of A and B is drawn from it (drawn when not given). Returns the page's path."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    code = code or secrets.token_hex(3)
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(32))
    listed = sorted({*names, style})
    options = "".join(f'<option value="{html.escape(n)}">{html.escape(n)}</option>' for n in listed)
    blocks, key = [], []
    for k, (plain, styled) in enumerate(takes):
        first = "styled" if rng.random() < 0.5 else "plain"
        a, b = f"{code}_{k + 1}a.wav", f"{code}_{k + 1}b.wav"
        shutil.copyfile(styled if first == "styled" else plain, folder / a)
        shutil.copyfile(plain if first == "styled" else styled, folder / b)
        key.append({"take": k, "styled": "A" if first == "styled" else "B"})
        blocks.append(TAKE.format(number=k + 1, k=k, a=a, b=b, options=options))
    (folder / f"listen_{code}.key.json").write_text(
        json.dumps({"code": code, "style": style, "takes": key}, indent=1) + "\n", encoding="utf-8"
    )
    target = folder / f"listen_{code}.html"
    target.write_text(PAGE.format(code=code, takes="\n".join(blocks)), encoding="utf-8")
    return target


def _place(take: Any) -> bool:
    """Whether `take` is a take's place on a page: a whole number."""
    return isinstance(take, int) and not isinstance(take, bool)


def verdict(answers: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
    """What the answers say: for each take whether the way of singing was named right (`named`), whether it was
    heard as processed (`processed`), whether the styled take was told from the plain one (`told`), and `counts`
    (named right and not processed); `passed`: two of three takes count (`needed`: two thirds of the page's
    takes, never fewer than `NEEDED`: one take cannot pass a way of singing). ValueError for answers or a key
    that are not what the page saves."""
    rows = answers.get("answers") if isinstance(answers, dict) else None
    if not isinstance(rows, list) or not all(isinstance(a, dict) and _place(a.get("take")) for a in rows):
        raise ValueError('the answers are not what the page saves: {"code": ..., "answers": [{"take": 0, ...}, ...]}')
    takes_of = key.get("takes") if isinstance(key, dict) else None
    if (
        not isinstance(takes_of, list)
        or not takes_of
        or not all(isinstance(t, dict) and _place(t.get("take")) and t.get("styled") in ("A", "B") for t in takes_of)
        or len({t["take"] for t in takes_of}) != len(takes_of)  # a take listed twice would count twice
        or not isinstance(key.get("style"), str)
        or not key["style"]
    ):
        raise ValueError(
            "the key is not a page's listen_<code>.key.json: "
            '{"code": ..., "style": "lead", "takes": [{"take": 0, "styled": "A"}, ...]}, every take once'
        )
    if len({a["take"] for a in rows}) != len(rows):
        raise ValueError("the answers hold a take twice: not what the page saves")
    if answers.get("code") != key.get("code"):
        raise ValueError(f"the answers are of page {answers.get('code')}, the key of page {key.get('code')}")
    given = {a["take"]: a for a in rows}
    takes = []
    for t in key["takes"]:
        a = given.get(t["take"], {})
        named, processed = a.get("name") == key["style"], a.get("processed")
        takes.append(
            {
                "take": t["take"],
                "named": named,
                "processed": processed,
                "told": a.get("styled") == t["styled"],
                "counts": bool(named and processed == "no"),
            }
        )
    count = sum(t["counts"] for t in takes)
    needed = max(NEEDED, -(-2 * len(takes) // 3))  # two of three: of a page of more takes, two thirds
    return {"style": key.get("style"), "takes": takes, "count": count, "needed": needed, "passed": count >= needed}


def sing(
    voice: Any, style: str, folder: Path, seeds: Sequence[int], score_path: Path | None = None
) -> list[tuple[Path, Path]]:
    """Sings the plain and the styled take of each seed (bench A unless a score is given), one after another."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("style_bench", ROOT / "tools" / "style_bench.py")
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    score = bench.load_score(score_path or bench.BENCH_A)
    feel = bench.with_sections(style, bench.SECTIONS_A if score_path is None else None)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for seed in seeds:
        plain = voice.sing(score, seed=seed, feel="plain").save(folder / f"{seed}_plain.wav")
        styled = voice.sing(score, seed=seed, feel=feel).save(folder / f"{seed}_styled.wav")
        out.append((Path(plain), Path(styled)))
    return out


def stored(folder: Path) -> list[tuple[Path, Path]]:
    """The takes of a folder: every <n>_plain.wav that has its <n>_styled.wav."""
    pairs = [(p, p.with_name(p.name.replace("_plain.wav", "_styled.wav"))) for p in sorted(folder.glob("*_plain.wav"))]
    return [(a, b) for a, b in pairs if b.exists()]


def main(argv: Sequence[str] | None = None) -> int:
    """The command; what the engine refuses by name (a score, a voice, a way of singing) ends it with that
    message, not with a traceback."""
    from hinase_toki.errors import TokiError

    try:
        return _main(argv)
    except TokiError as err:
        raise SystemExit(str(err)) from None


def _main(argv: Sequence[str] | None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("style", nargs="?", help="the way of singing: a manner, manner:strength or a feel file")
    ap.add_argument("--voice", help="a voice folder or a voice's name: the takes are sung")
    ap.add_argument("--takes", type=Path, help="a folder of takes that are there: <n>_plain.wav and <n>_styled.wav")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--score", type=Path, help="the score sung (default: bench A)")
    ap.add_argument("--out", type=Path, help="the folder the page is written to")
    ap.add_argument("--verdict", type=Path, metavar="ANSWERS", help="the saved answers: say whether the style passed")
    ap.add_argument("--key", type=Path, help="with --verdict: the page's key file")
    a = ap.parse_args(argv)
    if a.verdict:
        if not a.key:
            raise SystemExit("--verdict: --key FILE, the page's listen_<code>.key.json")
        read = []
        for path in (a.verdict, a.key):
            try:
                read.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as err:
                raise SystemExit(f"{path}: not JSON that can be read ({err})") from None
        try:
            got = verdict(read[0], read[1])
        except ValueError as err:
            raise SystemExit(f"{a.verdict}: {err}") from None
        print(json.dumps(got, indent=1))
        return 0 if got["passed"] else 1
    if not a.style or not a.out:
        raise SystemExit(
            "a way of singing and --out FOLDER: python tools/style_listen.py shout --voice VOICE --out listen/"
        )
    parts = [s.strip() for s in a.seeds.split(",") if s.strip()]
    if not parts or not all(s.isascii() and s.isdigit() and len(s) <= 9 and int(s) >= 1 for s in parts):
        raise SystemExit(
            f"--seeds: whole numbers from 1 to 999999999 separated by commas (1,2,3), not {a.seeds[:60]!r}"
        )
    if a.out.exists() and not a.out.is_dir():
        raise SystemExit(f"--out: {a.out} is a file; the page and its takes are written to a folder")
    if a.takes:
        takes = stored(a.takes)
        if not takes:
            raise SystemExit(f"{a.takes}: no <n>_plain.wav with its <n>_styled.wav")
    elif a.voice:
        import hinase_toki as toki
        from hinase_toki import perform

        perform.Feel.parse(a.style)  # an unknown way of singing is said before a model is loaded
        if a.score is not None and not a.score.is_file():
            raise SystemExit(f"--score: no such file: {a.score}")
        takes = sing(toki.load(a.voice), a.style, a.out / "takes", [int(s) for s in parts], a.score)
    else:
        raise SystemExit("--voice VOICE (the takes are sung) or --takes FOLDER (they are there)")
    name = Path(a.style).name.split(".")[0].split(":")[0]
    try:
        print(page(name, takes, a.out))
    except OSError as err:
        raise SystemExit(f"--out: {a.out}: the page cannot be written ({err})") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
