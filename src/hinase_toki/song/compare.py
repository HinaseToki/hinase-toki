"""Two versions of a cover side by side (their cover/report_<v>.json), and a blind A/B of the same phrases from
both mixes to listen to: which one is which is written only to the key file.

    toki song compare songs/mysong/song.yaml v36 v37
    toki song compare songs/mysong/song.yaml v36 v37 --ab 8      # -> cover/ab_v36_v37.wav + .json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .._audio import SR
from . import spec as sp

# (label, where in the report, better when: "up" | "down")
ROWS = [
    ("within half a semitone", ("notes", "within_half"), "up"),
    ("within 0.3 semitone", ("notes", "within_third"), "up"),
    ("rough notes", ("notes", "rough"), "down"),
    ("weak notes", ("notes", "unvoiced"), "down"),
    ("fault score", ("notes", "faults"), "down"),
    ("naturalness (SingMOS)", ("naturalness",), "up"),
    ("letters misheard", ("final_misheard",), "down"),
    ("clarity (STOI)", ("clarity",), "up"),
    ("clicks", ("clicks",), "down"),
    ("sung (times the whole song)", ("whole_takes_equal",), "down"),
]


def report(s: sp.Spec, v: str) -> dict:
    """report_<v>.json; its naturalness from naturalness_<v>.json (cover-natural) where that was scored later."""
    f = s.work / f"report_{v}.json"
    if not f.exists():
        raise SystemExit(f"{f} not found")
    r = json.loads(f.read_text(encoding="utf-8"))
    n = s.work / f"naturalness_{v}.json"
    if n.exists():
        r["naturalness"] = json.loads(n.read_text(encoding="utf-8"))["mean"]
    return r


def _get(r: dict, path: tuple):
    for k in path:
        r = r.get(k) if isinstance(r, dict) else None  # type: ignore[assignment]  # moved code: the value is set on this path
    return r


def table(a: dict, b: dict) -> list[str]:
    lines = [f"| | {a['version']} | {b['version']} | |", "|---|---|---|---|"]
    for label, path, good in ROWS:
        x, y = _get(a, path), _get(b, path)
        if x is None and y is None:
            continue
        mark = ""
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and x != y:
            mark = "B" if (y > x) == (good == "up") else "A"
        lines.append(f"| {label} | {x if x is not None else '-'} | {y if y is not None else '-'} | {mark} |")
    return lines


def mix_audio(s: sp.Spec, r: dict) -> np.ndarray:
    from .band import stereo

    wav = Path(r["mix"]).with_suffix(".wav")
    if not wav.exists():
        wav = s.folder / f"{s.name}_toki_mix_{r['version']}.wav"
    L, R = stereo(wav if wav.exists() else Path(r["mix"]))
    return np.stack([L, R], 1)


def phrases_to_hear(a: dict, b: dict, n: int) -> list[int]:
    """The phrases either report sent the ear to first, then evenly over the song."""
    spans = a.get("spans") or b.get("spans")
    if not spans:
        raise SystemExit("the reports hold no phrase times (made before cover-compare): make the covers again")

    def at(t: str) -> float:
        m, sec = t.split(":")
        return int(m) * 60 + float(sec)

    out = []
    for r in (a, b):
        for i in r.get("listen_here") or []:
            p = min(range(len(spans)), key=lambda j: abs(spans[j][0] - at(i["at"])))
            if p not in out:
                out.append(p)
    even = [int(p) for p in np.linspace(0, len(spans) - 1, max(1, n)).round()]
    for p in even + [p for p in range(len(spans)) if p not in even]:  # spread first, then any left to fill n
        if len(out) >= n:
            break
        if p not in out:
            out.append(p)
    return sorted(out[:n])


def _clip(x: np.ndarray, lo: int, hi: int) -> np.ndarray:
    y = x[lo:hi].copy()
    f = min(int(0.02 * SR), len(y) // 2)
    if f:
        y[:f] *= np.linspace(0, 1, f)[:, None]
        y[-f:] *= np.linspace(1, 0, f)[:, None]
    return y


def ab(s: sp.Spec, a: dict, b: dict, n: int = 8, seed: int = 0, audio=None, match: bool = True) -> tuple[Path, Path]:
    """Each chosen phrase from both mixes, one after the other in a random order, a second of silence between
    pairs. Both at the quieter one's loudness (`match`): the louder of two mixes sounds better for that alone.
    audio(report) -> stereo (tests)."""
    from .master import lufs, write

    get = audio or (lambda r: mix_audio(s, r))
    xa, xb = get(a), get(b)
    level = None
    if match:
        la, lb = lufs(xa), lufs(xb)
        if np.isfinite(la) and np.isfinite(lb):  # a silent version has no loudness to match
            level = min(la, lb)
            xa, xb = xa * 10 ** ((level - la) / 20), xb * 10 ** ((level - lb) / 20)
    spans = a.get("spans") or b.get("spans")
    rng = np.random.default_rng(seed)
    gap, short = np.zeros((SR, 2)), np.zeros((int(0.4 * SR), 2))
    parts, key = [], []
    for i, p in enumerate(phrases_to_hear(a, b, n), 1):
        lo, hi = int(max(0, spans[p][0] - 0.3) * SR), int((spans[p][1] + 0.5) * SR)  # type: ignore[index]  # moved code: the value is set on this path
        first = "A" if rng.random() < 0.5 else "B"
        one, two = (xa, xb) if first == "A" else (xb, xa)
        parts += [_clip(one, lo, hi), short, _clip(two, lo, hi), gap]
        key.append(
            {
                "pair": i,
                "at": f"{int(spans[p][0] // 60)}:{spans[p][0] % 60:04.1f}",  # type: ignore[index]  # moved code: the value is set on this path
                "first": a["version"] if first == "A" else b["version"],
                "second": b["version"] if first == "A" else a["version"],
                **({"matched_lufs": round(level, 2)} if level is not None else {}),
            }
        )
    out = s.work / f"ab_{a['version']}_{b['version']}.wav"
    write(out, np.concatenate(parts))
    k = out.with_suffix(".json")
    k.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return out, k


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="toki song compare", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("spec", type=Path)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ab", type=int, default=0, help="this many phrases for a blind A/B")
    ap.add_argument("--as-mixed", action="store_true", help="the A/B at each mix's own loudness (default: matched)")
    x = ap.parse_args(argv)
    s = sp.load(x.spec)
    ra, rb = report(s, x.a), report(s, x.b)
    print("\n".join(table(ra, rb)))
    if x.ab:
        wav, key = ab(s, ra, rb, x.ab, match=not x.as_mixed)
        print(f"\nA/B: {wav} ({x.ab} pairs, each in random order) - listen, choose, then check {key}")


if __name__ == "__main__":
    main()
