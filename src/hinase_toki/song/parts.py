"""Settings for parts of a song, a cache that sings again only the phrases that changed, and a report of what
each phrase was sung with.

A part names phrases one of four ways and sets engine options for them (engine.PHRASE_KEYS):

    parts:
      - phrases: [3, 7]                         # as engine.phrases counts them (they move when the score changes)
        set: {vibrato: false}
      - at: "0:32-0:41"                          # seconds or m:ss; every phrase it overlaps
        set: {center: null, high: 74}
      - bars: "17-20"                           # bars of `beats_per_bar` beats (4 unless the song says), bar 1 at beat 0
        set: {vowel_share: .55, steps: 60}
      - lyric: "あすの"                          # phrases whose sung lyrics hold it; nth: only that occurrence (1, 2 ...)
        nth: 2
        set: {seed: 12}

Later parts win over earlier ones; a note's own expression (high=, center=, vs= ...) wins over every part.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import hinase_toki as _hinase_toki
import numpy as np

from . import _en as en

WAYS = ("phrases", "at", "bars", "lyric")


def _seconds(x) -> float:
    x = str(x).strip()
    if ":" in x:
        m, s = x.split(":", 1)
        return int(m) * 60 + float(s)
    return float(x)


def _range(text, conv) -> tuple[float, float]:
    if isinstance(text, (list, tuple)):
        a, b = text
    else:
        a, _, b = str(text).partition("-")
        b = b or a
    return conv(a), conv(b)


def spans(notes: list[en.Note], beat: float, o: en.Options) -> list[tuple[float, float, str]]:
    """(start s, end s, sung lyrics) of each phrase, as engine.render sings them."""
    segs, _ = en.phrases(notes, beat, o.split, o.max_seconds, o.breaths)
    out = []
    for s, ns in segs:
        out.append(
            (
                s * beat,
                (s + sum(n.beats for n in ns)) * beat,
                "".join(n.lyric for n in ns if n.midi is not None and n.lyric != "AP"),
            )
        )
    return out


def which(
    part: dict, notes: list[en.Note], beat: float, o: en.Options, beats_per_bar: float = 4
) -> tuple[set[int], list[str]]:
    """The phrases (1, 2 ...) a part names, and warnings (a range that only grazes a phrase, a lyric not found)."""
    ways = [w for w in WAYS if w in part]
    if len(ways) != 1:
        raise ValueError(f"a part names its phrases one way ({', '.join(WAYS)}), not {ways or 'none'}: {part}")
    bad = set(part) - set(WAYS) - {"set", "nth", "name"}
    if bad:
        raise ValueError(f"unknown part keys {sorted(bad)}: {part}")
    sp = spans(notes, beat, o)
    way, warn = ways[0], []
    if way == "phrases":
        ks = {int(k) for k in (part["phrases"] if isinstance(part["phrases"], (list, tuple)) else [part["phrases"]])}
        out = {k for k in ks if 1 <= k <= len(sp)}
        warn += [f"phrase {k} does not exist ({len(sp)} phrases)" for k in sorted(ks - out)]
        return out, warn
    if way == "lyric":
        text, nth, out, seen = str(part["lyric"]), part.get("nth"), set(), 0
        for k, (_, _, lyr) in enumerate(sp, 1):
            n = lyr.count(text)
            for _ in range(n):
                seen += 1
                if nth is None or seen == int(nth):
                    out.add(k)
        if not out:
            warn.append(f"lyric {text!r}{f' #{nth}' if nth else ''} not found")
        return out, warn
    if way == "at":
        a, b = _range(part["at"], _seconds)
    else:
        a, b = _range(part["bars"], float)
        a, b = (a - 1) * beats_per_bar * beat, b * beats_per_bar * beat
    out = set()
    for k, (s, e, _) in enumerate(sp, 1):
        over = min(b, e) - max(a, s)
        if over > 0:
            out.add(k)
            if over < 0.5 * (e - s):
                warn.append(f"{way} {part[way]} covers only part of phrase {k} ({s:.1f}-{e:.1f} s): set for all of it")
    if not out:
        warn.append(f"{way} {part[way]} covers no phrase")
    return out, warn


def resolve(
    parts: list[dict] | None, notes: list[en.Note], beat: float, o: en.Options, beats_per_bar: float = 4
) -> tuple[dict[int, dict], list[str]]:
    """{phrase: settings} for engine.render(per_phrase=...), later parts over earlier ones, and the warnings."""
    out: dict[int, dict] = {}
    warns: list[str] = []
    for part in parts or []:
        sets = dict(part.get("set") or {})
        en.phrase_options(o, sets)  # unknown settings: an error now, not mid-song
        ks, w = which(part, notes, beat, o, beats_per_bar)
        warns += w
        for k in ks:
            out[k] = {**out.get(k, {}), **sets}
    return out, warns


def fingerprint(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(x for x in Path(folder).rglob("*") if x.is_file()):
        st = f.stat()
        h.update(f"{f.relative_to(folder)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


ENGINE = hashlib.sha256(
    b"".join(p.read_bytes() for p in sorted(Path(_hinase_toki.__file__).parent.glob("_*.py")))
).hexdigest()[:12]  # a change of the engine (hinase_toki) sings again


class PhraseCache:
    """Each phrase sung once per (notes, tempo, options, seed, export files, engine): a song sung again after
    a part changed sings only the phrases that changed. Files: <folder>/<key>.npz."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._prints: dict[str, str] = {}
        self.hits = self.sung = 0

    def _print(self, d: Path | None) -> str:
        if d is None:
            return ""
        d = str(d)  # type: ignore[assignment]  # moved code: the value is set on this path
        if d not in self._prints:  # type: ignore[comparison-overlap]  # moved code: the value is set on this path
            self._prints[d] = fingerprint(Path(d)) if Path(d).is_dir() else d  # type: ignore[assignment, index]  # moved code: the value is set on this path
        return self._prints[d]  # type: ignore[index]  # moved code: the value is set on this path

    def key(self, v: en.Voice, notes: list[en.Note], beat: float, o: en.Options) -> str:
        parts = {
            "notes": [[n.lyric, n.midi, round(n.beats, 6), sorted(n.expr.items())] for n in notes],
            "beat": round(beat, 9),
            "options": asdict(o),
            "seed": v.seed,
            # where the phrase is in the song: an export fed its noise draws it from (seed, phrase), and curves over
            # the song (lanes) fall on it by its time. The same words later in the song are another phrase.
            "phrase": [v.phrase, round(v.t0, 6)] if v.noise_inputs or v.lanes else None,
            "engine": ENGINE,
            "exports": [self._print(v.dir)],
        }
        mine = [i for i, n in enumerate(notes) if "ten" in n.auto]
        if mine:  # the engine's ten is kept inside the voice's range, a person's is not: another take
            parts["engine_ten"] = mine
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]

    def sing(self, v: en.Voice, notes: list[en.Note], beat: float, o: en.Options, k: int) -> en.Phrase:
        f = self.folder / f"{self.key(v, notes, beat, o)}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                self.hits += 1
                return en.Phrase(0.0, z["wav"], [str(x) for x in z["ph"]], [int(x) for x in z["durs"]], z["pitch"])
        p = v.sing_phrase(notes, beat, o)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")  # whole or not there: takes are sung side by side
        np.savez(tmp, wav=p.wav, ph=np.array(p.ph), durs=np.array(p.durs), pitch=p.pitch)
        os.replace(tmp, f)
        self.sung += 1
        return p


def report(
    song: en.Song,
    notes: list[en.Note],
    beat: float,
    o: en.Options,
    per_phrase: dict[int, dict],
    warnings: list[str],
    previous: dict | None = None,
) -> dict:
    """What each phrase was sung with, its pitch and roughness (cover.judge), and what changed since `previous`."""
    from . import judge as jd

    sp = spans(notes, beat, o)
    sung = jd.sung_notes(notes, beat)
    rows = jd.analyse(song.audio, en.SR, sung)
    groups = jd.notes_in(sung, [(s, e) for s, e, _ in sp])
    old = {p["phrase"]: p for p in (previous or {}).get("phrases", [])}
    out = []
    for k, ((s, e, lyr), g) in enumerate(zip(sp, groups), 1):
        r = rows[g] if g else rows[:0]
        item = {
            "phrase": k,
            "start": round(s, 2),
            "end": round(e, 2),
            "lyrics": lyr,
            "settings": per_phrase.get(k, {}),
            "faults": round(float(jd.note_faults(r).sum()), 2) if len(r) else 0.0,
            "off_semitone": int((r[:, 0] > 0.5).sum()) if len(r) else 0,
            "rough": int((r[:, 4] < 3).sum()) if len(r) else 0,
        }
        if k in old and (old[k].get("settings") != item["settings"] or old[k].get("faults") != item["faults"]):
            item["before"] = {"settings": old[k].get("settings"), "faults": old[k].get("faults")}
        out.append(item)
    return {"options": asdict(o), "warnings": warnings, "phrases": out}
