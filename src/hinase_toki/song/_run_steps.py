"""What a cover's takes are measured with: judged, heard, scored for naturalness."""

from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from . import hooks
from .._audio import read_wav
from . import _en as en
from . import judge as jd
from . import listen as ls
from . import natural as nt
from . import spec as sp
from ._run_report import listen_here, previous_reports, write_report  # noqa: E402,F401  (moved; the names stay)


def next_version(folder: Path, name: str) -> str:
    seen = [
        int(m.group(1)) for f in folder.glob(f"{name}_toki_mix_v*.wav") if (m := re.search(r"_v(\d+)\.wav$", f.name))
    ]
    return f"v{max(seen, default=0) + 1}"


def measured(wav: Path, notes: list[jd.Sung]) -> np.ndarray:
    """judge.analyse rows, kept next to the take (.judge.npy) for as long as the take and its notes stay."""
    key = hashlib.sha1(
        f"{wav.stat().st_size}:{wav.stat().st_mtime_ns}:{[(n.midi, round(n.start, 4)) for n in notes]}".encode()
    ).hexdigest()
    cache = wav.with_suffix(".judge.npz")
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return z["rows"]
    y, sr = read_wav(wav)
    rows = jd.analyse(y, sr, notes)
    np.savez(cache, rows=rows, key=key)
    return rows


def _cache(s: sp.Spec, w: Path, ext: str) -> Path:
    """Next to a take; for anything else (the final vocal) in cover/."""
    return w.with_suffix(ext) if w.parent == s.work / "takes" else s.work / f"{w.stem}{ext}"


def hear(
    s: sp.Spec, wavs: dict[str, Path], segs: list, texts: list[str], sang: dict[str, set | None] | None = None
) -> dict:
    """Letters misheard per phrase and take, kept next to each take (.heard.json) for as long as it and the
    phrase times stay. listen.here: written down in this process, else by the host's hooks.hear_remote."""
    sang = sang or {}
    out, todo = {}, {}
    for k, w in wavs.items():
        only = sang.get(k)
        key = hashlib.sha1(
            json.dumps(
                [
                    w.stat().st_size,
                    w.stat().st_mtime_ns,
                    segs,
                    texts,
                    s.listen["model"],
                    sorted(only) if only is not None else None,
                ]
            ).encode()
        ).hexdigest()
        cache = _cache(s, w, ".heard.json")
        if cache.exists() and (c := json.loads(cache.read_text(encoding="utf-8"))).get("key") == key:
            out[k] = c["scored"]
        else:
            todo[k] = (w, cache, key)
    if not todo:
        return out
    if s.listen.get("here"):
        heard = ls.transcribe_here({k: v[0] for k, v in todo.items()}, segs, s.listen["model"], sang)
        scored = ls.score(heard, texts)
    else:
        if hooks.hear_remote is None:
            raise RuntimeError("listen.here is off and no host hears the takes (hinase_toki.song.hooks.hear_remote)")
        scored = hooks.hear_remote(s, {k: v[0] for k, v in todo.items()}, segs, texts, sang)
    for k, (w, cache, key) in todo.items():
        if k in scored:
            out[k] = scored[k]
            cache.write_text(json.dumps({"key": key, "scored": scored[k]}, ensure_ascii=False), encoding="utf-8")
    return out


def naturalness(s: sp.Spec, wavs: dict[str, Path], segs: list, sang: dict[str, set | None]) -> dict:
    """Each phrase's predicted MOS per take, kept next to the take (.mos.json)."""
    out, todo = {}, {}
    for k, w in wavs.items():
        only = sang.get(k)
        key = hashlib.sha1(
            json.dumps(
                [
                    w.stat().st_size,
                    w.stat().st_mtime_ns,
                    segs,
                    s.judge["model"],
                    sorted(only) if only is not None else None,
                ]
            ).encode()
        ).hexdigest()
        cache = _cache(s, w, ".mos.json")
        if cache.exists() and (c := json.loads(cache.read_text(encoding="utf-8"))).get("key") == key:
            out[k] = c["mos"]
        else:
            todo[k] = (w, cache, key)
    if todo:
        got = nt.phrases({k: v[0] for k, v in todo.items()}, segs, sang, s.judge["model"])
        for k, (w, cache, key) in todo.items():
            out[k] = got[k]
            cache.write_text(json.dumps({"key": key, "mos": got[k]}), encoding="utf-8")
    return out


def moved_notes(before: list[en.Note], after: list[en.Note]) -> list[int]:
    """Sung notes (judge.sung_notes order) whose cents or breathiness the habit changed."""
    sung = lambda ns: [x for x in ns if x.sung]  # noqa: E731
    return [
        i
        for i, (x, y) in enumerate(zip(sung(before), sung(after)))
        if x.expr.get("cents") != y.expr.get("cents") or x.expr.get("br") != y.expr.get("br")
    ]
