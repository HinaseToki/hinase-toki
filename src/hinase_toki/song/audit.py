"""What can be measured of a sung take without ears, against its score:

    toki check vocal.wav score.ust [--json]         (.txt, .ustx, .ust, .mid, .toki.yaml)

  squeaks       voiced frames more than 2.5 semitones from the note being sung, for 30 ms or longer
  leaks         sound in a rest (no note, no breath) within 30 dB of the singing, for 40 ms or longer
  sung breaths  breaths that came out as notes (voiced for more than 40 % of their length)
  notes         per note (hinase_toki.song.judge): off pitch, unvoiced, too quiet, rough

A squeak on a single very high note is often the pitch tracker, not the voice (it reads a strong lower partial as
the pitch): those are listed as `doubtful` and never retaken.  Nothing here hears whether the take is beautiful.

`mend` sings the phrases with trouble again with other seeds and keeps the best of each.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._audio import SR
from ..score import Score
from . import judge as jd


def _runs(mask: np.ndarray, t: np.ndarray, least: float) -> list[tuple[float, float]]:
    out, start = [], None
    for i, on in enumerate(np.r_[mask, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if t[i - 1] - t[start] >= least:
                out.append((float(t[start]), float(t[i - 1])))
            start = None
    return out


def spans(score: Score) -> list[tuple[float, float, str, int | None]]:
    """(start s, end s, lyric, midi) of every note and breath of the score (rests left out)."""
    out, beat = [], 0.0
    for n in score:
        if n.lyric:
            out.append((score.time_at(beat), score.time_at(beat + n.beats), n.lyric, n.midi))
        beat += n.beats
    return out


def audit(audio: np.ndarray, score: Score, sr: int = SR) -> dict[str, Any]:
    """The take measured against its score (see the module's notes)."""
    y = np.asarray(audio, np.float32)
    t, m, _, db = jd.track(y, sr)
    notes = spans(score)
    voiced = np.isfinite(m)
    ref = float(np.percentile(db[voiced], 70)) if voiced.any() else -60.0
    want = np.full(len(t), np.nan)
    kind = np.zeros(len(t), int)  # 0 rest, 1 sung, 2 breath
    edge = np.zeros(len(t), bool)  # a consonant belongs to the note after it, a release to the note before
    for a, e, ly, midi in notes:
        w = (t >= a) & (t < e)
        kind[w] = 2 if ly == "AP" else 1
        if ly != "AP" and midi is not None:
            want[w] = midi
        edge |= (t >= a - 0.12) & (t < e + 0.15)

    def describe(span: tuple[float, float]) -> dict[str, Any]:
        a, e = span
        w = (t >= a) & (t <= e)
        n = next((n for n in notes if n[0] <= a < n[1]), None)
        return {
            "at": round(a, 2),
            "len": round(e - a + 0.01, 2),
            "pitch": None if not np.isfinite(m[w]).any() else round(float(np.nanmedian(m[w])), 1),
            "note": None if n is None else f"{n[2]} {n[3]}",
            "level": round(float(db[w].max() - ref), 1),
        }

    off = np.abs(m - want)
    found = [describe(s) for s in _runs((kind == 1) & voiced & (off > 2.5), t, 0.03)]
    squeaks: list[dict[str, Any]] = []
    doubtful: list[dict[str, Any]] = []
    for s in found:  # a short "octave" on a note at A5 or above is the tracker reading a lower partial
        high = s["note"] is not None and int(s["note"].split()[-1]) >= 81
        (doubtful if high and s["len"] <= 0.12 and s["pitch"] is not None and s["pitch"] < 70 else squeaks).append(s)
    sung_breaths = []
    for a, e, ly, _midi in notes:
        if ly != "AP":
            continue
        w = (t >= a) & (t < e)
        share = float(voiced[w].mean()) if w.any() else 0.0
        if share > 0.4:
            sung_breaths.append(
                {"at": round(a, 2), "voiced": round(share, 2), "level": round(float(np.percentile(db[w], 75) - ref), 1)}
            )
    sung = [jd.Sung(ly, midi, a, e - a) for a, e, ly, midi in notes if ly != "AP" and midi is not None]
    rows = jd.analyse(y, sr, sung, (t, m, _, db))

    def why(r: np.ndarray) -> str:
        return " ".join(
            w
            for w, on in (
                ("unvoiced", r[2] < 0.4),
                (f"off {r[1]:+.1f}", r[0] > 0.5),
                ("quiet", r[3] < -12),
                ("rough", r[4] < 3),
            )
            if on
        )

    bad = [
        {"at": round(n.start, 2), "note": f"{n.lyric} {n.midi}", "why": why(r)}
        for n, r, f in zip(sung, rows, jd.note_faults(rows))
        if f >= 0.5
    ]
    return {
        "notes": jd.summary(rows) if len(rows) else {"notes": 0},
        "squeaks": squeaks,
        "doubtful": doubtful,
        "leaks": [describe(s) for s in _runs((kind == 0) & ~edge & (db > ref - 30), t, 0.04)],
        "sung_breaths": sung_breaths,
        "bad_notes": bad,
    }


def troubles(
    rep: dict[str, Any], a: float, e: float, kinds: Sequence[str] = ("squeaks", "sung_breaths")
) -> list[float]:
    """Where, between a and e seconds, the audit found what a retake can cure."""
    return [x["at"] for k in kinds for x in rep[k] if a <= x["at"] < e]


def mend(
    voice: Any,
    song: Any,
    score: Score,
    seeds: Sequence[int] = (1001, 2001, 3001, 4001),
    kinds: Sequence[str] = ("squeaks", "sung_breaths"),
    log: Any = None,
) -> Any:
    """The song with each phrase the audit faults sung again with other seeds, the best take of each kept.

    kinds: what counts (add "bad_notes" for rough, unvoiced and off notes; another seed seldom cures those).
    Returns the mended Song (the same object when nothing was wrong)."""
    from .._voice import PAD

    rep = audit(song.audio, score, song.sample_rate)
    for i, p in enumerate(song.plan.phrases):
        a, e = p.start - PAD, p.start + p.seconds
        bad = troubles(rep, a, e, kinds)
        if not bad:
            continue
        best, least = song, len(bad)
        for seed in seeds:
            again = voice.retake(song, phrase=i, seed=seed)
            n = len(troubles(audit(again.audio, score, again.sample_rate), a, e, kinds))
            if log:
                log(f"phrase {i + 1} ({a:.1f}-{e:.1f} s): {len(bad)} at {bad}; seed {seed} leaves {n}")
            if n < least:
                best, least = again, n
            if n == 0:
                break
        song = best
    return song


def quiet_rests(audio: np.ndarray, score: Score, sr: int = SR, lead: float = 0.15, tail: float = 0.25) -> np.ndarray:
    """Nothing sounds where the score has neither a note nor a breath (lead s before a note for its consonant,
    tail s after it for its release)."""
    keep = np.zeros(len(audio))
    for a, e, _, _ in spans(score):
        keep[max(0, int((a - lead) * sr)) : int((e + tail) * sr)] = 1.0
    w = max(1, int(0.03 * sr))
    return (np.asarray(audio, np.float32) * np.convolve(keep, np.ones(w) / w, "same")).astype(np.float32)


def patch(
    voice: Any, audio: np.ndarray, score: Score, start: float, end: float, seed: int = 1001, sr: int = SR, **sing: Any
) -> np.ndarray:
    """The take with the notes that start between `start` and `end` seconds sung again (another seed, or a score
    changed there) and set in place; everything else stays sample for sample.  Cut at rests: a note sounding
    across either edge is cut with it."""
    notes, beat = [], 0.0
    for n in score:
        at = score.time_at(beat)
        notes.append(n if start <= at < end or not n.lyric else type(n).rest(n.beats))
        beat += n.beats
    part = Score(notes, score.tempo)
    for lane, curve in score.curves.items():
        part.curves[lane] = curve
    new = np.asarray(voice.sing(part, seed=seed, **sing).audio, np.float32)
    old = np.asarray(audio, np.float32)
    size = max(len(old), min(len(new), int(end * sr) + sr))
    old, new = np.pad(old, (0, size - len(old))), np.pad(new, (0, max(0, size - len(new))))[:size]
    gate = np.zeros(size)
    gate[max(0, int(start * sr)) : int(end * sr)] = 1.0
    w = max(1, int(0.04 * sr))
    gate = np.convolve(gate, np.ones(w) / w, "same")
    return (old * (1 - gate) + new * gate).astype(np.float32)


def main() -> None:
    from .._audio import read_wav

    ap = argparse.ArgumentParser(
        prog="toki check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("vocal", type=Path, help="the sung take (.wav)")
    ap.add_argument("score", type=Path, help="its score")
    ap.add_argument("--lyrics", type=Path, help="a .mid's words")
    ap.add_argument("--track", type=int, help="a .mid's melody track")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    words = a.lyrics.read_text(encoding="utf-8") if a.lyrics else None
    is_midi = a.score.suffix.lower() in (".mid", ".midi")
    score = Score.load(a.score, lyrics=words, track=a.track) if is_midi else Score.load(a.score)
    audio, sr = read_wav(a.vocal)
    rep = audit(audio, score, sr)
    if a.json:
        print(json.dumps(rep, ensure_ascii=False))
        return
    n = rep["notes"]
    print(
        f"{n.get('notes', 0)} notes: {n.get('over_semitone', 0)} over a semitone off, {n.get('unvoiced', 0)} unvoiced, {n.get('quiet', 0)} quiet, {n.get('rough', 0)} rough"
    )
    for key, title in (
        ("squeaks", "squeaks"),
        ("sung_breaths", "breaths sung as notes"),
        ("leaks", "sound in rests"),
        ("bad_notes", "notes with faults"),
        ("doubtful", "doubtful (the tracker, most likely)"),
    ):
        print(f"{title}: {len(rep[key])}")
        for x in rep[key][:40]:
            print("   ", {k: v for k, v in x.items() if v is not None})


if __name__ == "__main__":
    main()
