"""The reference vocal of a cover (the original singer, separated from `reference:` or given as `reference_vocal:`):
where its syllables start, how far it sits from the score, which phrases it sings elsewhere, and where the score
disagrees with it. Notes move only by whole half beats (phrases, within +-2 beats) or at most 60 ms (starts); the
song keeps its length.
"""

from __future__ import annotations

from typing import Any

from pathlib import Path

import numpy as np

from . import _en as en
from . import judge as jd

PHRASE_REST = 2.0  # beats of rest that separate phrases here


def vocal(s) -> Path | None:
    if s.reference_vocal:
        return Path(s.reference_vocal)
    if not s.reference:
        return None
    from . import band as bd

    no_vocals = bd.separate(Path(s.reference), s.work)
    return Path(no_vocals).with_name("vocals.wav")


def onsets(y: np.ndarray, sr: int, rise: float = 6.0, gap: float = 0.06) -> np.ndarray:
    """Seconds where the level rises more than `rise` dB within 25 ms (at least `gap` apart)."""
    t, _, _, db = jd.track(y, sr)
    k = max(1, int(round(0.025 / (t[1] - t[0])))) if len(t) > 1 else 1
    up = np.r_[np.zeros(k), db[k:] - db[:-k]] > rise
    loud = db > np.max(db) - 45 if len(db) else db
    out: list[float] = []
    for i in np.flatnonzero(up & loud):
        start = t[i]
        if not out or start - out[-1] >= gap:
            out.append(float(start))
    return np.array(out)


def offset(ref: np.ndarray, score: np.ndarray, span: float = 2.0, step: float = 0.005, sigma: float = 0.02) -> float:
    """Seconds to add to score times to land on the reference (cross-correlation of the two onset trains)."""
    if not len(ref) or not len(score):
        return 0.0
    grid = np.arange(min(ref.min(), score.min()) - span - 0.1, max(ref.max(), score.max()) + span + 0.1, step)

    def train(x):
        return np.exp(-0.5 * ((grid[:, None] - x[None]) / sigma) ** 2).sum(1)

    a, b = train(ref), train(score)
    lags = np.arange(-int(span / step), int(span / step) + 1)
    fit = [np.dot(a, np.roll(b, k)) for k in lags]
    return float(lags[int(np.argmax(fit))] * step)


def _starts(notes: list[en.Note]) -> list[float]:
    out, pos = [], 0.0
    for n in notes:
        out.append(pos)
        pos += n.beats
    return out


def _pitch(ref_t, ref_m, a: float, b: float) -> float:
    w = (ref_t >= a + 0.2 * (b - a)) & (ref_t < a + 0.8 * (b - a))
    g = ref_m[w]
    g = g[np.isfinite(g)]
    return float(np.median(g)) if len(g) >= 2 else float("nan")


def _phrases(notes: list[en.Note]) -> list[tuple[int, int]]:
    """(first, last) index of each phrase's sung notes; phrases are split at rests of PHRASE_REST beats."""
    out: list[Any] = []
    cur: list[Any] = []
    for i, n in enumerate(notes):
        if n.midi is None and n.beats >= PHRASE_REST:
            if cur:
                out.append((cur[0], cur[-1]))
            cur = []
        elif n.midi is not None:
            cur.append(i)
    if cur:
        out.append((cur[0], cur[-1]))
    return out


def shift_phrases(
    notes: list[en.Note], beat: float, ref_t: np.ndarray, ref_m: np.ndarray, off: float, max_beats: float = 2.0
) -> tuple[list[en.Note], list[float]]:
    """Each phrase moved by the half-beat shift whose (duration-weighted) share of notes the reference sings within
    .6 semitones is best, if that beats no shift by .1; the rests around it give and take the beats."""
    out = [n.copy() for n in notes]
    starts, shifts = _starts(out), []
    for a, b in _phrases(out):

        def share(k):
            hit = tot = 0.0
            for i in range(a, b + 1):
                n = out[i]
                if n.midi is None:
                    continue
                s0 = off + (starts[i] + k) * beat
                m = _pitch(ref_t, ref_m, s0, s0 + n.beats * beat)
                tot += n.beats
                hit += n.beats * (np.isfinite(m) and abs(m - n.midi) < 0.6)
            return hit / tot if tot else 0.0

        before = next((j for j in range(a - 1, -1, -1) if out[j].midi is None), None)
        after = next((j for j in range(b + 1, len(out)) if out[j].midi is None), None)
        room_l = out[before].beats if before is not None else 0.0
        room_r = out[after].beats if after is not None else 0.0
        # a move takes beats from the rest on one side and gives them to the other: both must exist
        movable = before is not None and after is not None
        ks = [
            k / 2
            for k in range(-int(2 * max_beats), int(2 * max_beats) + 1)
            if k == 0 or (movable and -room_l <= k / 2 <= room_r)
        ]
        best = max(ks, key=lambda k: (share(k), -abs(k)))
        k = best if share(best) > share(0) + 0.1 else 0
        if k:
            out[before].beats += k  # type: ignore[index]  # moved code: the value is set on this path
            out[after].beats -= k  # type: ignore[index]  # moved code: the value is set on this path
            starts = _starts(out)
        shifts.append(k)
    return out, shifts


def snap(
    notes: list[en.Note], beat: float, ref_onsets: np.ndarray, off: float, limit: float = 0.06
) -> tuple[list[en.Note], int]:
    """Each sung note's start onto the nearest reference onset within `limit` s; the note before absorbs it."""
    out = [n.copy() for n in notes]
    moved, pos = 0, 0.0
    for i, n in enumerate(out):
        start = pos
        pos += n.beats
        if i == 0 or n.midi is None or not len(ref_onsets):
            continue
        r = ref_onsets[np.argmin(np.abs(ref_onsets - (off + start * beat)))]
        d = (r - off) / beat - start
        if 1e-3 / beat < abs(d) <= limit / beat and out[i - 1].beats + d > 1e-3 and n.beats - d > 1e-3:
            out[i - 1].beats += d
            n.beats -= d
            moved += 1
    return out, moved


def targets(notes: list[en.Note], beat: float, ref_onsets: np.ndarray, off: float, limit: float = 0.06) -> list[float]:
    """Per sung note, where its vowel should start (score seconds): the reference onset within `limit`, else the score."""
    out, pos = [], 0.0
    for n in notes:
        if n.sung:
            s = pos * beat
            if len(ref_onsets):
                r = ref_onsets[np.argmin(np.abs(ref_onsets - (off + s)))] - off
                s = r if abs(r - s) <= limit else s
            out.append(float(s))
        pos += n.beats
    return out


def issues(notes: list[en.Note], beat: float, ref_t: np.ndarray, ref_m: np.ndarray, off: float) -> list[dict]:
    """Where the score and the reference disagree: a note the reference sings a semitone or more away (any octave),
    and .3 s or more of reference voice inside a rest."""
    out, pos = [], 0.0
    dt = ref_t[1] - ref_t[0] if len(ref_t) > 1 else 0.005
    for n in notes:
        a, b = off + pos * beat, off + (pos + n.beats) * beat
        if n.midi is not None:
            m = _pitch(ref_t, ref_m, a, b)
            d = (m - n.midi + 6) % 12 - 6 if np.isfinite(m) else 0
            if abs(d) >= 1:
                out.append(
                    {"at": round(pos * beat, 3), "kind": "pitch", "lyric": n.lyric, "semitones": round(float(d), 2)}
                )
        elif n.lyric == "":
            w = np.flatnonzero((ref_t >= a) & (ref_t < b))
            voiced = np.isfinite(ref_m[w])
            run, best, start, at = 0, 0, None, None
            for j, v in zip(w, voiced):
                if v:
                    start = ref_t[j] if run == 0 else start
                    run += 1
                    if run > best:
                        best, at = run, start
                else:
                    run = 0
            if best * dt >= 0.3:
                out.append({"at": round(float(at) - off, 3), "kind": "missing", "seconds": round(best * dt, 2)})  # type: ignore[arg-type]  # moved code: the value is set on this path
        pos += n.beats
    return out
