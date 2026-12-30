"""How Toki sings a song: per-note expression written into the score before it is sung (2026-12-01).

push: a supported, forward voice. Every held note (PUSH_HOLD s or more) less breathy (more so the higher it is),
high held notes kept voiced, high notes louder than low ones (a singer's level rises with the pitch; the export's
falls), long notes (VIB_HOLD s or more) a fuller vibrato. Notes that already carry a setting keep it.

follow: a reference vocal (a human cover, separated): where it sits against the score (searched), then for every
note it sings clearly on pitch its scoop (sung from below; not the way up from a lower note it sings on from) and
its level against the song; and how far behind the beat it sings. Its level replaces push's base level, with the push
and pitch terms on top: without push only the scoops and the beat are taken from it.

Levels are smoothed over neighbouring notes of a phrase, so no note jumps out of its line.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import _en as en

PUSH_HOLD = 0.25  # s: notes this long or longer are pushed
VIB_HOLD = 0.6  # s: and these get VIB of vibrato
VIB = 0.2  # semitones
HIGH = 69  # MIDI: from here on louder (HIGH_DB), below quieter (LOW_DB); high held notes kept voiced
HIGH_DB, LOW_DB = 3.0, -1.0
DYN_LIMIT = 5.0
SCOOP_FROM, SCOOP_GAIN, SCOOP_MAX = 0.3, 1.5, 1.2  # semitones: a reference scoop over SCOOP_FROM, scaled, capped
REF_DB_GAIN, REF_DB_LIMIT = 0.6, 3.0
MODEL_LATE = 0.010  # s: how late the export's voice comes in after the beat (its consonant before)


def _breath(m: int) -> float:
    return -3.0 - 2.0 * (m >= 66) - 1.0 * (m >= 71)


PARTS = ("br", "dyn", "high", "vib")


def push(notes: list[en.Note], beat: float, base: dict[int, float] | None = None, parts=PARTS) -> int:
    """Writes br / dyn / high / vib into the notes (in place); base: a level per note index from follow();
    parts: which of the four it writes (to test each on its own). Returns how many notes it changed."""
    parts = set(parts)
    changed = 0
    for i, n in enumerate(notes):
        if n.midi is None:
            continue
        d = n.beats * beat
        e, before = n.expr, dict(n.expr)
        dyn = (base or {}).get(i, 0.0)
        if d >= PUSH_HOLD:
            if "br" in parts:
                e.setdefault("br", _breath(n.midi))
            dyn += 1.0
            if n.midi >= HIGH and "high" in parts:
                e.setdefault("high", 1)
        dyn += HIGH_DB if n.midi >= HIGH else LOW_DB
        if "dyn" not in e and "dyn" in parts:
            e["dyn"] = round(float(np.clip(dyn, -DYN_LIMIT, DYN_LIMIT)), 1)
        if d >= VIB_HOLD and "vib" in parts:
            e.setdefault("vib", VIB)
        changed += e != before
    return changed


def smooth_levels(notes: list[en.Note], split: float = 1.0) -> None:
    """Each note's dyn halfway to the mean of itself and its neighbours in the phrase (rests of `split` beats end
    a phrase)."""
    phrase: list[en.Note] = []

    def flush():
        vals = [n.expr.get("dyn", 0.0) for n in phrase]
        for j, n in enumerate(phrase):
            near = vals[max(0, j - 1) : j + 2]
            n.expr["dyn"] = round(0.5 * vals[j] + 0.5 * sum(near) / len(near), 1)

    for n in notes:
        if n.midi is None:
            if n.beats >= split and phrase:
                flush()
                phrase = []
        else:
            phrase.append(n)
    if phrase:
        flush()


def _starts(notes: list[en.Note], beat: float) -> list[float]:
    t, out = 0.0, []
    for n in notes:
        out.append(t)
        t += n.beats * beat
    return out


def align(
    notes: list[en.Note],
    beat: float,
    t: np.ndarray,
    m: np.ndarray,
    lo: float = -3.0,
    hi: float = 12.0,
    step: float = 0.05,
) -> tuple[float, float]:
    """(seconds to add to score times to land on the reference, share of its pitched frames within half a
    semitone of the score there)."""
    starts = _starts(notes, beat)
    v = np.isfinite(m)
    best, most = (0.0, -1.0), 0
    for shift in np.arange(lo, hi + 1e-9, step):
        sc = np.full(len(t), np.nan)
        for n, s in zip(notes, starts):
            if n.midi is not None:
                a, b = np.searchsorted(t, s + shift), np.searchsorted(t, s + shift + n.beats * beat)
                sc[a:b] = n.midi
        ok = v & np.isfinite(sc)
        if ok.sum() < 200:
            continue
        hit = np.abs(m[ok] - sc[ok]) < 0.5
        if int(hit.sum()) > most:  # the most of it on the score: a share alone is as high where little of it overlaps
            best, most = (float(shift), float(hit.mean())), int(hit.sum())
    return best


def _way_up(m: np.ndarray, a: float, b: float) -> bool:
    """Whether the pitch track m goes from the lower note `a` straight up to `b` without a break. A scoop breaks off
    (its consonant), or goes most of the way at once and then stays under the note: its second half takes over
    twice as long as its first."""
    share = (m - a) / (b - a)
    if not np.isfinite(share).all() or not (share > 0.9).any():
        return False
    start, half, there = (int(np.argmax(share > x)) for x in (0.1, 0.5, 0.9))
    return there - half <= 2 * (half - start) + 1


def follow(
    notes: list[en.Note], beat: float, t: np.ndarray, m: np.ndarray, db: np.ndarray, shift: float
) -> tuple[dict[int, float], int]:
    """Scoops written into the notes (in place) and a level per note index, from the reference's pitch track
    (t, m MIDI with nan unpitched, db) placed `shift` s from the score. Returns (levels, scoops written)."""
    dt = t[1] - t[0]
    ref = np.nanpercentile(db[np.isfinite(m)], 70)
    levels, scoops = {}, 0
    for i, (n, s) in enumerate(zip(notes, _starts(notes, beat))):
        if n.midi is None:
            continue
        w = (t >= s + shift) & (t < s + shift + n.beats * beat)
        x = m[w]
        if len(x) < 5 or np.isfinite(x).mean() < 0.5:
            continue
        steady = np.nanmedian(x[int(len(x) * 0.3) : int(len(x) * 0.8)])
        if not np.isfinite(steady) or abs(steady - n.midi) > 0.8:  # another note or an octave slip
            continue
        first = x[: max(2, int(0.05 / dt))]
        first = first[np.isfinite(first)]
        low = steady  # what the note's start is measured from
        prev = notes[i - 1] if i else None
        if prev is not None and prev.midi is not None and prev.midi < n.midi:
            if _way_up(m[(t >= s + shift - 0.1) & (t < s + shift + 0.2)], prev.midi, n.midi):
                low = min(steady, float(prev.midi))
        scoop = float(low - np.median(first)) if len(first) else 0.0
        if scoop > SCOOP_FROM and "scoop" not in n.expr:
            n.expr["scoop"] = round(min(SCOOP_MAX, scoop * SCOOP_GAIN), 2)
            scoops += 1
        levels[i] = float(np.percentile(db[w], 75) - ref)
    if levels:
        mid = float(np.median(list(levels.values())))
        levels = {i: float(np.clip((v - mid) * REF_DB_GAIN, -REF_DB_LIMIT, REF_DB_LIMIT)) for i, v in levels.items()}
    return levels, scoops


def lateness(notes: list[en.Note], beat: float, t: np.ndarray, m: np.ndarray, shift: float) -> float:
    """Median seconds the reference's voice comes in after the beat on notes that start after a voiceless stretch
    (a voiceless consonant): its feel for the beat."""
    on = np.isfinite(m)
    k = max(1, int(round(0.04 / (t[1] - t[0]))))
    out = []
    for n, s in zip(notes, _starts(notes, beat)):
        if n.midi is None or n.beats * beat < 0.15:
            continue
        w = np.flatnonzero((t >= s + shift - 0.15) & (t < s + shift + 0.2))
        for j in w:
            if on[j : j + k].all() and j >= 3 and not on[j - 3 : j].any():
                out.append(t[j] - (s + shift))
                break
    return float(np.median(out)) if out else 0.0


def apply(
    notes: list[en.Note],
    beat: float,
    reference: Path | None = None,
    push_on: bool = True,
    late: bool = True,
    fit_min: float = 0.0,
) -> dict:
    """push (and follow, with a reference vocal) on the notes in place; with a reference the score's lead rest
    grows by how much later than the export it sings. fit_min: a reference that lines up with the score less well
    than this (share of its pitched frames on the score) is not followed at all: its scoops and levels would land on
    the wrong notes (2026-12-02: at fit .52 the words dragged). Returns what was done."""
    info: dict = {"push": push_on, "reference": str(reference) if reference else None}
    base = None
    if reference:
        from .._audio import SR, load
        from . import judge as jd

        y = load(Path(reference))  # at SR, whatever rate it was recorded at
        t, m, _, db = jd.track(y, SR)
        shift, fit = align(notes, beat, t, m)
        if fit < fit_min:
            info.update(shift=round(shift, 3), fit=round(fit, 3), followed=False)
            if push_on:
                info["pushed"] = push(notes, beat, None)
                smooth_levels(notes)
            return info
        base, scoops = follow(notes, beat, t, m, db, shift)
        lag = float(np.clip(lateness(notes, beat, t, m, shift) - MODEL_LATE, 0.0, 0.04)) if late else 0.0
        if lag and notes and notes[0].midi is None:
            notes[0].beats += lag / beat
        # its levels are part of the push: without it, or on a note that has a level, none is written
        used = sum("dyn" not in notes[i].expr for i in base) if push_on else 0
        info.update(shift=round(shift, 3), fit=round(fit, 3), scoops=scoops, levels=used, late_ms=round(lag * 1000))
    if push_on:
        info["pushed"] = push(notes, beat, base)
        smooth_levels(notes)
    return info
