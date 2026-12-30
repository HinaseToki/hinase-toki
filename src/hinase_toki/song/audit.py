"""What can be measured of a sung take without ears, against its score:

    toki check vocal.wav score.ust [--json]         (.txt, .ustx, .ust, .mid, .toki.yaml)

  squeaks       voiced frames more than 2.5 semitones from the note being sung, for 30 ms or longer; where the note
                itself asks its pitch to move (a drop, a fall, a scoop ...), from all it is asked to pass through;
                at the seam of two notes sung on without a rest, where the plan is at hand and the voice does what
                it says, from both notes
  leaks         sound in a rest (no note, no breath) within 30 dB of the singing, for 40 ms or longer
  sung breaths  breaths that came out as notes (voiced for more than 40 % of their length)
  notes         per note (hinase_toki.song.judge): off pitch, unvoiced, too quiet, rough
  diction       the words (hinase_toki.song.diction): per kind of consonant its length, its burst or noise and the
                dip in its closure against the vowel after it, a vowel sung again on the next note, one clarity
                score 0..1; and `cuts`: onsets and releases chopped out of or into silence (a gate shut on a note)
  dynamics      how even the take is: the spread of the notes' levels, the sung-out parts over the soft ones, and,
                for a score that says how loud each note is meant (`dyn`: a performed score), how closely the take
                follows it and how much brighter a louder note is

`toki check vocal.wav score --ear` also has a speech recogniser write the words down (hinase_toki.song.ear: the
letters it gets wrong, the worst lines; the [listen] extra).
`toki check vocal.wav score --chain` also puts the take through the mix's voice chain (mix.polish, mix.voice_chain)
and says what is left of the words and the dynamics after it.

A squeak on a single very high note is often the pitch tracker, not the voice (it reads a strong lower partial as
the pitch): those are listed as `doubtful` and never retaken.  Nothing here hears whether the take is beautiful.

A note whispered on purpose is not a fault: a short き/く/し/す/... before a voiceless onset (the devoice rule of
hinase_toki.rules, under its `devoice_top`) or a note with its own `voi`.  With the song's plan at hand
(`audit(song.audio, score, plan=song.plan)`) the notes are the ones that were sung whispered; without it the rule
is applied to the score (`devoice=False`, `toki check --no-devoice`: the take was sung with the rule off).  The
report counts them (`whispered`).  Each faulted note says what cures it: `retake` (rough, unvoiced, too quiet, a
squeak: another seed) or `score` (voiced but off pitch: when other seeds sing it off too, a detune on the note).

A note sung soft on purpose (its `dyn`, the dynamics curve over it: a performed score) is not too quiet: its level
is read against what was asked of it.

A note made rough on purpose (`rough` 0.1 or more on the note, or under the score's roughness curve) is not
reported as rough.  Inside such a note the pitch tracker is not to be trusted: what it reads as a squeak inside a
growl, a fry or a scream (their sub-harmonics sound an octave under the note), or an octave or more under any
rough note (its noise hides the period), is listed as `doubtful`.  The report counts the notes (`roughened`).

`mend` sings the phrases with trouble again with other seeds and keeps the best of each.  `refine` is the whole
loop: sing, mend, then for the notes still off pitch a detune (`cents`) and for the rough ones less breathiness
(`br`) written on the note, those phrases sung again and each change kept only where the faults went down
(`toki sing --refine [ROUNDS]`).  `refine` sings the score as the performance engine performs it
(hinase_toki.perform) and knows who wrote what: where a note is off pitch and the engine gave it a scoop, a fall or
a vibrato, those are softened on that note first (and a detune only if it is still off); a value a person wrote,
in the score or in a feel file, is never changed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .. import rules as _rules
from .._audio import FT, SR
from .._curves import LEAD
from .._pitch import GESTURES, consonant_tails, gesture_pitch, shape_pitch
from .._voice import PAD
from ..score import Note, Score
from . import diction as dc
from . import judge as jd

DEVOICE_TOP = _rules.DEVOICE_TOP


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


def _reader() -> Callable[[str], list[str]]:
    """Kana -> phonemes with the package's Japanese dictionary; a lyric it cannot read has no onset."""
    from .._text import kana_phonemes, read_dictionary

    dic = read_dictionary(Path(__file__).resolve().parents[1] / "data" / "dictionary-ja.txt")

    def read(text: str) -> list[str]:
        try:
            return kana_phonemes(dic, text) or [""]
        except ValueError:
            return [""]

    return read


def whispered(
    score: Score, plan: Any = None, *, devoice: bool = True, devoice_top: int | None = DEVOICE_TOP
) -> list[bool]:
    """For each sung note of the score (not rests, not breaths), whether it is whispered on purpose: as the plan
    sang it when the song's plan is given, else by the devoice rule applied to the score (devoice=False: only the
    notes with their own `voi`)."""
    count = sum(n.midi is not None and n.lyric not in ("", "AP") for n in score)
    phrases = getattr(plan, "phrases", None) or []
    if phrases and all(getattr(p, "_plan", None) is not None for p in phrases):
        got = [n.expr.get("voi", 0) <= jd.WHISPER for p in phrases for n in p._plan.notes if n.sung]
        if len(got) == count:
            return got
    tempo, notes = score._for_engine()
    if devoice:
        _rules.devoice(notes, 60 / tempo, _reader(), top=devoice_top)
    return [n.expr.get("voi", 0) <= jd.WHISPER for n in notes if n.sung]


ROUGH_ON_PURPOSE = 0.1  # a note this rough or more is meant to be
EASED = ("scoop", "ovs", "fall", "drop", "vib")  # what the engine gave a note that `refine` takes back first
SUB_KINDS = ("fry", "growl", "scream")  # their sub-harmonics read as the octave under the note


def _under(off: float) -> bool:
    """A pitch offset (semitones) that is the note read an octave or more under itself."""
    return bool(np.isfinite(off)) and off <= -11.3


def roughened(score: Score) -> list[tuple[float, str]]:
    """For each sung note of the score, how rough it is meant to be (0..1: its `rough`, or the roughness curve at
    its middle) and the kind."""
    from .. import _rough

    lane = score.curves["roughness"]._lane() if "roughness" in score.curves else None
    out, beat = [], 0.0
    for n in score:
        a, e = score.time_at(beat), score.time_at(beat + n.beats)
        beat += n.beats
        if n.midi is None or n.lyric in ("", "AP"):
            continue
        amount = float(n.expr.get("rough", 0.0))
        if lane is not None:
            vals, on = lane.values(np.array([(a + e) / 2]))
            if on[0]:
                amount = float(vals[0]) if lane.mode == "replace" else amount + float(vals[0])
        kind = _rough.name(n.expr["rough_type"]) if "rough_type" in n.expr else _rough.DEFAULT
        out.append((float(np.clip(amount, 0.0, 1.0)), kind))
    return out


MOVES = GESTURES | {"scoop", "fall", "port"}  # what a note asks its own pitch to do (`cents` puts the voice right)


def asked_moves(score: Score, plan: Any = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each sung note of the score, how far under and over itself its own gestures take its pitch (semitones,
    (0 or under, 0 or over) every FT s from its start), as the engine makes them of a level pitch: the range asked
    around each moment, as wide in time as the pitch is read over. Nothing the model does by itself is in it.
    plan: the song's plan, which knows where a note ends for the next one's consonant (a drop lies before it)."""
    bpm, rows = score._for_engine()
    beat = 60 / bpm
    rows = [n.copy(expr={k: v for k, v in n.expr.items() if k != "cents"}) for n in rows]
    frames = [max(0, round(n.beats * beat / FT)) for n in rows]
    sung = [i for i, n in enumerate(score) if n.midi is not None and n.lyric not in ("", "AP")]
    if not any(rows[i].expr.keys() & MOVES for i in sung):
        return [(np.zeros(1), np.zeros(1))] * len(sung)
    tails = [0] * len(rows)
    inner = [getattr(p, "_plan", None) for p in getattr(plan, "phrases", None) or []]
    held = [
        (n, tail)
        for p in inner
        if p is not None
        for n, tail in zip(p.notes, consonant_tails(p.words, p.durs, p.ph_note))
        if n.sung
    ]
    if len(held) == len(sung):  # the plan is of this score
        for i, (_, tail) in zip(sung, held):
            tails[i] = tail
    level = np.concatenate([np.full(d, float(n.midi or 0), np.float32) for n, d in zip(rows, frames)])[None]
    moved = (gesture_pitch(shape_pitch(level, frames, rows), frames, rows, beat, tails) - level)[0]
    ends = np.cumsum(frames)
    reach = int(np.ceil(jd.WIN / 2 / SR / FT)) + 1  # frames either side that one reading of the pitch hears
    out = []
    for i in sung:
        part = moved[ends[i] - frames[i] : ends[i]] if frames[i] else np.zeros(1)
        seen = np.lib.stride_tricks.sliding_window_view(np.pad(part, reach, mode="edge"), 2 * reach + 1)
        out.append((np.minimum(seen.min(axis=1), 0.0), np.maximum(seen.max(axis=1), 0.0)))
    return out


SEAM = 0.06  # s either side of where one note is sung on into the next: the pitch lies between the two
FOLLOWED = 1.0  # semitones from the planned pitch a glide at such a seam is sung within


def planned(plan: Any, t: np.ndarray) -> np.ndarray:
    """The pitch (MIDI) the song's plan has at these times (s); nan outside its phrases, and without a plan."""
    out = np.full(len(t), np.nan)
    for p in getattr(plan, "phrases", None) or []:
        if getattr(p, "_plan", None) is None:
            continue
        row = np.asarray(p.pitch, float)
        at = np.floor((t - (p.start - PAD)) / FT).astype(int)
        inside = (at >= 0) & (at < len(row))
        out[inside] = row[at[inside]]
    return out


def _measure(
    audio: np.ndarray, score: Score, sr: int, whisper: Sequence[bool], plan: Any = None
) -> tuple[dict[str, Any], list[jd.Sung], np.ndarray, list[int]]:
    """(the report, the sung notes, their judge rows, each one's place in the score)."""
    y = np.asarray(audio, np.float32)
    t, m, _, db = jd.track(y, sr)
    notes = spans(score)
    voiced = np.isfinite(m)
    ref = float(np.percentile(db[voiced], 70)) if voiced.any() else -60.0
    index = [i for i, n in enumerate(score) if n.midi is not None and n.lyric not in ("", "AP")]
    sung = [jd.Sung(ly, midi, a, e - a) for a, e, ly, midi in notes if ly != "AP" and midi is not None]
    for n, w in zip(sung, whisper):
        n.whisper = bool(w)
    want = np.full(len(t), np.nan)
    kind = np.zeros(len(t), int)  # 0 rest, 1 sung, 2 breath
    edge = np.zeros(len(t), bool)  # a consonant belongs to the note after it, a release to the note before
    for a, e, ly, _midi in notes:
        w = (t >= a) & (t < e)
        kind[w] = 2 if ly == "AP" else 1
        edge |= (t >= a - LEAD) & (t < e + 0.15)
    least, most = np.zeros(len(t)), np.zeros(len(t))  # how far from the note its own gestures ask the pitch to go
    for n, (under, over) in zip(sung, asked_moves(score, plan)):  # a whispered note has no pitch to be off
        if not n.whisper:
            w = (t >= n.start) & (t < n.start + n.dur)
            want[w] = n.midi
            at = np.clip(((t[w] - n.start) / FT).astype(int), 0, len(under) - 1)
            least[w], most[w] = under[at], over[at]
    glides = np.abs(m - planned(plan, t)) <= FOLLOWED
    for one, two in zip(sung, sung[1:]):  # a leap is on its way a little before the next note is written to start
        seam = two.start
        if one.whisper or two.whisper or abs(one.start + one.dur - seam) > 1e-3:
            continue
        w = glides & (np.abs(t - seam) <= SEAM)
        least[w] = np.minimum(least[w], np.minimum(one.midi, two.midi) - want[w])
        most[w] = np.maximum(most[w], np.maximum(one.midi, two.midi) - want[w])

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

    off = np.maximum(np.maximum(m - want - most, want + least - m), 0.0)  # past all the note was asked to pass through
    found = [describe(s) for s in _runs((kind == 1) & voiced & (off > 2.5), t, 0.03)]
    squeaks: list[dict[str, Any]] = []
    doubtful: list[dict[str, Any]] = []
    rough = roughened(score)
    meant = [  # the notes made rough on purpose: (start, end, midi, whether its kind sounds under the note)
        (n.start, n.start + n.dur, n.midi, sort in SUB_KINDS)
        for n, (amt, sort) in zip(sung, rough)
        if amt >= ROUGH_ON_PURPOSE
    ]

    def misread(s: dict[str, Any]) -> bool:
        """A squeak inside a note made rough: a growl, fry or scream's own sub-harmonics, or (any kind) the tracker
        reading the note an octave or more under itself through the noise."""
        return any(
            under or (s["pitch"] is not None and _under(s["pitch"] - midi))
            for a, e, midi, under in meant
            if a - 0.05 <= s["at"] < e + 0.05
        )

    for s in found:  # a short "octave" on a note at A5 or above is the tracker reading a lower partial
        high = s["note"] is not None and int(s["note"].split()[-1]) >= 81
        if high and s["len"] <= 0.12 and s["pitch"] is not None and s["pitch"] < 70:
            doubtful.append(s)
        elif misread(s):
            doubtful.append(s)
        else:
            squeaks.append({**s, "cure": "retake"})
    sung_breaths = []
    for a, e, ly, _midi in notes:
        if ly != "AP":
            continue
        w = (t >= a) & (t < e)
        share = float(voiced[w].mean()) if w.any() else 0.0
        if share > 0.4:
            sung_breaths.append(
                {
                    "at": round(a, 2),
                    "voiced": round(share, 2),
                    "level": round(float(np.percentile(db[w], 75) - ref), 1),
                    "cure": "retake",
                }
            )
    rows = jd.analyse(y, sr, sung, (t, m, _, db))
    asked = dc.asked_levels(score)  # a note asked to be soft is not too quiet for being so
    if len(rows) and any(asked.values()):
        usual = float(np.percentile(list(asked.values()), 70))
        rows[:, 3] -= np.minimum(0.0, np.array([asked.get(i, usual) for i in index[: len(rows)]]) - usual)
    for k, (amt, sort) in enumerate(rough[: len(rows)]):
        if amt >= ROUGH_ON_PURPOSE and not sung[k].whisper:  # rough because it was asked to be (whispered: no pitch)
            rows[k, 4] = max(rows[k, 4], 10.0)
            if sort in ("fry", "scream"):  # pulses and noise where a tone was: nothing of it is measured as a note
                rows[k] = (0.0, 0.0, 1.0, 0.0, 10.0)
            elif rows[k, 2] >= 0.4 and sort in SUB_KINDS:  # its pitch is read under the note: no fault
                rows[k, 0], rows[k, 1] = 0.0, 0.0
            elif rows[k, 2] >= 0.4:  # through the noise the tracker reads some frames octaves under: folded back
                n = sung[k]
                w = (t >= n.start + 0.2 * n.dur) & (t < n.start + 0.9 * n.dur) & np.isfinite(m)
                if w.sum() > 3:
                    fold = float(np.median((m[w] - n.midi + 6.0) % 12.0 - 6.0))
                    rows[k, 0], rows[k, 1] = abs(fold), fold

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

    by_score = jd.pitch_fault(rows) & ~jd.rough_fault(rows) if len(rows) else np.zeros(0, bool)
    bad = [
        {
            "at": round(n.start, 2),
            "note": f"{n.lyric} {n.midi}",
            "index": i,
            "why": why(r),
            "cure": "score" if s else "retake",
        }
        for n, r, f, i, s in zip(sung, rows, jd.note_faults(rows), index, by_score)
        if f >= 0.5
    ]
    rep = {
        "notes": jd.summary(rows) if len(rows) else {"notes": 0},
        "whispered": sum(n.whisper for n in sung),
        "roughened": sum(amt >= ROUGH_ON_PURPOSE for amt, _ in rough),
        "squeaks": squeaks,
        "doubtful": doubtful,
        "leaks": [describe(s) for s in _runs((kind == 0) & ~edge & (db > ref - 30), t, 0.04)],
        "sung_breaths": sung_breaths,
        "bad_notes": bad,
    }
    return rep, sung, rows, index


def audit(
    audio: np.ndarray,
    score: Score,
    sr: int = SR,
    *,
    plan: Any = None,
    devoice: bool = True,
    devoice_top: int | None = DEVOICE_TOP,
) -> dict[str, Any]:
    """The take measured against its score (see the module's notes). plan: the song's plan (`song.plan`), which
    knows the notes that were whispered; without it the devoice rule is applied to the score (devoice=False: the
    take was sung with the rule off; devoice_top: the rule's top, a MIDI number or None)."""
    rep = _measure(audio, score, sr, whispered(score, plan, devoice=devoice, devoice_top=devoice_top), plan)[0]
    return _words(rep, audio, score, sr, plan)


GUARDED = ("leaks", "sung_breaths", "squeaks", "bad_notes")  # what `guards` counts from `audit`'s report


def _take(audio: Any) -> tuple[np.ndarray, int]:
    """A take as `guards` measures it: one channel of samples at full scale 1, and how many of its samples were
    no number (NaN, infinite: counted, then read as silence). Whole-number samples are a wav's own (int16: 32768
    is full scale) in an array of the wav's width: a wider one (int64, a list of Python ints) does not say its
    full scale and is a ValueError. Two channels, in either layout, are averaged."""
    a = np.asarray(audio)
    if a.ndim not in (1, 2) or not a.size or (a.ndim == 2 and min(a.shape) > 2):
        raise ValueError(f"guards: a take is samples in one or two channels, not an array of shape {a.shape}")
    if a.dtype.kind in "iu" and a.dtype.itemsize > 4:  # full scale is the width's, and no wav is this wide
        raise ValueError(
            f"guards: whole-number samples in {a.dtype} have no full scale (a wav's are int16 or int32: "
            "audio.astype(np.int16) if they are a 16-bit wav's, or give floats at full scale 1)"
        )
    y = a.astype(np.float64)
    if a.dtype.kind in "iu":
        full = float(2 ** (8 * a.dtype.itemsize - 1))
        y = (y - full if a.dtype.kind == "u" else y) / full
    if y.ndim == 2:
        y = y.mean(axis=int(np.argmin(y.shape)))
    bad = ~np.isfinite(y)
    return (np.where(bad, 0.0, y) if bad.any() else y), int(bad.sum())


def _plain(x: float | None, digits: int) -> float | None:
    """A number a bench can print (rounded), or None when there is none (not measured, not finite)."""
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def guards(
    audio: np.ndarray,
    score: Score,
    sr: int = SR,
    *,
    gain: float | None = None,
    report: dict[str, Any] | None = None,
    plan: Any = None,
) -> dict[str, Any]:
    """The faults no take may have and its level, as one row of numbers for a bench: sound in rests (`leaks`),
    `clicks`, breaths sung as notes (`sung_breaths`), `squeaks` and `bad_notes` (counts); `not_finite`, the samples
    that are no number (they are read as silence by the rest); `rest_noise_db`, the level of the rests against
    the sung notes (None: no rest long enough to measure); `peak_db` (dBFS), `ceiling_gain_db` (what the
    render's ceiling turned the take down by; None when `gain`, `Song.gain`, is not given or is no gain) and
    `lufs`. Every value is a whole number, a finite number or None. audio: one channel or two, float (full scale
    1) or a wav's whole numbers; a take with no samples, more channels or whole numbers wider than a wav's (int64) is a ValueError, one of a
    few samples is measured like any other. report: what `audit` said of this take (measured here when not given)."""
    from . import master as ms

    y, bad = _take(audio)
    rep = report if report is not None and all(k in report for k in GUARDED) else None
    if rep is None:
        rep = audit(np.asarray(y, np.float32), score, sr, plan=plan)
    sung, rest = np.zeros(len(y), bool), np.ones(len(y), bool)
    for a, e, lyric, midi in spans(score):
        rest[max(0, int((a - LEAD) * sr)) : int((e + 0.15) * sr)] = False  # its consonant before, its release after
        if midi is not None and lyric != "AP":
            sung[max(0, int(a * sr)) : int(e * sr)] = True
    noise = None
    if rest.sum() >= 0.1 * sr and sung.any() and float(np.mean(y[sung] ** 2)) > 0:
        noise = 10 * np.log10(max(float(np.mean(y[rest] ** 2)), 1e-12) / float(np.mean(y[sung] ** 2)))
    peak = float(np.abs(y).max())
    loud = ms.lufs(y) if sr == SR else None  # the meter's filters are made for the library's rate
    turned = isinstance(gain, (int, float, np.number)) and bool(np.isfinite(gain)) and gain > 0
    return {
        "leaks": len(rep["leaks"]),
        "clicks": jd.clicks(np.asarray(y, np.float32), sr),
        "sung_breaths": len(rep["sung_breaths"]),
        "squeaks": len(rep["squeaks"]),
        "bad_notes": len(rep["bad_notes"]),
        "not_finite": bad,
        "rest_noise_db": _plain(noise, 1),
        "peak_db": _plain(20 * np.log10(peak), 2) if peak > 0 else None,
        "ceiling_gain_db": _plain(20 * np.log10(float(gain)), 2) if turned and gain is not None else None,
        "lufs": _plain(loud, 1),
    }


def _words(rep: dict[str, Any], audio: np.ndarray, score: Score, sr: int, plan: Any = None) -> dict[str, Any]:
    """The report with the take's diction and dynamics (hinase_toki.song.diction)."""
    y = np.asarray(audio, np.float32)
    rep["diction"] = dc.diction(y, score, sr, plan=plan)
    rep["dynamics"] = dc.evenness(y, score, sr)
    return rep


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

    rep = audit(song.audio, score, song.sample_rate, plan=song.plan)
    for i, p in enumerate(song.plan.phrases):
        a, e = p.start - PAD, p.start + p.seconds
        bad = troubles(rep, a, e, kinds)
        if not bad:
            continue
        best, least = song, len(bad)
        for seed in seeds:
            again = voice.retake(song, phrase=i, seed=seed)
            n = len(troubles(audit(again.audio, score, again.sample_rate, plan=again.plan), a, e, kinds))
            if log:
                log(f"phrase {i + 1} ({a:.1f}-{e:.1f} s): {len(bad)} at {bad}; seed {seed} leaves {n}")
            if n < least:
                best, least = again, n
            if n == 0:
                break
        song = best
    return song


def quiet_rests(audio: np.ndarray, score: Score, sr: int = SR, lead: float = LEAD, tail: float = 0.25) -> np.ndarray:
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


class Refined(NamedTuple):
    """What `refine` returns: the take (mono, at the voice's sample rate), the score as mended, the report."""

    audio: np.ndarray
    score: Score
    report: dict[str, Any]


def refine(
    voice: Any,
    score: Score,
    *,
    rounds: int = 2,
    seeds: Sequence[int] = (1001, 2001, 3001, 4001),
    over: float = 0.28,
    gain: float = 0.75,
    limit: float = 110.0,
    rough_br: float = -15.0,
    log: Any = None,
    feel: Any = None,
    **sing: Any,
) -> Refined:
    """The score sung, measured and corrected until it is as right as it gets.

    0. perform: the score as the performance engine sings it (feel: as `voice.sing` takes it; "plain": as written);
    1. sing (`**sing` goes to `voice.sing`: seed, lyrics, rules, tempo, options, workers, progress);
    2. mend: each phrase that squeaks or sings a breath again with `seeds`, the best take kept;
    3. up to `rounds` times: a note still off pitch by more than `over` semitones in the kept take gets a detune
       on the note (`cents`: -`gain` of what was measured, within +-`limit` in all), a rough one less breathiness
       (`br` += `rough_br`, down to -30); only those phrases are sung again (the same seed, the score changed),
       and a phrase's changes are kept only if its faults went down, else taken back and not tried again.
       Where the engine gave the off note a scoop, a fall or a vibrato, those are softened first (scoop and fall
       taken off, the vibrato halved) and the detune comes only in a later round.  What a person wrote (a note's
       own expression in the score, a line in a feel file) is never changed: such a note gets no detune if its
       `cents` is the person's, no `br` if that is.

    Returns (audio, score, report): the take, the performed score with the kept changes (sing it again and the
    same take comes out), and `audit`'s report with `refine`: {before, after, rounds, changed, softened, seed,
    phrases, feel}."""
    perform = getattr(voice, "perform", None)
    asked: dict[str, Any] = {}
    if perform is not None and sing.get("options") is not None:
        from ..perform import Feel

        # a style reads the voice's settings (revision 1 is left as it was: the voice's own)
        if Feel.parse(feel if feel is not None else getattr(voice, "feel", None)).rev > 1:
            asked = {"options": sing["options"]}
    tempo, seed = sing.get("tempo"), sing.get("seed")
    done = perform(score, feel, tempo=tempo, seed=seed, **asked) if perform is not None else None
    if done is not None:
        score = done.score
        if getattr(done, "options", None):  # what a style asks of the voice's options
            sing = {**sing, "options": done.sing_options(sing.get("options"))}
        sing = {**sing, "feel": "plain"}  # the score is the performed one from here on
    pinned = done.pinned if done is not None else {}
    engine = done.touched if done is not None else {}
    timed = score
    if sing.get("tempo"):  # sung at this tempo: measured at it
        timed = score._with(list(score))
        timed.tempo = float(sing["tempo"])
    say = log or (lambda _m: None)
    song = voice.sing(score, **sing)
    if seeds:
        song = mend(voice, song, timed, seeds, log=log)
    sr = song.sample_rate
    whisper = whispered(timed, song.plan)
    notes = list(score)
    starts = [p.start for p in song.plan.phrases]
    again = {k: sing[k] for k in ("lyrics", "rules") if k in sing}

    def phrase_of(at: float) -> int:
        return max(0, int(np.searchsorted(starts, at + 1e-6, side="right")) - 1)

    def engine_only(i: int) -> set[str]:
        """What the engine wrote on a note and no person did."""
        return set(engine.get(i, {})) - pinned.get(i, set())

    def faults(rep: dict[str, Any], sung: list[jd.Sung], rows: np.ndarray, p: int) -> float:
        a = starts[p] - 0.3
        e = starts[p + 1] - 0.3 if p + 1 < len(starts) else float("inf")
        mine = [k for k, n in enumerate(sung) if phrase_of(n.start) == p]
        return jd.faults(rows, mine) + len(troubles(rep, a, e))

    rep, sung, rows, index = _measure(song.audio, timed, sr, whisper, song.plan)
    before = rep["notes"]
    dead: set[int] = set()  # notes whose change did not help
    softened: set[int] = set()  # notes whose engine-made scoop, fall or vibrato was taken back
    history: list[dict[str, Any]] = []
    for r in range(1, int(rounds) + 1):
        pitch, rough = jd.pitch_fault(rows), jd.rough_fault(rows)
        todo: dict[int, dict[int, Note]] = {}
        for k, (n, row) in enumerate(zip(sung, rows)):
            i, old = index[k], notes[index[k]]
            if i in dead or n.whisper:
                continue
            mine = pinned.get(i, set())
            if pitch[k] and abs(row[1]) > over:
                soft = [key for key in EASED if old.expr.get(key) and key in engine.get(i, {}) and key not in mine]
                if soft and i not in softened:  # the engine's own shaping of this note first
                    softened.add(i)
                    new = old.replace(**{key: (round(old.expr[key] / 2, 2) if key == "vib" else None) for key in soft})
                elif "cents" in mine:
                    continue
                else:
                    cents = old.expr.get("cents", 0.0) - 100 * gain * float(row[1])
                    new = old.replace(cents=float(round(float(np.clip(cents, -limit, limit)))))
            elif rough[k]:
                if "br" in mine:
                    continue
                new = old.replace(br=round(max(-30.0, old.expr.get("br", 0.0) + rough_br), 1))
            else:
                continue
            if new != old:
                todo.setdefault(phrase_of(n.start), {})[i] = new
        if not todo:
            break
        kept: list[int] = []
        back: list[int] = []
        for p, changes in sorted(todo.items()):
            trial = list(notes)
            for i, new in changes.items():
                trial[i] = new
            took = voice.retake(song, phrase=p, score=timed._with(trial), **again)
            rep2, sung2, rows2, _ = _measure(took.audio, timed, sr, whisper, took.plan)
            was, now = faults(rep, sung, rows, p), faults(rep2, sung2, rows2, p)
            say(f"round {r}, phrase {p + 1}: {len(changes)} notes changed in the score, faults {was:.1f} -> {now:.1f}")
            if now < was - 1e-9:
                song, notes, rep, sung, rows = took, trial, rep2, sung2, rows2
                kept.append(p + 1)
            else:
                dead.update(changes)
                back.append(p + 1)
        history.append({"round": r, "kept": kept, "taken_back": back})
    out = score._with(notes)
    kept_seeds = {p.index: p.seed for p in song.plan.phrases if p.seed != song.seed}
    out.phrase_seeds.update(kept_seeds)  # a phrase mend kept with another seed: sung with it again
    changed = [
        {"index": i, "note": f"{n.lyric} {n.midi}", **{k: n.expr[k] for k in ("cents", "br") if k in n.expr}}
        for i, (n, o) in enumerate(zip(notes, score))
        if n != o
    ]
    eased = [
        {
            "index": i,
            "note": f"{n.lyric} {n.midi}",
            # an ovs or a drop only where the engine gave it: one a person wrote was never touched
            **{k: n.expr.get(k) for k in EASED if k in o.expr and (k not in ("ovs", "drop") or k in engine_only(i))},
        }
        for i, (n, o) in enumerate(zip(notes, score))
        if i in softened and any(n.expr.get(k) != o.expr.get(k) for k in EASED)
    ]
    rep["refine"] = {
        "before": before,
        "after": rep["notes"],
        "rounds": history,
        "changed": changed,
        "softened": eased,
        "seed": song.seed,
        "phrase_seeds": {str(k): v for k, v in kept_seeds.items()},
        "phrases": len(starts),
        "feel": done.line if done is not None else None,
    }
    _words(rep, song.audio, out if not sing.get("tempo") else timed._with(notes), sr, song.plan)
    return Refined(np.asarray(song.audio, np.float32), out, rep)


def main() -> None:
    from .._audio import read_wav

    ap = argparse.ArgumentParser(
        prog="toki check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("vocal", type=Path, help="the sung take (.wav)")
    ap.add_argument("score", type=Path, help="its score")
    ap.add_argument("--lyrics", type=Path, help="a .mid's words")
    ap.add_argument("--track", type=int, help="a .mid's melody track")
    ap.add_argument("--no-devoice", action="store_true", help="the take was sung with the devoice rule off")
    ap.add_argument(
        "--devoice-top", type=int, default=DEVOICE_TOP, metavar="MIDI", help="the rule's top as it was sung (72)"
    )
    ap.add_argument(
        "--tempo", type=float, help="the tempo the take was sung at (toki sing --tempo), if not the score's"
    )
    ap.add_argument(
        "--chain", action="store_true", help="also after the mix's voice chain: what it leaves of words and dynamics"
    )
    ap.add_argument(
        "--ear",
        nargs="?",
        const="medium",
        metavar="MODEL",
        help="also hear the words: a speech recogniser's letters wrong (CER) and the worst lines "
        "(faster-whisper, medium unless named; the [listen] extra)",
    )
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    words = a.lyrics.read_text(encoding="utf-8-sig") if a.lyrics else None
    is_midi = a.score.suffix.lower() in (".mid", ".midi")
    score = Score.load(a.score, lyrics=words if is_midi else None, track=a.track)  # a .mid's or a .ustx's track
    if a.tempo is not None:  # sung at this tempo: measured at it (0 or less is refused, not passed over)
        tempo = Score([], a.tempo).tempo
        score = score._with(list(score))
        score.tempo = tempo
    audio, sr = read_wav(a.vocal)
    rep = audit(audio, score, sr, devoice=not a.no_devoice, devoice_top=a.devoice_top)
    if a.chain:
        from . import mix as mx

        mixed = mx.voice_chain(mx.polish(np.asarray(audio, np.float32)))
        rep["chain"] = dc.compare(audio, mixed, score, sr)
        rep["chain"].pop("before")
    if a.ear:
        from . import ear

        rep["heard"] = ear.hear(audio, score, sr, recognizer=ear.whisper(a.ear))
    if a.json:
        print(json.dumps(rep, ensure_ascii=False))
        return
    n = rep["notes"]
    print(
        f"{n.get('notes', 0)} notes: {n.get('over_semitone', 0)} over a semitone off, {n.get('unvoiced', 0)} unvoiced, {n.get('quiet', 0)} quiet, {n.get('rough', 0)} rough; {rep['whispered']} whispered on purpose (not faults)"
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
    for line in dc.lines(rep["diction"], rep["dynamics"]):
        print(line)
    if a.chain:
        after, kept = rep["chain"]["after"], rep["chain"]["kept"]
        print("after the mix's voice chain:")
        for line in dc.lines(after["diction"], after["evenness"]):
            print("   ", line)
        share = lambda x: "-" if x is None else f"{100 * x:.0f} %"  # noqa: E731
        print(
            f"    kept: {share(kept['note_sd'])} of the notes' spread, {share(kept['contrast'])} of the sections' "
            f"contrast; clarity {-kept['clarity_lost']:+.3f}"
            if kept["clarity_lost"] is not None
            else f"    kept: {share(kept['note_sd'])} of the notes' spread"
        )
    if a.ear:
        for line in ear.report(rep["heard"]):
            print(line)


if __name__ == "__main__":
    main()
