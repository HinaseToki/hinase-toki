"""Two things a listener says of a take that no pitch measure finds, measured without ears against its score:

  the words   `diction`: for each kind of consonant (plosive, affricate, fricative, nasal, flap) how long it is, how
              loud its burst or noise is against the vowel after it, how far the level dips in a plosive's closure,
              and a vowel sung again on the next note (あ あ): the dip that says it started again.  One clarity
              score, 0..1, over them all.
  the levels  `evenness`: how far the notes' levels spread (dB), how far the soft parts lie under the sung-out
              ones, and, when the score says how loud each note was meant (`dyn`, a dynamics curve), how closely
              the take follows it (the correlation of asked and sung).

    from hinase_toki.song import diction
    diction.diction(audio, score)                 # or (audio, score, plan=song.plan): the phonemes' own times
    diction.evenness(audio, score)

Both are in `toki check`'s report (hinase_toki.song.audit).  `compare(before, after, score)` puts two takes of one
score side by side: the voice as sung against the same voice after a mix chain says what the chain took away.

Without the song's plan a consonant is looked for where it must be: in the 0.14 s before its note starts (a
note's consonants are sung before the note's time).  Its length is then read from the sound (the stretch under
the vowel's level, or the stretch of noise), which is rougher than the plan's own number.

The ranges the clarity score is set against are first guesses from the phonetics literature on spoken Japanese
and English stops and fricatives (closures 15 dB or more under the vowel for voiceless stops, bursts and
frication 10 to 25 dB under it), not chosen by ear.  The score says whether one take's consonants stand out more
than another's; it does not hear whether the words are understood.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._audio import FT, SR
from ..score import Score

__all__ = [
    "CLASSES",
    "WANT",
    "asked_levels",
    "class_of",
    "compare",
    "consonants",
    "cuts",
    "diction",
    "evenness",
    "lines",
    "note_levels",
]

CLASSES: dict[str, tuple[str, ...]] = {
    "plosive": ("k", "t", "p", "g", "d", "b"),
    "affricate": ("ch", "ts", "j", "z"),
    "fricative": ("s", "sh", "h", "f"),
    "nasal": ("n", "m"),
    "flap": ("r",),
}
VOICED = ("g", "d", "b", "j", "z")  # a voiced stop's closure still sounds (its voice bar): less of a dip is asked
HISS = ("s", "sh", "ch", "ts", "j", "z")  # their noise is above 4 kHz; the others' is read above 2 kHz
_KIND = {p: kind for kind, ps in CLASSES.items() for p in ps}
BEFORE = 0.14  # a note's consonant is looked for in this much time before the note (s), without a plan

# what a clear consonant measures, by kind: (measure, the value that scores 0, the value that scores 1), in dB
# against the vowel after it.  A voiced stop's closure still sounds (its voice bar): it asks for less of a dip.
WANT: dict[str, tuple[tuple[str, float, float], ...]] = {
    "plosive": (("dip", 6.0, 24.0), ("burst", -32.0, -16.0)),
    "voiced plosive": (("dip", 1.0, 8.0), ("burst", -34.0, -20.0)),
    "affricate": (("dip", 2.0, 12.0), ("burst", -30.0, -12.0)),
    "fricative": (("burst", -34.0, -14.0),),
    "nasal": (("dip", 1.0, 6.0),),
    "flap": (("dip", 1.0, 6.0),),
    "repeat": (("dip", 0.5, 4.0),),
}


def class_of(phoneme: str) -> str | None:
    """The kind of consonant a phoneme is (a key of `CLASSES`), None for a vowel, a rest or a stop (cl)."""
    return _KIND.get(phoneme)


def _reader() -> Callable[[str], list[str]]:
    from .._text import kana_phonemes, read_dictionary

    dic = read_dictionary(Path(__file__).resolve().parents[1] / "data" / "dictionary-ja.txt")

    def read(text: str) -> list[str]:
        try:
            return kana_phonemes(dic, text) or []
        except ValueError:
            return []

    return read


def _db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12)) if len(x) else -120.0


def _env(y: np.ndarray, sr: int, ms: float = 5.0) -> tuple[np.ndarray, int]:
    """The level (dB) of `y` every millisecond, over windows of `ms`; and the samples in a millisecond."""
    step = max(1, sr // 1000)
    n = len(y) // step
    if not n:  # a take shorter than a millisecond: the one level it has
        return np.full(1, _db(y)), step
    p = np.square(np.asarray(y[: n * step], np.float64)).reshape(n, step).mean(1)
    w = max(1, int(round(ms)))
    p = np.convolve(p, np.ones(w) / w, "same")
    return 10 * np.log10(p + 1e-12), step


def _bands(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(the voice above 2 kHz, the voice above 4 kHz): where bursts and frication are."""
    from scipy.signal import butter, sosfiltfilt

    y = np.asarray(y, np.float64)
    n = len(y)
    if n < 16:  # shorter than the filters' own padding: filtered with silence after it
        y = np.pad(y, (0, 16 - n))
    return (
        sosfiltfilt(butter(4, 2000, "high", fs=sr, output="sos"), y)[:n],
        sosfiltfilt(butter(4, 4000, "high", fs=sr, output="sos"), y)[:n],
    )


def _sung(n: Any) -> bool:
    return n.midi is not None and n.lyric not in ("", "AP")


def _notes(score: Score) -> list[tuple[int, float, float, Any]]:
    """(row, start s, end s, note) of every sung note."""
    out, beat = [], 0.0
    for i, n in enumerate(score):
        if _sung(n):
            out.append((i, score.time_at(beat), score.time_at(beat + n.beats), n))
        beat += n.beats
    return out


# ---------------------------------------------------------------- the levels
def note_levels(audio: np.ndarray, score: Score, sr: int = SR) -> list[tuple[int, float, float]]:
    """(row in the score, when it starts, its level in dB) for every sung note that sounds: the level over the
    note's middle (from 30 % to 90 % of it, where its vowel is).  Notes of silence (a っ, a note whispered away)
    are left out."""
    y = np.asarray(audio, np.float64)
    rows = []
    for i, a, e, _n in _notes(score):
        lo, hi = int((a + 0.3 * (e - a)) * sr), int((a + 0.9 * (e - a)) * sr)
        seg = y[lo : max(hi, lo + 1)]
        if len(seg):
            rows.append((i, a, _db(seg)))
    if not rows:
        return []
    top = float(np.percentile([r[2] for r in rows], 90))
    if top < -100.0:  # nothing sounds
        return []
    return [r for r in rows if r[2] > top - 30.0]


def asked_levels(score: Score) -> dict[int, float]:
    """What the score asks of each sung note, in dB: its `dyn` and the dynamics curve at its middle."""
    lane = score.curves["dynamics"]._lane() if "dynamics" in score.curves else None
    out: dict[int, float] = {}
    for i, a, e, n in _notes(score):
        want = float(n.expr.get("dyn", 0.0))
        if lane is not None:
            vals, on = lane.values(np.array([(a + e) / 2]))
            if on[0]:
                want = float(vals[0]) if lane.mode == "replace" else want + float(vals[0])
        out[i] = want
    return out


def evenness(
    audio: np.ndarray,
    score: Score,
    sr: int = SR,
    *,
    sections: Sequence[tuple[float, float, str]] | None = None,
) -> dict[str, Any]:
    """How even the take is: `note_sd` (dB, the spread of the notes' levels), `line_range` (dB, between the
    loudest and the softest line), `sections` (each part of the song with its mean level, around the song's) and
    `contrast` (dB, the sung-out parts over the soft ones; None when the song has not both), `asked_sd` and
    `follows` (the correlation of the level each note was asked for with the level it was sung at; None when the
    score asks nothing).  sections: (from beat, to beat, kind) rows; found from the score when not given."""
    from .. import perform

    rows = note_levels(audio, score, sr)
    if len(rows) < 2:
        return {
            "notes": len(rows),
            "note_sd": 0.0,
            "line_range": 0.0,
            "sections": [],
            "contrast": None,
            "asked_sd": 0.0,
            "follows": None,
            "brighter": None,
        }
    level = np.array([r[2] for r in rows])
    mean = float(level.mean())
    beats, at = [], 0.0
    for n in score:
        beats.append(at)
        at += n.beats
    parts = list(sections) if sections is not None else perform.sections(score)
    shown: list[dict[str, Any]] = []
    by_kind: dict[str, list[float]] = {}
    for a, e, kind in parts:
        mine = [lv for (i, _, lv) in rows if a <= beats[i] < e]
        if not mine:
            continue
        shown.append(
            {"from": round(a, 3), "to": round(e, 3), "kind": kind, "level": round(float(np.mean(mine)) - mean, 2)}
        )
        by_kind.setdefault(kind, []).extend(mine)
    contrast = None
    if "soft" in by_kind and "out" in by_kind:
        contrast = round(float(np.mean(by_kind["out"]) - np.mean(by_kind["soft"])), 2)
    lines, last = [], None
    for i, _, lv in rows:  # lines: sung notes with nothing between them
        if last is not None and i == last + 1:
            lines[-1].append(lv)
        else:
            lines.append([lv])
        last = i
    means = [float(np.mean(ln)) for ln in lines if len(ln) >= 2]
    rep: dict[str, Any] = {
        "notes": len(rows),
        "note_sd": round(float(level.std()), 2),
        "line_range": round(max(means) - min(means), 2) if means else 0.0,
        "sections": shown,
        "contrast": contrast,
    }
    asked = asked_levels(score)
    want = np.array([asked[i] for i, _, _ in rows])
    ends = {i: (a, e) for i, a, e, _ in _notes(score)}
    spans = [ends[i] for i, _, _ in rows]
    rep["asked_sd"] = round(float(want.std()), 2)
    rep["follows"] = round(float(np.corrcoef(want, level)[0, 1]), 3) if want.std() > 0.05 else None
    # dB the voice at 2-5 kHz gains on the voice under 1 kHz per dB a note is asked louder, at the same pitch (a
    # higher note is brighter by itself, and the higher notes are the ones asked louder)
    rep["brighter"] = None
    if want.std() > 0.05:
        tone = np.array([_balance(np.asarray(audio, np.float64), a, e, sr) for a, e in spans])
        pitch = np.array([float(score[i].midi) for i, _, _ in rows])
        ok = np.isfinite(tone)
        if ok.sum() >= 12:
            fit = np.linalg.lstsq(np.c_[want[ok], pitch[ok], np.ones(int(ok.sum()))], tone[ok], rcond=None)[0]
            rep["brighter"] = round(float(fit[0]), 3)
    return rep


def _balance(y: np.ndarray, a: float, e: float, sr: int) -> float:
    """The level of 2-5 kHz over that of 0.1-1 kHz (dB) in the middle of a note."""
    seg = y[int((a + 0.3 * (e - a)) * sr) : int((a + 0.9 * (e - a)) * sr)]
    if len(seg) < 256:
        return float("nan")
    power = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    high, low = power[(f >= 2000) & (f < 5000)].sum(), power[(f >= 100) & (f < 1000)].sum()
    return float(10 * np.log10((high + 1e-12) / (low + 1e-12)))


# ---------------------------------------------------------------- the words
def _spans(plan: Any) -> list[tuple[float, float, str, int]] | None:
    """(start s, end s, phoneme, the phrase it is in) of every phoneme of a song's plan; None without one."""
    phrases = getattr(plan, "phrases", None) or []
    if not phrases or any(getattr(p, "_plan", None) is None for p in phrases):
        return None
    from .._voice import PAD

    out = []
    for k, p in enumerate(phrases):
        at = p.start - PAD
        for ph, d in zip(p.phonemes, p.durations):
            out.append((at, at + d * FT, ph, k))
            at += d * FT
    return out


def _stretch(mask: np.ndarray, at: int) -> int:
    """How many of the values around index `at` are set without a gap."""
    if not len(mask) or not mask[at]:
        return 0
    a = b = at
    while a > 0 and mask[a - 1]:
        a -= 1
    while b + 1 < len(mask) and mask[b + 1]:
        b += 1
    return b - a + 1


def consonants(audio: np.ndarray, score: Score, sr: int = SR, *, plan: Any = None) -> list[dict[str, Any]]:
    """One row per consonant that starts a sung note, and per vowel sung again on the next note: `at` (the note's
    start, s), `ph`, `kind`, `ms` (its length), `dip` (dB the level falls under the vowel after it), `burst` (dB,
    its burst or noise against that vowel; not for nasals, flaps and vowels) and `clear` (0..1, see `WANT`)."""
    y = np.asarray(audio, np.float64)
    env, step = _env(y, sr)
    hi2, hi4 = (_env(b, sr)[0] for b in _bands(y, sr))
    hiss20 = np.convolve(10 ** (hi4 / 10), np.ones(20) / 20, "same")
    read = _reader()
    notes = _notes(score)
    known = _spans(plan)
    heads: dict[int, tuple[float, float]] = {}  # the note (by its order) -> its first consonant's span, from the plan
    if known is not None:
        vowels = [(a, e) for a, e, ph, _ in known if class_of(ph) is None and ph not in ("SP", "AP", "cl")]
        starts = np.array([a for a, _ in vowels])
        for k, (_i, a, _e, _n) in enumerate(notes):
            j = int(np.argmin(np.abs(starts - a))) if len(starts) else -1
            if j < 0 or abs(starts[j] - a) > 0.08:
                continue
            q = next((x for x, s in enumerate(known) if s[0] == vowels[j][0]), 0)
            c0 = c1 = known[q][0]
            while q > 0 and class_of(known[q - 1][2]) is not None:
                q -= 1
                c0 = known[q][0]
            if c1 > c0:
                heads[k] = (c0, c1)
    top = float(np.percentile(env, 99))
    ms = lambda t: int(round(t * sr / step))  # noqa: E731
    rows: list[dict[str, Any]] = []
    for k, (_i, a, e, n) in enumerate(notes):
        ph = list(n.phonemes) if n.phonemes else read(n.lyric)
        if not ph:
            continue
        prev = notes[k - 1] if k and notes[k - 1][2] >= a - 1e-6 else None
        kind = class_of(ph[0])
        if kind is None:
            before = (list(prev[3].phonemes) if prev[3].phonemes else read(prev[3].lyric)) if prev is not None else []
            if not before or len(ph) != 1 or before[-1] != ph[0] or ph[0] not in ("a", "i", "u", "e", "o"):
                continue
            kind = "repeat"
        v0, v1 = ms(a + 0.02), ms(a + min(0.12, max(0.04, 0.8 * (e - a))))
        if v1 <= v0 or v1 > len(env):
            continue
        vowel = float(10 * np.log10(np.mean(10 ** (env[v0:v1] / 10))))
        if vowel < top - 35:  # the note itself is silent (whispered, cut): nothing to stand against
            continue
        if kind == "repeat":
            w0, w1 = ms(a - 0.04), ms(a + 0.04)
        elif k in heads:
            w0, w1 = ms(heads[k][0] - 0.03), ms(heads[k][1] + 0.01)
        else:
            since = prev[1] + 0.5 * (a - prev[1]) if prev is not None else a - BEFORE
            w0, w1 = ms(max(a - BEFORE, since)), ms(a + 0.01)
        w0 = max(0, w0)
        if w1 - w0 < 3:
            continue
        low = int(np.argmin(env[w0:w1]))
        dip = vowel - float(env[w0 + low])
        row: dict[str, Any] = {"at": round(a, 3), "ph": ph[0], "kind": kind, "dip": round(dip, 1)}
        if kind == "repeat":
            ref = float(10 * np.log10(np.mean(10 ** (env[max(0, ms(a - 0.1)) : ms(a - 0.05)] / 10)) + 1e-12))
            row["dip"] = round(min(vowel, ref) - float(env[w0 + low]), 1)
        long = _stretch(env[w0:w1] < vowel - max(3.0, row["dip"] / 2), low)
        if kind in ("plosive", "affricate"):
            band = hi4 if ph[0] in HISS else hi2
            row["burst"] = round(float(band[w0 + low : ms(a + 0.015)].max(initial=-120.0)) - vowel, 1)
        elif kind == "fricative":
            band20 = 10 * np.log10(hiss20[w0:w1] + 1e-12) if ph[0] in HISS else hi2[w0:w1]
            row["burst"] = round(float(band20.max()) - vowel, 1)
            long = _stretch(band20 > band20.max() - 10.0, int(np.argmax(band20)))
        row["ms"] = round(1000 * (heads[k][1] - heads[k][0])) if k in heads else int(long)
        want = WANT["voiced plosive" if kind == "plosive" and ph[0] in VOICED else kind]
        row["clear"] = round(float(np.mean([np.clip((row[m] - lo) / (hi - lo), 0.0, 1.0) for m, lo, hi in want])), 3)
        rows.append(row)
    return rows


def diction(audio: np.ndarray, score: Score, sr: int = SR, *, plan: Any = None) -> dict[str, Any]:
    """The words of a take: for each kind of consonant (and `repeat`: a vowel sung again on the next note) how
    many there are, the median length (`ms`), dip and burst (dB against the vowel after it) and the mean clarity;
    `clarity`, 0..1, over every consonant; `timed` says where the lengths come from ("plan": the phonemes' own
    times; "sound": read from the audio).  plan: the song's plan (`song.plan`)."""
    rows = consonants(audio, score, sr, plan=plan)
    kinds: dict[str, Any] = {}
    for kind in (*CLASSES, "repeat"):
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        kinds[kind] = {
            "n": len(mine),
            "ms": round(float(np.median([r["ms"] for r in mine]))),
            "dip": round(float(np.median([r["dip"] for r in mine])), 1),
            **({"burst": round(float(np.median([r["burst"] for r in mine])), 1)} if "burst" in mine[0] else {}),
            "clear": round(float(np.mean([r["clear"] for r in mine])), 3),
        }
    return {
        "clarity": round(float(np.mean([r["clear"] for r in rows])), 3) if rows else None,
        "consonants": len(rows),
        "timed": "plan" if _spans(plan) is not None else "sound",
        "kinds": kinds,
        "cuts": cuts(audio, sr),
    }


def cuts(audio: np.ndarray, sr: int = SR) -> dict[str, int]:
    """Sounds chopped instead of sung: `onsets` that stand within 6 dB of the note's own level 5 ms out of
    silence, `releases` that fall into silence as fast (a gate shut on a note).  Silence is 8 ms or more at 70 dB
    under the take's loudest, the note's level that of the 30 ms further in (within 20 dB of the loudest: a
    breath is not a note).  A consonant's burst rises out of a closure that still sounds, a fade of 20 ms or more
    is slower than this: neither is counted."""
    y = np.asarray(audio, np.float64)
    env, _ = _env(y, sr, 5.0)  # over 5 ms: a whole period of the lowest sung pitch
    if len(env) < 64 or float(env.max()) < -100.0:
        return {"onsets": 0, "releases": 0}
    top = float(env.max())

    def chopped(level: np.ndarray) -> int:
        still = (level < top - 70.0).astype(float)
        quiet = np.convolve(still, np.ones(8), "valid") >= 8  # quiet[i]: the 8 ms from i on are all silent
        count = 0
        for i in np.flatnonzero(quiet[:-1] & ~quiet[1:]) + 8:  # the first ms that sounds after the silence
            body = level[i + 20 : i + 50]
            if len(body) and i + 5 < len(level):
                inside = float(np.median(body))
                count += int(inside > top - 20.0 and level[i + 5] >= inside - 6.0)
        return count

    return {"onsets": chopped(env), "releases": chopped(env[::-1])}


def compare(before: np.ndarray, after: np.ndarray, score: Score, sr: int = SR, *, plan: Any = None) -> dict[str, Any]:
    """Two takes of one score side by side (the voice as sung, the same voice after a mix chain): each one's
    `diction` and `evenness`, and `kept`: the share of the first take's note spread and section contrast that the
    second still has, and the clarity lost (the first's minus the second's)."""
    d0, d1 = diction(before, score, sr, plan=plan), diction(after, score, sr, plan=plan)
    e0, e1 = evenness(before, score, sr), evenness(after, score, sr)
    kept: dict[str, Any] = {
        "note_sd": round(e1["note_sd"] / e0["note_sd"], 3) if e0["note_sd"] else None,
        "contrast": round(e1["contrast"] / e0["contrast"], 3) if e0.get("contrast") and e1.get("contrast") else None,
        "clarity_lost": round(d0["clarity"] - d1["clarity"], 3) if d0["clarity"] is not None else None,
    }
    return {"before": {"diction": d0, "evenness": e0}, "after": {"diction": d1, "evenness": e1}, "kept": kept}


def lines(words: dict[str, Any], levels: dict[str, Any]) -> list[str]:
    """`diction`'s and `evenness`'s reports as the lines `toki check` prints."""
    out = []
    if levels.get("notes", 0) >= 2:
        said = f"dynamics: the notes' levels spread {levels['note_sd']:g} dB, the lines lie {levels['line_range']:g} dB apart"
        if levels.get("contrast") is not None:
            said += f", the sung-out parts {levels['contrast']:+g} dB against the soft ones"
        out.append(said)
        if levels.get("follows") is not None:
            tone = levels.get("brighter")
            out.append(
                f"    the score asks a spread of {levels['asked_sd']:g} dB; the take follows it {levels['follows']:+.2f} "
                "(1: every note as loud as asked)"
                + (f"; {tone:+.2f} dB brighter per dB louder" if tone is not None else "")
            )
    if words.get("clarity") is not None:
        where = "the plan" if words["timed"] == "plan" else "the sound"
        out.append(
            f"diction: clarity {words['clarity']:.2f} of 1 over {words['consonants']} consonants (lengths from {where}); "
            "dip and burst in dB against the vowel after"
        )
        for kind, k in words["kinds"].items():
            burst = f"  burst {k['burst']:+6.1f}" if "burst" in k else ""
            out.append(
                f"    {kind:9s} {k['n']:4d}  {k['ms']:3d} ms  dip {k['dip']:5.1f}{burst}  clear {k['clear']:.2f}"
            )
    cut = words.get("cuts") or {}
    out.append(f"cut onsets: {cut.get('onsets', 0)}, cut releases: {cut.get('releases', 0)}")
    return out
