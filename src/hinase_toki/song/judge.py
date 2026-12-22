"""Measuring a sung take against its score (numpy + scipy only, so it runs where the voice is rendered).

- pitch: YIN on 46 ms windows every 5 ms; a frame is voiced when its aperiodicity is low and it is not silent
- per note (its middle 20-90 %): offset from the score (semitones), share of voiced frames, loudness against
  the song's sung level, cleanliness (periodic against noise, dB)
- faults: the weights the phrase choice uses (an unsung note 1, a note a semitone off .8, a near miss .3,
  a note 12 dB under the song 1, a rough one .5)
- habit: the offset every seed gives a note (what arrange corrects in the score)
- manner: how the voice moves inside long notes, its vibrato, how even neighbouring notes are
- breaths: how loud the breath before each phrase is against the voice
- clarity: short-time objective intelligibility (STOI, 600 Hz and up) of the voice inside a mix
"""

from __future__ import annotations


from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from . import _en as en

HOP = 220
WIN = 2048


@dataclass
class Sung:
    lyric: str
    midi: int | None  # None: a rest (never among the sung notes that are measured)
    start: float
    dur: float
    whisper: bool = False  # voi <= WHISPER: its vowel is meant to be unvoiced (a devoiced mora)


WHISPER = -10.0


def sung_notes(notes: list[en.Note], beat: float) -> list[Sung]:
    out, t = [], 0.0
    for n in notes:
        if n.sung:
            out.append(Sung(n.lyric, n.midi, t, n.beats * beat, n.expr.get("voi", 0) <= WHISPER))
        t += n.beats * beat
    return out


def phrase_spans(
    notes: list[en.Note], beat: float, split: float = 1.0, max_seconds: float = 12.0, breaths: str = "auto"
) -> list[tuple[float, float]]:
    """The engine's phrases, in seconds: what is sung in one pass (and can be swapped whole). breaths: the policy
    the takes are sung with (song.yaml voice.breaths), which moves where a phrase starts and where a long one is cut."""
    segs, _ = en.phrases(notes, beat, split, max_seconds, breaths)
    return [(s * beat, (s + sum(n.beats for n in ns)) * beat) for s, ns in segs]


# ---------------------------------------------------------------- pitch
def yin(
    y: np.ndarray, sr: int, fmin: float = 90.0, fmax: float = 1100.0, hop: int = HOP, win: int = WIN, chunk: int = 1500
):
    """f0 (Hz, nan where unvoiced), aperiodicity (0 periodic .. 1 noise) and level (dB) every `hop` samples;
    frame i is centred at i*hop + win/2."""
    y = np.asarray(y, np.float64)
    w = win // 2
    lo, hi = int(sr / fmax), min(w - 2, int(sr / fmin))
    n = max(0, (len(y) - win) // hop + 1)
    f0, ap, db = np.full(n, np.nan), np.ones(n), np.full(n, -120.0)
    nfft = 1 << (2 * win - 1).bit_length()
    for a in range(0, n, chunk):
        idx = np.arange(a, min(n, a + chunk))
        fr = np.lib.stride_tricks.sliding_window_view(y, win)[idx * hop]
        x0 = fr[:, :w]
        r = np.fft.irfft(np.fft.rfft(fr, nfft) * np.conj(np.fft.rfft(x0, nfft)), nfft)[:, : hi + 2]
        cs = np.concatenate([np.zeros((len(fr), 1)), np.cumsum(fr**2, axis=1)], axis=1)
        e0 = cs[:, w][:, None]
        tau = np.arange(hi + 2)
        et = cs[:, tau + w] - cs[:, tau]
        d = np.maximum(e0 + et - 2 * r, 0)
        d[:, 0] = 0
        cm = d[:, 1:] * np.arange(1, hi + 2) / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
        cm = np.concatenate([np.ones((len(fr), 1)), cm], axis=1)
        seg = cm[:, lo : hi + 1]
        below = seg < 0.15
        first = np.where(below.any(1), below.argmax(1), seg.argmin(1))
        k = first.copy()  # walk down to the bottom of that dip
        for _ in range(hi - lo):
            nxt = np.minimum(k + 1, seg.shape[1] - 1)
            step = seg[np.arange(len(k)), nxt] < seg[np.arange(len(k)), k]
            if not step.any():
                break
            k = np.where(step, nxt, k)
        t = k + lo
        a_, b_, c_ = (
            cm[np.arange(len(t)), t - 1],
            cm[np.arange(len(t)), t],
            cm[np.arange(len(t)), np.minimum(t + 1, hi + 1)],
        )
        den = a_ - 2 * b_ + c_
        with np.errstate(all="ignore"):
            shift = np.where(np.abs(den) > 1e-12, 0.5 * (a_ - c_) / den, 0.0)
        lev = 10 * np.log10(e0[:, 0] / w + 1e-14)
        ok = (b_ < 0.35) & (lev > -55)
        f0[idx] = np.where(ok, sr / (t + np.clip(shift, -1, 1)), np.nan)
        ap[idx] = np.clip(b_, 0, 1)
        db[idx] = lev
    return f0, ap, db


def track(y: np.ndarray, sr: int):
    """Times (s), MIDI pitch (nan unvoiced), aperiodicity, level (dB)."""
    f0, ap, db = yin(y, sr)
    t = (np.arange(len(f0)) * HOP + WIN / 2) / sr
    return t, 69 + 12 * np.log2(f0 / 440.0), ap, db


# ---------------------------------------------------------------- notes
COLS = ("abs_off", "off", "voiced", "level", "clean")


CLOSURE = set("っッ")


def is_closure(lyric: str) -> bool:
    """A note sung as っ alone: a stop, silent by design (the engine sings it as cl)."""
    return bool(lyric) and set(lyric) <= CLOSURE


def analyse(y: np.ndarray, sr: int, notes: list[Sung], tr=None) -> np.ndarray:
    """One row per note: |offset|, offset (semitones, nan when unsung), voiced share, level against the song
    (dB), cleanliness (dB). A っ note, or one whispered on purpose (voi), gets a neutral row (on pitch, voiced, level,
    clean): its silence is not a fault, and it keeps its place so rows and notes stay in step."""
    t, m, ap, db = tr if tr is not None else track(y, sr)
    sung = np.isfinite(m)
    ref = np.percentile(db[sung], 70) if sung.any() else 0.0
    rows = []
    for n in notes:
        if is_closure(n.lyric) or n.whisper:
            rows.append((0.0, 0.0, 1.0, 0.0, 10.0))
            continue
        w = (t >= n.start + 0.2 * n.dur) & (t < n.start + 0.9 * n.dur)
        if not w.any():
            rows.append((1.5, np.nan, 0.0, -60.0, -5.0))
            continue
        c = m[w][np.isfinite(m[w])]
        off = float(np.median(c) - n.midi) if len(c) > 3 else np.nan
        a = np.clip(ap[w], 1e-4, 1 - 1e-4)
        rows.append(
            (
                abs(off) if np.isfinite(off) else 1.5,
                off,
                float(np.isfinite(m[w]).mean()),
                float(np.percentile(db[w], 75) - ref),
                float(np.median(10 * np.log10((1 - a) / a))),
            )
        )
    return np.array(rows, float).reshape(-1, len(COLS))


def note_faults(rows: np.ndarray, rough: float = 0.5) -> np.ndarray:
    """Each note's fault weight (see the module notes); rough: the weight of a rough (noisy, crackling) note."""
    r = np.asarray(rows, float).reshape(-1, len(COLS))
    return (
        (r[:, 2] < 0.4)
        + (r[:, 0] > 0.5) * 0.8
        + ((r[:, 0] > 0.3) & (r[:, 0] <= 0.5)) * 0.3
        + (r[:, 3] < -12)
        + (r[:, 4] < 3) * rough
    ).astype(float)


def pitch_fault(rows: np.ndarray) -> np.ndarray:
    """Notes whose only trouble a detune can mend: sung (voiced, loud enough) but off by more than .3."""
    r = np.asarray(rows, float).reshape(-1, len(COLS))
    return (r[:, 0] > 0.3) & np.isfinite(r[:, 1]) & (r[:, 2] >= 0.4) & (r[:, 3] >= -12)


def rough_fault(rows: np.ndarray) -> np.ndarray:
    """Notes sung but rough (less breathiness can mend)."""
    r = np.asarray(rows, float).reshape(-1, len(COLS))
    return (r[:, 4] < 3) & (r[:, 2] >= 0.4) & (r[:, 3] >= -12)


def faults(rows: np.ndarray, idx=None, rough: float = 0.5) -> float:
    """The sum of note_faults (over idx)."""
    r = rows if idx is None else rows[idx]
    return float(note_faults(r, rough).sum()) if len(r) else 0.0


def notes_in(notes: list[Sung], spans: list[tuple[float, float]]) -> list[list[int]]:
    return [[i for i, n in enumerate(notes) if a - 0.02 <= n.start < b] for a, b in spans]


@dataclass
class Pieces:
    """What the choice is made over: each phrase split at its inner rests of `split_rest` s or more (silence in
    every take, so another take's piece meets it without a seam). spans and groups per piece, owner: its phrase;
    cuts: where piece j ends and j+1 begins (mid-rest between phrases, early in an inner rest so the next
    piece keeps its breath)."""

    spans: list[tuple[float, float]]
    groups: list[list[int]]
    owner: list[int]
    cuts: list[float]


def pieces(notes: list[Sung], spans: list[tuple[float, float]], split_rest: float = 0.35) -> Pieces:
    ps, gs, ow = [], [], []
    for j, g in enumerate(notes_in(notes, spans)):
        runs = [[g[0]]] if g else [[]]
        for i in g[1:]:
            p = notes[runs[-1][-1]]
            if split_rest and notes[i].start - p.start - p.dur >= split_rest:
                runs.append([i])
            else:
                runs[-1].append(i)
        for k, r in enumerate(runs):
            a = spans[j][0] if k == 0 else notes[r[0]].start
            b = spans[j][1] if k == len(runs) - 1 else notes[r[-1]].start + notes[r[-1]].dur
            ps.append((a, b))
            gs.append(r)
            ow.append(j)
    cuts = []
    for k in range(len(ps) - 1):
        if ow[k] == ow[k + 1]:
            gap = ps[k + 1][0] - ps[k][1]
            cuts.append(ps[k][1] + min(0.4 * gap, 0.15))
        else:
            cuts.append((ps[k][1] + ps[k + 1][0]) / 2)
    return Pieces(ps, gs, ow, cuts)


def habit(rows: list[np.ndarray]) -> np.ndarray:
    """The offset of each note that the seeds share (median; nan where none sang it)."""
    off = np.array([r[:, 1] for r in rows])
    import warnings

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a note none of them sang stays nan
        return np.nanmedian(np.where(np.isfinite(off), off, np.nan), axis=0)


def summary(rows: np.ndarray) -> dict:
    d = rows[:, 0]
    return {
        "notes": len(rows),
        "within_half": round(float((d <= 0.5).mean()), 3),
        "within_third": round(float((d <= 0.3).mean()), 3),
        "over_semitone": int((d > 1).sum()),
        "unvoiced": int((rows[:, 2] < 0.4).sum()),
        "quiet": int((rows[:, 3] < -14).sum()),
        "rough": int((rows[:, 4] < 3).sum()),
        "faults": round(faults(rows), 1),
    }


# ---------------------------------------------------------------- how it sings
def manner(y: np.ndarray, sr: int, notes: list[Sung], tr=None) -> dict:
    """Movement (cents) inside notes of .4 s or more, vibrato (cents, around a 200 ms average), note loudness
    spread and the mean step between neighbours (dB), cleanliness."""
    t, m, ap, db = tr if tr is not None else track(y, sr)
    move, vib, lev = [], [], []
    for n in notes:
        w = (t >= n.start + 0.25 * n.dur) & (t < n.start + 0.85 * n.dur)
        c = m[w][np.isfinite(m[w])]
        q = db[(t >= n.start + 0.2 * n.dur) & (t < n.start + 0.9 * n.dur)]
        if len(q):
            lev.append(np.percentile(q, 75))
        if n.dur >= 0.4 and len(c) > 20:
            move.append(np.std(c) * 100)
            k = min(41, len(c) // 2 * 2 - 1)
            res = c - np.convolve(np.pad(c, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(c)]
            vib.append(np.std(res[len(res) // 3 :]) * 100)
    levels = np.array(lev)
    p = lambda v: [round(float(np.percentile(v, q)), 1) for q in (10, 50, 90)] if len(v) else []  # noqa: E731
    return {
        "movement": p(move),
        "vibrato": p(vib),
        "level_spread": round(float(levels.std()), 1) if len(levels) else 0.0,
        "level_step": round(float(np.abs(np.diff(levels)).mean()), 1) if len(levels) > 1 else 0.0,
    }


def breaths(y: np.ndarray, sr: int, notes: list[Sung], tr=None) -> dict:
    """The breath before each phrase (rests of .4 s or more, the last .55 s before the note, away from the
    previous note's release) against the next note's level."""
    t, m, ap, db = tr if tr is not None else track(y, sr)
    out = []
    for p, q in zip(notes, notes[1:]):
        gap = q.start - (p.start + p.dur)
        if gap < 0.4:
            continue
        a, b = max(p.start + p.dur + 0.22, q.start - 0.55), q.start - 0.13
        w, v = db[(t >= a) & (t < b)], db[(t >= q.start) & (t < q.start + max(q.dur, 0.2))]
        if len(w) >= 5 and len(v):
            out.append(float(np.percentile(w, 90) - np.percentile(v, 75)))
    return {
        "rests": len(out),
        "median_db": round(float(np.median(out)), 1) if out else None,
        "loudest_db": round(float(np.max(out)), 1) if out else None,
    }


def clicks(y: np.ndarray, sr: int) -> int:
    d2 = np.abs(np.diff(y, 2))
    if not len(d2):  # a take of one or two samples has no step to be a click
        return 0
    w = max(1, min(int(0.02 * sr), len(d2)))  # (a take shorter than the 20 ms window: its whole length)
    loc = np.sqrt(np.convolve(d2**2, np.ones(w) / w, "same")) + 1e-5
    return int(((d2 > 10 * loc) & (d2 > 0.03)).sum())


# ---------------------------------------------------------------- the voice inside a mix
def clarity(clean: np.ndarray, mix: np.ndarray, sr: int) -> float:
    """STOI (Taal et al. 2011) with one-third-octave bands from 600 Hz (a high voice has nothing to hide
    below); 1 = every syllable's shape survives the mix."""
    k = min(len(clean), len(mix))
    x, y = (resample_poly(np.asarray(z[:k], float), 100, sr // 100) for z in (clean, mix))
    win = np.hanning(258)[1:-1]
    frames = lambda z: np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(z, 256)[::128] * win, 512)).T ** 2  # noqa: E731
    X, Y = frames(x), frames(y)
    energy = 10 * np.log10(X.sum(0) + 1e-12)
    f = np.fft.rfftfreq(512, 1e-4)
    bands = np.array(
        [(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6)) for c in 150 * 2 ** (np.arange(15) / 3)], float
    )[6:]
    Xb, Yb = np.sqrt(bands @ X), np.sqrt(bands @ Y)
    keep = energy > energy.max() - 40
    out = []
    for a in range(0, Xb.shape[1] - 30, 10):
        if keep[a : a + 30].mean() < 0.8:
            continue
        u, v = Xb[:, a : a + 30], Yb[:, a : a + 30]
        v = np.minimum(
            v * np.linalg.norm(u, axis=1, keepdims=True) / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9),
            u * (1 + 10 ** (15 / 20)),
        )
        u, v = u - u.mean(1, keepdims=True), v - v.mean(1, keepdims=True)
        out.append(np.mean((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)))
    return float(np.mean(out)) if out else 0.0
