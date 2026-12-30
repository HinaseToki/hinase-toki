"""A meter for sung takes (numpy only, no model): what a take measures, note by note, and one take against another.

    from hinase_toki import _measure as ms
    got = ms.measure(song.audio, song.plan, None, score)      # {"notes": [one dict a sung note], "take": {...}}
    ms.paired(ms.measure(styled...), ms.measure(plain...))    # the per-note differences' medians

The meter is independent of what makes the sound: it reads the audio, the pitch that was asked for (the plan's
f0, Hz per frame of 512 samples; without a plan the score's notes) and the phoneme times of the plan. The
harmonic part of the spectrum is what `_hn.harmonic_mask` keeps at that pitch. The noise is not what the mask
leaves (between close harmonics the mask never closes, and a 46 ms Hann window's side lobes lie only 30 to 50 dB
under a harmonic, so a clean voice would read as noisy): it is read from a second spectrum (93 ms, a
Blackman-Harris window), as the level of the bins 0.3 of the pitch or more away from every harmonic, taken to
lie under the harmonics too. Each of its frames is read along the pitch asked (laid out so that the pitch stands
still in it): over 93 ms a vibrato's upper harmonics would otherwise smear into those bins. Every measure is
checked in tests/test_measure.py on a signal with the value planted.

Levels are dB of the mean square (a full-scale sine reads -3.0). A note's measures are taken on its vowel, over
30-90 % of the note, unless said otherwise. With a plan the vowel ends where the plan says: the next note's
consonant lies inside the end of the note before it, and nothing of a vowel is read there or within 30 ms of
the consonants on either side (nor is a pitch). A note the plan whispers on purpose (`voi` of -10 or under: a
devoiced す) has no pitch, and none is read of it. Without a plan (a score alone) the vowel's end is not known and
the note's own 30-90 % is read, the consonant after it included.

Per note (`notes`; nan where a measure has nothing to read):
  presence     harmonic level at 2-5 kHz minus harmonic level under 1 kHz
  harm, noise  harmonic and noise level in `BANDS` (0.1-1, 1-2, 2-4, 4-8, 8-12 kHz)
  low          level under 250 Hz minus level at 250 Hz-1 kHz
  air          level at 6-12 kHz minus level under 1 kHz
  h1h2, h1a3   the first harmonic minus the second; minus the strongest harmonic at 2.5-3.5 kHz
  noise_hi     noise level at 2-8 kHz; `noise_rel`: that less the note's level (a take sung quieter holds as much
               less noise and is no less noisy: how noisy a way of singing is, is `noise_rel`)
  hnr, cpp     harmonics-to-noise ratio (the level less the noise, against the noise; read true from 5 to 40 dB)
               and cepstral peak prominence, on the note's longest steady stretch (the pitch moving under
               `STEADY`, 4 semitones a second) of 60 ms or more. Under 1 semitone a second, as first planned,
               a real plan's pitch leaves a steady stretch on 9 of bench A's 54 notes; under 4, on 36. A note
               with a vibrato has none.
  jitter, shimmer, sub, am    `roughness` of the note (moved here from hinase_toki.song.human); `sub` is read
               along the note's own pitch, so that a vibrato is no subharmonic
  level        the note's level; `asked`: the level the score asks of it (`dyn`)
  attack       a line's first note: ms the vowel takes from 10 % to 90 % of its level, counted from the level its
               own consonant leaves before it. Read from the area the rise leaves open under the level the vowel
               settles at (`onset`), not from where 90 % is first touched
  release      a line's last note: ms from 90 % down to 10 %
  release_fade a line's last note: dB its vowel's last 60 ms lie under its middle (30-60 % of it)
  scoop        cents the note comes in under where it settles; `glide`: it comes up from the note before it in
               the same line (then that way in is the way between the notes, and no scoop for `scoop_share`)
  vib          whether a vibrato was found; `vib_rate` Hz, `vib_cents` each way, `vib_delay` s into the note,
               `lvib` dB each way of the level at that rate; `vib_asked` when the caller asked one of the note.
               Looked for on notes of 0.5 s or more and on the notes asked; nan on the others. The way into
               the note (a scoop, the way up from the note before), the way out of it (a drop) and a turn
               inside it (a kobushi) are not read as a swing of it
  late         ms the vowel starts after the note's written start (from the plan's phoneme times; against the
               score as it was written when `grid` is given: a performance moves the notes it sings)
  high_ok      a note at A5 or above: whether the harmonics stand at the pitch asked (a comb, not a pitch
               tracker), and not an octave off; False when nothing was sung there
  off          cents the steady part sits from the note; an octave over or under reads +-1200 (`octaves`)
  placed       what the caller asked of this note (`asked`): "vib", "rough", a gesture's kind
  whispered    the note is whispered on purpose (`voi` of -10 dB or under: the devoice rule's す, or a person's). It
               has no harmonics, so nothing that reads the voice is read on it (`VOICED`), and its level is no part
               of the take's `level_sd`, `level_range` and `follows_res`: at 17 dB under the rest, three such notes
               of 54 made the plain voice's sd 4.0 dB where the sung notes' is 0.9

Of the take (`take`): the medians of the above, and `sibilance` (level at 5-10 kHz on s, sh, ts, ch), `level_sd`
and `level_range` (the notes' levels: sd and 10th to 90th percentile), `follows_res` (the median absolute rest of
sung against asked level), `loudness` (K-weighted, of the sung notes: LUFS without the gates) and `crest`,
`vib_recall` (of the notes a vibrato was asked of, the share it was found on) and `vib_share` (of all notes of
0.5 s or more), `scoop_share` (the share that come in 40 cents or more under, of the notes that do not come up
from the note before), `onset_sd` and `late` (line starts), `leaks` (as hinase_toki.song.audit counts them: a
breath the score writes is not a rest), `clicks` and `rest_noise`, `high_ok`.

Of two takes (`paired`): every number is a change, styled less plain, but `vib_recall` and `high_ok` (the styled
take's own). Each numeric note measure's median difference (a measure a style places on some notes, `vib_cents`,
`scoop`, `sub`, `am`, on the notes it was asked of; `late` on the line starts), the takes' own numbers as
differences, `formant` (how far the styled take's harmonic envelope lies up the frequency axis from the plain
one's, %; three pitches a vowel are enough), for the notes a gesture was asked of `gesture_gain` and `gesture_r`
(the sung pitch difference against the gesture asked; `asked_of` reads what was asked off the two plans) and, for
the notes made rough, `am_x` (how many times as much the level swings at 30-80 Hz as on the same notes plain).

The function `hnr` is the autocorrelation one `roughness` uses (it reads low past 25 dB); a note's `hnr` is the
spectral one above. While a take is measured it costs about 7 MB a second of audio over about 60 MB (a 25 s
bench take 0.3 GB, three minutes 1.3 GB at the peak): a whole song is better measured in parts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ._audio import HOP, SR, Array
from ._curves import LEAD
from ._finish import WHISPER
from ._hn import NFFT, harmonic_mask
from ._text import SUNG

__all__ = [
    "BANDS",
    "Span",
    "asked_of",
    "breaths",
    "clicks",
    "crest",
    "cycles",
    "formant_lag",
    "gesture",
    "gestures",
    "hnr",
    "lufs",
    "measure",
    "onset",
    "paired",
    "phones",
    "plan_f0",
    "rise",
    "roughness",
    "score_f0",
    "spans",
    "track",
    "vibrato",
]

BANDS = ((100.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 12000.0))
SIBILANTS = ("s", "sh", "ts", "ch")
THOP = 256  # samples between two values of the sung pitch `track` reads (5.8 ms)
HELD = 0.5  # a note this long (s) can carry a vibrato
SCOOP = 40.0  # cents under itself a note comes in to count as scooped
VIB_LEAST = 10.0  # cents each way: under it a wobble is not a vibrato
HIGH = 81  # A5: from here a pitch tracker is not trusted, the comb is
EDGE = 0.03  # s kept between what is read of a vowel and the consonants beside it (the noise is read over 93 ms)
STILL = 0.02  # a note whose level swings by less than this (a share) is still: what `am_x` is read against
RUNNING = 40.0  # cents between two values of the pitch (5.8 ms): faster is a way between notes, not a gesture
STEADY = 4.0  # semitones a second: a pitch that moves less is steady enough to read `hnr` and `cpp` on
NAN = float("nan")


# ---------------------------------------------------------------- roughness (moved from hinase_toki.song.human)
def _band(x: Array, sr: int, lo: float, hi: float) -> Array:
    """x with only lo..hi Hz left (a brick wall in the spectrum: for a stretch, not a stream)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    spec[(f < lo) | (f > hi)] = 0
    out: Array = np.fft.irfft(spec, len(x))
    return out


def cycles(x: Array, sr: int, f0: float) -> tuple[Array, Array]:
    """(period s, peak-to-peak level) of each cycle of a voiced stretch whose pitch is near f0: the cycles are cut at
    the rising zero crossings of its fundamental (0.6-1.6 f0)."""
    x = np.asarray(x, float)
    low = _band(x, sr, 0.6 * f0, 1.6 * f0)
    up = np.flatnonzero((low[:-1] < 0) & (low[1:] >= 0))
    if len(up) < 4:
        return np.zeros(0), np.zeros(0)
    at = up + low[up] / (low[up] - low[up + 1])  # where the line between the two samples crosses 0
    periods = np.diff(at) / sr
    body = _band(x, sr, 0.6 * f0, 5000.0)
    level = np.array([np.ptp(body[int(a) : int(b) + 1]) for a, b in zip(at, at[1:])])
    ok = (periods > 0.6 / f0) & (periods < 1.6 / f0)  # a crossing lost or doubled is not a cycle
    return periods[ok], level[ok]


def hnr(x: Array, sr: int, f0: float) -> float:
    """Harmonics-to-noise ratio (dB) of a voiced stretch: from the autocorrelation at one period, the window's own
    taken out (Boersma 1993), the median over windows of about six periods."""
    x = np.asarray(x, float)
    if not f0 > 0:
        return float("nan")
    period = sr / f0
    win = int(6 * period)
    if len(x) < win + 2 or win < 16:
        return float("nan")
    w = np.hanning(win)
    ww = np.correlate(w, w, "full")[win - 1 :]
    out = []
    for a in range(0, len(x) - win, max(1, win // 2)):
        seg = x[a : a + win]
        seg = (seg - seg.mean()) * w
        r = np.correlate(seg, seg, "full")[win - 1 :]
        if r[0] <= 1e-12:
            continue
        r = r[: win // 2] / r[0] / (ww[: win // 2] / ww[0])  # the half where the window still overlaps itself
        lo, hi = int(0.85 * period), min(int(1.15 * period) + 2, win // 2)
        peak = float(np.clip(r[lo:hi].max(), 1e-6, 1 - 1e-6))
        out.append(10 * np.log10(peak / (1 - peak)))
    return float(np.median(out)) if out else float("nan")


def _along_pitch(x: Array, sr: int, f0: float) -> Array:
    """x read along its own pitch, so that the pitch stands at f0 throughout: the slow movement of its cycles'
    length (a vibrato, a drift: what stays after a median over five cycles and a mean over 30 ms) is taken out
    by reading x faster or slower; what moves from one cycle to the next (jitter, a subharmonic) stays. x itself
    where its cycles cannot be read."""
    low = _band(x, sr, 0.6 * f0, 1.6 * f0)
    up = np.flatnonzero((low[:-1] < 0) & (low[1:] >= 0))
    if len(up) < 8:
        return x
    at = up + low[up] / (low[up] - low[up + 1])
    periods = np.diff(at) / sr
    ok = (periods > 0.6 / f0) & (periods < 1.6 / f0)
    if ok.sum() < 6:
        return x
    mid = 0.5 * (at[:-1] + at[1:])
    hz = 1.0 / np.interp(mid, mid[ok], periods[ok])
    pad = np.pad(hz, 2, mode="edge")
    hz = np.median(np.stack([pad[i : i + len(hz)] for i in range(5)]), axis=0)
    per_sample = np.interp(np.arange(len(x)), mid, hz)
    per_sample = _mean_over(per_sample, int(0.03 * sr))
    turns = np.concatenate([[0.0], np.cumsum(per_sample[:-1])]) / sr  # cycles sung up to each sample
    even = np.arange(0.0, turns[-1], f0 / sr)  # the same cycles at f0
    out: Array = np.interp(even, turns, x)
    return out


def roughness(audio: Array, start: float, end: float, sr: int, f0: float) -> dict[str, float]:
    """A voiced stretch (start..end s) measured: jitter (%, local: the mean change of the period from one cycle to
    the next against the mean period), shimmer (%, the same of the cycles' level), hnr (dB), modulation (the
    level's movement at 30-80 Hz against its mean, 0..1) and sub (dB: the energy halfway between the harmonics
    against the harmonics, read along the stretch's own pitch: a vibrato moves it by under 1 dB). f0: its pitch
    in Hz."""
    x = np.asarray(audio, float)[int(start * sr) : int(end * sr)]
    if not f0 > 0 or not np.isfinite(f0) or len(x) < int(8 * sr / f0):
        return {k: float("nan") for k in ("f0", "jitter", "shimmer", "hnr", "modulation", "sub")}
    periods, level = cycles(x, sr, f0)
    jitter = 100 * float(np.abs(np.diff(periods)).mean() / periods.mean()) if len(periods) > 3 else float("nan")
    shimmer = 100 * float(np.abs(np.diff(level)).mean() / level.mean()) if len(level) > 3 else float("nan")
    env = np.abs(x)
    k = max(1, int(sr / 400))
    env = np.convolve(env, np.ones(k) / k, "same")
    spec = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env))))
    f = np.fft.rfftfreq(len(env), 1 / sr)
    band = (f >= 30) & (f <= min(80.0, 0.45 * f0))
    modulation = float(2 * np.sqrt((spec[band] ** 2).sum()) / (np.hanning(len(env)).sum() * env.mean() + 1e-12))
    even = _along_pitch(x, sr, f0)  # a vibrato would carry the upper harmonics into the halfway bins
    full = np.abs(np.fft.rfft(even * np.hanning(len(even)))) ** 2
    ff = np.fft.rfftfreq(len(even), 1 / sr)
    k_max = int(min(4000.0, sr / 2 - f0) / f0)
    on = sum(full[np.abs(ff - k * f0) < 0.08 * f0].sum() for k in range(1, k_max + 1))
    half = sum(full[np.abs(ff - (k + 0.5) * f0) < 0.08 * f0].sum() for k in range(0, k_max))
    return {
        "f0": round(float(f0), 1),
        "jitter": round(jitter, 2),
        "shimmer": round(shimmer, 2),
        "hnr": round(hnr(x, sr, f0), 1),
        "modulation": round(modulation, 3),
        "sub": round(float(10 * np.log10((half + 1e-20) / (on + 1e-20))), 1),
    }


def clicks(y: Array, sr: int) -> int:
    """Samples that jump out of their surroundings (the second difference ten times its local level)."""
    d2 = np.abs(np.diff(y, 2))
    w = min(int(0.02 * sr), len(d2))
    if w < 1:
        return 0  # too short to hold a jump
    loc = np.sqrt(np.convolve(d2**2, np.ones(w) / w, "same")) + 1e-5
    return int(((d2 > 10 * loc) & (d2 > 0.03)).sum())


# ---------------------------------------------------------------- what was asked: notes, phonemes, pitch
@dataclass(frozen=True)
class Span:
    """A sung note of the score in seconds. vowel: where its vowel starts (the plan's phoneme time; the note's
    start without a plan). first, last: it starts, ends a line. asked: the level its `dyn` asks, dB.
    vowel_end: where the vowel ends, when the plan says (the next note's consonant lies inside the end of this
    note); None: not known, the note's end is taken. grid: where the note starts as it was written, when the
    score is a performed one (`late` is read against it); None: its own start. whispered: it is whispered on
    purpose (`voi` of `WHISPER` or under, the plan's when there is one: the devoice rule's are only in it)."""

    index: int  # its place in the score
    start: float
    end: float
    midi: int
    lyric: str
    vowel: float
    first: bool
    last: bool
    asked: float
    sound: str = ""  # its vowel (the plan's phoneme; the lyric without a plan)
    vowel_end: float | None = None
    grid: float | None = None
    whispered: bool = False


def _whispers(plan: Any) -> list[bool]:
    """Of each sung note of a song's plan, in order: whether it is whispered on purpose."""
    inner = [getattr(p, "_plan", None) for p in getattr(plan, "phrases", None) or []]
    return [float(n.expr.get("voi", 0.0)) <= WHISPER for p in inner if p is not None for n in p.notes if n.sung]


def phones(plan: Any) -> list[tuple[str, float, float, int]]:
    """(phoneme, start s, end s, the place among the song's sung notes of its note or -1) of a song's plan."""
    from ._voice import PAD

    out: list[tuple[str, float, float, int]] = []
    count = 0
    for p in getattr(plan, "phrases", None) or []:
        inner = getattr(p, "_plan", None)
        if inner is None:
            continue
        place = {}
        for i, n in enumerate(inner.notes):
            if n.sung:
                place[i] = count
                count += 1
        at = float(p.start) - PAD
        for ph, d, k in zip(inner.ph, inner.durs, inner.ph_note):
            out.append((ph, at, at + d * HOP / SR, place.get(int(k), -1)))
            at += d * HOP / SR
    return out


def spans(score: Any, plan: Any = None, grid: Any = None) -> list[Span]:
    """Every sung note of the score (a hinase_toki.Score), with its vowel's start and end from the plan when one
    is given and holds the same sung notes. grid: the score as it was written, when `score` is the performed one
    and holds the same sung notes: each note's `grid` is its written start."""
    rows = []
    beat = 0.0
    for i, n in enumerate(score):
        sung = n.midi is not None and n.lyric not in ("", "AP")
        rows.append((i, score.time_at(beat), score.time_at(beat + n.beats), n, sung))
        beat += n.beats
    count = sum(r[4] for r in rows)
    vowel: dict[int, float] = {}
    until: dict[int, float] = {}
    sound: dict[int, str] = {}
    for ph, a, e, k in phones(plan) if plan is not None else []:
        if k < 0 or ph not in SUNG:
            continue
        if k not in vowel:
            vowel[k], until[k], sound[k] = a, e, ph
        elif abs(a - until[k]) < 1e-6:  # the note's sung phonemes go on (a vowel, then ん)
            until[k] = e
    if vowel and max(vowel) >= count:  # the plan is of another score
        vowel = {}
    written = [n.start for n in spans(grid)] if grid is not None else []
    if len(written) != count:  # the written score holds other notes: nothing to read against
        written = []
    whispers = _whispers(plan) if vowel else []
    out = []
    k = 0
    for j, (i, a, e, n, sung) in enumerate(rows):
        if not sung:
            continue
        starts = min(max(vowel.get(k, a), a - 0.2), e - 0.01)
        out.append(
            Span(
                index=i,
                start=a,
                end=e,
                midi=int(n.midi),
                lyric=n.lyric,
                vowel=starts,
                first=j == 0 or not rows[j - 1][4],
                last=j == len(rows) - 1 or not rows[j + 1][4],
                asked=float(n.expr.get("dyn", 0.0)),
                sound=sound.get(k, n.lyric) if vowel else n.lyric,
                vowel_end=max(until[k], starts + 0.01) if vowel and k in until else None,
                grid=written[k] if written else None,
                whispered=whispers[k] if k < len(whispers) else float(n.expr.get("voi", 0.0)) <= WHISPER,
            )
        )
        k += 1
    return out


def breaths(score: Any) -> list[tuple[float, float]]:
    """(start s, end s) of every breath the score writes (its AP notes)."""
    out, beat = [], 0.0
    for n in score if score is not None else []:
        if n.lyric == "AP":
            out.append((float(score.time_at(beat)), float(score.time_at(beat + n.beats))))
        beat += n.beats
    return out


def plan_f0(plan: Any, seconds: float) -> Array:
    """Hz per frame (HOP samples; frame i is the samples from i * HOP on) of a song's plan, 0 outside its phrases
    and on rests, breaths and closures. A phrase starts where it starts, not on a frame: its pitch is read at the
    frames' middles."""
    from ._voice import PAD

    out = np.zeros(int(np.ceil(seconds * SR / HOP)) + 1)
    middle = (np.arange(len(out)) + 0.5) * HOP / SR
    for p in getattr(plan, "phrases", None) or []:
        inner = getattr(p, "_plan", None)
        if inner is None:
            continue
        pitch = np.asarray(inner.pitch[0], float)
        on = np.repeat([ph not in ("AP", "SP", "cl") for ph in inner.ph], inner.durs)[: len(pitch)]
        on = np.pad(on, (0, len(pitch) - len(on)))
        at = (middle - (float(p.start) - PAD)) * SR / HOP - 0.5  # in the phrase's own frames
        inside = (at > -0.5) & (at < len(pitch) - 0.5)
        if not inside.any() or not len(pitch):
            continue
        near = np.clip(np.round(at[inside]).astype(int), 0, len(pitch) - 1)
        midi = np.interp(at[inside], np.arange(len(pitch)), pitch)
        hz = np.where(on[near], 440.0 * np.power(2.0, (midi - 69.0) / 12.0), 0.0)
        out[inside] = np.where(hz > 0, hz, out[inside])
    return out


def score_f0(notes: Sequence[Span], seconds: float) -> Array:
    """Hz per frame from the notes alone: each note flat on its pitch."""
    out = np.zeros(int(np.ceil(seconds * SR / HOP)) + 1)
    for n in notes:
        out[int(n.start * SR / HOP) : int(np.ceil(n.end * SR / HOP))] = 440.0 * 2.0 ** ((n.midi - 69) / 12)
    return out


def asked_of(score: Any, plan: Any, plain_plan: Any, seconds: float) -> dict[int, dict[str, Any]]:
    """What a performed score asks that the meter reads against (`measure`'s `asked`), by a note's place: its
    vibrato (`vib`, the rate), that it was made rough (`rough`) and its gestures (`gesture`: a scoop at its start, a
    drop at its end, or both), each as the pitch asked of the styled take less the plain take's, over the 0.3 s the
    gesture lies in, where neither pitch runs from one note to the next (there the two takes differ by when they
    change notes, and a pitch read over 23 ms says little). A drop is what either revision of the engine writes at a
    line's end: `fall` (semitones) or `drop` (cents). plan, plain_plan: the two takes' plans; seconds: the longer
    take's length."""
    styled, plain = plan_f0(plan, seconds), plan_f0(plain_plan, seconds)
    theirs = spans(score, plain_plan)
    out: dict[int, dict[str, Any]] = {}
    for k, n in enumerate(spans(score, plan)):
        expr = score[n.index].expr
        want: dict[str, Any] = {}
        if expr.get("vib", 0) > 0:
            want["vib"] = {"rate": float(expr["vib_rate"]) if expr.get("vib_rate") else None}
        if expr.get("rough", 0) > 0:
            want["rough"] = True
        kinds = ["scoop"] if expr.get("scoop", 0) > 0 else []
        if expr.get("fall", 0) > 0 or expr.get("drop", 0) > 0:
            kinds.append("drop")
        if kinds and k < len(theirs):
            count = int((n.end - n.start) * SR / THOP) + 1
            at = (int(n.start * SR / THOP) + np.arange(count) + 0.5) * THOP / SR  # where the trace is read
            mine = np.interp(at * SR / HOP - 0.5, np.arange(len(styled)), styled)
            base = np.interp(at - n.start + theirs[k].start, (np.arange(len(plain)) + 0.5) * HOP / SR, plain)
            with np.errstate(divide="ignore", invalid="ignore"):
                cents = np.where((mine > 0) & (base > 0), 1200 * np.log2(mine / np.maximum(base, 1e-9)), 0.0)
            still = np.ones(count, bool)
            for hz in (mine, base):  # not where either pitch runs (the way in from the note before)
                with np.errstate(divide="ignore", invalid="ignore"):
                    line = np.where(hz > 0, 1200 * np.log2(np.maximum(hz, 1e-9)), np.nan)
                step = np.abs(np.diff(line, prepend=line[:1]))
                still &= np.maximum(step, np.r_[step[1:], step[-1:]]) <= RUNNING
            middle = 0.5 * (n.start + n.end)
            asked: list[dict[str, Any]] = []
            for kind in kinds:
                inside = at - n.start <= 0.3 if kind == "scoop" else n.end - at <= 0.3
                if len(kinds) == 2:  # each its own half of a short note
                    inside = inside & ((at < middle) if kind == "scoop" else (at >= middle))
                asked.append({"kind": kind, "cents": np.where(still & inside, cents, 0.0)})
                if kind == "drop":
                    asked[-1]["anchor"] = "end"
            want["gesture"] = asked[0] if len(asked) == 1 else asked
        if want:
            out[n.index] = want
    return out


def gestures(note: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The gestures asked of a note (`gesture`: none, one mapping or several), as a list."""
    want = note.get("gesture")
    if isinstance(want, Mapping):
        return [want]
    return [g for g in want if isinstance(g, Mapping)] if isinstance(want, (list, tuple)) else []


# ---------------------------------------------------------------- spectra
FINE = 4096  # the window the noise is read with: long, and one whose side lobes lie 92 dB down


def _stft_power(
    y: Array, nfft: int, hop: int, pad_to: int | None = None, steep: bool = False, part: tuple[int, int] | None = None
) -> Array:
    """[frames, bins] power, frame i centred at (i + 0.5) * hop, scaled so that a band's sum is its mean square.
    steep: a Blackman-Harris window in place of the Hann one. part: only the frames from, to."""
    win = np.hanning(nfft + 1)[:-1]
    if steep:
        k = 2 * np.pi * np.arange(nfft) / nfft
        win = 0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)
    frames = len(y) // hop + 1
    lead = nfft // 2 - hop // 2
    x = np.pad(np.asarray(y, float), (lead, max(0, (frames - 1) * hop + nfft - lead - len(y))))
    seg = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop][:frames]
    if part is not None:
        seg = seg[part[0] : part[1]]
    size = pad_to or nfft
    scale = 2.0 / (nfft * float((win**2).sum())) * (nfft / size)  # as many more bins share the same power
    out: Array = np.empty((len(seg), size // 2 + 1))
    for lo in range(0, len(seg), 512):  # a part at a time: the windowed frames of a long take are not held at once
        out[lo : lo + 512] = np.abs(np.fft.rfft(seg[lo : lo + 512] * win, size, axis=1)) ** 2 * scale
    return out


def _fine_power(y: Array, hz: Array) -> Array:
    """[frames, FINE // 2 + 1] the spectrum the noise is read from (a Blackman-Harris window of FINE samples,
    scaled as `_stft_power`), each frame read along its own pitch: before the transform the frame is laid out so
    that the pitch asked (hz, per frame of HOP) stands still at the frame's own value. Over 93 ms the upper
    harmonics of a vibrato would otherwise smear into the bins between them and be read as noise. A frame where
    hz is 0 stays 0: nothing is read there."""
    y = np.asarray(y, float)
    frames = len(hz)
    out = np.zeros((frames, FINE // 2 + 1))
    on = np.flatnonzero(hz > 0)
    if not len(on):
        return out
    k = 2 * np.pi * np.arange(FINE) / FINE
    win = 0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)
    scale = 2.0 / (FINE * float((win**2).sum()))
    steps = (np.arange(FINE) - FINE // 2).astype(float)
    centres = (np.arange(frames) + 0.5) * HOP
    room = 2 * FINE  # samples kept on both sides of a part: a frame reaches FINE each way, the rest is margin
    for lo in range(0, len(on), 256):  # a part at a time: four times its samples are held
        rows = on[lo : lo + 256]
        a = int(centres[rows[0]]) - room
        b = int(centres[rows[-1]]) + room
        part = np.zeros(b - a)
        src_lo, src_hi = max(a, 0), min(b, len(y))
        if src_hi > src_lo:
            part[src_lo - a : src_hi - a] = y[src_lo:src_hi]
        spec = np.fft.rfft(part)
        fine = np.fft.irfft(np.concatenate([spec, np.zeros(2 * len(part) - len(spec) + 1)]), 4 * len(part)) * 4
        at = np.arange(a, b)
        pitch = _smooth_pitch(hz, at)
        phase = np.concatenate([[0.0], np.cumsum(pitch)])[:-1]  # cycles * SR up to each sample
        seg = np.empty((len(rows), FINE))
        for r, i in enumerate(rows):
            c = int(centres[i]) - a
            near = slice(c - FINE, c + FINE)
            where = np.interp(phase[c] + steps * hz[i], phase[near], np.arange(c - FINE, c + FINE, dtype=float)) * 4
            i0 = np.clip(where.astype(int), 0, len(fine) - 2)
            w = where - i0
            seg[r] = fine[i0] * (1 - w) + fine[i0 + 1] * w
        out[rows] = np.abs(np.fft.rfft(seg * win, axis=1)) ** 2 * scale
    return out


def _db(power: Any) -> float:
    return float(10 * np.log10(np.maximum(power, 1e-20)))


def _smooth_pitch(hz: Array, at: Array) -> Array:
    """The pitch (Hz per frame of HOP, 0: none) at the samples `at`: a smooth curve through the frames' values
    where four frames in a row hold one (a line between the frames bends at every frame, and that bend, 86 times
    a second, would stand beside every harmonic as noise), a line where fewer do, held past the first and last."""
    on = np.flatnonzero(hz > 0)
    centres = (np.arange(len(hz)) + 0.5) * HOP
    out: Array = np.interp(at, centres[on], np.log(hz[on]))
    pos = np.asarray(at, float) / HOP - 0.5
    i = np.floor(pos).astype(int)
    ok = (i >= 1) & (i + 2 < len(hz))
    j = np.where(ok, i, 1)
    if len(hz) >= 4:
        with np.errstate(divide="ignore"):
            logs = np.log(hz)
        ok &= (hz[j - 1] > 0) & (hz[j] > 0) & (hz[j + 1] > 0) & (hz[j + 2] > 0)
        u = (pos - j)[ok]
        a, b, c, d = (logs[j[ok] + k] for k in (-1, 0, 1, 2))
        out[ok] = b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))
    return np.exp(out)


def _lobes(power: Array, f0: Array, sr: int, top: float = 5000.0, most: int = 24) -> Array:
    """[frames, most] the power of each harmonic of f0 (its lobe summed), 0 past `top` Hz or where f0 is 0."""
    bins = power.shape[1]
    width = sr / (2 * (bins - 1))
    hz = np.asarray(f0, float)
    out = np.zeros((len(hz), most))
    csum = np.concatenate([np.zeros((len(hz), 1)), np.cumsum(power, axis=1)], axis=1)
    rows = np.arange(len(hz))
    for k in range(1, most + 1):
        mid = k * hz
        half = np.minimum(np.maximum(2.5 * width, 2.0 * width + 0.03 * mid), 0.45 * np.maximum(hz, 1.0))
        lo = np.clip(np.round((mid - half) / width).astype(int), 0, bins - 1)
        hi = np.clip(np.round((mid + half) / width).astype(int) + 1, 0, bins)
        got = csum[rows, hi] - csum[rows, lo]
        out[:, k - 1] = np.where((hz > 0) & (mid <= top), got, 0.0)
    return out


def _steady(f0: Array, lo: int, hi: int, least: int) -> tuple[int, int] | None:
    """The longest run of frames in lo..hi whose pitch moves under `STEADY` semitones a second, when `least` or
    longer."""
    hz = np.asarray(f0[lo:hi], float)
    if len(hz) < 2:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        st = 12 * np.log2(np.where(hz > 0, hz, np.nan))
    slope = np.abs(np.gradient(st)) * SR / HOP
    ok = np.isfinite(slope) & (slope < STEADY)
    best, start = (0, 0), None
    for i, on in enumerate(np.r_[ok, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return (lo + best[0], lo + best[1]) if best[1] - best[0] >= least else None


def _cpp(y: Array, sr: int, f0: float) -> float:
    """Cepstral peak prominence (dB) of a steady voiced stretch: the cepstrum's peak at the pitch period over the
    line fitted through the cepstrum from 1 ms on, the median over 46 ms windows."""
    n = 2048
    if len(y) < n or not f0 > 0:
        return NAN
    seg = np.lib.stride_tricks.sliding_window_view(np.asarray(y, float), n)[:: n // 4]
    logs = 20 * np.log10(np.abs(np.fft.rfft(seg * np.hanning(n), axis=1)) + 1e-9)
    ceps = np.abs(np.fft.irfft(logs, axis=1))[:, : n // 2]
    q = np.arange(n // 2) / sr
    fit = (q >= 0.001) & (q <= 0.02)
    near = np.flatnonzero((q >= 0.85 / f0) & (q <= 1.15 / f0))
    if not len(near) or near[-1] >= n // 2 or fit.sum() < 8:
        return NAN
    out = []
    for c in ceps:
        peak = near[int(np.argmax(c[near]))]
        slope, base = np.polyfit(q[fit], c[fit], 1)
        out.append(20 * np.log10(max(c[peak], 1e-9) / max(slope * q[peak] + base, 1e-9)))
    return float(np.median(out))


# ---------------------------------------------------------------- loudness
def lufs(y: Array, sr: int = SR, on: Array | None = None) -> float:
    """K-weighted loudness (ITU-R BS.1770 weighting, LUFS) of the samples where `on` is set (all of them without
    it): no gates, so that it is the loudness of the sung notes and of nothing else."""
    x = np.asarray(y, float)
    if not len(x):
        return NAN
    size = 1 << (len(x) - 1).bit_length()  # a fast length; the zeros after the take add nothing to it
    f = np.fft.rfftfreq(size, 1 / sr)
    z = np.exp(-2j * np.pi * f / sr)

    def biquad(b: tuple[float, float, float], a: tuple[float, float, float]) -> Array:
        got: Array = (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
        return got

    amp = 10 ** (4.0 / 40)  # a 4 dB shelf from 1.5 kHz, then a high-pass at 38 Hz
    w0 = 2 * np.pi * 1500.0 / sr
    cs, al = np.cos(w0), np.sin(w0) / (2 * 0.7071752369554193)
    root = 2 * np.sqrt(amp) * al
    shelf = biquad(
        (amp * ((amp + 1) + (amp - 1) * cs + root), -2 * amp * ((amp - 1) + (amp + 1) * cs),
         amp * ((amp + 1) + (amp - 1) * cs - root)),
        ((amp + 1) - (amp - 1) * cs + root, 2 * ((amp - 1) - (amp + 1) * cs), (amp + 1) - (amp - 1) * cs - root),
    )  # fmt: skip
    w0 = 2 * np.pi * 38.13547087602444 / sr
    cs, al = np.cos(w0), np.sin(w0) / (2 * 0.5003270373238773)
    high = biquad(((1 + cs) / 2, -(1 + cs), (1 + cs) / 2), (1 + al, -2 * cs, 1 - al))
    weighted = np.fft.irfft(np.fft.rfft(x, size) * shelf * high, size)[: len(x)]
    if on is not None:
        mask = np.zeros(len(weighted), bool)
        given = np.asarray(on, bool).reshape(-1)[: len(weighted)]
        mask[: len(given)] = given
        weighted = weighted[mask]
    if not len(weighted):
        return NAN
    return float(-0.691 + 10 * np.log10(np.mean(weighted**2) + 1e-20))


def crest(y: Array, notes: Sequence[Span]) -> float:
    """The peak over the level (dB) of what is sung: the samples inside the notes."""
    sung = np.asarray(y, float)[_inside(notes, len(y))]
    return _db(np.max(np.abs(sung)) ** 2) - _db(np.mean(sung**2)) if len(sung) and np.any(sung) else NAN


def _inside(notes: Sequence[Span], count: int) -> Array:
    """Of `count` samples: which lie in a note."""
    on = np.zeros(count, bool)
    for n in notes:
        on[max(int(n.start * SR), 0) : max(int(n.end * SR), 0)] = True
    return on


# ---------------------------------------------------------------- the level's rise and fall
def _envelope(y: Array, sr: int, f0: float) -> Array:
    """The level (amplitude) once a millisecond: the root mean square over one pitch period, which the harmonics
    leave no ripple in."""
    period = max(8, int(round(sr / max(f0, 40.0))))
    sq = np.concatenate([[0.0], np.cumsum(np.asarray(y, float) ** 2)])
    at = (np.arange(int(len(y) * 1000 / sr)) * sr / 1000).astype(int)
    lo, hi = np.clip(at - period // 2, 0, len(y)), np.clip(at - period // 2 + period, 0, len(y))
    out: Array = np.sqrt((sq[hi] - sq[lo]) / period)
    return out


def _crossing(env: Array, i: int, level: float) -> float:
    """Where between values i and i + 1 of env the level is crossed."""
    if i + 1 >= len(env) or env[i + 1] == env[i]:
        return float(i)
    return i + float(np.clip((level - env[i]) / (env[i + 1] - env[i]), 0.0, 1.0))


def rise(y: Array, sr: int, f0: float, start: float, end: float, falling: bool = False) -> float:
    """ms the level takes from 10 % to 90 % of what it reaches between start and end (s); falling: from 90 % down
    to 10 %, read from the end. The level is read once a millisecond over one period of f0."""
    a, b = max(0, int(start * sr)), min(len(y), int(end * sr))
    if b - a < int(0.02 * sr) or not f0 > 0:
        return NAN
    env = _envelope(np.asarray(y, float)[a:b], sr, f0)
    if falling:
        env = env[::-1]
    if not len(env) or env.max() <= 1e-7:
        return NAN
    top = float(np.percentile(env, 95))
    over = np.flatnonzero(env >= 0.9 * top)
    if not len(over):
        return NAN
    hi = int(over[0])
    under = np.flatnonzero(env[: hi + 1] <= 0.1 * top)
    if not len(under):
        return NAN  # the stretch starts inside the sound: no rise to read
    lo = int(under[-1])
    return _crossing(env, hi - 1, 0.9 * top) - _crossing(env, lo, 0.1 * top) if hi > lo else 0.0


NEAR_TOP = 0.89  # of the level a vowel settles at (1 dB under it): what lies above counts as risen
SETTLED = (0.08, 0.25)  # s after a vowel's start: where the level it settles at is read


def onset(y: Array, sr: int, f0: float, start: float, end: float) -> float:
    """ms the level of what starts at `start` (s; a vowel) and is over at `end` takes from 10 % to 90 % of the
    level it settles at (the median over `SETTLED`), nan where it stands there already or never comes up.

    What sounds before it (its consonant) is no part of it: the level's lowest point from there on, before it has
    risen, is the floor the rise is counted from; where the level falls steadily to before `start` (the sound
    began early), the floor is followed back down.

    The time is not read off where 90 % is first touched. A sung vowel often starts with a short swell to about
    where it settles, dips by a dB or two and comes up again: whether that first swell touches 90 % turns on a
    few tenths of a dB and moves such a reading from 8 to 160 ms (the same syllable of one take, sung three
    times). Read instead is the area the rise leaves open under `NEAR_TOP`, from the 10 % on, given as the time of
    the straight ramp that leaves as much: a straight ramp reads 0.8 of its length, a dip of a dB nothing, and a
    note that comes in 6 dB under itself for 60 ms the part of it that is missing."""
    y = np.asarray(y, float)
    a, b = max(0, int((start - 0.06) * sr)), min(len(y), int(end * sr))
    if b - a < int(0.02 * sr) or not f0 > 0:
        return NAN
    env = _envelope(y[a:b], sr, f0)
    zero = (start - a / sr) * 1000  # the start among the values, one a ms
    till = min(len(env), int(zero + 1000 * SETTLED[1]))
    since = min(int(zero + 1000 * SETTLED[0]), till - 30)  # of a short vowel: its last 30 ms
    first = int(np.clip(round(zero) - 12, 0, max(len(env) - 1, 0)))
    if since <= first:
        return NAN
    top = float(np.median(env[since:till]))
    over = np.flatnonzero(env[first:till] >= NEAR_TOP * top)
    if top <= 1e-7 or not len(over):
        return NAN
    up = first + int(over[0])
    low = first + int(np.argmin(env[first : up + 1]))
    while low > 0 and env[low - 1] < env[low]:
        low -= 1
    floor = float(env[low])
    if floor >= 0.5 * top:
        return NAN  # the level stands there already: no rise to read
    share = (env[low:till] - floor) / (top - floor)
    begun = int(np.flatnonzero(share[: up - low + 1] <= 0.1)[-1])
    part = _crossing(share, begun, 0.1) - begun  # of the first ms: what lies before the 10 %
    left = np.maximum(0.0, 1.0 - share[begun:] / NEAR_TOP)
    area = float(left.sum()) - 0.5 * float(left[0]) - part * float(left[0])  # a trapezium a ms
    return max(0.0, area) * 0.8 / ((NEAR_TOP - 0.1) ** 2 / (2 * NEAR_TOP))


# ---------------------------------------------------------------- the sung pitch
def track(y: Array, guide: Array, sr: int = SR) -> tuple[Array, Array, Array]:
    """The pitch that was sung, read beside the pitch that was asked: (Hz, share, level dB) every THOP samples
    (value i at (i + 0.5) * THOP). guide: Hz per frame of HOP samples (0: nothing sung). The pitch is searched
    within 450 cents of the guide as the comb of harmonics that holds most of the spectrum, then read from the
    harmonics' own peaks; share is the part of the level under 5 kHz that stands on that comb. nan where the guide
    is 0 or the take is silent. A voice an octave over or under what was asked fills the same comb: `octaves`
    tells them apart (where it says an octave under, share counts what stands halfway between the teeth too)."""
    hz, share, level, _leap = _track(y, guide, sr)
    return hz, share, level


def octaves(y: Array, guide: Array, sr: int = SR) -> Array:
    """Beside `track`, value for value: +1 where the voice stands an octave over the pitch `track` reads (the
    comb's odd harmonics are empty: 20 dB under the even ones), -1 where it stands an octave under (as much
    level halfway between the comb's teeth as on them), else 0."""
    return _track(y, guide, sr)[3]


def _track(y: Array, guide: Array, sr: int) -> tuple[Array, Array, Array, Array]:
    y = np.asarray(y, float)
    frames = len(y) // THOP + 1
    at = (np.arange(frames) + 0.5) * THOP / HOP - 0.5  # in guide frames
    gd = np.asarray(guide, float)
    if not len(gd):
        gd = np.zeros(1)
    idx = np.clip(np.round(at).astype(int), 0, len(gd) - 1)
    near = gd[idx]
    lo_i, hi_i = np.clip(np.floor(at).astype(int), 0, len(gd) - 1), np.clip(np.ceil(at).astype(int), 0, len(gd) - 1)
    both = (gd[lo_i] > 0) & (gd[hi_i] > 0)
    fr = at - np.floor(at)
    with np.errstate(divide="ignore"):
        mid = np.exp((1 - fr) * np.log(np.maximum(gd[lo_i], 1e-9)) + fr * np.log(np.maximum(gd[hi_i], 1e-9)))
    want = np.where(both, mid, near)
    hz, share, level = np.full(frames, np.nan), np.zeros(frames), np.full(frames, -120.0)
    leap = np.zeros(frames, int)
    size, step = 8192, 512
    for nfft, pick in ((1024, want >= 200.0), (2048, (want > 0) & (want < 200.0))):
        for lo in range(0, frames if pick.any() else 0, step):  # a part at a time: a long take stays in memory
            some = np.flatnonzero(pick[lo : lo + step])
            if not len(some):
                continue
            power = _stft_power(y, nfft, THOP, size, part=(lo, min(lo + step, frames)))
            hz[lo + some], share[lo + some], level[lo + some], leap[lo + some] = _comb(power[some], want[lo + some], sr)
    hz[level < -70.0] = np.nan
    return hz, share, level, leap


def _comb(power: Array, want: Array, sr: int) -> tuple[Array, Array, Array, Array]:
    bins = power.shape[1]
    width = sr / (2 * (bins - 1))
    mag = np.sqrt(power)
    rows = np.arange(len(want))
    count = np.clip((5000.0 / np.maximum(want * 1.3, 1.0)).astype(int), 1, 10)
    steps = np.arange(-450.0, 451.0, 10.0)
    score = np.zeros((len(want), len(steps)))
    for j, c in enumerate(steps):
        f = want * 2.0 ** (c / 1200.0)
        for k in range(1, 11):
            pos = np.clip(k * f / width, 0, bins - 2)
            i0 = pos.astype(int)
            w = pos - i0
            score[:, j] += np.where(k <= count, mag[rows, i0] * (1 - w) + mag[rows, i0 + 1] * w, 0.0)
    best = want * 2.0 ** (steps[np.argmax(score, axis=1)] / 1200.0)
    num, den, comb = np.zeros(len(want)), np.zeros(len(want)), np.zeros(len(want))
    reach = np.arange(-4, 5)
    for k in range(1, 11):
        centre = np.clip(np.round(k * best / width).astype(int), 5, bins - 6)
        near = mag[rows[:, None], centre[:, None] + reach[None, :]]
        top = centre + reach[np.argmax(near, axis=1)]
        a, b, c = (np.log(mag[rows, top + d] + 1e-12) for d in (-1, 0, 1))
        bend = a - 2 * b + c
        shift = np.where(np.abs(bend) > 1e-12, 0.5 * (a - c) / np.where(bend == 0, 1.0, bend), 0.0)
        f_k = (top + np.clip(shift, -1, 1)) * width / k
        weight = np.where((k <= count) & (np.abs(1200 * np.log2(np.maximum(f_k, 1e-9) / best)) < 60), mag[rows, top], 0)
        num += weight * f_k
        den += weight
        around = np.clip(top[:, None] + np.arange(-8, 9)[None, :], 0, bins - 1)
        comb += np.where(k <= count, power[rows[:, None], around].sum(axis=1), 0.0)
    f = np.arange(bins) * width
    total = power[:, (f >= 50) & (f <= 5000 * 1.3)].sum(axis=1)
    hz = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    share = np.clip(comb / np.maximum(total, 1e-20), 0.0, 1.0)
    level = 10 * np.log10(np.maximum(power.sum(axis=1), 1e-20))
    csum = np.concatenate([np.zeros((len(want), 1)), np.cumsum(power, axis=1)], axis=1)
    half = np.clip((0.15 * best / width).astype(int), 1, 8)

    def at(times: float) -> Array:
        """The power around `times` the pitch found (0 where that lies past the spectrum)."""
        mid = np.round(times * best / width).astype(int)
        lo, hi = np.clip(mid - half, 0, bins - 1), np.clip(mid + half + 1, 0, bins)
        got: Array = np.where(times * best < 0.45 * sr, csum[rows, hi] - csum[rows, lo], 0.0)
        return got

    odd, even = at(1.0) + at(3.0), at(2.0) + at(4.0)
    between = at(0.5) + at(1.5) + at(2.5) + at(3.5)
    leap = np.where((even > 0) & (odd < 0.01 * even), 1, np.where(between > 0.5 * (odd + even), -1, 0))
    # an octave under, half of the voice stands between the teeth: its share is counted with them
    under = sum(np.where(k <= count, at(k - 0.5), 0.0) for k in range(1, 11))
    share = np.where(leap < 0, np.clip((comb + under) / np.maximum(total, 1e-20), 0.0, 1.0), share)
    return hz, share, level, leap


def vibrato(
    cents: Array, hop: float = THOP / SR, rate: float | None = None, level: Array | None = None
) -> dict[str, Any]:
    """The vibrato of a note's sung pitch (cents, a value every `hop` s; nan where nothing was read): the sine
    that fits it best, at the rate asked (searched within 1.5 Hz of it; 4 to 8 Hz without one). Returns `vib`
    (found: 10 cents or more each way over a cycle and a half or more, and what it runs over mostly that one
    sine), `vib_rate` (Hz), `vib_cents` (each way, where it has grown), `vib_delay` (s from the first value to
    where it reaches half of that) and `lvib` (dB each way the level moves at that rate; `level`: dB at the same
    times).

    What is fitted is the note as a style lays it: a slow curve (where the pitch stays, and its drift) and a
    sine that sets in at some time, grows over some time and may fade at the note's end; the rate, the three
    times and the extent are the ones that leave the least. The fit is a robust one (`_fits`), so what is no
    part of that picture (the way in of a scoop, the way out of a drop, a turn inside the note) is left out of
    it and not read as swing. Without a vibrato found, `vib_cents` is the swing of a sine over the whole note."""
    none = {"vib": False, "vib_rate": NAN, "vib_cents": NAN, "vib_delay": NAN, "lvib": NAN}
    x = np.asarray(cents, float)
    ok = np.isfinite(x)
    if ok.sum() * hop < 0.3:
        return none
    if rate is not None and not (np.isfinite(rate) and rate > 0):
        rate = None  # not a rate: searched as if none was asked
    if rate is not None and rate * hop > 0.25:
        return none  # under four values to a cycle: no such swing can be read off these values
    t = (np.arange(len(x)) * hop)[ok]
    x = x[ok]
    t0, t1 = float(t[0]), float(t[-1])
    centre = rate or 5.5
    low = max(3.0, centre - 1.5) if centre >= 3.0 else max(0.5, centre - 1.5)
    low, high = (low, centre + 1.5) if rate else (4.0, 8.0)
    # every rate, with every time the vibrato may set in and end at that leaves a cycle and a half of it (coarsely:
    # on every second value); then finer around the best of them, with every way it may grow and fade
    rates = np.arange(low, high + 1e-9, 0.1)
    step = max(0.06, (t1 - t0) / 40)  # of a note longer than 2.4 s: no more than 40 times
    sets_in = np.arange(t0, max(t1 - 1.5 / high, t0) + 1e-9, step)
    f, d, r, e = (
        a.ravel() for a in np.meshgrid(rates, sets_in, np.array([0.02, 0.3]), t1 - np.array([0.0, 0.2]), indexing="ij")
    )
    keep = ((e - d) * f >= 1.5 - 1e-9) | ((d == t0) & (e == t1))  # the whole note stays in, however short
    f, d, r, e = f[keep], d[keep], r[keep], e[keep]
    fit = _fits(t[::2], x[::2], f, d, r, e, np.zeros(len(f)), steps=8, starts=(False,))
    order = np.argsort(fit.cost)
    picked: list[int] = []  # the best of them, and the next two that are another rate, start or end
    for k in order:
        if all(abs(f[k] - f[j]) > 0.15 or abs(d[k] - d[j]) > 1.5 * step or e[k] != e[j] for j in picked):
            picked.append(int(k))
        if len(picked) == CLOSER:
            break
    grows = np.array([0.02, 0.1, 0.2, 0.35, 0.5])

    def around(k: int, rates_by: Array, sets_in_by: Array) -> Array:
        """Candidates around coarse fit k: [f, d, r, e, q] by candidate."""
        ends = [(t1, 0.0), (t1, 0.12)] if e[k] == t1 else [(e[k] + by, 0.0) for by in (-0.08, -0.04, 0.0, 0.04, 0.08)]
        f2, d2, r2, end = (
            a.ravel()
            for a in np.meshgrid(
                np.clip(f[k] + rates_by, low, high),
                np.clip(d[k] + sets_in_by, t0, None),
                grows,
                np.arange(len(ends)),
                indexing="ij",
            )
        )
        e2, q2 = np.array(ends)[end.astype(int)].T
        keep = ((e2 - d2) * f2 >= 1.5 - 1e-9) | ((d2 == t0) & (e2 == t1))
        out: Array = np.stack([f2, d2, r2, e2, q2])[:, keep]
        return out

    # on every value, with every way it may grow and end: which of them it is, then finer around that one
    each = [around(k, np.array([-0.04, 0.0, 0.04]), step * np.array([-1, 0, 1]) / 3) for k in picked]
    closer = _fits(t, x, *np.concatenate(each, axis=1))
    k = picked[int(np.searchsorted(np.cumsum([c.shape[1] for c in each]), int(np.argmin(closer.cost)), side="right"))]
    fine = _fits(t, x, *around(k, np.arange(-0.06, 0.0601, 0.02), step * np.arange(-2, 3) / 3))
    # of the fits that leave as little (within one value's worth), the one that sets in first: under a scoop,
    # whose values have no say, a vibrato cannot be told to have started late
    near = np.flatnonzero(fine.cost <= fine.cost.min() + 1.0)
    first = near[fine.d[near] == fine.d[near].min()]
    k = int(first[np.argmin(fine.cost[first])])
    found, at, grow, end_at, fade = (float(a[k]) for a in (fine.f, fine.d, fine.r, fine.e, fine.q))
    inside = (t >= at) & (t <= end_at)
    has_say = fine.weight(t, x, k) > 0
    gate = inside & has_say  # what of the note the sine is held against, and agrees with
    grown = np.hypot(*_basis(t, *(a[k : k + 1] for a in (fine.f, fine.d, fine.r, fine.e, fine.q)))[0, :, 3:].T)
    swing = float(fine.swing[k]) * float(grown[gate].max(initial=0.0))  # as far as it is seen to grow on this note
    peaked = low + 0.03 < found < high - 0.03  # a rate at the edge of the search is a drift, not a vibrato
    is_one = bool(
        swing >= VIB_LEAST
        and peaked
        and (end_at - at) * found >= 1.5 - 1e-9
        and found * float(gate.sum()) * hop >= 1.2
        and float(gate.sum()) >= 0.5 * float(inside.sum())
        and fine.pure[k] >= 0.5
        and fine.cost[k] <= 0.8 * fine.none
    )
    if not is_one:
        # no vibrato: the swing a sine over the whole note has, at the rate that fits best
        every = np.ones(len(rates))
        whole = _fits(t, x, rates, t0 * every, 0.02 * every, t1 * every, 0 * every, starts=(True,))
        j = int(np.argmin(whole.cost))
        return {**none, "vib_cents": round(float(whole.swing[j]), 1)}
    out: dict[str, Any] = {
        "vib": True,
        "vib_rate": round(found, 2),
        "vib_cents": round(swing, 1),
        "vib_delay": round(at + (grow / 2 if at > t0 or grow > 0.05 else 0.0), 3),
        "lvib": NAN,
    }
    if level is not None and len(level) == len(cents):
        lv = np.asarray(level, float)[ok]
        fair = np.isfinite(lv) & has_say
        if fair.sum() >= 8:
            basis = _basis(t, *(a[k : k + 1] for a in (fine.f, fine.d, fine.r, fine.e, fine.q)))[0]
            got = np.linalg.lstsq(basis[fair], lv[fair], rcond=None)[0]
            out["lvib"] = round(float(np.hypot(got[3], got[4])), 2)
    return out


class _Fits(NamedTuple):
    f: Array  # of every candidate: rate (Hz)
    d: Array  # where the sine sets in (s)
    r: Array  # how long it grows (s)
    e: Array  # where it ends (s)
    q: Array  # how long it fades before that (s)
    coef: Array  # [candidate, 5]: what `_basis` is weighted by
    swing: Array  # cents each way, grown
    cost: Array  # what the fit leaves, every candidate held to the same spread
    pure: Array  # the share of the movement, where the sine runs, that is the sine
    none: float  # the cost of the slow curve alone

    def weight(self, t: Array, x: Array, k: int) -> Array:
        """The say each value has in candidate k's fit: 0 where it is left out of it."""
        basis = _basis(t, *(a[k : k + 1] for a in (self.f, self.d, self.r, self.e, self.q)))
        out: Array = _weigh(x[None, :] - (basis @ self.coef[k : k + 1, :, None])[:, :, 0])[0]
        return out


def _basis(t: Array, f: Array, d: Array, r: Array, e: Array, q: Array) -> Array:
    """[candidate, value, 5]: a slow curve (1, u, u*u) and a sine at f that sets in at d, grows over r, fades
    over q and ends at e."""
    u = (t - t[0]) / max(float(t[-1] - t[0]), 1e-9)
    env = np.clip((t[None, :] - d[:, None]) / np.maximum(r[:, None], 1e-6), 0.0, 1.0) * (t[None, :] <= e[:, None])
    env = env * np.where(
        q[:, None] > 0, np.clip((e[:, None] - t[None, :]) / np.maximum(q[:, None], 1e-6), 0.0, 1.0), 1.0
    )
    turn = 2 * np.pi * f[:, None] * t[None, :]
    out = np.empty((len(f), len(t), 5))
    out[:, :, 0], out[:, :, 1], out[:, :, 2] = 1.0, u, u * u
    out[:, :, 3], out[:, :, 4] = env * np.sin(turn), env * np.cos(turn)
    return out


CUT = 4.685  # spreads from a fit a value lies to be left out of it (Tukey's biweight)
SPREAD = 3.0  # cents: the least spread a fit is held to (what a pitch read every 6 ms scatters by)
CLOSER = 3  # of the coarse fits, so many are looked at closer
AT_ONCE = 400_000  # values (candidates x the note's) fitted at once: 16 MB of `_basis`


def _spread(left: Array) -> Array:
    """The spread of what each fit leaves ([candidate, value]): the median's, never under `SPREAD`."""
    out: Array = np.maximum(1.4826 * np.median(np.abs(left), axis=1), SPREAD)
    return out


def _weigh(left: Array) -> Array:
    z = left / (CUT * _spread(left)[:, None])
    out: Array = np.where(np.abs(z) < 1, (1 - z * z) ** 2, 0.0)
    return out


def _fits(
    t: Array, x: Array, f: Array, d: Array, r: Array, e: Array, q: Array, steps: int = 10,
    starts: Sequence[bool] = (False, True),
) -> _Fits:  # fmt: skip
    """Each candidate vibrato (rate f, set in at d, grown over r, faded over q, over at e) fitted to the cents x
    at the times t together with a slow curve, by least squares that are weighted again and again (Tukey's
    biweight on the spread of what is left): values far from the fit lose their say, so a scoop, a drop or a
    turn is left out of it. `starts`: what the weights start from, every value having its say (False) or those
    near the note's median (True: what is far from where the note stays has none from the first fit on); of the
    two fits a candidate keeps the one that leaves less. `AT_ONCE` values are fitted at a time."""
    eye = 1e-9 * np.eye(5)
    near = _weigh((x - np.median(x))[None, :])

    def left_by(b: Array, coef: Array) -> Array:
        out: Array = x[None, :] - (b @ coef[:, :, None])[:, :, 0]
        return out

    def robust(b: Array, stays: bool) -> Array:
        w = np.repeat(near, len(b), axis=0) if stays else np.ones(b.shape[:2])
        for _ in range(steps + 1):
            bw = (b * w[:, :, None]).transpose(0, 2, 1)
            coef: Array = np.linalg.solve(bw @ b + eye, (bw @ x)[:, :, None])[:, :, 0]
            w = _weigh(left_by(b, coef))
        return coef

    parts = [slice(i, i + max(1, AT_ONCE // len(t))) for i in range(0, len(f), max(1, AT_ONCE // len(t)))]
    coefs = np.empty((len(starts), len(f), 5))
    spreads = np.empty((len(starts), len(f)))
    for part in parts:
        basis = _basis(t, f[part], d[part], r[part], e[part], q[part])
        for i, stays in enumerate(starts):
            coefs[i, part] = robust(basis, stays)
            spreads[i, part] = _spread(left_by(basis, coefs[i, part]))
    flat = _basis(t, f[:1], d[:1], r[:1], e[:1], q[:1])
    flat[:, :, 3:] = 0.0
    alone = [left_by(flat, robust(flat, stays)) for stays in starts]
    common = max(min([float(np.min(spreads)), *(float(_spread(left)[0]) for left in alone)]), SPREAD)

    def cost(rest: Array) -> Array:
        z = np.clip(np.abs(rest) / (CUT * common), 0.0, 1.0)
        out: Array = (1 - (1 - z * z) ** 3).sum(axis=1)
        return out

    coef, costs, pure = np.empty((len(f), 5)), np.empty(len(f)), np.empty(len(f))
    for part in parts:
        basis = _basis(t, f[part], d[part], r[part], e[part], q[part])
        lefts = np.stack([left_by(basis, coefs[i, part]) for i in range(len(starts))])
        each = np.stack([cost(left) for left in lefts])
        best = np.argmin(each, axis=0)
        here = np.arange(lefts.shape[1])
        left, coef[part], costs[part] = lefts[best, here], coefs[:, part][best, here], each[best, here]
        wave = (basis[:, :, 3:] @ coef[part][:, 3:, None])[:, :, 0]
        on = (t[None, :] >= d[part, None]) * (t[None, :] <= e[part, None]) * _weigh(left)
        pure[part] = 1.0 - (on * left**2).sum(axis=1) / np.maximum((on * (left + wave) ** 2).sum(axis=1), 1e-9)
    least = min(float(cost(left)[0]) for left in alone)
    return _Fits(f, d, r, e, q, coef, np.hypot(coef[:, 3], coef[:, 4]), costs, pure, least)


def _mean_over(x: Array, k: int) -> Array:
    """The moving mean over k values (edges: over what is there)."""
    k = max(1, min(int(k), len(x)))
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo, hi = np.clip(i - k // 2, 0, len(x)), np.clip(i - k // 2 + k, 0, len(x))
    out: Array = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return out


def measure(
    wav: Array,
    plan: Any,
    f0: Array | None,
    score: Any,
    *,
    asked: Mapping[int, Mapping[str, Any]] | None = None,
    notes: Sequence[Span] | None = None,
    sibilant: Sequence[tuple[float, float]] | None = None,
    grid: Any = None,
    sr: int = SR,
) -> dict[str, Any]:
    """A take measured note by note (see the module's notes for every name).

    wav: the take, mono at 44.1 kHz. plan: the song's plan (`song.plan`: the phoneme times and the pitch asked),
    or None. f0: Hz per frame of 512 samples, the pitch asked (None: the plan's; without a plan each note flat).
    score: the score that was sung (the performed one when a performance was).
    asked: by a note's place in the score, what the caller asked of it and the meter cannot read from the score:
    `{"vib": {"rate": Hz}}` (a vibrato, searched at that rate), `{"gesture": {...}}` (or a list of them, kept for
    `paired`) and
    `{"rough": True}` (the note was made rough: `paired` reads `sub` and `am` on such notes).
    notes, sibilant: the notes and the (start, end) of the sibilants in place of the score's and the plan's (for
    signals made without either).
    grid: the score as it was written, when `score` is the performed one: `late` and `onset_sd` are read against
    its note starts (a performance moves the notes it sings; against the performed score a vowel would be held
    against its own moved note).

    Returns `{"notes": [a dict a sung note], "take": {...}}`; a note's `trace` (the sung pitch, cents from the
    note, a value every THOP samples from the note's start; nan where no pitch is read) is for `paired`.
    Raises ValueError for audio of more than one channel, for samples that are not numbers and for an `asked`
    that is not a mapping a note."""
    if sr != SR:
        raise ValueError(f"the meter reads {SR} Hz audio, not {sr}")
    y = np.asarray(wav, float)
    if y.ndim == 2 and 1 in y.shape:
        y = y.reshape(-1)
    if y.ndim != 1:
        raise ValueError(f"the meter reads one channel, not an array of shape {y.shape}: mix it down first")
    if not np.isfinite(y).all():
        raise ValueError("the take holds samples that are not numbers (nan or inf)")
    for index, want in (asked or {}).items():
        if not isinstance(want, Mapping):
            raise ValueError(f"asked[{index!r}] is {want!r}: what is asked of a note is a mapping, {{'vib': {{...}}}}")
    given = y
    if len(y) < FINE:  # shorter than one window: the silence after it is read as the rest it is
        y = np.pad(y, (0, FINE - len(y)))
    rows = list(notes) if notes is not None else spans(score, plan, grid)
    seconds = len(y) / sr
    if f0 is None:
        f0 = plan_f0(plan, seconds) if plan is not None else score_f0(rows, seconds)
    hz = np.asarray(f0, float).reshape(-1)
    hz = np.where(np.isfinite(hz) & (hz > 0) & (hz < sr / 4), hz, 0.0)  # a pitch the spectrum cannot hold: none
    power = _stft_power(y, NFFT, HOP)
    frames = min(len(power), len(hz))
    power, hz = power[:frames], hz[:frames]
    fine = _fine_power(y, hz)
    freq = np.arange(fine.shape[1]) * sr / FINE
    free = np.zeros(fine.shape, bool)
    for lo in range(0, frames, 512):  # a part at a time
        part = hz[lo : lo + 512, None]
        away = np.abs(freq[None, :] - part * np.round(freq[None, :] / np.maximum(part, 1.0)))
        free[lo : lo + 512] = (away >= 0.3 * part) & (away >= 5.0 * sr / FINE) & (part > 0) & (freq > 50.0)[None, :]
    ctx = _Context(y, hz, power, power * harmonic_mask(hz), fine, free, _lobes(power, hz, sr), *_track(y, hz, sr))
    out = []
    for k, n in enumerate(rows):
        below = k > 0 and not n.first and rows[k - 1].midi < n.midi  # it comes up from the note before
        out.append(_note(ctx, n, (asked or {}).get(n.index, {}), below))
    if sibilant is None and plan is not None:
        sibilant = [(a, e) for ph, a, e, _k in phones(plan) if ph in SIBILANTS]
    take = _take(ctx, rows, out, sibilant or [], breaths(score))
    if len(given) < len(y):
        take["clicks"] = clicks(given.astype(np.float32), SR)  # where the take stops is not a jump in it
    return {"notes": out, "take": take}


@dataclass
class _Context:
    y: Array
    hz: Array  # asked, per frame of HOP
    power: Array
    harm: Array
    fine: Array  # the spectrum the noise is read from (FINE samples, a steep window, along the pitch)
    free: Array  # its bins away from every harmonic: what is there is noise
    lobes: Array
    sung: Array  # per THOP
    share: Array
    level: Array
    leap: Array  # +1, -1: the voice an octave over, under the pitch read

    def band(self, part: Array, rows: Array, lo: float, hi: float) -> float:
        f = np.arange(part.shape[1]) * SR / NFFT
        if not len(rows):
            return NAN
        return _db(part[rows][:, (f >= lo) & (f < hi)].sum(axis=1).mean())

    def loud(self, start: float, end: float) -> float:
        """The level (dB) between two times (s)."""
        seg = self.y[max(int(start * SR), 0) : max(int(end * SR), 0)]
        return _db(np.mean(seg**2)) if len(seg) else NAN

    def noise(self, rows: Array, lo: float, hi: float) -> float:
        """The noise level in lo..hi Hz: what lies between the harmonics, taken to lie under them as well."""
        f = np.arange(self.fine.shape[1]) * SR / FINE
        pick = (f >= lo) & (f < hi)
        if not len(rows):
            return NAN
        free = self.free[rows][:, pick]
        density = (self.fine[rows][:, pick] * free).sum(axis=1) / np.maximum(free.sum(axis=1), 1)
        return _db(float(density.mean()) * int(pick.sum()))

    def hnr(self, rows: Array) -> float:
        """Harmonics-to-noise ratio (dB) over 50 Hz and up: the level less the noise against the noise, the
        median over the frames."""
        f = np.arange(self.fine.shape[1]) * SR / FINE
        pick = f > 50.0
        free = self.free[rows][:, pick]
        part = self.fine[rows][:, pick]
        noise = (part * free).sum(axis=1) / np.maximum(free.sum(axis=1), 1) * int(pick.sum())
        ok = (free.sum(axis=1) > 0) & (noise > 0)
        if not ok.any():
            return NAN
        ratio = np.maximum(part.sum(axis=1)[ok] - noise[ok], 1e-20) / noise[ok]
        return float(np.median(10 * np.log10(ratio)))


def _vowel_part(n: Span) -> tuple[float, float]:
    """(start, end) s of what is read of a note's vowel: 30-90 % of the note and, where the plan says where the
    vowel ends, inside the vowel and `EDGE` off the consonants beside it (of a short vowel: its middle 30 ms)."""
    dur = n.end - n.start
    a, b = max(n.start + 0.3 * dur, n.vowel), n.start + 0.9 * dur
    if n.vowel_end is None:
        return a, b
    b = min(b, n.vowel_end)
    if b <= a:  # the vowel is over before 30 % of the note: all of it
        a, b = n.vowel, n.vowel_end
    lo, hi = max(a, n.vowel + EDGE), min(b, n.vowel_end - EDGE)
    if hi - lo < 0.03:
        middle = 0.5 * (a + b)
        lo, hi = max(a, middle - 0.015), min(b, middle + 0.015)
    return lo, hi


def _note(ctx: _Context, n: Span, want: Mapping[str, Any], below: bool) -> dict[str, Any]:
    dur = n.end - n.start
    a, b = _vowel_part(n)
    lo, hi = int(np.ceil(a * SR / HOP - 0.5)), int(np.ceil(b * SR / HOP - 0.5))
    rows = np.arange(max(lo, 0), min(hi, len(ctx.hz)))
    rows = rows[ctx.hz[rows] > 0]
    out: dict[str, Any] = {"index": n.index, "midi": n.midi, "start": round(n.start, 4), "dur": round(dur, 4)}
    out["sound"] = n.sound
    late = n.vowel - (n.start if n.grid is None else n.grid)
    out.update(first=n.first, last=n.last, asked=n.asked, late=round(1000 * late, 1))
    out.update(_spectral(ctx, rows))
    seg = ctx.y[max(int(a * SR), 0) : max(int(b * SR), 0)]
    out["level"] = _db(np.mean(seg**2)) if len(seg) else NAN
    out["noise_rel"] = out["noise_hi"] - out["level"]
    pitch = float(np.median(ctx.hz[rows])) if len(rows) else NAN
    out.update(_voice_quality(ctx, rows, a, b, pitch))
    out["attack"] = NAN
    over = n.end if n.vowel_end is None else min(n.end, n.vowel_end)
    if n.first:  # the vowel's own rise: what its consonant sounds before it is the floor, not a part of it
        out["attack"] = onset(ctx.y, SR, pitch, n.vowel, over)
    out["release"] = rise(ctx.y, SR, pitch, max(n.vowel, n.end - 0.6), n.end + 0.08, falling=True) if n.last else NAN
    out["release_fade"] = NAN
    if n.last and over - n.vowel >= 0.15:
        middle, tail = n.vowel + 0.3 * (over - n.vowel), n.vowel + 0.6 * (over - n.vowel)
        out["release_fade"] = ctx.loud(middle, tail) - ctx.loud(over - 0.06, over)
    out.update(_pitch(ctx, n, want, below))
    out["gesture"] = want.get("gesture")
    placed = {"vib"} if "vib" in want else set()
    if want.get("rough"):
        placed.add("rough")
    placed.update(str(g.get("kind", "gesture")) for g in gestures(want))
    out["placed"] = sorted(placed)
    out["whispered"] = n.whispered
    if n.whispered:  # no harmonics to read: what a comb, a period or a pitch finds there is the noise's
        out.update(dict.fromkeys(VOICED, NAN), vib=False, high_ok=None)
        out["trace"] = np.full(len(out["trace"]), np.nan)
    return out


def _spectral(ctx: _Context, rows: Array) -> dict[str, Any]:
    out: dict[str, Any] = {
        "presence": ctx.band(ctx.harm, rows, 2000, 5000) - ctx.band(ctx.harm, rows, 0, 1000),
        "low": ctx.band(ctx.power, rows, 0, 250) - ctx.band(ctx.power, rows, 250, 1000),
        "air": ctx.band(ctx.power, rows, 6000, 12000) - ctx.band(ctx.power, rows, 0, 1000),
        "noise_hi": ctx.noise(rows, 2000, 8000),
        "harm": [round(ctx.band(ctx.harm, rows, lo, hi), 2) for lo, hi in BANDS],
        "noise": [round(ctx.noise(rows, lo, hi), 2) for lo, hi in BANDS],
        "h1h2": NAN,
        "h1a3": NAN,
        "partials": [],
    }
    if len(rows):
        lobes = ctx.lobes[rows].mean(axis=0)
        pitch = float(np.median(ctx.hz[rows]))
        out["h1h2"] = _db(lobes[0]) - _db(lobes[1])
        k = np.arange(1, len(lobes) + 1) * pitch
        third = lobes[(k >= 2500) & (k <= 3500)]
        out["h1a3"] = _db(lobes[0]) - _db(float(np.max(third))) if len(third) else NAN
        out["partials"] = [(round(float(f), 1), round(_db(p), 2)) for f, p in zip(k, lobes) if p > 0]
    return out


def _voice_quality(ctx: _Context, rows: Array, a: float, b: float, pitch: float) -> dict[str, Any]:
    out: dict[str, Any] = {"hnr": NAN, "cpp": NAN, "jitter": NAN, "shimmer": NAN, "sub": NAN, "am": NAN}
    if not len(rows):
        return out
    rough = roughness(ctx.y, a, b, SR, pitch)
    out.update(jitter=rough["jitter"], shimmer=rough["shimmer"], sub=rough["sub"], am=rough["modulation"])
    run = _steady(ctx.hz, int(rows[0]), int(rows[-1]) + 1, int(np.ceil(0.06 * SR / HOP)))
    if run is not None:
        seg = ctx.y[run[0] * HOP : run[1] * HOP]
        still = float(np.median(ctx.hz[run[0] : run[1]]))
        out["hnr"] = ctx.hnr(np.arange(run[0], run[1]))
        out["cpp"] = _cpp(seg, SR, still)
    return out


def _pitch(ctx: _Context, n: Span, want: Mapping[str, Any], below: bool) -> dict[str, Any]:
    lo, hi = max(int(n.start * SR / THOP), 0), min(int(np.ceil(n.end * SR / THOP)), len(ctx.sung))
    hi = max(hi, lo)
    note_hz = 440.0 * 2.0 ** ((n.midi - 69) / 12)
    with np.errstate(divide="ignore", invalid="ignore"):
        trace = 1200 * np.log2(ctx.sung[lo:hi] / note_hz)
    t = (lo + np.arange(len(trace)) + 0.5) * THOP / SR - n.start
    dur = n.end - n.start
    # no pitch is read where the vowel is over (the next note's consonant, the fade): the comb finds one in
    # anything; nor within half the window the pitch is read with of that end, nor where little stands on the comb
    stop = (n.end if n.vowel_end is None else min(n.end, n.vowel_end)) - n.start
    reach = 0.025 if note_hz < 200.0 else 0.015
    trace = np.where((t <= stop - reach) & (ctx.share[lo:hi] >= 0.3), trace, np.nan)
    if n.whispered:  # breath alone, asked for: what the comb finds in it is no pitch
        trace[:] = np.nan
    body = (t >= 0.3 * dur) & (t <= 0.9 * dur) & np.isfinite(trace)
    out: dict[str, Any] = {"trace": trace, "off": NAN, "scoop": NAN, "glide": bool(below), "vib_asked": "vib" in want}
    # a high note with nothing to read was not sung (one whispered on purpose has nothing to be read)
    out["high_ok"] = False if n.midi >= HIGH and not n.whispered else None
    out.update(vibrato(np.full(1, np.nan)))
    if not body.any():
        return out
    settled = float(np.median(trace[body]))
    leap = ctx.leap[lo:hi][body]
    octave = 1200.0 if (leap > 0).mean() > 0.5 else -1200.0 if (leap < 0).mean() > 0.5 else 0.0
    out["off"] = round(settled + octave, 1)
    head = (t >= n.vowel - n.start) & (t <= n.vowel - n.start + min(0.15, 0.5 * dur)) & np.isfinite(trace)
    if head.any():
        out["scoop"] = round(max(0.0, settled - float(np.min(trace[head]))), 1)
    if n.midi >= HIGH:
        out["high_ok"] = bool(abs(settled + octave) <= 50.0 and float(np.median(ctx.share[lo:hi][body])) >= 0.5)
    if dur >= HELD or "vib" in want:
        sung = t >= n.vowel - n.start
        rate = (want.get("vib") or {}).get("rate")
        try:
            rate = float(rate) if rate is not None else None
        except (TypeError, ValueError):
            rate = None
        got = vibrato(trace[sung], THOP / SR, rate, ctx.level[lo:hi][sung])
        if np.isfinite(got["vib_delay"]):
            got["vib_delay"] = round(got["vib_delay"] + max(0.0, n.vowel - n.start), 3)
        out.update(got)
    return out


def _median(values: Sequence[Any]) -> float:
    got = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(got)) if got else NAN


NOTE_MEDIANS = (
    "presence", "low", "air", "noise_hi", "noise_rel", "h1h2", "h1a3", "hnr", "cpp", "jitter", "shimmer", "sub",
    "am", "attack", "release", "release_fade", "level", "off", "scoop",
)  # fmt: skip
# what is read of the voice and not of a whisper
VOICED = (
    "presence", "noise_rel", "h1h2", "h1a3", "hnr", "cpp", "jitter", "shimmer", "sub", "am", "off", "scoop",
    "vib_rate", "vib_cents", "vib_delay", "lvib",
)  # fmt: skip


def _take(
    ctx: _Context,
    rows: Sequence[Span],
    notes: Sequence[dict[str, Any]],
    sibilant: Sequence[tuple[float, float]],
    breath: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {key: _median([n[key] for n in notes]) for key in NOTE_MEDIANS}
    for name in ("harm", "noise"):
        out[name] = [_median([n[name][k] for n in notes]) for k in range(len(BANDS))]
    out["notes"] = len(notes)
    voiced = [n for n in notes if np.isfinite(n["level"]) and not n["whispered"]]
    levels = np.array([n["level"] for n in voiced])
    out["level_sd"] = float(levels.std()) if len(levels) else NAN
    out["level_range"] = float(np.percentile(levels, 90) - np.percentile(levels, 10)) if len(levels) else NAN
    pairs = np.array([(n["level"], n["asked"]) for n in voiced])
    out["follows_res"] = NAN
    if len(pairs) and np.ptp(pairs[:, 1]) > 0:
        rest = (pairs[:, 0] - np.median(pairs[:, 0])) - (pairs[:, 1] - np.median(pairs[:, 1]))
        out["follows_res"] = float(np.median(np.abs(rest)))
    on = _inside(rows, len(ctx.y))
    out["loudness"] = lufs(ctx.y, SR, on) if on.any() else NAN
    out["crest"] = crest(ctx.y, rows)
    hiss = np.zeros(len(ctx.power), bool)
    for a, e in sibilant:
        hiss[max(int(np.ceil(a * SR / HOP - 0.5)), 0) : max(int(np.ceil(e * SR / HOP - 0.5)), 0)] = True
    out["sibilance"] = ctx.band(ctx.power, np.flatnonzero(hiss), 5000, 10000)
    out.update(_take_pitch(notes))
    out.update(_rests(ctx.y, rows, breath))
    out["clicks"] = clicks(ctx.y.astype(np.float32), SR)
    return out


def _take_pitch(notes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    asked = [n for n in notes if n["vib_asked"]]
    held = [n for n in notes if n["dur"] >= HELD and not n["whispered"]]
    with_vib = [n for n in notes if n["vib"]]
    # a note that comes up from the note before it arrives from under itself by the way between them: not a scoop
    scoops = [n["scoop"] for n in notes if np.isfinite(n["scoop"]) and not n["glide"]]
    high = [n["high_ok"] for n in notes if n["high_ok"] is not None]
    lates = np.array([n["late"] for n in notes])
    return {
        "vib_recall": sum(bool(n["vib"]) for n in asked) / len(asked) if asked else NAN,
        "vib_share": sum(bool(n["vib"]) for n in held) / len(held) if held else NAN,
        "vib_rate": _median([n["vib_rate"] for n in with_vib]),
        "vib_cents": _median([n["vib_cents"] for n in with_vib]),
        "vib_delay": _median([n["vib_delay"] for n in with_vib]),
        "lvib": _median([n["lvib"] for n in with_vib]),
        "scoop_share": sum(s >= SCOOP for s in scoops) / len(scoops) if scoops else NAN,
        "high_ok": sum(high) / len(high) if high else NAN,
        "onset_sd": float(lates.std()) if len(lates) else NAN,
        "late": _median([n["late"] for n in notes if n["first"]]),
    }


def _rests(y: Array, rows: Sequence[Span], breath: Sequence[tuple[float, float]] = ()) -> dict[str, Any]:
    """`leaks` (stretches of 40 ms or more in the rests, away from the edges of the notes and of the breaths the
    score writes, within 30 dB of the sung level: as hinase_toki.song.audit counts them) and `rest_noise` (the
    rests' median level under the sung level, dB). A written breath is not a rest."""
    hop, win = int(0.005 * SR), int(0.02 * SR)
    if len(y) < win or not rows:
        return {"leaks": 0, "rest_noise": NAN}
    sq = np.concatenate([[0.0], np.cumsum(y**2)])
    at = np.arange(0, len(y) - win + 1, hop)
    db = 10 * np.log10((sq[at + win] - sq[at]) / win + 1e-14)
    t = (at + win / 2) / SR
    sung, edge = np.zeros(len(t), bool), np.zeros(len(t), bool)
    for n in rows:
        sung |= (t >= n.start) & (t < n.end)
        edge |= (t >= n.start - LEAD) & (t < n.end + 0.15)
    for a, e in breath:
        edge |= (t >= a - LEAD) & (t < e + 0.15)
    if not sung.any():
        return {"leaks": 0, "rest_noise": NAN}
    ref = float(np.percentile(db[sung], 70))
    rest = ~sung & ~edge
    loud = np.r_[rest & (db > ref - 30), False]
    leaks, start = 0, None
    for i, flag in enumerate(loud):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            leaks += (i - start) * hop / SR >= 0.04
            start = None
    return {"leaks": int(leaks), "rest_noise": float(np.median(db[rest]) - ref) if rest.any() else NAN}


# ---------------------------------------------------------------- two takes
def gesture(diff: Array, asked: Array) -> tuple[float, float]:
    """(gain, r) of a sung pitch difference against the gesture asked (both cents, value for value): the gain is
    the least-squares share of the gesture that was sung (1: all of it), r their correlation. Read where the
    gesture is 1 cent or more."""
    d, g = np.asarray(diff, float), np.asarray(asked, float)
    k = min(len(d), len(g))
    d, g = d[:k], g[:k]
    ok = np.isfinite(d) & np.isfinite(g) & (np.abs(g) >= 1.0)
    if ok.sum() < 3:
        return NAN, NAN
    d, g = d[ok], g[ok]
    gain = float(d @ g / (g @ g))
    spread = float(d.std() * g.std())
    return gain, float(np.mean((d - d.mean()) * (g - g.mean())) / spread) if spread > 0 else NAN


def _local_line(x: Array, v: Array, grid: Array, width: float) -> Array:
    """v over x smoothed onto grid: a line fitted around each grid point, the points weighted by a bell `width` wide."""
    d = x[None, :] - grid[:, None]
    w = np.exp(-0.5 * (d / width) ** 2)
    s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
    t0, t1 = (w * v[None, :]).sum(1), (w * v[None, :] * d).sum(1)
    den = s0 * s2 - s1**2
    flat = t0 / np.maximum(s0, 1e-12)
    out: Array = np.where(np.abs(den) > 1e-9, (s2 * t0 - s1 * t1) / np.where(den == 0, 1.0, den), flat)
    return out


FORMANT_NOTES = 40  # of one vowel: more are thinned out (every partial is held against every other)


def formant_lag(
    styled: Sequence[Sequence[tuple[float, float]]],
    plain: Sequence[Sequence[tuple[float, float]]],
    sounds: Sequence[str] | None = None,
) -> float:
    """How far up the frequency axis the styled notes' harmonic envelope lies from the plain notes', % (+: the
    formants higher). Each note is its partials, (Hz, dB), the same notes in both. sounds: each note's vowel.

    A note knows its envelope only at its harmonics, and both takes know it at the same ones, so the two cannot
    be laid over each other as they are. For every shift tried, the plain take's partials are moved half of it
    up the (log) frequency axis and the styled take's half of it down, and one smooth envelope a vowel is laid
    through them all (each note's own level in each take taken out). At the true shift the two takes' partials
    are points of one curve; at any other they disagree. The shift of least disagreement over all vowels is read
    (0.3-4.5 kHz; within 12 %). What tells is each partial's neighbours: the note's other harmonics and the notes
    of the same vowel on other pitches (three pitches a vowel are enough). A change of tone that is not a shift
    (a tilt, a broad lift) is not told from one."""
    lo, hi = np.log(300.0), np.log(4500.0)
    shifts = np.arange(-12.0, 12.0 + 1e-9, 0.5)
    cost = np.zeros(len(shifts))
    names = list(sounds) if sounds is not None else [""] * len(styled)
    used = 0
    for name in sorted(set(names)):
        pick = [i for i, s in enumerate(names) if s == name and len(styled[i]) >= 4 and len(plain[i]) >= 4]
        if len(pick) > FORMANT_NOTES:
            pick = [pick[int(j)] for j in np.linspace(0, len(pick) - 1, FORMANT_NOTES).round()]
        xs, vs, groups, takes = [], [], [], []
        for k, i in enumerate(pick):
            for take, partials in enumerate((styled[i], plain[i])):
                f = np.array([p[0] for p in partials], float)
                v = np.array([p[1] for p in partials], float)
                ok = (f >= 240.0) & (f <= 5400.0) & np.isfinite(v)
                xs.append(np.log(f[ok]))
                vs.append(v[ok])
                groups.append(np.full(int(ok.sum()), 2 * k + take))
                takes.append(np.full(int(ok.sum()), take))
        if not xs:
            continue
        x0, v, group, take_of = (np.concatenate(part) for part in (xs, vs, groups, takes))
        inside = (x0 >= lo) & (x0 <= hi)
        ids = np.unique(group)
        if inside.sum() < 8 or len(ids) < 2:
            continue
        place = np.searchsorted(ids, group)
        own = np.array([v[group == g].mean() for g in ids])
        for j, shift in enumerate(shifts):
            half = 0.5 * np.log1p(shift / 100.0)
            x = x0 + np.where(take_of == 0, -half, half)
            for _ in range(2):  # the envelope, then each note's level against it, and again
                env = _local_line(x, v - own[place], x, 0.05)
                own = np.array([(v - env)[group == g].mean() for g in ids])
            env = _local_line(x, v - own[place], x, 0.05)
            cost[j] += float((((v - own[place] - env)[inside]) ** 2).sum())
        used += len(pick)
    if not used:
        return NAN
    j = int(np.clip(np.argmin(cost), 1, len(shifts) - 2))
    a, b, c = cost[j - 1], cost[j], cost[j + 1]
    return float(shifts[j]) + (0.5 * float(0.5 * (a - c) / (a - 2 * b + c)) if a - 2 * b + c > 0 else 0.0)


# every number of a take (`measure(...)["take"]`), beside `harm` and `noise` by band
TAKE = (
    *NOTE_MEDIANS, "level_sd", "level_range", "follows_res", "loudness", "crest", "sibilance", "vib_recall",
    "vib_share", "vib_rate", "vib_cents", "vib_delay", "lvib", "scoop_share", "high_ok", "onset_sd", "late",
    "leaks", "rest_noise", "clicks",
)  # fmt: skip
PAIRED = (*NOTE_MEDIANS, "late", "vib_cents")
# of the styled take itself, where a change against plain says nothing: plain is asked no vibrato and no pitch
OWN = ("vib_recall", "high_ok")
# the takes' own numbers, styled less plain
TAKE_CHANGES = (
    "level_sd", "level_range", "follows_res", "loudness", "crest", "sibilance", "rest_noise", "onset_sd",
    "vib_share", "vib_rate", "vib_delay", "lvib", "scoop_share", "leaks", "clicks",
)  # fmt: skip
# measures a style places on some notes only: read on the notes it was asked of (`asked`), when any was
PLACED = {"vib_cents": "vib", "scoop": "scoop", "sub": "rough", "am": "rough"}


def paired(style: Mapping[str, Any], plain: Mapping[str, Any]) -> dict[str, Any]:
    """A styled take against the plain take of the same score and seed (two results of `measure`): every number
    is a change, styled less plain, but `OWN` (`vib_recall`, `high_ok`: the styled take's own).

    For every numeric note measure the median over the notes of styled minus plain; `harm` and `noise` by band.
    A measure a style places on some notes only (`PLACED`: `vib_cents` on the notes asked a vibrato, `scoop` on
    the notes asked a scoop, `sub` and `am` on the notes made rough) is read on those notes when the styled
    take's `asked` names any (over every note the median would be the notes that were left alone); `vib_cents`
    is read only where a vibrato was looked for in both takes (a note asked one that is too short for plain to
    have been looked at counts as holding none there); `late` on the line starts. Then the takes' own
    numbers as changes (`TAKE_CHANGES`: `level_sd`, `loudness`, `vib_share`, `scoop_share`, ...) and as a ratio
    where a target is one (`level_range_x`; `am_x`, on the notes made rough); `formant`; and by the kind of
    gesture asked (`gesture`: {kind:
    {"gain", "r", "notes"}}), with `gesture_gain` and `gesture_r` over all kinds. Notes are matched by their
    place in the score."""
    theirs = {n["index"]: n for n in plain["notes"]}
    both = [(n, theirs[n["index"]]) for n in style["notes"] if n["index"] in theirs]
    out: dict[str, Any] = {"notes": len(both)}
    for key in PAIRED:
        pick = [(a, b) for a, b in both if a["first"]] if key == "late" else both
        ask = PLACED.get(key)
        if ask and any(ask in a.get("placed", ()) for a, _ in both):
            pick = [(a, b) for a, b in both if ask in a.get("placed", ())]
            if key == "vib_cents":  # a plain note too short to be looked at for a vibrato holds none
                pick = [(a, b if np.isfinite(b[key]) else {**b, key: 0.0}) for a, b in pick]
        out[key] = _median([a[key] - b[key] for a, b in pick])
    for name in ("harm", "noise"):
        out[name] = [_median([a[name][k] - b[name][k] for a, b in both]) for k in range(len(BANDS))]
    one, two = style["take"], plain["take"]
    for key in TAKE_CHANGES:
        out[key] = float(one[key] - two[key])
    for key in OWN:
        out[key] = one[key]
    out["level_range_x"] = float(one["level_range"] / two["level_range"]) if two["level_range"] > 0 else NAN
    out["am_x"] = _median(
        [a["am"] / max(float(b["am"]), STILL) for a, b in both if "rough" in a.get("placed", ()) and b["am"] == b["am"]]
    )
    out["formant"] = formant_lag(
        [a["partials"] for a, _ in both], [b["partials"] for _, b in both], [a["sound"] for a, _ in both]
    )
    out["formant_pitches"] = len({(a["sound"], a["midi"]) for a, _ in both}) / max(
        1, len({a["sound"] for a, _ in both})
    )
    kinds: dict[str, list[tuple[float, float]]] = {}
    for a, b, want in [(one, two, g) for one, two in both for g in gestures(one)]:
        if want.get("cents") is None:
            continue
        k = min(len(a["trace"]), len(b["trace"]))
        if want.get("anchor") == "end":
            diff = (a["trace"][len(a["trace"]) - k :] - b["trace"][len(b["trace"]) - k :])[::-1]
            curve = np.asarray(want["cents"], float)[::-1]
        else:
            diff, curve = a["trace"][:k] - b["trace"][:k], np.asarray(want["cents"], float)
        kinds.setdefault(str(want.get("kind", "gesture")), []).append(gesture(diff, curve))
    out["gesture"] = {
        kind: {"gain": _median([g for g, _ in got]), "r": _median([r for _, r in got]), "notes": len(got)}
        for kind, got in kinds.items()
    }
    every = [g for got in kinds.values() for g in got]
    out["gesture_gain"], out["gesture_r"] = _median([g for g, _ in every]), _median([r for _, r in every])
    return out
