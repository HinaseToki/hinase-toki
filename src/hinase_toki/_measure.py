"""A meter for sung takes (numpy only, no model): what a take measures, note by note, and one take against another.

    from hinase_toki import _measure as ms
    got = ms.measure(song.audio, song.plan, None, score)      # {"notes": [one dict a sung note], "take": {...}}
    ms.paired(ms.measure(styled...), ms.measure(plain...))    # the per-note differences' medians

The meter is independent of what makes the sound: it reads the audio, the pitch that was asked for (the plan's
f0, Hz per frame of 512 samples; without a plan the score's notes) and the phoneme times of the plan. The
harmonic part of the spectrum is what `_rough.harmonic_mask` keeps at that pitch. The noise is not what the mask
leaves (between close harmonics the mask never closes, and a 46 ms Hann window's side lobes lie only 30 to 50 dB
under a harmonic, so a clean voice would read as noisy): it is read from a second spectrum (93 ms, a
Blackman-Harris window), as the level of the bins 0.3 of the pitch or more away from every harmonic, taken to
lie under the harmonics too. Every measure is checked in tests/test_measure.py on a signal with the value
planted.

Levels are dB of the mean square (a full-scale sine reads -3.0). A note's measures are taken on its vowel, over
30-90 % of the note, unless said otherwise.

Per note (`notes`; nan where a measure has nothing to read):
  presence     harmonic level at 2-5 kHz minus harmonic level under 1 kHz
  harm, noise  harmonic and noise level in `BANDS` (0.1-1, 1-2, 2-4, 4-8, 8-12 kHz)
  low          level under 250 Hz minus level at 250 Hz-1 kHz
  air          level at 6-12 kHz minus level under 1 kHz
  h1h2, h1a3   the first harmonic minus the second; minus the strongest harmonic at 2.5-3.5 kHz
  noise_hi     noise level at 2-8 kHz
  hnr, cpp     harmonics-to-noise ratio (the level less the noise, against the noise; read true from 5 to 40 dB)
               and cepstral peak prominence, on the note's longest steady stretch (the pitch moving under 1
               semitone a second) of 60 ms or more
  jitter, shimmer, sub, am    `roughness` of the note (moved here from hinase_toki.song.human)
  level        the note's level; `asked`: the level the score asks of it (`dyn`)
  attack       a line's first note: ms the vowel takes from 10 % to 90 % of its level (one value a millisecond)
  release      a line's last note: ms from 90 % down to 10 %
  scoop        cents the note comes in under where it settles
  vib          whether a vibrato was found; `vib_rate` Hz, `vib_cents` each way, `vib_delay` s into the note,
               `lvib` dB each way of the level at that rate; `vib_asked` when the caller asked one of the note
  late         ms the vowel starts after the note's written start (from the plan's phoneme times)
  high_ok      a note at A5 or above: whether the harmonics stand at the pitch asked (a comb, not a pitch tracker)
  off          cents the steady part sits from the note

Of the take (`take`): the medians of the above, and `sibilance` (level at 5-10 kHz on s, sh, ts, ch), `level_sd`
and `level_range` (the notes' levels: sd and 10th to 90th percentile), `follows_res` (the median absolute rest of
sung against asked level), `loudness` (K-weighted, of the sung notes: LUFS without the gates) and `crest`,
`vib_recall` (of the notes a vibrato was asked of, the share it was found on) and `vib_share` (of all notes of
0.5 s or more), `scoop_share` (the share that come in 40 cents or more under), `onset_sd` and `late` (line
starts), `leaks`, `clicks` and `rest_noise`, `high_ok`.

Of two takes (`paired`): each numeric note measure's median difference, `formant` (how far the styled take's
harmonic envelope lies up the frequency axis from the plain one's, %) and, for the notes a gesture was asked of,
`gesture_gain` and `gesture_r` (the sung pitch difference against the gesture asked).

The function `hnr` is the autocorrelation one `roughness` uses (it reads low past 25 dB); a note's `hnr` is the
spectral one above. A take costs about 5 MB a second while it is measured: a whole song is better measured in parts.

This module reads `harmonic_mask` from `_rough`; a later change moves it to `_hn` and `_rough` keeps the name, so
the import stays valid.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._audio import HOP, SR, Array
from ._rough import NFFT, harmonic_mask
from ._text import SUNG

__all__ = [
    "BANDS",
    "Span",
    "clicks",
    "cycles",
    "formant_lag",
    "gesture",
    "hnr",
    "lufs",
    "measure",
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


def roughness(audio: Array, start: float, end: float, sr: int, f0: float) -> dict[str, float]:
    """A voiced stretch (start..end s) measured: jitter (%, local: the mean change of the period from one cycle to
    the next against the mean period), shimmer (%, the same of the cycles' level), hnr (dB), modulation (the
    level's movement at 30-80 Hz against its mean, 0..1) and sub (dB: the energy halfway between the harmonics
    against the harmonics). f0: its pitch in Hz."""
    x = np.asarray(audio, float)[int(start * sr) : int(end * sr)]
    if not np.isfinite(f0) or len(x) < int(8 * sr / f0):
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
    full = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    ff = np.fft.rfftfreq(len(x), 1 / sr)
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
    w = int(0.02 * sr)
    loc = np.sqrt(np.convolve(d2**2, np.ones(w) / w, "same")) + 1e-5
    return int(((d2 > 10 * loc) & (d2 > 0.03)).sum())


# ---------------------------------------------------------------- what was asked: notes, phonemes, pitch
@dataclass(frozen=True)
class Span:
    """A sung note of the score in seconds. vowel: where its vowel starts (the plan's phoneme time; the note's
    start without a plan). first, last: it starts, ends a line. asked: the level its `dyn` asks, dB."""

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


def spans(score: Any, plan: Any = None) -> list[Span]:
    """Every sung note of the score (a hinase_toki.Score), with its vowel's start from the plan when one is given
    and holds the same sung notes."""
    rows = []
    beat = 0.0
    for i, n in enumerate(score):
        sung = n.midi is not None and n.lyric not in ("", "AP")
        rows.append((i, score.time_at(beat), score.time_at(beat + n.beats), n, sung))
        beat += n.beats
    count = sum(r[4] for r in rows)
    vowel: dict[int, float] = {}
    sound: dict[int, str] = {}
    for ph, a, _e, k in phones(plan) if plan is not None else []:
        if k >= 0 and ph in SUNG and k not in vowel:
            vowel[k], sound[k] = a, ph
    if vowel and max(vowel) >= count:  # the plan is of another score
        vowel = {}
    out = []
    k = 0
    for j, (i, a, e, n, sung) in enumerate(rows):
        if not sung:
            continue
        out.append(
            Span(
                index=i,
                start=a,
                end=e,
                midi=int(n.midi),
                lyric=n.lyric,
                vowel=min(max(vowel.get(k, a), a - 0.2), e - 0.01),
                first=j == 0 or not rows[j - 1][4],
                last=j == len(rows) - 1 or not rows[j + 1][4],
                asked=float(n.expr.get("dyn", 0.0)),
                sound=sound.get(k, n.lyric) if vowel else n.lyric,
            )
        )
        k += 1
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
    out: Array = np.abs(np.fft.rfft(seg * win, size, axis=1)) ** 2 * (2.0 / (nfft * float((win**2).sum())))
    if pad_to and pad_to > nfft:
        out *= nfft / pad_to  # as many more bins share the same power
    return out


def _db(power: Any) -> float:
    return float(10 * np.log10(np.maximum(power, 1e-20)))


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
    """The longest run of frames in lo..hi whose pitch moves under 1 semitone a second, when `least` or longer."""
    hz = np.asarray(f0[lo:hi], float)
    if len(hz) < 2:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        st = 12 * np.log2(np.where(hz > 0, hz, np.nan))
    slope = np.abs(np.gradient(st)) * SR / HOP
    ok = np.isfinite(slope) & (slope < 1.0)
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
        weighted = weighted[np.asarray(on, bool)[: len(weighted)]]
    if not len(weighted):
        return NAN
    return float(-0.691 + 10 * np.log10(np.mean(weighted**2) + 1e-20))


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

    def cross(i: int, level: float) -> float:
        """Where between i and i + 1 the level is crossed."""
        if i + 1 >= len(env) or env[i + 1] == env[i]:
            return float(i)
        return i + float(np.clip((level - env[i]) / (env[i + 1] - env[i]), 0.0, 1.0))

    return cross(hi - 1, 0.9 * top) - cross(lo, 0.1 * top) if hi > lo else 0.0


# ---------------------------------------------------------------- the sung pitch
def track(y: Array, guide: Array, sr: int = SR) -> tuple[Array, Array, Array]:
    """The pitch that was sung, read beside the pitch that was asked: (Hz, share, level dB) every THOP samples
    (value i at (i + 0.5) * THOP). guide: Hz per frame of HOP samples (0: nothing sung). The pitch is searched
    within 450 cents of the guide as the comb of harmonics that holds most of the spectrum, then read from the
    harmonics' own peaks; share is the part of the level under 5 kHz that stands on that comb. nan where the guide
    is 0 or the take is silent."""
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
    size = 8192
    for nfft, pick in ((1024, want >= 200.0), (2048, (want > 0) & (want < 200.0))):
        for lo in range(0, frames if pick.any() else 0, 2048):  # a part at a time: a long take stays in memory
            some = np.flatnonzero(pick[lo : lo + 2048])
            if not len(some):
                continue
            power = _stft_power(y, nfft, THOP, size, part=(lo, min(lo + 2048, frames)))
            hz[lo + some], share[lo + some], level[lo + some] = _comb(power[some], want[lo + some], sr)
    hz[level < -70.0] = np.nan
    return hz, share, level


def _comb(power: Array, want: Array, sr: int) -> tuple[Array, Array, Array]:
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
        comb += np.where(k <= count, power[rows[:, None], top[:, None] + np.arange(-8, 9)[None, :]].sum(axis=1), 0.0)
    f = np.arange(bins) * width
    total = power[:, (f >= 50) & (f <= 5000 * 1.3)].sum(axis=1)
    hz = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    share = np.clip(comb / np.maximum(total, 1e-20), 0.0, 1.0)
    level = 10 * np.log10(np.maximum(power.sum(axis=1), 1e-20))
    return hz, share, level


def vibrato(
    cents: Array, hop: float = THOP / SR, rate: float | None = None, level: Array | None = None
) -> dict[str, Any]:
    """The vibrato of a note's sung pitch (cents, a value every `hop` s; nan where nothing was read): a matched
    filter at the rate asked (searched within 1.5 Hz of it; 4 to 8 Hz without one). Returns `vib` (found: 10 cents
    or more each way, and the wobble mostly one sine), `vib_rate` (Hz), `vib_cents` (each way, where it has grown),
    `vib_delay` (s from the first value to where it reaches half of that) and `lvib` (dB each way the level moves
    at that rate; `level`: dB at the same times). The late part of the note has to hold a cycle and a half of it."""
    none = {"vib": False, "vib_rate": NAN, "vib_cents": 0.0, "vib_delay": NAN, "lvib": NAN}
    x = np.asarray(cents, float)
    ok = np.isfinite(x)
    if ok.sum() * hop < 0.3:
        return none
    t = np.arange(len(x)) * hop
    x = np.interp(t, t[ok], x[ok])
    centre = rate or 5.5
    wob = x - _mean_over(x, int(round(1 / (centre * hop))))
    tail = t >= min(0.4 * t[-1], t[-1] - 0.3)
    grid = np.arange(max(3.0, centre - 1.5), centre + 1.5 + 1e-9, 0.02) if rate else np.arange(4.0, 8.0 + 1e-9, 0.02)
    win = np.hanning(int(tail.sum()) + 2)[1:-1]
    seg = (wob[tail] - wob[tail].mean()) * win
    amp = np.abs(np.exp(-2j * np.pi * grid[:, None] * t[tail][None, :]) @ seg)
    j = int(np.argmax(amp))
    found = float(grid[j])
    if 0 < j < len(grid) - 1:
        a, b, c = amp[j - 1], amp[j], amp[j + 1]
        found += 0.02 * float(0.5 * (a - c) / (a - 2 * b + c)) if a - 2 * b + c != 0 else 0.0
    wob = x - _mean_over(x, int(round(1 / (found * hop))))
    extent = _demod(wob, t, found, hop)
    top = float(np.percentile(extent, 80))
    if top < VIB_LEAST:
        return {**none, "vib_cents": round(top, 1)}
    grown = extent >= 0.7 * top
    first = int(np.argmax(extent >= 0.5 * top))
    seg = (wob[tail] - wob[tail].mean()) * win  # the late part of the note: is it one sine at that rate?
    swing = 2 * abs(complex(np.exp(-2j * np.pi * found * t[tail]) @ seg)) / float(win.sum())
    pure = (swing**2 / 2) * float((win**2).sum()) / max(float(seg @ seg), 1e-9)
    peaked = 0 < j < len(grid) - 1  # a rate at the edge of the search is a drift, not a vibrato
    cycles_read = found * float(t[tail][-1] - t[tail][0])
    out: dict[str, Any] = {
        "vib": bool(swing >= 0.5 * VIB_LEAST and pure >= 0.4 and peaked and cycles_read >= 1.5),
        "vib_rate": round(found, 2),
        "vib_cents": round(float(np.median(extent[grown])), 1),
        "vib_delay": round(float(t[first]), 3),
        "lvib": NAN,
    }
    if level is not None and len(level) == len(x):
        lv = np.asarray(level, float)
        moved = lv - _mean_over(lv, int(round(1 / (found * hop))))
        out["lvib"] = round(float(np.median(_demod(moved, t, found, hop)[grown])), 2)
    return out


def _mean_over(x: Array, k: int) -> Array:
    """The moving mean over k values (edges: over what is there)."""
    k = max(1, min(int(k), len(x)))
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo, hi = np.clip(i - k // 2, 0, len(x)), np.clip(i - k // 2 + k, 0, len(x))
    out: Array = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return out


def _demod(x: Array, t: Array, rate: float, hop: float) -> Array:
    """How far x swings each way at `rate` around each time: a sine fitted over two periods."""
    k = max(3, int(round(2 / (rate * hop))) | 1)
    win = np.hanning(k + 2)[1:-1]
    turn = x * np.exp(-2j * np.pi * rate * t)
    num = np.convolve(turn, win, "same")
    den = np.convolve(np.ones(len(x)), win, "same")
    out: Array = 2 * np.abs(num / np.maximum(den, 1e-12))
    return out


# ---------------------------------------------------------------- one take
def measure(
    wav: Array,
    plan: Any,
    f0: Array | None,
    score: Any,
    *,
    asked: Mapping[int, Mapping[str, Any]] | None = None,
    notes: Sequence[Span] | None = None,
    sibilant: Sequence[tuple[float, float]] | None = None,
    sr: int = SR,
) -> dict[str, Any]:
    """A take measured note by note (see the module's notes for every name).

    wav: the take, mono at 44.1 kHz. plan: the song's plan (`song.plan`: the phoneme times and the pitch asked),
    or None. f0: Hz per frame of 512 samples, the pitch asked (None: the plan's; without a plan each note flat).
    score: the score that was sung (the performed one when a performance was).
    asked: by a note's place in the score, what the caller asked of it and the meter cannot read from the score:
    `{"vib": {"rate": Hz}}` (a vibrato, searched at that rate) and `{"gesture": {...}}` (kept for `paired`).
    notes, sibilant: the notes and the (start, end) of the sibilants in place of the score's and the plan's (for
    signals made without either).

    Returns `{"notes": [a dict a sung note], "take": {...}}`; a note's `trace` (the sung pitch, cents from the
    note, a value every THOP samples from the note's start) is for `paired`."""
    if sr != SR:
        raise ValueError(f"the meter reads {SR} Hz audio, not {sr}")
    y = np.asarray(wav, float).reshape(-1)
    rows = list(notes) if notes is not None else spans(score, plan)
    seconds = len(y) / sr
    if f0 is None:
        f0 = plan_f0(plan, seconds) if plan is not None else score_f0(rows, seconds)
    hz = np.asarray(f0, float)
    power = _stft_power(y, NFFT, HOP)
    frames = min(len(power), len(hz))
    power, hz = power[:frames], hz[:frames]
    fine = _stft_power(y, FINE, HOP, steep=True)[:frames]
    freq = np.arange(fine.shape[1]) * sr / FINE
    away = np.abs(freq[None, :] - hz[:, None] * np.round(freq[None, :] / np.maximum(hz, 1.0)[:, None]))
    free = (away >= 0.3 * hz[:, None]) & (away >= 5.0 * sr / FINE) & (hz > 0)[:, None] & (freq > 50.0)[None, :]
    ctx = _Context(y, hz, power, power * harmonic_mask(hz), fine, free, _lobes(power, hz, sr), *track(y, hz, sr))
    out = [_note(ctx, n, (asked or {}).get(n.index, {})) for n in rows]
    if sibilant is None and plan is not None:
        sibilant = [(a, e) for ph, a, e, _k in phones(plan) if ph in SIBILANTS]
    return {"notes": out, "take": _take(ctx, rows, out, sibilant or [])}


@dataclass
class _Context:
    y: Array
    hz: Array  # asked, per frame of HOP
    power: Array
    harm: Array
    fine: Array  # the spectrum the noise is read from (FINE samples, a steep window)
    free: Array  # its bins away from every harmonic: what is there is noise
    lobes: Array
    sung: Array  # per THOP
    share: Array
    level: Array

    def band(self, part: Array, rows: Array, lo: float, hi: float) -> float:
        f = np.arange(part.shape[1]) * SR / NFFT
        if not len(rows):
            return NAN
        return _db(part[rows][:, (f >= lo) & (f < hi)].sum(axis=1).mean())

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


def _note(ctx: _Context, n: Span, want: Mapping[str, Any]) -> dict[str, Any]:
    dur = n.end - n.start
    a, b = max(n.start + 0.3 * dur, n.vowel), n.start + 0.9 * dur
    lo, hi = int(np.ceil(a * SR / HOP - 0.5)), int(np.ceil(b * SR / HOP - 0.5))
    rows = np.arange(max(lo, 0), min(hi, len(ctx.hz)))
    rows = rows[ctx.hz[rows] > 0]
    out: dict[str, Any] = {"index": n.index, "midi": n.midi, "start": round(n.start, 4), "dur": round(dur, 4)}
    out["sound"] = n.sound
    out.update(first=n.first, last=n.last, asked=n.asked, late=round(1000 * (n.vowel - n.start), 1))
    out.update(_spectral(ctx, rows))
    seg = ctx.y[int(a * SR) : int(b * SR)]
    out["level"] = _db(np.mean(seg**2)) if len(seg) else NAN
    pitch = float(np.median(ctx.hz[rows])) if len(rows) else NAN
    out.update(_voice_quality(ctx, rows, a, b, pitch))
    out["attack"] = rise(ctx.y, SR, pitch, n.vowel - 0.06, min(n.end, n.vowel + 0.4)) if n.first else NAN
    out["release"] = rise(ctx.y, SR, pitch, max(n.vowel, n.end - 0.6), n.end + 0.08, falling=True) if n.last else NAN
    out.update(_pitch(ctx, n, want))
    out["gesture"] = want.get("gesture")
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


def _pitch(ctx: _Context, n: Span, want: Mapping[str, Any]) -> dict[str, Any]:
    lo, hi = int(n.start * SR / THOP), min(int(np.ceil(n.end * SR / THOP)), len(ctx.sung))
    with np.errstate(divide="ignore", invalid="ignore"):
        trace = 1200 * np.log2(ctx.sung[lo:hi] / (440.0 * 2.0 ** ((n.midi - 69) / 12)))
    t = (lo + np.arange(len(trace)) + 0.5) * THOP / SR - n.start
    dur = n.end - n.start
    body = (t >= 0.3 * dur) & (t <= 0.9 * dur) & np.isfinite(trace)
    out: dict[str, Any] = {"trace": trace, "off": NAN, "scoop": NAN, "high_ok": None, "vib_asked": "vib" in want}
    out.update(vibrato(np.full(1, np.nan)))
    if not body.any():
        return out
    settled = float(np.median(trace[body]))
    out["off"] = round(settled, 1)
    head = (t >= n.vowel - n.start) & (t <= n.vowel - n.start + min(0.15, 0.5 * dur)) & np.isfinite(trace)
    if head.any():
        out["scoop"] = round(max(0.0, settled - float(np.min(trace[head]))), 1)
    if n.midi >= HIGH:
        out["high_ok"] = bool(abs(settled) <= 50.0 and float(np.median(ctx.share[lo:hi][body])) >= 0.5)
    if dur >= HELD or "vib" in want:
        sung = t >= n.vowel - n.start
        rate = (want.get("vib") or {}).get("rate")
        got = vibrato(trace[sung], THOP / SR, float(rate) if rate else None, ctx.level[lo:hi][sung])
        if np.isfinite(got["vib_delay"]):
            got["vib_delay"] = round(got["vib_delay"] + max(0.0, n.vowel - n.start), 3)
        out.update(got)
    return out


def _median(values: Sequence[Any]) -> float:
    got = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(got)) if got else NAN


NOTE_MEDIANS = (
    "presence", "low", "air", "noise_hi", "h1h2", "h1a3", "hnr", "cpp", "jitter", "shimmer", "sub", "am", "attack",
    "release", "level", "off", "scoop",
)  # fmt: skip


def _take(
    ctx: _Context, rows: Sequence[Span], notes: Sequence[dict[str, Any]], sibilant: Sequence[tuple[float, float]]
) -> dict[str, Any]:
    out: dict[str, Any] = {key: _median([n[key] for n in notes]) for key in NOTE_MEDIANS}
    for name in ("harm", "noise"):
        out[name] = [_median([n[name][k] for n in notes]) for k in range(len(BANDS))]
    out["notes"] = len(notes)
    levels = np.array([n["level"] for n in notes if np.isfinite(n["level"])])
    out["level_sd"] = float(levels.std()) if len(levels) else NAN
    out["level_range"] = float(np.percentile(levels, 90) - np.percentile(levels, 10)) if len(levels) else NAN
    pairs = np.array([(n["level"], n["asked"]) for n in notes if np.isfinite(n["level"])])
    out["follows_res"] = NAN
    if len(pairs) and np.ptp(pairs[:, 1]) > 0:
        rest = (pairs[:, 0] - np.median(pairs[:, 0])) - (pairs[:, 1] - np.median(pairs[:, 1]))
        out["follows_res"] = float(np.median(np.abs(rest)))
    on = np.zeros(len(ctx.y), bool)
    for n in rows:
        on[int(n.start * SR) : int(n.end * SR)] = True
    out["loudness"] = lufs(ctx.y, SR, on) if on.any() else NAN
    sung = ctx.y[on]
    out["crest"] = _db(np.max(np.abs(sung)) ** 2) - _db(np.mean(sung**2)) if len(sung) and np.any(sung) else NAN
    hiss = np.zeros(len(ctx.power), bool)
    for a, e in sibilant:
        hiss[int(np.ceil(a * SR / HOP - 0.5)) : int(np.ceil(e * SR / HOP - 0.5))] = True
    out["sibilance"] = ctx.band(ctx.power, np.flatnonzero(hiss), 5000, 10000)
    out.update(_take_pitch(notes))
    out.update(_rests(ctx.y, rows))
    out["clicks"] = clicks(ctx.y.astype(np.float32), SR)
    return out


def _take_pitch(notes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    asked = [n for n in notes if n["vib_asked"]]
    held = [n for n in notes if n["dur"] >= HELD]
    with_vib = [n for n in notes if n["vib"]]
    scoops = [n["scoop"] for n in notes if np.isfinite(n["scoop"])]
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


def _rests(y: Array, rows: Sequence[Span]) -> dict[str, Any]:
    """`leaks` (stretches of 40 ms or more in the rests, away from the notes' edges, within 30 dB of the sung
    level) and `rest_noise` (the rests' median level under the sung level, dB)."""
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
        edge |= (t >= n.start - 0.12) & (t < n.end + 0.15)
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


def _pooled_envelope(notes: Sequence[Sequence[tuple[float, float]]], grid: Array, width: float) -> Array:
    """One envelope (dB over log Hz) through the partials of several notes of one vowel: each note's own level
    is taken out, so that notes on different pitches fill each other's gaps between the harmonics."""
    x = np.concatenate([np.log([p[0] for p in n]) for n in notes])
    v = np.concatenate([[p[1] for p in n] for n in notes])
    which = np.concatenate([np.full(len(n), i) for i, n in enumerate(notes)])
    own = np.array([v[which == i].mean() for i in range(len(notes))])
    env = _local_line(x, v - own[which], grid, width)
    for _ in range(4):
        own = np.array([(v[which == i] - np.interp(x[which == i], grid, env)).mean() for i in range(len(notes))])
        env = _local_line(x, v - own[which], grid, width)
    return env


def formant_lag(
    styled: Sequence[Sequence[tuple[float, float]]],
    plain: Sequence[Sequence[tuple[float, float]]],
    sounds: Sequence[str] | None = None,
) -> float:
    """How far up the frequency axis the styled notes' harmonic envelope lies from the plain notes', % (+: the
    formants higher). Each note is its partials, (Hz, dB), the same notes in both. sounds: each note's vowel; the
    notes of one vowel are laid into one envelope (a note alone knows its envelope only at its harmonics; notes on
    other pitches fill the gaps), smoothed alike in both takes, and one shift is fitted over all vowels
    (0.3-4.5 kHz). With one pitch a vowel the shift reads too small: `measure` counts the pitches."""
    grid = np.linspace(np.log(200.0), np.log(5200.0), 400)
    inside = (grid >= np.log(300.0)) & (grid <= np.log(4500.0))
    shifts = np.arange(-12.0, 12.0 + 1e-9, 0.25)
    cost = np.zeros(len(shifts))
    names = list(sounds) if sounds is not None else [""] * len(styled)
    used = 0
    for name in sorted(set(names)):
        pick = [i for i, s in enumerate(names) if s == name and len(styled[i]) >= 4 and len(plain[i]) >= 4]
        if not pick:
            continue
        one = _pooled_envelope([styled[i] for i in pick], grid, 0.06)
        two = _pooled_envelope([plain[i] for i in pick], grid, 0.06)
        for j, s in enumerate(shifts):
            rest = one[inside] - np.interp(grid[inside] - np.log1p(s / 100.0), grid, two)
            cost[j] += len(pick) * float(np.mean((rest - rest.mean()) ** 2))
        used += len(pick)
    if not used:
        return NAN
    j = int(np.clip(np.argmin(cost), 1, len(shifts) - 2))
    a, b, c = cost[j - 1], cost[j], cost[j + 1]
    return float(shifts[j]) + (0.25 * float(0.5 * (a - c) / (a - 2 * b + c)) if a - 2 * b + c > 0 else 0.0)


PAIRED = (*NOTE_MEDIANS, "late", "vib_cents")


def paired(style: Mapping[str, Any], plain: Mapping[str, Any]) -> dict[str, Any]:
    """A styled take against the plain take of the same score and seed (two results of `measure`): for every
    numeric note measure the median over the notes of styled minus plain; `harm` and `noise` by band; the takes'
    own numbers as differences (`level_sd`, `loudness`, ...) and as a ratio where a target is one (`level_range_x`);
    `formant`; and by the kind of gesture asked (`gesture`: {kind: {"gain", "r", "notes"}}), with `gesture_gain`
    and `gesture_r` over all kinds. Notes are matched by their place in the score."""
    theirs = {n["index"]: n for n in plain["notes"]}
    both = [(n, theirs[n["index"]]) for n in style["notes"] if n["index"] in theirs]
    out: dict[str, Any] = {"notes": len(both)}
    for key in PAIRED:
        out[key] = _median([a[key] - b[key] for a, b in both])
    for name in ("harm", "noise"):
        out[name] = [_median([a[name][k] - b[name][k] for a, b in both]) for k in range(len(BANDS))]
    one, two = style["take"], plain["take"]
    for key in ("level_sd", "level_range", "follows_res", "loudness", "crest", "sibilance", "rest_noise", "onset_sd"):
        out[key] = float(one[key] - two[key])
    for key in (
        "vib_recall",
        "vib_share",
        "vib_rate",
        "vib_delay",
        "lvib",
        "scoop_share",
        "high_ok",
        "leaks",
        "clicks",
    ):
        out[key] = one[key]  # of the styled take itself: a target on these is absolute
    out["level_range_x"] = float(one["level_range"] / two["level_range"]) if two["level_range"] > 0 else NAN
    out["formant"] = formant_lag(
        [a["partials"] for a, _ in both], [b["partials"] for _, b in both], [a["sound"] for a, _ in both]
    )
    out["formant_pitches"] = len({(a["sound"], a["midi"]) for a, _ in both}) / max(
        1, len({a["sound"] for a, _ in both})
    )
    kinds: dict[str, list[tuple[float, float]]] = {}
    for a, b in both:
        want = a.get("gesture")
        if not want:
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
