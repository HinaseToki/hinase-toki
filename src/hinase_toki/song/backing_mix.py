"""Mixes a rendered vocal with an accompaniment synthesised from the song's MIDI (no soundfont): a sound
per instrument family, noise/sine drums, the MIDI's own volume, expression, pan, pedal and pitch bends;
the vocal gets a high-pass, a de-esser, gentle 3:1 compression, a wide quiet double, an echo on the beat
and a short reverb; the mix is mastered to a streaming level.

    python -m hinase_toki.song.backing_mix song.mid 15 vocal.wav mix.wav --level 1.2
    ... --harmony upper.wav --harmony lower.wav          # parts made with hinase_toki.song.harmony

<melody track> is skipped (the voice sings it). --level is the backing's loudness relative to the voice.
"""

from __future__ import annotations

import argparse

import numpy as np

from .._audio import SR, load
from ._midi import MidiFile
from .master import lufs, master, write

# (harmonic amplitudes, attack s, decay time constant s (None = sustain), release s, gain)
FAMILY = {
    "piano": ([1, 0.5, 0.25, 0.12, 0.06], 0.005, 0.9, 0.08, 0.22),
    "epiano": ([1, 0.3, 0.08], 0.005, 1.2, 0.1, 0.18),
    "strings": ([1, 0.6, 0.45, 0.3, 0.2, 0.12], 0.08, None, 0.15, 0.10),
    "guitar": ([1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3], 0.005, None, 0.06, 0.07),
    "bass": ([1, 0.45, 0.15], 0.005, 2.0, 0.05, 0.30),
    "bell": ([1], 0.002, 1.2, 0.3, 0.14),
    "organ": ([1], 0.01, None, 0.06, 0.09),
    "pluck": ([1], 0.003, 0.6, 0.06, 0.16),
    "choir": ([1], 0.12, None, 0.2, 0.10),
    "brass": ([1], 0.05, None, 0.08, 0.10),
    "reed": ([1], 0.04, None, 0.07, 0.10),
    "flute": ([1], 0.06, None, 0.08, 0.12),
    "lead": ([1], 0.008, None, 0.06, 0.08),
    "pad": ([1], 0.3, None, 0.4, 0.08),
    "perc": ([1], 0.002, 0.15, 0.05, 0.30),
}
PAN = {
    "piano": -0.25,
    "epiano": 0.3,
    "strings": 0.45,
    "guitar": -0.5,
    "bass": 0.0,
    "bell": 0.35,
    "organ": -0.35,
    "pluck": 0.4,
    "choir": 0.2,
    "brass": 0.3,
    "reed": -0.3,
    "flute": 0.25,
    "lead": 0.15,
    "pad": -0.2,
    "perc": 0.1,
}
# General MIDI program -> family, by the first program of each range
_GM = [
    (0, "piano"),
    (4, "epiano"),
    (6, "pluck"),
    (8, "bell"),
    (16, "organ"),
    (24, "pluck"),
    (29, "guitar"),
    (32, "bass"),
    (40, "strings"),
    (45, "pluck"),
    (47, "perc"),
    (48, "strings"),
    (52, "choir"),
    (55, "brass"),
    (64, "reed"),
    (72, "flute"),
    (80, "lead"),
    (88, "pad"),
    (104, "pluck"),
    (112, "bell"),
    (115, "perc"),
    (120, "pad"),
]


def family(program: int) -> str:
    return next(f for first, f in reversed(_GM) if program >= first)


def _lowpass(y: np.ndarray, hz: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    return sosfilt(butter(2, hz, "low", fs=SR, output="sos"), y).astype(np.float32)


def _partials(f, t, n, tilt, tau, inharm=0.0, phase_seed=0):
    """Sum of n partials (amplitude k**-tilt, partial k decays with time constant tau(k), stretched
    by inharmonicity like a real string)."""
    rng = np.random.default_rng(phase_seed)
    y = np.zeros(len(t), np.float32)
    for k in range(1, n + 1):
        fk = k * f * np.sqrt(1 + inharm * k * k)
        if fk >= SR / 2 - 500:
            break
        y += (k**-tilt) * np.exp(-t / tau(k)) * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28))
    return y


def tone(note: float, dur: float, vel: int, fam: str) -> np.ndarray:
    """One note of an instrument family, shaped to sound played rather than generated: string
    inharmonicity and partial-by-partial decay (piano), a detuned bowed section with late vibrato
    (strings), plucked partials through a drive and a cabinet (guitar), soft-bell FM (e-piano)."""
    harm, att, dec, rel, gain = FAMILY[fam]
    n = int((dur + rel) * SR)
    t = np.arange(n) / SR
    f = 440 * 2 ** ((note - 69) / 12)
    seed = int(note * 7 + dur * 1000) % 9973
    if fam == "piano":
        body = lambda k: 1.8 * (1 + 110 / f) / (1 + 0.35 * k)
        y = 0.5 * (
            _partials(f * 2 ** (0.8 / 1200), t, 16, 1.3, body, 0.0004, seed)
            + _partials(f * 2 ** (-0.8 / 1200), t, 16, 1.3, body, 0.0004, seed + 1)
        )  # two strings beat
        ham = np.random.default_rng(seed).standard_normal(min(n, int(0.012 * SR))) * 0.25
        y[: len(ham)] += _lowpass(ham * np.linspace(1, 0, len(ham)), 3000)
        env = np.minimum(1, t / att)
    elif fam == "epiano":
        idx = 2.2 * np.exp(-t * 3.0) + 0.4  # FM: bright at the strike, then round
        y = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
        y += 0.12 * np.exp(-t * 18) * np.sin(2 * np.pi * f * 14 * t)  # the tine
        env = np.minimum(1, t / att) * np.exp(-t / 1.6)
    elif fam == "strings":
        y = np.zeros(n, np.float32)
        vib_on = np.clip((t - 0.25) / 0.3, 0, 1)  # vibrato comes in after the bow settles
        for v, cents in enumerate((-7, 0, 6)):
            rate = 5.2 + 0.4 * v
            dev = 2 ** ((cents + 9 * vib_on * np.sin(2 * np.pi * rate * t + v)) / 1200)
            ph = 2 * np.pi * np.cumsum(f * dev) / SR
            for k in range(1, 18):
                if k * f > 9000:
                    break
                y += (k**-1.5) * np.sin(k * ph + k * v)
        y = _lowpass(y / 3, 5500)
        env = np.minimum(1, t / 0.15)
    elif fam == "guitar":
        y = _partials(f, t, 14, 1.0, lambda k: 1.2 / (1 + 0.25 * k), 0.0, seed)
        y = np.tanh(3.0 * y)  # drive
        y = _lowpass(y, 3500)  # cabinet
        env = np.minimum(1, t / att)
    elif fam == "bass":
        y = _partials(f, t, 8, 1.4, lambda k: 1.6 / (1 + 0.5 * k), 0.0, seed)
        y = _lowpass(y, 1500)
        env = np.minimum(1, t / att)
    elif fam == "bell":
        y = sum(
            a * np.sin(2 * np.pi * f * r * t + 1) * np.exp(-t * d)
            for r, a, d in ((1, 1, 2), (2.76, 0.5, 4), (5.4, 0.25, 8), (8.93, 0.12, 14))
            if f * r < SR / 2
        )
        env = np.minimum(1, t / att)
    elif fam == "organ":
        y = (
            sum(
                a * np.sin(2 * np.pi * f * r * t + r)
                for r, a in ((0.5, 0.4), (1, 1), (1.5, 0.3), (2, 0.6), (3, 0.35), (4, 0.3), (6, 0.12), (8, 0.1))
                if f * r < SR / 2
            )
            / 2
        )
        y = y * (1 + 0.06 * np.sin(2 * np.pi * 6.2 * t))
        env = np.minimum(1, t / att)
    elif fam == "pluck":
        y = _partials(f, t, 14, 1.1, lambda k: 1.1 / (1 + 0.5 * k), 0.0002, seed)
        env = np.minimum(1, t / att)
    elif fam in ("choir", "brass", "reed", "flute", "lead", "pad"):
        vib = {"choir": 9, "brass": 5, "reed": 8, "flute": 10, "lead": 6, "pad": 4}[fam] * np.clip(
            (t - 0.25) / 0.3, 0, 1
        )
        y = np.zeros(n, np.float32)
        for v, cents in enumerate({"choir": (-9, 0, 8), "pad": (-8, 0, 7), "lead": (-5, 5)}.get(fam, (0,))):
            ph = 2 * np.pi * np.cumsum(f * 2 ** ((cents + vib * np.sin(2 * np.pi * (5 + 0.3 * v) * t + v)) / 1200)) / SR
            for k in range(1, {"flute": 5, "pad": 10}.get(fam, 24)):
                if k * f > 11000:
                    break
                if fam == "reed" and k % 2 == 0:
                    continue  # a closed pipe: odd partials
                form = 1.0
                if fam == "choir":  # an "a"-like vowel
                    form = (
                        sum(np.exp(-(((k * f - c) / w) ** 2)) for c, w in ((750, 250), (1150, 300), (2700, 500))) + 0.08
                    )
                y += (
                    form
                    * k ** -{"flute": 2.2, "reed": 1.0, "brass": 1.1, "lead": 1.0, "choir": 0.6, "pad": 1.4}[fam]
                    * np.sin(k * ph + k * v)
                )
        if fam == "brass":  # brightness opens with the attack
            soft = _lowpass(y, 1200)
            open_ = np.clip(t / 0.12, 0, 1)
            y = soft * (1 - open_) + _lowpass(y, 5000) * open_
        elif fam in ("lead", "pad"):
            y = _lowpass(y, 6500 if fam == "lead" else 2500)
        elif fam == "flute":
            y = y + 0.04 * _lowpass(np.random.default_rng(seed).standard_normal(n).astype("float32"), 4000)
        y = y / {"choir": 3, "pad": 2, "lead": 1.6, "brass": 1.4}.get(fam, 1)
        env = np.minimum(1, t / att)
    elif fam == "perc":
        g = np.random.default_rng(seed).standard_normal(n)
        y = np.sin(2 * np.pi * np.cumsum(f * 0.5 * (1 + 0.5 * np.exp(-t * 30))) / SR) * np.exp(
            -t * 12
        ) + 0.25 * _lowpass(g, 3000) * np.exp(-t * 30)
        env = np.minimum(1, t / att)
    else:
        y = _partials(f, t, len(harm), 1.0, lambda k: 1.0)
        env = np.minimum(1, t / att)
    env = env * np.clip((dur + rel - t) / rel, 0, 1)
    return (y * env * gain * (vel / 127)).astype(np.float32)


_DRUMS: dict = {}


def drum(note: int, vel: int, rng: np.random.Generator) -> np.ndarray:
    """Drum hits from filtered noise and swept sines (a few variations of each, picked at random)."""
    from scipy.signal import butter, sosfilt

    kind = (
        "kick"
        if note in (35, 36)
        else "snare"
        if note in (37, 38, 39, 40)
        else "hat_o"
        if note == 46
        else "hat"
        if note in (42, 44)
        else "cym"
        if note in (49, 51, 52, 55, 57, 59)
        else "tom"
    )
    key = (kind, note if kind == "tom" else 0)
    if key not in _DRUMS:
        r = np.random.default_rng(len(_DRUMS) + 11)
        bank = []
        for _ in range(4):
            if kind == "kick":
                t = np.arange(int(0.3 * SR)) / SR
                y = np.sin(2 * np.pi * np.cumsum(45 + 110 * np.exp(-t * 35)) / SR) * np.exp(-t * 11)
                click = sosfilt(butter(2, 2500, "high", fs=SR, output="sos"), r.standard_normal(len(t))) * np.exp(
                    -t * 400
                )
                y, g = y + 0.3 * click, 0.55
            elif kind == "snare":
                t = np.arange(int(0.22 * SR)) / SR
                noise = sosfilt(butter(2, [1200, 9000], "band", fs=SR, output="sos"), r.standard_normal(len(t)))
                y, g = 0.8 * noise * np.exp(-t * 18) + 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30), 0.32
            elif kind in ("hat", "hat_o"):
                t = np.arange(int((0.3 if kind == "hat_o" else 0.07) * SR)) / SR
                noise = sosfilt(butter(3, 7000, "high", fs=SR, output="sos"), r.standard_normal(len(t)))
                y, g = noise * np.exp(-t * (10 if kind == "hat_o" else 55)), 0.09
            elif kind == "cym":
                t = np.arange(int(1.5 * SR)) / SR
                noise = sosfilt(butter(2, 5000, "high", fs=SR, output="sos"), r.standard_normal(len(t)))
                y, g = noise * np.exp(-t * 2.5), 0.05
            else:
                t = np.arange(int(0.35 * SR)) / SR
                f = 80 + (note - 41) * 12
                y, g = np.sin(2 * np.pi * np.cumsum(f * (1 + 0.4 * np.exp(-t * 20))) / SR) * np.exp(-t * 9), 0.3
            bank.append((y * g).astype(np.float32))
        _DRUMS[key] = bank
    bank = _DRUMS[key]
    return bank[int(rng.integers(len(bank)))] * (vel / 127)


def bend(y: np.ndarray, points: list[tuple[float, float]]) -> np.ndarray:
    """A note with its pitch bends: [(seconds, semitones)] held until the next one, over 10 ms steps."""
    if not points:
        return y
    n, step = len(y), int(0.01 * SR)
    semi = np.zeros(n)
    for t, v in points:
        semi[max(0, int(t * SR)) :] = v
    k = np.ones(step) / step
    semi = np.convolve(np.pad(semi, step, mode="edge"), k, "same")[step : step + n]
    at = np.concatenate([[0], np.cumsum(2 ** (semi / 12))[:-1]])
    return np.interp(at, np.arange(n), y, right=0.0).astype("float32")


def backing(midi_path: str, melody_track: int):
    """Stereo accompaniment (L, R) of every track but the melody."""
    mf = MidiFile(midi_path)
    total = int((mf.length + 2) * SR)
    L, R = np.zeros(total, np.float32), np.zeros(total, np.float32)
    rng = np.random.default_rng(0)

    def add(y, s, pan):
        a = int(s * SR)
        n = min(len(y), total - a)
        if n > 0:
            L[a : a + n] += y[:n] * np.cos((pan + 1) * np.pi / 4) * 1.41
            R[a : a + n] += y[:n] * np.sin((pan + 1) * np.pi / 4) * 1.41

    for i in range(len(mf.tracks)):
        ch = mf.channel(i)
        if i == melody_track or ch is None:
            continue
        drums = ch == 9
        for p in mf.played(i):
            if p.gain <= 0:
                continue
            # played, not sequenced: a few ms early or late, a little louder or softer
            s = max(0.0, p.start + rng.normal(0, 0.004 if drums else 0.007))
            v = int(np.clip(p.velocity * rng.normal(1.0, 0.07), 20, 127))
            if drums:
                pan = 0.0 if p.note in (35, 36, 38, 40) else (0.3 if p.note < 45 else -0.3)
                add(drum(p.note, v, rng) * min(1.27, p.gain), s, pan)
            else:
                fam = family(p.program)
                pan = p.pan if p.pan is not None else PAN[fam] * (1 if i % 2 else -1)
                add(bend(tone(p.note, p.dur, v, fam), p.bend) * min(1.27, p.gain), s, pan)
    return L, R


def double(v: np.ndarray, cents: float = 9.0, level_: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Two quiet copies, a little sharp on one side and flat on the other, a few ms late: a wider voice
    (the pitch moves by a slowly drifting delay, so the timing stays)."""
    out = []
    n = np.arange(len(v))
    for side, (c, base, rate) in enumerate(((cents, 0.018, 0.31), (-cents, 0.026, 0.37))):
        depth = (2 ** (abs(c) / 1200) - 1) / (2 * np.pi * rate)  # peak pitch change = c cents
        d = (base + depth * (1 + np.sin(2 * np.pi * rate * n / SR + side * 2))) * SR
        out.append((level_ * np.interp(n - d, n, v, left=0.0)).astype("float32"))
    return out[0], out[1]


def delay(v: np.ndarray, seconds: float, feedback: float = 0.3, repeats: int = 4) -> np.ndarray:
    """Darkening echoes every `seconds` (the voice itself is not in it)."""
    out = np.zeros_like(v)
    e, d = v, int(seconds * SR)
    for k in range(1, repeats + 1):
        e = _lowpass(e, 5000) * (feedback if k > 1 else 1.0)
        a = d * k
        if a >= len(v):
            break
        out[a:] += e[: len(v) - a]
    return out


def reverb_ir(sec=1.8, decay=3.2, seed=1):
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    lp = butter(2, 6000, "low", fs=SR, output="sos")  # darker tail
    out = []
    for _ in range(2):  # decorrelated left / right
        x = sosfilt(lp, rng.standard_normal(len(t)) * np.exp(-t * decay))
        out.append(np.concatenate([np.zeros(int(0.025 * SR)), x / np.sqrt(np.sum(x**2))]).astype(np.float32))
    return out


def compress(x: np.ndarray, threshold_db=-20.0, ratio=3.0, attack=0.01, release=0.12) -> np.ndarray:
    """Gentle compression so quiet words come forward (block-wise envelope follower)."""
    env, e, B = np.zeros_like(x), 0.0, 64
    att, rel = np.exp(-B / (attack * SR)), np.exp(-B / (release * SR))  # per block of B samples
    ax = np.abs(x)
    for i in range(0, len(x), B):
        v = ax[i : i + B].max()
        e = att * e + (1 - att) * v if v > e else rel * e + (1 - rel) * v
        env[i : i + B] = e
    thr = 10 ** (threshold_db / 20) * ax.max()
    gain = np.where(env > thr, thr * (env / thr) ** (1 / ratio) / np.maximum(env, 1e-9), 1.0)
    return (x * gain).astype(np.float32)


def de_ess(x: np.ndarray, freq: float = 5500.0, share: float = 0.3, ratio: float = 4.0) -> np.ndarray:
    """Takes the edge off harsh s/sh: where the band above `freq` carries more than `share` of the
    energy, that band is turned down (4:1 above the threshold); the rest of the voice is untouched."""
    from scipy.signal import butter, sosfiltfilt

    hi = sosfiltfilt(butter(4, freq, "high", fs=SR, output="sos"), x).astype("float32")
    lo = x - hi  # zero-phase split: lo + hi == x
    B = 256
    n = len(x) // B * B
    e_hi = np.sqrt(np.mean(hi[:n].reshape(-1, B) ** 2, 1)) + 1e-9
    e_all = np.sqrt(np.mean(x[:n].reshape(-1, B) ** 2, 1)) + 1e-9
    r = e_hi / e_all
    g = np.where(r > share, (share / r) ** (1 - 1 / ratio), 1.0)
    g = np.convolve(g, np.ones(5) / 5, mode="same")  # smooth (about 30 ms)
    gain = np.ones(len(x), "float32")
    gain[:n] = np.repeat(g, B)
    return (lo + hi * gain).astype("float32")


def level(x: np.ndarray, window: float = 2.0, limit_db: float = 3.0) -> np.ndarray:
    """Evens out the vocal from phrase to phrase (lines were rendered separately): each stretch is
    nudged toward the song's typical sung level, by at most `limit_db`, changing slowly."""
    B = int(0.05 * SR)
    n = len(x) // B * B
    e = np.sqrt(np.mean(x[:n].reshape(-1, B) ** 2, 1)) + 1e-9
    sung = e > 0.1 * e.max()
    if not sung.any():
        return x
    target = np.median(e[sung])
    w = max(1, int(window / 0.05))
    ker = np.ones(w) / w
    local = np.sqrt(
        np.convolve(np.where(sung, e**2, 0), ker, "same") / np.maximum(np.convolve(sung * 1.0, ker, "same"), 1e-3)
    )
    g = np.clip(target / np.maximum(local, 1e-9), 10 ** (-limit_db / 20), 10 ** (limit_db / 20))
    g = np.convolve(g, ker, "same")
    gain = np.ones(len(x), "float32")
    gain[:n] = np.repeat(g, B)
    return (x * gain).astype("float32")


def ducking(voc: np.ndarray, depth_db: float = 2.5) -> np.ndarray:
    """Backing gain: down by up to `depth_db` while the voice is loud (20 ms down, 250 ms back up)."""
    B = 256
    n = len(voc) // B * B
    e = np.sqrt(np.mean(voc[:n].reshape(-1, B) ** 2, 1))
    e = e / (np.percentile(e[e > 0], 95) + 1e-9) if (e > 0).any() else e
    target = 1 - (1 - 10 ** (-depth_db / 20)) * np.clip(e, 0, 1)
    g, out = 1.0, np.empty_like(target)
    att, rel = np.exp(-B / (0.02 * SR)), np.exp(-B / (0.25 * SR))
    for i, v in enumerate(target):
        g = att * g + (1 - att) * v if v < g else rel * g + (1 - rel) * v
        out[i] = g
    gain = np.ones(len(voc), "float32")
    gain[:n] = np.repeat(out, B)
    return gain


def read_vocal(path: str, total: int) -> np.ndarray:
    voc = np.asarray(load(path), np.float32)
    return np.pad(voc, (0, max(0, total - len(voc))))[:total]


def vocal_chain(voc: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    voc = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), voc).astype(np.float32)  # no rumble
    voc = compress(level(de_ess(voc)))
    return voc / max(1e-6, float(np.abs(voc).max()))


def mix(
    midi_path: str,
    melody_track: int,
    vocal_path: str,
    out: str,
    backing_level: float = 1.2,
    harmonies: tuple = (),
    doubled: float = 0.25,
    echo: float = 0.10,
    target: float = -14.0,
):
    from scipy.signal import fftconvolve

    L, R = backing(midi_path, melody_track)
    total = len(L)
    voc = vocal_chain(read_vocal(vocal_path, total))
    beat = 60 / MidiFile(midi_path).bpm
    while beat > 0.5:  # an echo of 0.25-0.5 s whatever the tempo
        beat /= 2
    dl, dr = double(voc, level_=doubled)
    ec = echo * delay(voc, beat)
    ir = reverb_ir()
    vl, vr = (voc + w + ec + 0.22 * fftconvolve(voc + ec, h)[:total] for w, h in ((dl, ir[0]), (dr, ir[1])))
    for k, h in enumerate(harmonies):  # behind the lead, left and right
        y = 0.4 * vocal_chain(read_vocal(h, total))
        pan = (-0.6, 0.6, -0.35, 0.35)[k % 4]
        for side, g in ((vl, np.cos((pan + 1) * np.pi / 4)), (vr, np.sin((pan + 1) * np.pi / 4))):
            side += g * 1.41 * (y + 0.3 * fftconvolve(y, ir[0])[:total])
    bl, br = (x + 0.18 * fftconvolve(x, h)[:total] for x, h in zip((L, R), ir))
    rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-3] ** 2)) if (np.abs(x) > 1e-3).any() else 1.0  # noqa: E731
    k = rms(voc) / rms((bl + br) / 2) * backing_level
    duck = ducking(voc)  # the backing makes room while she sings
    st = np.stack([vl + k * bl * duck, vr + k * br * duck], 1)
    st = master(st, target)
    write(out, st)
    print(f"wrote {out}: {total / SR:.1f} s stereo, backing level {backing_level}, {lufs(st):.1f} LUFS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midi")
    ap.add_argument("melody_track", type=int, help="the track the voice sings (left out of the backing)")
    ap.add_argument("vocal")
    ap.add_argument("out")
    ap.add_argument("--level", type=float, default=1.2, help="backing loudness relative to the voice")
    ap.add_argument(
        "--harmony", action="append", default=[], help="another sung part, mixed behind the lead (repeatable)"
    )
    ap.add_argument("--double", type=float, default=0.25, help="level of the wide double (0: none)")
    ap.add_argument("--echo", type=float, default=0.10, help="level of the echo (0: none)")
    ap.add_argument("--target", type=float, default=-14.0, help="loudness of the result (LUFS)")
    a = ap.parse_args()
    mix(a.midi, a.melody_track, a.vocal, a.out, a.level, tuple(a.harmony), a.double, a.echo, a.target)


if __name__ == "__main__":
    main()
