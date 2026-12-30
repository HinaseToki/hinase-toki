"""A finished vocal made to sound recorded: what was done by hand on the first covers, as one pass.

    toki song post vocal.wav score.txt --tempo 137 --takes 'takes/*.wav' --breaths 'takes/a*.wav' out.wav

1. splice: a rough note (cleanliness under 3 dB) or one clearly off pitch (over .4 semitone, .1 s or longer)
   comes from the take that sings it and its neighbours with fewer faults - level-matched over the note
   +-100 ms, 20 ms fades, nothing changed where no take is better;
2. attacks: the band over 3 kHz is held to +4 dB over its own 30 ms before (or half the body under 3 kHz),
   at most 6 dB of reduction - a consonant's spike, not the consonant (a global breathiness cut weakens them);
3. breaths: rests of .2 s or more get the loudest breath the full takes drew there, 21 dB (rests of .4 s or
   more) or 25 dB (shorter) under the next note, a 60 ms rise and a 12 ms release before its
   consonant;
4. booth: diffuse early reflections (6 short noise bursts 4-23 ms, not a comb), a soft top (~-2 dB over 15 kHz),
   a gentle tanh preamp and a -68 dB band-limited (120 Hz-9 kHz) mic floor faded in and out over 2 s.
"""

from __future__ import annotations

from typing import Any

import argparse
import glob
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt, sosfiltfilt

from .._audio import read_wav, write_wav
from . import _en as en
from . import judge as jd

STEPS = ("splice", "attacks", "breaths", "booth")  # in this order; song.yaml assemble.post: a list of them
REFLECTIONS = ((0.0042, 0.06), (0.0067, 0.045), (0.0093, 0.035), (0.0131, 0.025), (0.0178, 0.018), (0.0234, 0.012))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2) + 1e-12))


def fit(x: np.ndarray, n: int) -> np.ndarray:
    return np.pad(x, (0, max(0, n - len(x))))[:n]


def needs_fix(
    rows: np.ndarray, notes: list[jd.Sung], clean: float = 3.0, off: float = 0.4, min_dur: float = 0.1
) -> list[int]:
    return [i for i in range(len(notes)) if rows[i, 4] < clean or (rows[i, 0] > off and notes[i].dur >= min_dur)]


def splice(
    v: np.ndarray,
    takes: dict[str, np.ndarray],
    sr: int,
    notes: list[jd.Sung],
    fade: float = 0.02,
    pad: float = 0.03,
    level: float = 0.1,
) -> list[tuple[int, str]]:
    """Rough or off notes of v (in place) from the take that sings them clean. Returns (note, take) replaced."""
    if not takes:
        return []
    takes = {k: fit(x, len(v)) for k, x in takes.items()}
    rows = {k: jd.analyse(x, sr, notes) for k, x in takes.items()}
    r0 = jd.analyse(v, sr, notes)
    done = []
    for i in needs_fix(r0, notes):
        n, w = notes[i], slice(max(0, i - 1), i + 2)
        best = min(takes, key=lambda k: (jd.faults(rows[k][w]), -rows[k][i, 4], k))
        if jd.faults(rows[best][w]) >= jd.faults(r0[w]):
            continue
        a, b = max(0, int((n.start - pad) * sr)), min(len(v), int((n.start + n.dur + pad) * sr))
        w0, w1 = max(0, int((n.start - level) * sr)), min(len(v), int((n.start + n.dur + level) * sr))
        y = takes[best]
        g = rms(v[w0:w1]) / rms(y[w0:w1])
        k = min(int(fade * sr), (b - a) // 2)
        env = np.ones(b - a)
        env[:k], env[len(env) - k :] = np.linspace(0, 1, k), np.linspace(1, 0, k)
        v[a:b] = v[a:b] * (1 - env) + y[a:b] * g * env
        done.append((i, best))
    return done


def ease_attacks(
    v: np.ndarray, sr: int, split: float = 3000.0, over_db: float = 4.0, max_db: float = 6.0, before: float = 0.03
) -> tuple[np.ndarray, float]:
    """v with its consonant spikes eased, and the deepest reduction (dB)."""
    low = sosfiltfilt(butter(4, split, "low", fs=sr, output="sos"), v)
    high = v - low

    def env(x, n, origin=0):
        return np.sqrt(np.maximum(0, uniform_filter1d(x**2, max(1, n), origin=origin)))

    fast = env(high, int(0.001 * sr)) + 1e-7
    n = int(before * sr)
    ref = np.maximum(env(high, n, int(n * 0.4)), env(low, n) * 0.5) + 1e-7
    gain = np.clip((ref * 10 ** (over_db / 20) / fast) ** 0.7, 10 ** (-max_db / 20), 1)
    gain = uniform_filter1d(1 - maximum_filter1d(1 - gain, int(0.006 * sr)), int(0.004 * sr))
    return low + high * gain, float(20 * np.log10(gain.min()))


CONSONANT = 0.08  # s before a note its first consonant takes (as sung: k .07, m .08, h .05)
HISS = 0.16  # and one that hisses (s .16, sh .11, ts .09)


@lru_cache(maxsize=None)
def lead_in(lyric: str) -> float:
    """Seconds before a note that belong to its own first consonant; 0 for a vowel (and a lyric no one can read)."""
    from .diction import _reader, class_of

    ph = _reader()(lyric)
    kind = class_of(ph[0]) if ph else None
    return 0.0 if kind is None else HISS if kind in ("fricative", "affricate") else CONSONANT


def add_breaths(
    v: np.ndarray,
    sources: dict[str, np.ndarray],
    sr: int,
    notes: list[jd.Sung],
    min_rest: float = 0.2,
    long_rest: float = 0.4,
    under_long: float = 21.0,
    under_short: float = 25.0,
    floor_db: float = -60.0,
) -> list[float]:
    """Breaths (in place) into the rests, from the take that drew the loudest one there, up to the next note's own
    consonant (the other take's, laid over it, would sound it twice). Returns their times."""
    if not sources:
        return []
    sources = {k: fit(x, len(v)) for k, x in sources.items()}
    t, _, _, db = jd.track(v, sr)
    added = []
    for p, q in zip(notes, notes[1:]):
        end, st = p.start + p.dur, q.start
        gap = st - end
        if gap < min_rest:
            continue
        a, b = max(end + 0.08, st - min(0.45, gap * 0.8)), st - max(0.015, lead_in(q.lyric))
        if b - a < 0.08:
            continue
        k, j = int(a * sr), int(b * sr)
        nv = db[(t >= st) & (t < st + min(1.0, q.dur + 0.4))]
        if not len(nv):
            continue
        target = np.percentile(nv, 75) - (under_long if gap >= long_rest else under_short)
        lv, name = max((20 * np.log10(np.percentile(np.abs(y[k:j]), 99) + 1e-9), name) for name, y in sources.items())
        if lv < floor_db:
            continue
        seg = sources[name][k:j].copy()
        _, _, _, sdb = jd.track(np.pad(seg, (sr // 10, sr // 10)), sr)
        g = 10 ** ((target - np.percentile(sdb, 92)) / 20)
        n = len(seg)
        f1, f2 = min(int(0.06 * sr), n // 2), min(int(0.012 * sr), n // 3)
        e = np.ones(n)
        e[:f1] = np.sin(np.linspace(0, np.pi / 2, f1)) ** 2
        e[n - f2 :] = np.linspace(1, 0, f2)
        v[k:j] += seg * g * e
        added.append(round(st, 3))
    return added


def booth_ir(sr: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ir = np.zeros(int(0.04 * sr))
    ir[0] = 1
    m = int(0.0015 * sr)
    for d, a in REFLECTIONS:
        burst = rng.normal(0, 1, m) * np.hanning(m)
        k = int(d * sr)
        ir[k : k + m] += a * burst / np.sqrt(np.sum(burst**2))
    return ir


def booth(
    v: np.ndarray, sr: int, seed: int = 3, floor_db: float = -68.0, top: float = 15000.0, drive: float = 0.8
) -> np.ndarray:
    """A small vocal booth: early reflections, a soft top, a preamp curve, a mic floor."""
    rng = np.random.default_rng(seed + 1)
    y = fftconvolve(v, booth_ir(sr, seed))[: len(v)]
    y = sosfilt(butter(1, min(top, sr * 0.45), "low", fs=sr, output="sos"), y) * 0.25 + y * 0.75
    pk = float(np.abs(y).max()) or 1.0
    y = np.tanh(y / pk * drive) / np.tanh(drive) * pk
    if floor_db is not None:
        floor = sosfilt(butter(2, [120, min(9000, sr * 0.45)], "band", fs=sr, output="sos"), rng.normal(0, 1, len(y)))
        floor *= pk * 10 ** (floor_db / 20) / rms(floor)
        i = np.arange(len(y))
        y = y + floor * np.clip(np.minimum(i, len(y) - i) / (2 * sr), 0, 1)
    return y


def chosen(post: bool | list) -> tuple[str, ...]:
    """song.yaml's assemble.post as the steps it takes: true all of STEPS, false none, a list those it names (in
    STEPS' order: [splice, attacks, booth] is all but the breaths)."""
    if isinstance(post, bool):
        return STEPS if post else ()
    if not isinstance(post, list) or any(s not in STEPS for s in post):
        raise ValueError(f"assemble.post is true, false or a list of {', '.join(STEPS)}, not {post!r}")
    return tuple(s for s in STEPS if s in post)


def process(
    v: np.ndarray,
    sr: int,
    notes: list[jd.Sung],
    takes: dict[str, np.ndarray] | None = None,
    breath_takes: dict[str, np.ndarray] | None = None,
    steps=("splice", "attacks", "breaths", "booth"),  # STEPS
    seed: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """(recorded vocal, dry vocal before the booth, report)."""
    v = v.astype(float).copy()
    rep: dict[str, Any] = {"before": jd.summary(jd.analyse(v, sr, notes))}
    if "splice" in steps:
        rep["spliced"] = splice(v, takes or {}, sr, notes)
    if "attacks" in steps:
        v, rep["attack_deepest_db"] = ease_attacks(v, sr)
        rep["attack_deepest_db"] = round(rep["attack_deepest_db"], 1)
    if "breaths" in steps:
        rep["breaths"] = add_breaths(v, breath_takes if breath_takes is not None else (takes or {}), sr, notes)
        rep["breath_check"] = jd.breaths(v, sr, notes)
    dry = v.copy()
    rep["after"] = jd.summary(jd.analyse(dry, sr, notes))
    if "booth" in steps:
        v = booth(v, sr, seed)
    rep["clicks"] = jd.clicks(v, sr)
    return v, dry, rep


def _load(pattern: str | None, ref: Path) -> dict[str, np.ndarray]:
    out = {}
    for p in sorted(glob.glob(pattern)) if pattern else []:
        if Path(p).resolve() != ref.resolve():
            out[Path(p).parent.name + "/" + Path(p).stem] = read_wav(p)[0].astype(float)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vocal", type=Path)
    ap.add_argument("score", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tempo", type=float, required=True)
    ap.add_argument("--takes", help="glob of the other takes (same score and tempo) to splice notes from")
    ap.add_argument("--breaths", help="glob of the full takes to take breaths from (default: --takes)")
    ap.add_argument("--skip", default="", help="steps to leave out: splice,attacks,breaths,booth")
    ap.add_argument("--dry", type=Path, help="also write the vocal before the booth here")
    ap.add_argument("--report", type=Path, help="the full report (JSON) here")
    a = ap.parse_args(argv)
    v, sr = read_wav(a.vocal)
    notes = jd.sung_notes(en.read_score(a.score), 60 / a.tempo)
    takes = _load(a.takes, a.vocal)
    br = _load(a.breaths, a.vocal) if a.breaths else None
    skip = set(filter(None, a.skip.split(",")))
    y, dry, rep = process(v, sr, notes, takes, br, [s for s in STEPS if s not in skip])
    write_wav(a.out, y.astype(np.float32), sr)
    if a.dry:
        write_wav(a.dry, dry.astype(np.float32), sr)
    rep["spliced"] = [[i, notes[i].lyric, k] for i, k in rep.get("spliced", [])]
    if a.report:
        a.report.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    b, f = rep["before"], rep["after"]
    print(
        f"wrote {a.out}: {len(rep.get('spliced', []))} notes spliced, faults {b['faults']} -> {f['faults']}, "
        f"rough {b['rough']} -> {f['rough']}, {len(rep.get('breaths', []))} breaths "
        f"(median {rep.get('breath_check', {}).get('median_db')} dB), attacks down to {rep.get('attack_deepest_db')} dB, "
        f"clicks {rep['clicks']}"
    )


if __name__ == "__main__":
    main()
