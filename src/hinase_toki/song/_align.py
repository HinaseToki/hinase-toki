"""The forced aligner's inference: phoneme boundaries in a sung phrase whose phonemes are known (note scoring).

A small frame-level phoneme classifier (trained on manually aligned GTSinger Japanese singing; the weights are
the Hugging Face model HinaseToki/toki-aligner, CC BY-NC-SA 4.0) and a Viterbi search that fits the known phoneme
sequence to the audio. Everything here is numpy (+ scipy for resampling); no torch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

SR = 44100
LANG = "ja"
_JA = [
    ("a", "vowel"),
    ("i", "vowel"),
    ("u", "vowel"),
    ("e", "vowel"),
    ("o", "vowel"),
    ("ya", "vowel"),
    ("yu", "vowel"),
    ("yo", "vowel"),
    ("ye", "vowel"),
    ("wa", "vowel"),
    ("wi", "vowel"),
    ("we", "vowel"),
    ("wo", "vowel"),
    ("N", "vowel"),
    ("k", "consonant"),
    ("g", "consonant"),
    ("s", "consonant"),
    ("sh", "consonant"),
    ("z", "consonant"),
    ("j", "consonant"),
    ("t", "consonant"),
    ("ch", "consonant"),
    ("ts", "consonant"),
    ("d", "consonant"),
    ("n", "consonant"),
    ("h", "consonant"),
    ("f", "consonant"),
    ("b", "consonant"),
    ("p", "consonant"),
    ("m", "consonant"),
    ("r", "consonant"),
    ("cl", "consonant"),
]
GLOBAL = ["SP", "AP"]
_KIND = dict(_JA)


def is_vowel(lang: str, phoneme: str) -> bool:
    return phoneme in GLOBAL or _KIND.get(phoneme) == "vowel"


CLASSES = [p for p, _ in _JA] + GLOBAL  # ... , SP, AP
CID = {p: i for i, p in enumerate(CLASSES)}
SIL = (CID["SP"], CID["AP"])

SR_A, HOP, NFFT, N_MELS = 16000, 160, 512, 80  # 10 ms frames
FRAME = HOP / SR_A
NEG = -1e9


# ---------------------------------------------------------------- features (numpy)
def _mel_filterbank() -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    pts = mel2hz(np.linspace(hz2mel(50.0), hz2mel(8000.0), N_MELS + 2))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR_A)
    fb = np.zeros((N_MELS, len(freqs)), np.float32)
    for i in range(N_MELS):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return fb


_FB = _mel_filterbank()
_WIN = np.hanning(NFFT).astype(np.float32)


def features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Log-mel frames [T, 80] at 10 ms, mean-normalised per utterance (robust to level/channel)."""
    if sr != SR_A:
        g = np.gcd(SR_A, sr)
        y = resample_poly(y, SR_A // g, sr // g)
    y = np.pad(y.astype(np.float32), NFFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, NFFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * _WIN, axis=1)) ** 2
    mel = np.log(spec @ _FB.T + 1e-6)
    return (mel - mel.mean(axis=0, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------- sequence + Viterbi (numpy)
def mora_starts(ph: list[str], lang: str = LANG) -> list[int]:
    """Indices where a mora begins (a pause may only occur there)."""
    out = []
    for i, p in enumerate(ph):
        prev_open = i == 0 or is_vowel(lang, ph[i - 1]) or ph[i - 1] == "cl"
        if prev_open:
            out.append(i)
    return out


# shortest sung length per consonant in frames (10 ms): about 45 % of the median in manually aligned
# singing (GTSinger: s 135 ms, k 85, m 85, t 60, r 50, ...). Without it an unsure classifier squeezes
# 70 % of the consonants of a new voice to the 30 ms floor.
MIN_CONS = {
    "s": 6,
    "sh": 6,
    "ts": 6,
    "ch": 5,
    "k": 4,
    "m": 4,
    "n": 4,
    "f": 4,
    "z": 4,
    "j": 4,
    "h": 4,
    "b": 4,
    "t": 3,
    "g": 3,
    "d": 3,
    "p": 3,
    "r": 3,
    "cl": 4,
}


def min_frames(ph: list[str], total: float, lang: str = LANG) -> list[int]:
    """Minimum frames per phoneme for a phrase of `total` seconds: MIN_CONS for consonants, never more
    than about a third of the phrase's average mora (fast passages)."""
    mora = total / max(1, len(mora_starts(ph, lang))) / FRAME
    cap = max(1, int(mora * 0.34))
    return [min(MIN_CONS.get(p, 3), cap) if not is_vowel(lang, p) else min(3, cap) for p in ph]


def build_states(ph: list[str], lang: str = LANG, min_frames: int | list[int] = 3):
    """[(class ids, optional, phoneme index or -1, unit id)]: an optional pause slot before every mora
    and at the end; every phoneme is a chain of `min_frames` states (one number, or one per phoneme)
    so it lasts at least that long."""
    mins = [min_frames] * len(ph) if isinstance(min_frames, int) else list(min_frames)
    starts = set(mora_starts(ph, lang))
    states, unit = [], 0
    for i, p in enumerate(ph):
        if i in starts:
            states.append((SIL, True, -1, unit))
            unit += 1
        states += [((CID[p],), False, i, unit)] * mins[i]  # type: ignore[list-item]  # moved code: the value is set on this path
        unit += 1
    states.append((SIL, True, -1, unit))
    return states


def viterbi(logp: np.ndarray, states, sil_penalty: float = 2.0, window=None):
    """Monotonic alignment of states to frames. Optional states may get zero frames.
    window: optional (lo, hi) frame arrays per state; a state may only be active inside its window.
    Returns (state index per frame, total score)."""
    T, S = logp.shape[0], len(states)
    emit = np.empty((T, S), np.float64)
    for s, (cls, *_rest) in enumerate(states):
        emit[:, s] = logp[:, cls[0]] if len(cls) == 1 else np.max(logp[:, list(cls)], axis=1)
    if window is not None:
        t = np.arange(T)[:, None]
        emit = np.where((t >= window[0][None, :]) & (t <= window[1][None, :]), emit, NEG)
    opt = np.array([st[1] for st in states])
    enter = np.where(opt, -sil_penalty, 0.0)  # cost of opening a pause
    can_skip = np.zeros(S, bool)  # state s reachable from s-2 (s-1 optional)
    can_skip[2:] = opt[1:-1]
    n_required = int((~opt).sum())
    if T < n_required:
        raise ValueError(f"{T} frames cannot hold {n_required} phonemes")

    dp = np.full(S, NEG)
    dp[0] = emit[0, 0] + enter[0]
    if opt[0] and S > 1:
        dp[1] = emit[0, 1]
    back = np.zeros((T, S), np.int8)
    cand = np.full((3, S), NEG) + [[0.0], [1.0], [1.0]] * enter  # stay / advance / skip, reused per frame
    skips = np.flatnonzero(can_skip)  # the other states keep NEG + enter
    enter_skip, every = enter[skips], np.arange(S)
    best = np.zeros(S, np.intp)
    for t in range(1, T):  # type: ignore[assignment]  # moved code: the value is set on this path
        cand[0] = dp
        np.add(dp[:-1], enter[1:], out=cand[1, 1:])
        cand[2, skips] = dp[skips - 2] + enter_skip
        cand.argmax(axis=0, out=best)
        back[t] = best
        dp = cand[best, every] + emit[t]
    last = S - 1
    if opt[-1] and S > 1 and dp[S - 2] > dp[S - 1]:
        last = S - 2
    path = np.empty(T, np.int64)
    s = last
    for t in range(T - 1, -1, -1):  # type: ignore[assignment]  # moved code: the value is set on this path
        path[t] = s
        s -= int(back[t, s])
    return path, float(dp[last])


def segments_from_path(
    path: np.ndarray, states, logp: np.ndarray, ph: list[str], total: float, min_sil_frames: int = 4
):
    """[(phoneme, start, end)] contiguous from 0 to total; short pauses are absorbed."""
    units = np.array([states[s][3] for s in path])
    runs = []  # (first state of the unit, first frame, last frame + 1)
    start = 0
    for t in range(1, len(path) + 1):
        if t == len(path) or units[t] != units[start]:
            runs.append([int(path[start]), start, t])
            start = t
    segs: list[Any] = []
    for k, (s, a, b) in enumerate(runs):
        _, optional, idx, _ = states[s]
        if optional:
            inner = 0 < k < len(runs) - 1
            if inner and segs and b - a < min_sil_frames:
                segs[-1][2] = b  # too short to be a pause: extend previous phoneme
                continue
            name = "AP" if logp[a:b, SIL[1]].mean() > logp[a:b, SIL[0]].mean() else "SP"
            segs.append([name, a, b])
        else:
            segs.append([ph[idx], a, b])
    out = []
    for name, a, b in segs:
        ta = 0.0 if a == 0 else (a - 0.5) * FRAME
        tb = total if b == len(path) else (b - 0.5) * FRAME
        out.append([name, ta, min(tb, total)])
    return out


def path_score(path: np.ndarray, states, logp: np.ndarray) -> float:
    """Mean log-probability of the phoneme frames (pauses excluded): low = text does not match audio."""
    vals = [logp[t, states[s][0][0]] for t, s in enumerate(path) if not states[s][1]]
    return float(np.mean(vals)) if vals else NEG


def onset_window(states, onsets: list[float], n_frames: int, slack: float):
    """Frame windows per state from rough phoneme onsets (e.g. Whisper word times) +- slack seconds:
    phoneme i may be active from onset_i - slack until onset_{i+1} + slack."""
    nxt = list(onsets[1:]) + [n_frames * FRAME]
    lo, hi = np.zeros(len(states), int), np.full(len(states), n_frames - 1)
    for s, (_, optional, idx, _) in enumerate(states):
        if optional:
            continue
        lo[s] = int(max(0.0, onsets[idx] - slack) / FRAME)
        hi[s] = int(min(n_frames * FRAME, nxt[idx] + slack) / FRAME)
    for s, (_, optional, _, _) in enumerate(states):  # a pause slot lives between its neighbours' windows
        if optional:
            lo[s] = lo[s - 1] if s > 0 else 0
            hi[s] = hi[s + 1] if s + 1 < len(states) else n_frames - 1
    return lo, hi


def align(
    logp: np.ndarray,
    ph: list[str],
    total: float,
    lang: str = LANG,
    min_frames: int | list[int] = 3,
    onsets: list[float] | None = None,
    slack: float = 0.8,
):
    """ph: phonemes without SP/AP. onsets: rough onset (s) per phoneme; the path then stays within
    +- slack of them (falls back to the free alignment if that is impossible).
    min_frames: shortest length per phoneme (aligner.min_frames); 3 frames each when those do not fit.
    Returns (segments, score)."""
    if not isinstance(min_frames, int) and sum(min_frames) > len(logp):
        min_frames = 3
    states = build_states(ph, lang, min_frames)
    path = None
    if onsets is not None:
        path, total_score = viterbi(logp, states, window=onset_window(states, onsets, len(logp), slack))
        if total_score < NEG / 2:
            path = None
    if path is None:
        path, _ = viterbi(logp, states)
    return segments_from_path(path, states, logp, ph, total), path_score(path, states, logp)


# ---------------------------------------------------------------- the network, in numpy
def _conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int = 1) -> np.ndarray:
    """x [C_in, T], w [C_out, C_in, K] ('same' padding), b [C_out] -> [C_out, T]."""
    k = w.shape[2]
    pad = dilation * (k - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad)))
    t = x.shape[1]
    out = np.tensordot(w[:, :, 0], xp[:, 0:t], axes=1)
    for j in range(1, k):
        out += np.tensordot(w[:, :, j], xp[:, j * dilation : j * dilation + t], axes=1)
    return out + b[:, None]


def _gelu(x: np.ndarray) -> np.ndarray:
    from math import sqrt

    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / sqrt(2.0)))


def _group_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """GroupNorm with one group over [C, T]."""
    m, v = x.mean(), x.var()
    return (x - m) / np.sqrt(v + eps) * gamma[:, None] + beta[:, None]


class Aligner:
    """The classifier's log-probabilities per 10 ms frame. path: an ``aligner.npz`` (default: downloaded from
    HinaseToki/toki-aligner)."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            from ..hub import fetch_files

            path = fetch_files("HinaseToki/toki-aligner", ["aligner.npz"]) / "aligner.npz"
        with np.load(path, allow_pickle=False) as z:
            if [str(c) for c in z["classes"]] != CLASSES:
                raise ValueError("this aligner was trained with a different phoneme set")
            self.w: dict[str, Any] = {k: z[k].astype(np.float64) for k in z.files if k != "classes"}

    def logp(self, feats: np.ndarray) -> np.ndarray:
        w = self.w
        x = _conv1d(feats.astype(np.float64).T, w["inp.weight"], w["inp.bias"])
        for i in range(8):
            p = f"blocks.{i}."
            h = _conv1d(x, w[p + "conv.weight"], w[p + "conv.bias"], 2 ** (i % 4))
            h = _gelu(_group_norm(h, w[p + "norm.weight"], w[p + "norm.bias"]))
            x = x + _conv1d(h, w[p + "mix.weight"], w[p + "mix.bias"])
        y = _conv1d(x, w["out.weight"], w["out.bias"]).T
        y = y - y.max(axis=1, keepdims=True)
        return (y - np.log(np.exp(y).sum(axis=1, keepdims=True))).astype(np.float64)
