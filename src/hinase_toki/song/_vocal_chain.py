"""The vocal chain: double, delay, reverb, compression, de-essing, levels, ducking."""

from __future__ import annotations
import numpy as np
from .._audio import SR, load


VOICE_RATIO = 2.0  # the voice's compression in the chains (3:1 until 17.0: it halved what the singing meant)


def _bk():  # noqa: ANN202 (the module this was moved from, imported when first used: no import cycle)
    from . import backing_mix

    return backing_mix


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
        e = _bk()._lowpass(e, 5000) * (feedback if k > 1 else 1.0)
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
    if not n:  # under 6 ms: nothing to measure
        return np.asarray(x, "float32")
    e_hi = np.sqrt(np.mean(hi[:n].reshape(-1, B) ** 2, 1)) + 1e-9
    e_all = np.sqrt(np.mean(x[:n].reshape(-1, B) ** 2, 1)) + 1e-9
    r = e_hi / e_all
    g = np.where(r > share, (share / r) ** (1 - 1 / ratio), 1.0)
    g = np.convolve(g, np.ones(5) / 5, mode="same")[: len(g)]  # smooth (about 30 ms)
    gain = np.ones(len(x), "float32")
    gain[:n] = np.repeat(g, B)
    return (lo + hi * gain).astype("float32")


def level(x: np.ndarray, window: float = 2.0, limit_db: float = 3.0) -> np.ndarray:
    """Evens out the vocal from phrase to phrase (lines were rendered separately): each stretch is
    nudged toward the song's typical sung level, by at most `limit_db`, changing slowly."""
    B = int(0.05 * SR)
    n = len(x) // B * B
    if not n:
        return x
    e = np.sqrt(np.mean(x[:n].reshape(-1, B) ** 2, 1)) + 1e-9
    sung = e > 0.1 * e.max()  # type: ignore[call-overload]  # moved code: the value is set on this path
    if not sung.any():
        return x
    target = np.median(e[sung])
    w = min(len(e), max(1, int(window / 0.05)))  # a sound shorter than the window: all of it
    ker = np.ones(w) / w
    local = np.sqrt(
        np.convolve(np.where(sung, e**2, 0), ker, "same") / np.maximum(np.convolve(sung * 1.0, ker, "same"), 1e-3)
    )
    g = np.clip(target / np.maximum(local, 1e-9), 10 ** (-limit_db / 20), 10 ** (limit_db / 20))
    g = np.convolve(g, ker, "same")
    gain = np.ones(len(x), "float32")
    gain[:n] = np.repeat(g, B)
    return (x * gain).astype("float32")


def ride(x: np.ndarray, window: float = 4.0, most: float = 12.0) -> np.ndarray:
    """dB per sample: the level the voice holds from line to line, around its usual level (the median of 50 ms
    blocks over `window` s of singing, eased, within +-`most`).  A soft verse reads under 0, a chorus sung out over
    it.  What is meant when the score's own word is not at hand (see `riding`)."""
    from scipy.ndimage import median_filter, uniform_filter1d

    B = int(0.05 * SR)
    n = len(x) // B
    if not n:
        return np.zeros(len(x))
    e = np.sqrt(np.mean(np.asarray(x[: n * B], np.float64).reshape(n, B) ** 2, 1)) + 1e-9
    idx = np.flatnonzero(e > 0.03 * float(np.max(e)))
    if len(idx) < 3 or float(np.max(e)) < 1e-7:  # silence has no level to ride (and no rounding left of one)
        return np.zeros(len(x))
    level = 20 * np.log10(e[idx])
    slow = median_filter(level, size=max(3, int(window / 0.05)) | 1, mode="nearest") - np.median(level)
    at = np.interp(np.arange(n), idx, np.clip(slow, -most, most))
    at = uniform_filter1d(at, size=max(1, int(0.5 / 0.05)), mode="nearest")
    out: np.ndarray = np.interp(np.arange(len(x)), (np.arange(n) + 0.5) * B, at)
    return out


def riding(x: np.ndarray, work, intent: np.ndarray | None = None) -> np.ndarray:  # noqa: ANN001
    """`work` (levelling, compression) done on the voice with its meant dynamics taken out, and those put back:
    what was not meant is evened, what was meant stays.  intent: dB per sample (hinase_toki.song.mix.intent, from
    the score); None: the voice's own slow level (`ride`)."""
    r = ride(x) if intent is None else np.pad(np.asarray(intent, float), (0, max(0, len(x) - len(intent))))[: len(x)]
    g = 10 ** (r / 20)
    out: np.ndarray = np.asarray(work((x / g).astype(np.float32)), float) * g
    return out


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
    voc = np.asarray(load(path), np.float32)  # type: ignore[arg-type]  # moved code: the value is set on this path
    return np.pad(voc, (0, max(0, total - len(voc))))[:total]


def vocal_chain(voc: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    voc = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), voc).astype(np.float32)  # no rumble
    voc = riding(voc, lambda x: compress(level(de_ess(x)), ratio=VOICE_RATIO)).astype(np.float32)
    return voc / max(1e-6, float(np.abs(voc).max()))
