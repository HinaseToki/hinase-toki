"""Is the band with the voice? Two checks of a cover's backing.

    toki song check clash band.mid song.ust [--names piano,bass,...] [--piano 0]
    toki song check sync vocal.wav inst_piano.wav [inst_band.wav ...] [--window 15]

clash: per pitched track, the share of its note time a semitone (or major 7th) from a sung note, and the share
outside the piano's own accompaniment pitch classes (+-1/2 beat) where the piano plays.
sync: per window, the lag between the voice's pitch class (from the audio) and the band's chroma that gives the
most of the voice's pitch class in the band (10 ms steps, +-3 s); 0 is in time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import stft

from . import piano_band as pb

GRID = 8  # per 1/8 beat


def clash(tracks, mel, piano: int = 0) -> list[dict]:
    """tracks: piano_band.midi_tracks; mel: piano_band.melody. One row per pitched track with notes."""
    acc = pb.accompaniment(tracks[piano][1], mel) if 0 <= piano < len(tracks) else []
    T = int(max([s + d for s, d, _ in mel] + [s + d for _, ns in tracks for s, d, *_ in ns] + [0]) * GRID) + 64
    sung = np.full(T, -1)
    accw = np.zeros((T, 12))
    for s, d, n in mel:
        sung[int(s * GRID) : int((s + d) * GRID)] = n % 12
    for s, d, n, _ in acc:
        accw[int(s * GRID) : int((s + d) * GRID), n % 12] += 1
    out = []
    for i, (ch, ns) in enumerate(tracks):
        if ch == pb.DRUM_CH or not ns:
            continue
        tot = semi = off = cov = 0
        for s, d, n, _ in ns:
            for k in range(int(s * GRID), min(T, int((s + d) * GRID))):
                tot += 1
                if sung[k] >= 0 and (n - sung[k]) % 12 in (1, 11):
                    semi += 1
                w = accw[max(0, k - 4) : k + 4]
                if w.sum() > 0:
                    cov += 1
                    off += w[:, n % 12].sum() == 0
        out.append({"track": i, "notes": len(ns), "semitone": semi / max(1, tot), "outside_piano": off / max(1, cov)})
    return out


def chroma(x: np.ndarray, sr: int, hop: int = 441, n: int = 4096):
    """Frame times and a normalised 12-bin chroma (60 Hz-2 kHz)."""
    f, t, Z = stft(x, sr, nperseg=n, noverlap=n - hop)
    P = np.abs(Z) ** 2
    ok = (f > 60) & (f < 2000)
    pc = ((np.round(12 * np.log2(f[ok] / 440)) + 69) % 12).astype(int)
    C = np.zeros((12, P.shape[1]))
    for k in range(12):
        C[k] = P[ok][pc == k].sum(0)
    return t, C / (C.sum(0, keepdims=True) + 1e-12)


def sync(vocal_track, band: np.ndarray, sr: int, window: float = 15.0, reach: int = 300, step: int = 5) -> list[dict]:
    """vocal_track: judge.track of the vocal. Per window: the voice's pitch-class share at lag 0, its semitone
    neighbours' share, and the best lag (ms; positive: the band comes later)."""
    t, m, _, _ = vocal_track
    tt, C = chroma(band, sr)
    vm = np.interp(tt, t, np.nan_to_num(m, nan=-1))
    voiced = np.interp(tt, t, np.isfinite(m).astype(float)) > 0.9
    vpc = (np.round(vm) % 12).astype(int)
    dt = float(tt[1] - tt[0]) if len(tt) > 1 else 0.01
    out = []
    for w0 in np.arange(0, tt[-1] if len(tt) else 0, window):
        idx = np.flatnonzero(voiced & (tt >= w0) & (tt < w0 + window))
        if len(idx) < 50:
            continue
        best = max(
            (C[vpc[idx], np.clip(idx + lag, 0, C.shape[1] - 1)].mean(), lag) for lag in range(-reach, reach + 1, step)
        )
        out.append(
            {
                "from": float(w0),
                "share": float(C[vpc[idx], idx].mean()),
                "semitone": float((C[(vpc[idx] + 1) % 12, idx] + C[(vpc[idx] - 1) % 12, idx]).mean() / 2),
                "lag_ms": int(round(best[1] * dt * 1000)),
                "best": float(best[0]),
            }
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clash")
    c.add_argument("midi", type=Path)
    c.add_argument("ust", type=Path)
    c.add_argument("--piano", type=int, default=0, help="the track whose accompaniment is the harmony")
    c.add_argument("--names", default="", help="track names, comma-separated")
    s = sub.add_parser("sync")
    s.add_argument("vocal", type=Path)
    s.add_argument("band", type=Path, nargs="+")
    s.add_argument("--window", type=float, default=15.0)
    a = ap.parse_args(argv)
    if a.cmd == "clash":
        tracks, _ = pb.midi_tracks(a.midi)
        names = [x for x in a.names.split(",") if x]
        for r in clash(tracks, pb.melody(a.ust), a.piano):
            name = names[r["track"]] if r["track"] < len(names) else str(r["track"])
            print(
                f"{name:8s} notes {r['notes']:4d}  semitone vs voice {r['semitone']:.1%}  "
                f"not in piano harmony {r['outside_piano']:.1%}"
            )
        return
    from .._audio import read_wav
    from . import band as cb
    from . import judge as jd

    v, sr = read_wav(a.vocal)
    tr = jd.track(v, sr)
    for path in a.band:
        L, R = cb.stereo(path)
        print(path)
        for r in sync(tr, (L + R) / 2, cb.SR, a.window):
            print(
                f"  {r['from']:5.0f}s  voice pc {r['share']:.3f} (semitone {r['semitone']:.3f})  "
                f"best lag {r['lag_ms']:+5d} ms ({r['best']:.3f})"
            )


if __name__ == "__main__":
    main()
