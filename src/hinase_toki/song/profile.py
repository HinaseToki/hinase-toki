"""A mix as numbers: how loud and how dense it is, and per octave how much of it there is and how wide it sits.

    toki song profile reference.wav -o rock.json        # a mix you like, measured
    mix: {profile: rock.json}                           # song.yaml: mixed and mastered toward it (or `band`)

A profile holds numbers only, nothing of the recording itself. Every cover's report says how far its mix is from
the profile it was made toward (or from `band`, the one that ships).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import welch

from .._audio import SR
from . import master as ms

CENTRES = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000)  # octaves: each from centre / sqrt(2) to centre * sqrt(2)
LIMITS = {"lufs": 1.0, "lra": 1.5, "crest": 1.5, "mid": 3.0, "side": 3.0}  # further off than this: marked
FLOOR = -90.0  # dB: where there is nothing
MONO_BELOW = 120.0  # Hz: under this a mix keeps its sides empty (hinase_toki/song/bus.py)
SHIPPED = Path(__file__).resolve().parents[1] / "data" / "profiles"


@dataclass
class Profile:
    name: str
    lufs: float
    lra: float
    crest: float
    mid: list[float]  # per octave: the middle's level, dB under the whole
    side: list[float]  # per octave: the sides against the middle, dB
    corr: float  # left against right


def band_levels(x: np.ndarray) -> np.ndarray:
    """The power in each octave of CENTRES (linear), for a mono signal."""
    if len(x) < 64:
        return np.zeros(len(CENTRES))
    f, p = welch(x, SR, nperseg=min(8192, len(x)))
    return np.array([p[(f >= c / 2**0.5) & (f < c * 2**0.5)].sum() for c in CENTRES])


def measure(x: np.ndarray, name: str = "") -> Profile:
    """The profile of a stereo sound ([n, 2] at 44.1 kHz; one channel counts as both)."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    pm, ps = band_levels(mid), band_levels(side)
    whole = pm.sum()
    to_db = lambda p: 10 * np.log10(np.maximum(p, 1e-30))
    m = np.maximum(to_db(pm / whole), FLOOR) if whole > 0 else np.full(len(CENTRES), FLOOR)
    s = np.clip(to_db(ps) - to_db(pm), FLOOR, -FLOOR) * (pm > 0) + FLOOR * (pm <= 0)
    both = len(x) > 1 and x[:, 0].std() > 0 and x[:, 1].std() > 0
    return Profile(
        name=name,
        lufs=round(ms.lufs(x), 2) if len(x) else float("-inf"),
        lra=round(ms.lra(x), 2),
        crest=round(ms.crest(x), 2),
        mid=[round(float(v), 2) for v in m],
        side=[round(float(v), 2) for v in s],
        corr=round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3) if both else 1.0,
    )


def path_of(name: str | Path) -> Path:
    """Where a profile is: one that ships (by name) or a file."""
    p = Path(name)
    if p.suffix != ".json" and (SHIPPED / f"{name}.json").is_file():
        return SHIPPED / f"{name}.json"
    return p


def load(name: str | Path) -> Profile:
    p = path_of(name)
    if not p.is_file():
        have = ", ".join(sorted(f.stem for f in SHIPPED.glob("*.json")))
        raise FileNotFoundError(f"profile {name}: no file {p} (shipped: {have})")
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        out = Profile(**{f.name: d[f.name] for f in dataclasses.fields(Profile)})
        if len(out.mid) != len(CENTRES) or len(out.side) != len(CENTRES):
            raise ValueError(f"{len(CENTRES)} bands expected")
        out.lufs, out.lra, out.crest, out.corr = (float(v) for v in (out.lufs, out.lra, out.crest, out.corr))
        out.mid, out.side = [float(v) for v in out.mid], [float(v) for v in out.side]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{p}: not a profile written by `toki song profile` ({e})") from e
    return out


def save(p: Profile, path: Path) -> Path:
    d = dataclasses.asdict(p)
    if not np.isfinite(d["lufs"]):
        d["lufs"] = FLOOR
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return Path(path)


def compare(got: Profile, want: Profile) -> list[dict]:
    """Row by row how far `got` is from `want`: {"what", "got", "want", "diff", "over"} (over: past LIMITS)."""

    def row(what: str, kind: str, g: float, w: float, narrower_is_fine: bool = False) -> dict:
        g = max(float(g), FLOOR) if np.isfinite(g) else FLOOR
        d = round(g - w, 2)
        far = d > LIMITS[kind] if narrower_is_fine else abs(d) > LIMITS[kind]
        return {"what": what, "got": round(g, 2), "want": round(float(w), 2), "diff": d, "over": bool(far)}

    rows = [row(k, k, getattr(got, k), getattr(want, k)) for k in ("lufs", "lra", "crest")]
    for kind in ("mid", "side"):
        for c, g, w in zip(CENTRES, getattr(got, kind), getattr(want, kind)):
            # a bottom more in the middle than the profile's is as a mix is meant to be: only wider is marked
            rows.append(row(f"{kind} {c:g} Hz", kind, g, w, narrower_is_fine=kind == "side" and c < MONO_BELOW))
    return rows


def table(rows: list[dict], against: str) -> list[str]:
    """The rows as a Markdown table (a `!` where a row is over its limit)."""
    out = [f"| against profile `{against}` | got | want | diff |", "|---|---|---|---|"]
    out += [f"| {r['what']} | {r['got']} | {r['want']} | {r['diff']:+}{' !' if r['over'] else ''} |" for r in rows]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="toki song profile", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("audio", type=Path, help="a finished mix (wav; other formats and rates with ffmpeg)")
    ap.add_argument("-o", "--out", type=Path, help="where the profile goes (default: next to the audio, .profile.json)")
    ap.add_argument("--against", default=None, help="also print how far it is from this profile (a name or a file)")
    a = ap.parse_args()
    from .band import stereo

    L, R = stereo(a.audio)
    p = measure(np.stack([L, R], 1), a.audio.stem)
    out = save(p, a.out or a.audio.with_suffix(".profile.json"))
    print(f"{out}: {p.lufs} LUFS, range {p.lra} LU, crest {p.crest} dB")
    if a.against:
        print("\n".join(table(compare(p, load(a.against)), a.against)))


if __name__ == "__main__":
    main()
