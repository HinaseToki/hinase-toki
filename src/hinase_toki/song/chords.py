"""The chord under a sung note, for a band written from a song's bass line and its tune.

"The key's triad on the bass's note" is wrong often enough to hear: the bass's note is not always the chord's
root (D over F sharp is not F sharp minor), and a singer holds notes that are not in the plain triad (a D over an
A chord rubs against its C sharp).  So the chord is chosen among the key's triads that contain the bass's note, by
what is sung there and what the song's other instruments play, and its third gives way to a note she holds a
semitone from it.

    key = chords.key(sung)                                   # (tonic pitch class, "major" | "minor")
    chart = chords.chart(sung, bass, played, key, span=2.0)   # {beat: (root, (root, colour, fifth), bass)}

Notes are (start beat, beats, MIDI pitch).  Nothing here listens: it reads notes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

Notes = Sequence[tuple[float, float, int]]
# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def held(notes: Iterable[tuple[float, float, int]], beat: float, span: float) -> np.ndarray:
    """How long each pitch class sounds between beat and beat + span."""
    c = np.zeros(12)
    for s, d, p in notes:
        ov = min(beat + span, s + d) - max(beat, s)
        if ov > 0:
            c[p % 12] += ov
    return c


def key(notes: Notes) -> tuple[int, str]:
    """The key the notes are in: (tonic pitch class, "major" or "minor"), by how long each pitch class sounds."""
    c = held(notes, -1e9, 2e9)
    if not c.any():
        return 0, "major"
    best = max(
        (
            (float(np.corrcoef(np.roll(prof, k), c)[0, 1]), k, mode)
            for k in range(12)
            for mode, prof in (("major", _MAJOR), ("minor", _MINOR))
        ),
        key=lambda x: x[0],
    )
    return best[1], best[2]


def triads(key: tuple[int, str]) -> list[tuple[int, int, int]]:
    """The key's triads as (root, third, fifth) pitch classes; the diminished one is left out (no band holds it)."""
    tonic, mode = key
    steps = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    scale = [(tonic + s) % 12 for s in steps]
    out = []
    for i in range(7):
        r, t, f = scale[i], scale[(i + 2) % 7], scale[(i + 4) % 7]
        if (f - r) % 12 == 7:
            out.append((r, t, f))
    return out


def choose(
    bass: int, sung: np.ndarray, played: np.ndarray, among: Sequence[tuple[int, int, int]], hold: float = 0.75
) -> tuple[int, int, int]:
    """(root, colour, fifth) for one stretch.  bass: the bass's pitch class there; sung, played: how long each
    pitch class is sung and played there (see held).  Chosen among the triads that contain the bass's note: what
    is sung counts twice what is played, a tone a semitone from a sung note counts against, the bass's note as
    root is preferred a little.  If the third still sits a semitone from a note sung for `hold` beats or more,
    it becomes her note (a suspension), or the root (a bare fifth) if her note would rub against that."""
    semi = lambda a, b: abs((a - b + 6) % 12 - 6)  # noqa: E731
    rub = lambda t: sum(sung[k] for k in range(12) if k not in t and min(semi(k, x) for x in t) == 1)  # noqa: E731
    cands = [t for t in among if bass in t] or [(bass, (bass + 7) % 12, (bass + 7) % 12)]
    weight = max(1.0, float(played.sum()) / 4)
    score = lambda t: (
        2 * sum(sung[k] for k in t) + sum(played[k] for k in t) / weight - 2.5 * rub(t) + (0.6 if t[0] == bass else 0)
    )  # noqa: E731
    r, third, fifth = max(cands, key=score)
    for k in np.argsort(-sung):
        if sung[k] >= hold and k not in (r, third, fifth) and semi(int(k), third) == 1:
            third = int(k) if min(semi(int(k), x) for x in (r, fifth)) > 1 else r
            break
    return r, third, fifth


def chart(
    sung: Notes,
    bass: Notes,
    played: Notes = (),
    key_: tuple[int, str] | None = None,
    span: float = 2.0,
    end: float | None = None,
) -> dict[float, tuple[int, tuple[int, int, int], int]]:
    """{beat: (root, (root, colour, fifth), the bass's pitch class)} for every `span` beats where the bass plays.
    key_: the song's key (default: read from what is sung and played)."""
    among = triads(key_ or key([*sung, *played, *bass]))
    last = end if end is not None else max((s + d for s, d, _ in [*sung, *bass]), default=0.0)
    out: dict[float, tuple[int, tuple[int, int, int], int]] = {}
    for beat in np.arange(0.0, last, span):
        low = held(bass, float(beat), span)
        if low.sum() <= 0.1 * span:
            continue
        b = int(np.argmax(low))
        tri = choose(b, held(sung, float(beat), span), held(played, float(beat), span), among)
        out[float(beat)] = (tri[0], tri, b)
    return out


def rubbing(sung: Notes, chart_: dict[float, tuple[int, tuple[int, int, int], int]], span: float = 2.0) -> float:
    """The share of sung time that sits a semitone from a chord tone (or the bass's note) without being one."""
    rub = total = 0.0
    for beat, (_, tri, low) in chart_.items():
        c = held(sung, beat, span)
        tones = set(tri) | {low}
        total += float(c.sum())
        rub += float(
            sum(c[k] for k in range(12) if k not in tones and ((k + 1) % 12 in tones or (k - 1) % 12 in tones))
        )
    return rub / total if total else 0.0
