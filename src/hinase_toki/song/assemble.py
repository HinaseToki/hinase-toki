"""One voice from several takes. The engine sings every phrase on its own, so a phrase - or a piece of one
between rests (judge.pieces) - can come from any seed without a seam inside it; the base seed is the whole take
with the fewest faults, and another take's piece is used only where it is clearly better (faults, what a
listener misheard and how natural it sounds, when those were measured). A retake that sang only some phrases
is a candidate only there. Afterwards only two things are done: breaths are kept well under the voice, and a
note that stops dead is let go.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import judge as jd


def choose(
    rows: dict[str, np.ndarray],
    groups: list[list[int]],
    misheard: dict[str, list] | None = None,
    margin: float = 0.45,
    weight: float = 0.35,
    rough: float = 0.5,
    have: dict[str, set[int] | None] | None = None,
    owner: list[int] | None = None,
    natural: dict[str, list] | None = None,
    nat_weight: float = 1.0,
    floor: float = 0.0,
) -> tuple[str, list[str]]:
    """rows: per take, judge.analyse rows; groups: the notes of each piece, owner: its phrase (default: a piece
    is a phrase); have: per take, the phrases it sang (None: all); misheard / natural: per take and phrase, the
    share of letters a listener got wrong / the predicted MOS (None where not measured). A piece costs its
    faults, plus weight x misheard x its notes, plus nat_weight x (best MOS of its phrase - this take's) x its
    share of the phrase. floor: a take's misheard share counts only where it is more than `floor` above the
    best take's of that phrase (a recogniser's guesses vary by that much on the same singing). Returns the base
    take and the take of each piece."""
    takes = list(rows)
    owner = owner if owner is not None else list(range(len(groups)))
    have = have or {}
    size: dict[Any, Any] = {}
    for j, p in enumerate(owner):
        size[p] = size.get(p, 0) + len(groups[j])
    low = {}
    if misheard:
        for p in set(owner):
            got = [misheard[k][p] for k in takes if k in misheard and misheard[k][p] is not None and _sang(have, k, p)]
            low[p] = min(got) if got else 0.0
    top = {}
    if natural:
        for p in set(owner):
            got = [natural[k][p] for k in takes if k in natural and natural[k][p] is not None and _sang(have, k, p)]
            top[p] = max(got) if got else None

    def cost(k, j):
        p = owner[j]
        if not _sang(have, k, p):
            return float("inf")
        c = jd.faults(rows[k], groups[j], rough)
        if misheard and k in misheard and misheard[k][p] is not None:
            d = misheard[k][p] - low.get(p, 0.0)
            c += weight * (d if d > floor else 0.0) * len(groups[j])
        if natural and k in natural and natural[k][p] is not None and top.get(p) is not None:
            c += nat_weight * (top[p] - natural[k][p]) * len(groups[j]) / max(1, size[p])
        return c

    whole = [k for k in takes if have.get(k) is None] or takes
    base = min(whole, key=lambda k: (sum(cost(k, j) for j in range(len(groups))), k))
    pick = []
    for j in range(len(groups)):
        best = min(takes, key=lambda k: (cost(k, j), k != base))
        pick.append(best if cost(base, j) - cost(best, j) > margin else base)
    return base, pick


def _sang(have, k, p) -> bool:
    h = have.get(k)
    return h is None or p in h


def best_faults(rows, groups, owner, have=None, rough=0.5) -> dict[int, float]:
    """Each phrase's fewest faults: per piece, the fewest of any take that sang it (have: as in choose)."""
    have = have or {}
    per: dict[int, float] = {}
    for j, p in enumerate(owner):
        got = [jd.faults(rows[k], groups[j], rough) for k in rows if _sang(have, k, p)]
        per[p] = per.get(p, 0.0) + (min(got) if got else float("inf"))
    return per


def classify(
    rows: dict[str, np.ndarray],
    group: list[int],
    have: dict | None,
    phrase: int,
    share: float = 0.5,
    rough: float = 0.5,
) -> tuple[set[int], set[int]]:
    """The notes of `group` (one phrase's) wrong in at least `share` of the takes that sang `phrase`
    (systematic: new seeds will not mend them) and the ones wrong in fewer (random). With fewer than two
    takes nothing is systematic (one take cannot tell)."""
    have = have or {}
    took = [k for k in rows if _sang(have, k, phrase)]
    if not took or not group:
        return set(), set()
    if len(took) < 2:
        return set(), {i for i, w in zip(group, jd.note_faults(rows[took[0]][group], rough)) if w > 0}
    bad = np.array([jd.note_faults(rows[k][group], rough) > 0 for k in took])
    part = bad.mean(axis=0)
    return (
        {i for i, s in zip(group, part) if s >= share - 1e-9},
        {i for i, s in zip(group, part) if 0 < s < share - 1e-9},
    )


def stuck(before: float, after: float) -> bool:
    """A round that took less than a fifth (at least .1) off a phrase's faults: new seeds will not mend it."""
    return after > before - max(0.1, 0.2 * before)


def random_share(rows, groups, owner, pick, phrase: int, systematic: set[int], rough: float = 0.5) -> float:
    """The share of a phrase's faults (in the takes picked for its pieces) on notes that are not systematic."""
    tot = ran = 0.0
    for j, p in enumerate(owner):
        if p != phrase:
            continue
        w = jd.note_faults(rows[pick[j]][groups[j]], rough)
        tot += float(w.sum())
        ran += float(sum(x for i, x in zip(groups[j], w) if i not in systematic))
    return ran / tot if tot else 0.0


def costs(rows, groups, pick, misheard=None, weight=0.35, rough=0.5, owner=None) -> list[float]:
    """Each piece's faults (and misheard letters) in the take picked for it."""
    owner = owner if owner is not None else list(range(len(groups)))
    out = []
    for j, k in enumerate(pick):
        c = jd.faults(rows[k], groups[j], rough)
        if misheard and k in misheard and misheard[k][owner[j]] is not None:
            c += weight * misheard[k][owner[j]] * len(groups[j])
        out.append(c)
    return out


def join(
    audio: dict[str, np.ndarray],
    spans: list[tuple[float, float]],
    pick: list[str],
    notes: list[jd.Sung],
    groups: list[list[int]],
    sr: int,
    cuts: list[float] | None = None,
    has=None,
) -> np.ndarray:
    """Pieces cut at `cuts` (default: the middle of the rests between them), short fades, each brought to the
    level the takes that sang it share (within -1.4..+1.4 dB of its own). has(take, j): that take sang piece j."""
    n = max(len(a) for a in audio.values())
    audio = {k: np.pad(a, (0, n - len(a))) for k, a in audio.items()}
    cuts = cuts if cuts is not None else [(spans[j][1] + spans[j + 1][0]) / 2 for j in range(len(spans) - 1)]
    has = has or (lambda k, j: True)

    def level(y, g):
        if not g:
            return 1.0
        s = np.concatenate([y[int(notes[i].start * sr) : int((notes[i].start + notes[i].dur) * sr)] for i in g])
        return float(np.sqrt(np.mean(s**2))) + 1e-9

    out = np.zeros(n)
    for j, (k, g) in enumerate(zip(pick, groups)):
        lo = 0 if j == 0 else int(cuts[j - 1] * sr)
        hi = n if j == len(spans) - 1 else int(cuts[j] * sr)
        typical = float(np.median([level(a, g) for t, a in audio.items() if has(t, j)] or [level(audio[k], g)]))
        s = audio[k][lo:hi] * float(np.clip(typical / level(audio[k], g), 0.85, 1.18))
        f = min(220, len(s) // 2)
        if f:
            s[:f] *= np.linspace(0, 1, f)
            s[-f:] *= np.linspace(1, 0, f)
        out[lo : lo + len(s)] += s
    return out


def quiet_breaths(y: np.ndarray, sr: int, notes: list[jd.Sung], under: float = 27.0, tr=None) -> int:
    """The breath before each note after a rest (.22 s or more) is kept `under` dB below that note's
    level; the previous note's release is left alone. Returns how many were turned down."""
    t, _, _, db = tr if tr is not None else jd.track(y, sr)
    n = 0
    for p, q in zip(notes, notes[1:]):
        end, s = p.start + p.dur, q.start
        if s - end < 0.22:
            continue
        a, b = max(end + 0.12, s - 0.75), s - 0.10
        if b - a < 0.05:
            continue
        v = db[(t >= s) & (t < s + min(1.5, q.dur + 0.6))]
        w = db[(t >= a) & (t < b)]
        if not len(v) or not len(w):
            continue
        vo, lv = np.percentile(v, 75), np.percentile(w, 92)
        if lv <= vo - under:
            continue
        g = 10 ** ((vo - under - lv) / 20)
        k, j = int(a * sr), int(b * sr)
        env = np.full(j - k, g)
        f1, f2 = min(int(0.09 * sr), (j - k) // 2), min(int(0.03 * sr), (j - k) // 3)
        env[:f1] = 1 + (g - 1) * (1 - np.cos(np.linspace(0, np.pi, f1))) / 2
        env[-f2:] = g + (1 - g) * (1 - np.cos(np.linspace(0, np.pi, f2))) / 2
        y[k:j] *= env
        n += 1
    return n


def ease_ends(y: np.ndarray, sr: int, notes: list[jd.Sung], drop: float = 26.0) -> int:
    """A note before a rest that falls more than `drop` dB in 20 ms is leaned down over its last .18 s
    toward the stop, so it ends instead of being cut. Returns how many."""
    db = 20 * np.log10(np.array([y[i : i + 882].std() for i in range(0, len(y) - 882, 220)]) + 1e-7)
    n = 0
    for p, q in zip(notes, notes[1:] + [jd.Sung("", 0, 1e9, 0)]):
        if q.start - p.start - p.dur <= 0.2:
            continue
        e0 = int((p.start + p.dur) * sr / 220)  # db's frames are 220 samples apart (4.99 ms, not 5: by 66 s the
        # note's end had left the window and nothing after it was eased)
        z = db[max(0, e0 - 8) : e0 + 30]
        if len(z) < 8:
            continue
        g = z[:-4] - z[4:]
        u = int(np.argmax(g))
        if g[u] < drop or z[u] < -45:
            continue
        x = (max(0, e0 - 8) + u + 1) * 220  # the same frames
        f = min(int(0.18 * sr), x)
        r = 10 ** (-min(14, g[u] - 13) / 20)
        y[x - f : x] *= r + (1 - r) * (1 + np.cos(np.linspace(0, np.pi, f))) / 2
        k = min(int(0.06 * sr), len(y) - x)
        y[x : x + k] *= np.linspace(r, 1, k)
        n += 1
    return n


BETWEEN = 0.43  # a rest of a note's release and this many s or more lies between phrases (room for a .30 s breath)


def clean_rests(
    y: np.ndarray,
    sr: int,
    notes: list[jd.Sung],
    release: float = 0.12,
    lead: float = 0.30,
    inner_release: float = 0.08,
    inner_lead: float = 0.18,
) -> int:
    """Silence where nothing is sung, which the vocoder fills with an airy hiss that leaks into the mix.
    Between phrases (and before / after the song) a note keeps `release` s and the next one `lead` s before it
    (its consonant and breath); a shorter rest inside a phrase (under `release` + BETWEEN, whatever `lead` is) keeps
    `inner_release` and `inner_lead` (the next consonant: an s or ts needs about .15 s). Notes themselves are never
    touched. Returns how many rests."""
    edges = [(0.0, notes[0].start)] if notes else []
    edges += [(p.start + p.dur, q.start) for p, q in zip(notes, notes[1:])]
    if notes:
        edges.append((notes[-1].start + notes[-1].dur, len(y) / sr + lead))
    n = 0
    for end, nxt in edges:
        outer = end == 0 or nxt > len(y) / sr or nxt - end >= release + BETWEEN
        r, l, fade = (release, lead, int(0.04 * sr)) if outer else (inner_release, inner_lead, int(0.015 * sr))
        a = int((end + r) * sr) if end > 0 else 0
        b = min(len(y), int((nxt - l) * sr))
        if b - a < 2 * fade + int(0.02 * sr):
            continue
        if a > 0:
            y[a : a + fade] *= (1 + np.cos(np.linspace(0, np.pi, fade))) / 2
            a += fade
        if b < len(y):
            y[b - fade : b] *= (1 - np.cos(np.linspace(0, np.pi, fade))) / 2
            b -= fade
        y[a:b] = 0
        n += 1
    return n


def declick(y: np.ndarray, sr: int, ratio: float = 10.0, floor: float = 0.03, half: int = 12) -> int:
    """Clicks (a sample or a few far off the waveform's own curve, judge.clicks' rule) bridged by a cubic that
    meets the sound on both sides with its slope. Returns how many were mended."""
    d2 = np.abs(np.diff(y, 2))
    w = int(0.02 * sr)
    loc = np.sqrt(np.convolve(d2**2, np.ones(w) / w, "same")) + 1e-5
    hits = np.flatnonzero((d2 > ratio * loc) & (d2 > floor)) + 1
    n, i = 0, 0
    while i < len(hits):
        j = i
        while j + 1 < len(hits) and hits[j + 1] - hits[j] < 4 * half:
            j += 1
        a, b = hits[i] - half, hits[j] + half
        if a < 2 or b > len(y) - 3:
            i = j + 1
            continue
        m0, m1 = y[a] - y[a - 1], y[b + 1] - y[b]  # slopes per sample on both sides
        L = b - a
        s = np.arange(L + 1) / L
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        y[a : b + 1] = h00 * y[a] + h10 * L * m0 + h01 * y[b] + h11 * L * m1
        n += 1
        i = j + 1
    return n
