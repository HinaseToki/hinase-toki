"""Lyric lines fitted to the melody's phrases, and the line score."""

from __future__ import annotations
from .._audio import midi_to_note


def _mc():  # noqa: ANN202 (the module this was moved from, imported when first used: no import cycle)
    from . import midi_cover

    return midi_cover


def align_lines(
    notes: list[tuple[int, float, float]], lines: list[list[str]], gap: float = 0.5, unit: float = 0.25
) -> tuple[list[tuple[str, int, float, float]], dict]:
    """align_free between the pins: a line that starts with "@<beat>" begins at the first note from that beat
    on (for songs where the automatic alignment lets one section run into the next)."""
    cuts, plain = [0], []  # line index where each stretch starts; lines without pins
    at = [float("-inf")]
    for i, line in enumerate(lines):
        if line and line[0].startswith("@"):
            b = float(line[0][1:])
            if b <= at[-1]:
                raise ValueError(f"line {i + 1}: {line[0]} is not after the pin before it")
            if i > 0:
                cuts.append(i)
                at.append(b)
            else:
                at[0] = b
            line = line[1:]
        plain.append(line)
    ends = at[1:] + [float("inf")]
    out, info = (
        [],
        {
            "phrases": 0,
            "lines": len(lines),
            "groups": 0,
            "cost": 0.0,
            "sung_notes": 0,
            "line_spans": [],
            "unit_onsets": [],
            "units": [],
            "held": [],
        },
    )
    for k, (a, b) in enumerate(zip(cuts, cuts[1:] + [len(plain)])):
        part = [n for n in notes if at[k] - 1e-6 <= n[1] < ends[k] - 1e-6]
        if not part:
            raise ValueError(f"no melody notes for lines {a + 1}-{b}")
        sung, i = align_free(part, plain[a:b], gap, unit)  # type: ignore[assignment]  # moved code: the value is set on this path
        out += sung
        for key in ("phrases", "groups", "cost", "sung_notes"):
            info[key] = round(info[key] + i[key], 1)  # type: ignore[index]  # moved code: the value is set on this path
        for key in ("line_spans", "unit_onsets", "units", "held"):
            info[key] += i[key]  # type: ignore[index]  # moved code: the value is set on this path
    return out, info


def align_free(
    notes: list[tuple[int, float, float]], lines: list[list[str]], gap: float = 0.5, unit: float = 0.25
) -> tuple[list[tuple[str, int, float, float]], dict]:
    """Lyric lines -> melody phrases by dynamic programming (a group of 1-12 lines takes a group of
    1-4 consecutive phrases; a phrase may also stay instrumental), then morae onto the notes of each
    group. Cost: morae that do not fit the group's notes even after splitting, plus notes left over."""
    if not notes:
        raise ValueError("the melody has no notes to put the lyrics on")
    ph = _mc().phrases(notes, gap)
    units = [_mc().word_units(l) for l in lines]
    slots = [sum(max(1, round(d / unit)) for _, _, d in p) for p in ph]
    INF = float("inf")
    L, P = len(units), len(ph)

    def solve(most: int) -> tuple[list[list[float]], list[list[tuple | None]]]:
        best = [[INF] * (P + 1) for _ in range(L + 1)]
        back: list[list[tuple | None]] = [[None] * (P + 1) for _ in range(L + 1)]
        best[0][0] = 0.0
        for i in range(L + 1):
            for j in range(P + 1):
                c0 = best[i][j]
                if c0 == INF:
                    continue
                if j < P:  # instrumental phrase: no lyrics
                    c = c0 + 0.6 * len(ph[j])
                    if c < best[i][j + 1]:
                        best[i][j + 1], back[i][j + 1] = c, (i, j, "skip")
                for k in range(1, most + 1):
                    if i + k > L:
                        break
                    n = sum(len(u) for u in units[i : i + k])
                    for m in range(1, 5):
                        if j + m > P:
                            break
                        notes_n = sum(len(p) for p in ph[j : j + m])
                        cap = sum(slots[j : j + m])
                        cost = 2.0 * max(0, n - cap) + 0.5 * max(0, notes_n - n) + 0.3 * (k + m - 2)
                        if c0 + cost < best[i + k][j + m]:
                            best[i + k][j + m], back[i + k][j + m] = c0 + cost, (i, j, "map")
        return best, back

    best, back = solve(12)
    if min(best[L]) == INF:  # more lines than 12 a phrase (a melody that never rests): any number may share one
        best, back = solve(L)
    if min(best[L]) == INF:
        raise ValueError(f"{L} lyric lines do not fit the melody's {P} phrases")
    # end: every line used; phrases after the last lyric may stay instrumental
    j_end = min(range(P + 1), key=lambda j: best[L][j] + 0.6 * sum(len(p) for p in ph[j:]))
    groups, i, j = [], L, j_end
    while (i, j) != (0, 0):
        pi, pj, kind = back[i][j]  # type: ignore[misc]  # moved code: the value is set on this path
        if kind == "map":
            groups.append((pi, i, pj, j))
        i, j = pi, pj
    groups.reverse()
    out, held, spans = [], [], [None] * L
    onsets: list[list[float | None]] = [[None] * len(u) for u in units]  # beat each unit starts
    for li, lj, pi, pj in groups:
        gnotes = [n for p in ph[pi:pj] for n in p]
        g_units = [u for line in units[li:lj] for u in line]
        line_of = [li + n for n, line in enumerate(units[li:lj]) for _ in line]
        pos_of = [k for line in units[li:lj] for k in range(len(line))]
        sung, src = _mc().fit_indexed(g_units, gnotes, unit)
        cur = None
        for (_, _, s, d), u in zip(sung, src):
            if u is not None:
                cur = line_of[u]
                onsets[cur][pos_of[u]] = s
            if cur is not None:  # held notes belong to the line being sung
                a, b = spans[cur] or (s, s + d)
                spans[cur] = (min(a, s), max(b, s + d))
        out += sung
        held += [u is None for u in src]
    for row in onsets:  # units joined onto one note share its onset
        for k in range(len(row) - 2, -1, -1):
            if row[k] is None:
                row[k] = row[k + 1]
    info = {
        "phrases": P,
        "lines": L,
        "groups": len(groups),
        "cost": round(best[L][j_end], 1),
        "sung_notes": len(out),
        "line_spans": spans,
        "unit_onsets": onsets,
        "units": units,
        "held": held,
    }
    return out, info


def closed(sung: list[tuple[str, int, float, float]], most: float = 0.01) -> list[tuple[str, int, float, float]]:
    """The notes with each gap too short to write as a rest (`most` beats or less) sung through: the note before it
    is that much longer. Left out, such gaps add up, and the voice runs ahead of the MIDI."""
    ends = [s + d for _, _, s, d in sung]
    nexts = [s for _, _, s, _ in sung[1:]]
    return [
        (ly, p, s, n - s if n is not None and 0 < n - e <= most else d)
        for (ly, p, s, d), e, n in zip(sung, ends, [*nexts, None])
    ]


def web_score(
    sung: list[tuple[str, int, float, float]], max_rest: float | None = 2.0, start: float | None = None
) -> str:
    """Score text by lyric line (lyric NOTE beats, rests as '- 0 beats'), starting at the first note.
    exact timing (max_rest=None, start=0): rests keep their length and the intro is kept, so the
    render lines up with the original MIDI at its own tempo."""
    lines, t = [], (sung[0][2] if sung else 0.0) if start is None else start
    max_rest = float("inf") if max_rest is None else max_rest
    for lyric, p, s, d in closed(sung):
        if s - t > 0.01:
            lines.append(f"- 0 {min(s - t, max_rest):g}")
        lines.append(
            f"{lyric} {midi_to_note(p)} {d:.6g}"
        )  # six digits: a triplet cut at three runs ahead by a beat in a song
        t = s + d
    return "\n".join(lines) + "\n"
