"""A cover's score re-timed from a reference UTAU score (.ust): its rhythm and pitch, the score's own lyrics.

    toki score ust ref.ust score.txt out.txt [--offset auto] [--shift auto]
    toki score ust --midi band.mid ref.ust out.txt [--track 0] [--map 0:0,211:skip,351:-140]

The two are lined up by their lyrics (difflib); the beat offset and the transposition between them are the ones
most matched notes agree on (or given). Then each reference note keeps its start, length and pitch (moved by the
transposition) and takes the score's lyric:
- matched notes and same-length replaced runs: the score's lyric on the reference's note;
- a vowel the reference holds straight after a sung note (no rest): the same syllable carried to a new note;
- other reference-only notes after a rest (ad-libs), "ら" scat and breath marks ("br"): left out;
- score-only notes: kept where they overlap no reference note;
- "うぉ" (the particle を as some UST write it) becomes "を".
The song's length (the score's total beats) stays.

--midi: a score for a MIDI's form, pitch and rhythm from the MIDI's melody (one track's top note at each onset),
the syllables from the UST. --map places UST beats on the MIDI (FROM:BEATS added from that UST beat on, or
FROM:skip); the transposition is what most nearby notes agree on, per mapped piece, and the octave the UST's.
Each UST note takes the nearest free MIDI onset within a beat whose pitch class matches, then within .6 beat in
order; MIDI notes left between paired ones in a phrase hold the vowel ("ー"); a syllable with no MIDI note goes
in where none is near, or splits the note before it; the syllables keep the UST's order; no note is under 1/8
beat.
"""

from __future__ import annotations

from typing import Any

import argparse
import collections
import difflib
import re
from pathlib import Path

import numpy as np

from .._audio import midi_to_note, note_to_midi
from ._midi import beat_clock

TICKS = 480
VOWELS = set("あいうえお")
SKIP = {"R", "r", "br", "ら"}
RESTS = {"R", "r", "br", ""}  # a MIDI's form keeps every syllable, ら too


def read_ust(path: Path) -> list[tuple[float, str, float, int]]:
    """(start beat, lyric, beats, MIDI) of every event, rests included (Shift-JIS or UTF-8)."""
    raw = path.read_bytes()
    try:
        txt = raw.decode("shift_jis")
    except UnicodeDecodeError:
        txt = raw.decode("utf-8", errors="replace")
    out, t = [], 0.0
    for blk in re.split(r"\n(?=\[#)", txt.replace("\r\n", "\n")):
        if not re.match(r"\[#\d+\]", blk):
            continue
        kv = dict(line.split("=", 1) for line in blk.splitlines()[1:] if "=" in line)
        n = int(kv.get("Length", 0)) / TICKS
        out.append((t, kv.get("Lyric", "R"), n, int(kv.get("NoteNum", 60))))
        t += n
    return out


def read_score(path: Path) -> tuple[list[list], float]:
    """Sung notes [start beat, lyric, beats, MIDI] of a score and its total beats."""
    notes, t = [], 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p or line.lstrip().startswith("#") or p[0].rstrip(":").lower() in ("tempo", "mode"):
            continue
        if p[0] not in ("-", "R"):
            notes.append([t, p[0], float(p[2]), note_to_midi(p[1])])
        t += float(p[2])
    return notes, t


def align(ust: list, notes: list, offset: float | None = None, shift: int | None = None):
    """The reference's sung notes [beat, lyric, beats, MIDI, follows_a_note], moved onto the score's beats and key,
    and the lyric alignment's opcodes."""
    U, prev = [], False
    for t, ly, n, m in ust:
        if ly in SKIP:
            prev = False
            continue
        U.append([t, ly, n, m, prev])
        prev = True
    sm = difflib.SequenceMatcher(a=[u[1] for u in U], b=[o[1] for o in notes], autojunk=False)
    pairs = [(U[b.a + k], notes[b.b + k]) for b in sm.get_matching_blocks() for k in range(b.size)]
    if not pairs:
        raise SystemExit(
            "the UST and the melody share no lyric (a VCV UST such as '- か', 'a き' has to be CV: one kana a note)"
        )
    if offset is None:
        offset = collections.Counter(round(o[0] - u[0], 3) for u, o in pairs).most_common(1)[0][0]
    if shift is None:
        shift = collections.Counter(o[3] - u[3] for u, o in pairs).most_common(1)[0][0]
    for u in U:
        u[0] += offset
        u[3] += shift
    return U, sm.get_opcodes(), offset, shift


def retime(ust: list, notes: list, total: float, offset: float | None = None, shift: int | None = None):
    """Score rows (lyric, note, beats) and a report of what changed."""
    U, ops, offset, shift = align(ust, notes, offset, shift)
    out, report = [], []
    for op, a1, a2, b1, b2 in ops:
        us, os_ = U[a1:a2], notes[b1:b2]
        if op == "equal":
            out += [[u[0], u[1], u[2], u[3]] for u in us]
        elif op == "replace" and len(us) == len(os_):
            out += [[u[0], o[1], u[2], u[3]] for u, o in zip(us, os_)]
        elif op in ("replace", "delete"):
            k = 0
            for i, u in enumerate(us):
                held = u[1] in VOWELS and u[4]
                if op == "replace" and k < len(os_) and not held:
                    nxt_held = i + 1 < len(us) and us[i + 1][1] in VOWELS and us[i + 1][4]
                    out.append([u[0], os_[k][1].rstrip("っ") if nxt_held else os_[k][1], u[2], u[3]])
                    k += 1
                elif held:
                    out.append([u[0], u[1], u[2], u[3]])
            report.append((op, us[0][0], [o[1] for o in os_], [u[1] for u in us]))
        if op == "insert":
            for o in os_:
                if not any(n[0] < o[0] + o[2] - 1e-9 and o[0] < n[0] + n[2] - 1e-9 for n in out + U):
                    out.append(list(o))
            report.append(("score only", os_[0][0], [o[1] for o in os_], []))
    out = sorted((n for n in out if n[0] < total), key=lambda n: n[0])
    rows, t = [], 0.0
    for s, ly, n, m in out:
        ly = "を" if ly == "うぉ" else ly
        if s < t - 1e-9:
            n -= t - s
            s = t
        if n <= 1e-9:
            continue
        if s > t + 1e-9:
            rows.append(("-", "0", f"{s - t:g}"))
        n = min(n, total - s)
        rows.append((ly, midi_to_note(m), f"{n:g}"))
        t = s + n
    if total > t + 1e-9:
        rows.append(("-", "0", f"{total - t:g}"))
    return rows, {"offset": offset, "shift": shift, "changes": report}


# ---------------------------------------------------------------- a score for a MIDI's form
def midi_melody(path: Path, track: int = 0) -> list[tuple[float, float, int]]:
    """(start beat, beats, note) of a track's top note at each onset (1/96 beat)."""
    import mido

    mf = mido.MidiFile(str(path))
    beat, span = beat_clock(mf)
    t = 0
    on: dict[Any, Any] = {}
    top: dict[Any, Any] = {}
    for m in mf.tracks[track]:
        t += m.time
        if m.type == "note_on" and m.velocity:
            on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on:
            s = on.pop(m.note)
            k = round(beat(s) * 96) / 96
            if k not in top or m.note > top[k][1]:
                top[k] = (span(s, t), m.note)
    return [(s, d, n) for s, (d, n) in sorted(top.items())]


def parse_map(text: str) -> list[tuple[float, float | None]]:
    """ "0:0,211:skip,351:-140" -> [(0, 0), (211, None), (351, -140)]."""
    out = []
    for part in filter(None, (x.strip() for x in (text or "0:0").split(","))):
        f, _, o = part.partition(":")
        out.append((float(f), None if o.strip() == "skip" else float(o or 0)))
    return sorted(out)


def _piece(m: list, s: float) -> int:
    return max((k for k, (f, _) in enumerate(m) if s >= f - 1e-9), default=-1)


def from_midi(
    mid: list[tuple[float, float, int]],
    ust: list,
    mapping=None,
    octave: int | None = None,
    shifts: dict[int, int] | None = None,
) -> tuple[list[tuple[str, str, str]], dict]:
    """Score rows (lyric, note, beats) of the MIDI melody with the UST's syllables, and a report."""
    m = mapping or [(0.0, 0.0)]
    un = [(t, n, mi, ly.strip()) for t, ly, n, mi in ust if ly.strip() not in RESTS]
    pos = {}
    for i, u in enumerate(un):
        p = _piece(m, u[0])
        if p >= 0 and m[p][1] is not None:
            pos[i] = (p, u[0] + m[p][1])
    starts = np.array([x[0] for x in mid]) if mid else np.zeros(0)
    tr = dict(shifts or {})
    for p in {p for p, _ in pos.values()} - set(tr):
        votes: collections.Counter[Any] = collections.Counter()
        for i, (q, ms) in pos.items():
            if q == p and len(starts):
                k = int(np.argmin(np.abs(starts - ms)))
                if abs(starts[k] - ms) <= 0.26:
                    votes[(mid[k][2] - un[i][2]) % 12] += 1
        tr[p] = votes.most_common(1)[0][0] if votes else 0
    pair: dict[Any, Any] = {}
    used: set[Any] = set()
    for i in sorted(pos):
        p, ms = pos[i]
        last = max(used, default=-1)
        c = [
            (abs(mid[k][0] - ms), k)
            for k in range(last + 1, len(mid))
            if abs(mid[k][0] - ms) <= 1.0 and (mid[k][2] - un[i][2] - tr[p]) % 12 == 0
        ]
        if c:
            k = min(c)[1]
            pair[k] = i
            used.add(k)
    for i in sorted(pos):
        if i in pair.values():
            continue
        ms = pos[i][1]
        before = max([k for k, v in pair.items() if v < i], default=-1)
        after = min([k for k, v in pair.items() if v > i], default=len(mid))
        c = [(abs(mid[k][0] - ms), k) for k in range(before + 1, after) if k not in pair and abs(mid[k][0] - ms) <= 0.6]
        if c:
            pair[min(c)[1]] = i
    if octave is None:
        d = [un[i][2] - mid[k][2] for k, i in pair.items()]
        octave = int(round(float(np.median(d)) / 12)) * 12 if d else 0
    moved = {}  # per piece: semitones from a UST note to the score's
    for p in tr:
        d = [mid[k][2] + octave - un[i][2] for k, i in pair.items() if pos[i][0] == p]
        if d:
            moved[p] = collections.Counter(d).most_common(1)[0][0]
    ks = sorted(pair)
    out = []  # (beat, midi, lyric, ust index or None)
    for a, b in zip(ks, ks[1:] + [None]):
        out.append((mid[a][0], mid[a][2] + octave, un[pair[a]][3], pair[a]))
        if b is None:
            continue
        for k in range(a + 1, b):
            if mid[k][0] - (mid[k - 1][0] + mid[k - 1][1]) < 0.3 and mid[b][0] - mid[k][0] < 2.5:
                out.append((mid[k][0], mid[k][2] + octave, "ー", None))
    added, lost = 0, []
    for i in sorted(pos):
        if i in pair.values():
            continue
        p, ms = pos[i]
        n = un[i][2] + moved.get(p, (tr[p] + 6) % 12 - 6)
        near = [k for k, o in enumerate(out) if abs(o[0] - ms) <= 0.2]
        if not near:
            out.append((ms, n, un[i][3], i))
            added += 1
        elif out[near[0]][2] == "ー":
            out[near[0]] = (out[near[0]][0], out[near[0]][1], un[i][3], i)
            added += 1
        else:
            out.sort(key=lambda o: o[0])
            prev = max((k for k, o in enumerate(out) if o[3] is not None and o[3] < i), default=None)
            a = out[prev][0] if prev is not None else None
            b = out[prev + 1][0] if prev is not None and prev + 1 < len(out) else (a + 1 if a is not None else None)
            if a is not None and b - a >= 0.25:
                out.insert(prev + 1, (a + max(0.125, min(0.5, (b - a) / 2)), n, un[i][3], i))  # type: ignore[operator]  # moved code: the value is set on this path
                added += 1
            else:
                lost.append(un[i][3])
    out.sort(key=lambda o: o[0])
    order = iter(sorted(o[3] for o in out if o[3] is not None))
    out = [
        (o[0], o[1], un[j][3], j) if o[3] is not None else o  # type: ignore[index]  # moved code: the value is set on this path
        for o in out
        for j in [next(order) if o[3] is not None else None]
    ]
    ends = {round(s * 96) / 96: s + d for s, d, n in mid}
    rows, t = [], 0.0
    for k, (s, n, ly, _) in enumerate(out):
        if s > t + 1e-6:
            rows.append(["-", "0", s - t])
            t = s
        nxt = out[k + 1][0] if k + 1 < len(out) else s + 2
        own = ends.get(round(s * 96) / 96, s + 0.5)
        e = nxt if nxt - own < 0.26 else min(own, s + 4)
        e = min(max(e, s + 0.125), nxt)
        rows.append([ly, n, e - s])
        t = e
    rows = _min_eighth(rows)
    rows = [(r[0], "0" if r[0] == "-" else midi_to_note(int(r[1])), f"{round(r[2], 4):g}") for r in rows if r[2] > 1e-9]  # type: ignore[misc]  # moved code: the value is set on this path
    return rows, {  # type: ignore[return-value]  # moved code: the value is set on this path
        "paired": len(pair),
        "ust_notes": len(pos),
        "midi_onsets": len(mid),
        "held": sum(o[2] == "ー" for o in out),
        "added": added,
        "lost": lost,
        "shifts": tr,
        "octave": octave,
    }


def _min_eighth(rows: list[list], least: float = 0.125, donor: float = 0.375) -> list[list]:
    """A note under 1/8 beat: a held "ー" joins the note before; otherwise it borrows from a long neighbour."""
    k = 0
    while k < len(rows):
        r = rows[k]
        if r[0] != "-" and r[2] < least - 1e-9:
            if r[0] == "ー" and k and rows[k - 1][0] != "-":
                rows[k - 1][2] += r[2]
                rows.pop(k)
                continue
            need = least - r[2]
            if k and rows[k - 1][0] != "-" and rows[k - 1][2] >= donor:
                rows[k - 1][2] -= need
                r[2] = least
            elif k + 1 < len(rows) and rows[k + 1][2] >= donor:
                rows[k + 1][2] -= need
                r[2] = least
        k += 1
    return rows


def main():
    import sys

    if "--midi" in sys.argv[1:]:
        return main_midi(sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("ust", type=Path, help="the reference's main vocal track (.ust)")
    ap.add_argument("score", type=Path, help="the cover's score (lyric note beats per line)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--offset", default="auto", help="beats to add to the reference (auto: what most notes agree on)")
    ap.add_argument("--shift", default="auto", help="semitones to add to the reference (auto)")
    a = ap.parse_args()
    notes, total = read_score(a.score)
    rows, info = retime(
        read_ust(a.ust),
        notes,
        total,
        None if a.offset == "auto" else float(a.offset),
        None if a.shift == "auto" else int(a.shift),
    )
    a.out.write_text("".join(" ".join(r) + "\n" for r in rows), encoding="utf-8")
    print(
        f"wrote {a.out}: {sum(r[0] != '-' for r in rows)} notes, offset {info['offset']} beats, "
        f"shift {info['shift']:+d} semitones, {len(info['changes'])} places changed"
    )


def main_midi(argv):
    ap = argparse.ArgumentParser(prog="ust-score --midi")
    ap.add_argument("--midi", type=Path, required=True, help="the MIDI whose form and melody the score takes")
    ap.add_argument("ust", type=Path, help="the UTAU score whose syllables it sings")
    ap.add_argument("out", type=Path)
    ap.add_argument("--track", type=int, default=0, help="the MIDI's melody track")
    ap.add_argument("--map", default="0:0", help="UST beat -> MIDI: FROM:BEATS or FROM:skip, comma-separated")
    ap.add_argument("--octave", type=int, help="semitones added to the MIDI's notes (default: the UST's octave)")
    a = ap.parse_args(argv)
    rows, info = from_midi(midi_melody(a.midi, a.track), read_ust(a.ust), parse_map(a.map), a.octave)
    a.out.write_text("".join(" ".join(r) + "\n" for r in rows), encoding="utf-8")
    print(
        f"wrote {a.out}: {sum(r[0] != '-' for r in rows)} notes, {info['paired']}/{info['ust_notes']} syllables on "
        f"MIDI notes, {info['held']} held, {info['added']} added, {len(info['lost'])} lost, "
        f"shifts {info['shifts']}, octave {info['octave']:+d}"
    )


if __name__ == "__main__":
    main()
