"""Turns a MIDI melody + your own lyrics into a Toki score (the hinase_toki.song.preview score format).

    # 1) lyrics -> kana syllables, one line per lyric line (check and fix the readings by hand)
    python -m hinase_toki.song.midi_cover kana lyrics.txt syllables.txt
    # 2) list MIDI tracks to find the vocal melody
    python -m hinase_toki.song.midi_cover tracks song.mid
    # 3) score: one syllable per note in order; leftover notes are held ("-")
    python -m hinase_toki.song.midi_cover score song.mid syllables.txt score.txt --track 1
    #    (a line starting with @<beat>, e.g. "@199.5 い の ち", is pinned to the first note from that beat on)
    # 3b) line score: lyric lines matched to melody phrases (notes split / held to fit)
    python -m hinase_toki.song.midi_cover lines song.mid syllables.txt score.txt --track 1

Lyrics and melodies of other people's songs are their work: keep covers local (build/ is
not committed) and follow the original author's guidelines before sharing anything.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from . import _lang as eph
from ._midi import MidiFile
from .._audio import midi_to_note

SMALL = set("ゃゅょぁぃぅぇぉゎ")


def kana_syllables(kana: str) -> list[str]:
    """Hiragana -> sung syllables (morae): きゃ is one, っ and ん are their own, ー holds."""
    kana = eph.kata_to_hira(kana)
    out: list[str] = []
    for ch in kana:
        if ch in SMALL and out:
            out[-1] += ch
        elif ch == "ー" and out:
            out.append("-")
        elif ch in eph.KANA or ch in ("っ", "ん") or (len(ch) == 1 and "ぁ" <= ch <= "ゖ"):
            out.append(ch)
    return out


def lyrics_to_syllables(text: str) -> list[list[str]]:
    from .._text import hangul_to_kana
    from ._ja import lyric_particles, to_kana

    lines = []
    for raw in text.splitlines():
        raw = hangul_to_kana(raw.replace("　", " ").replace("SF", "エスエフ"))
        # particles first, while the spaces still separate the words (ぼくらは いのちに)
        line = re.sub(r"[「」『』、。!?！？,.\s]", "", to_kana(lyric_particles(raw)))
        if line:
            lines.append(kana_syllables(line))
    return lines


def tracks(path: Path) -> list[dict]:
    mid = MidiFile(path)
    out = []
    for i, (name, ev) in enumerate(mid.tracks):
        pitches = [m.note for _, m in ev if m.type == "note_on" and m.velocity > 0]
        if pitches:
            out.append(
                {
                    "track": i,
                    "name": name,
                    "notes": len(pitches),
                    "low": midi_to_note(min(pitches)),
                    "high": midi_to_note(max(pitches)),
                    "channel": mid.channel(i),
                }
            )
    return out


def melody(path: Path, track: int) -> tuple[float, list[tuple[int, float, float]]]:
    """(tempo bpm, [(midi, start_beats, dur_beats)]) for one track, made monophonic (highest note wins).
    Beats are of the first tempo: after a tempo change the notes still fall at their real times."""
    mid = MidiFile(path)
    notes = [(n, mid.beats(a), round(mid.beats(b) - mid.beats(a), 8)) for n, a, b in mid.spans(track)]
    notes.sort(key=lambda n: (n[1], -n[0]))
    mono = []
    for n in notes:
        if mono and abs(mono[-1][1] - n[1]) < 1e-6:
            continue  # chord: keep the highest note
        if mono and mono[-1][1] + mono[-1][2] > n[1]:
            p, s, _ = mono[-1]
            mono[-1] = (p, s, n[1] - s)  # overlap: cut the previous note
        mono.append(n)
    return mid.bpm, mono


def score(path: Path, syllables: list[str], track: int, max_rest: float = 4.0) -> tuple[str, dict]:
    bpm, notes = melody(path, track)
    lines = [f"tempo: {bpm:.1f}", "mode: soft"]
    t, k = 0.0, 0
    for p, s, d in notes:
        gap = s - t
        if gap > 0.01:
            lines.append(f"R {midi_to_note(p)} {min(gap, max_rest):.3f}")
        lyric = syllables[k] if k < len(syllables) else "ー"
        lyric = "ー" if lyric == "-" else lyric  # a held vowel: "-" is a rest to engine.read_score
        k += 1
        lines.append(f"{lyric} {midi_to_note(p)} {d:.3f}")
        t = s + d
    info = {
        "bpm": round(bpm, 1),
        "notes": len(notes),
        "syllables": len(syllables),
        "unused_syllables": max(0, len(syllables) - len(notes)),
    }
    return "\n".join(lines) + "\n", info


# ---------------------------------------------------------------- line-aware alignment
VOWEL_ROWS = [
    "あかさたなはまやらわがざだばぱぁゃ",
    "いきしちにひみりぎじぢびぴぃ",
    "うくすつぬふむゆるぐずづぶぷぅゅ",
    "えけせてねへめれげぜでべぺぇ",
    "おこそとのほもよろをごぞどぼぽぉょ",
]


def held_vowel(syl: str) -> str:
    """The vowel a syllable ends on, sung again on an extra note of the same word (melisma)."""
    c = syl.rstrip("っ")[-1:] or "あ"
    if c == "ん":
        return "ん"
    for row, v in zip(VOWEL_ROWS, "あいうえお"):
        if c in row:
            return v
    return "あ"


def phrases(notes: list[tuple[int, float, float]], gap: float = 0.5) -> list[list[tuple[int, float, float]]]:
    """Splits a melody where it rests for at least `gap` beats."""
    out = [[notes[0]]]
    for a, b in zip(notes, notes[1:]):
        if b[1] - (a[1] + a[2]) >= gap:
            out.append([])
        out[-1].append(b)
    return out


def word_units(line: list[str]) -> list[str]:
    """Morae that need their own note; っ rides on the mora before it (じっ), ー holds it."""
    out: list[str] = []
    for s in line:
        if s == "っ" and out:
            out[-1] += "っ"
        elif s == "-" and out:
            out.append(held_vowel(out[-1]))
        else:
            out.append(s)
    return out


def fit(
    units: list[str], notes: list[tuple[int, float, float]], unit: float = 0.25
) -> list[tuple[str, int, float, float]]:
    """Puts `units` on `notes`: too few notes -> split the longest ones (down to `unit` beats), then
    two morae share a note; too many notes -> the extra ones hold the previous vowel."""
    return fit_indexed(units, notes, unit)[0]


def fit_indexed(units, notes, unit=0.25):
    """fit() plus, for every output note, the index of the last unit sung on it (None: held vowel)."""
    notes = list(notes)
    while len(notes) < len(units):
        i = max(range(len(notes)), key=lambda k: notes[k][2])
        p, s, d = notes[i]
        if d < 2 * unit - 1e-6:
            break
        notes[i : i + 1] = [(p, s, d / 2), (p, s + d / 2, d / 2)]
    while len(notes) > len(units) > 0:  # too many notes: tie repeated pitches first
        same = [
            k
            for k in range(len(notes) - 1)
            if notes[k][0] == notes[k + 1][0] and abs(notes[k][1] + notes[k][2] - notes[k + 1][1]) < 1e-6
        ]
        if not same:
            break
        k = min(same, key=lambda k: notes[k][2] + notes[k + 1][2])
        p, s, d = notes[k]
        notes[k : k + 2] = [(p, s, d + notes[k + 1][2])]
    units, last = list(units), list(range(len(units)))
    while len(units) > len(notes):  # still short: join the shortest neighbours
        i = min(range(len(units) - 1), key=lambda k: len(units[k]) + len(units[k + 1]))
        units[i : i + 2] = [units[i] + units[i + 1]]
        last[i : i + 2] = [last[i + 1]]
    out, src, k = [], [], 0
    for j, (p, s, d) in enumerate(notes):
        # spread the morae evenly over the notes; notes between get the held vowel
        target = round((j + 1) * len(units) / len(notes)) if units else 0
        if k < target:
            lyric = units[k]
            src.append(last[k])
            k += 1
        else:
            lyric = held_vowel(out[-1][0]) if out else "あ"
            src.append(None)
        out.append((lyric, p, s, d))
    return out, src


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
        sung, i = align_free(part, plain[a:b], gap, unit)
        out += sung
        for key in ("phrases", "groups", "cost", "sung_notes"):
            info[key] = round(info[key] + i[key], 1)
        for key in ("line_spans", "unit_onsets", "units", "held"):
            info[key] += i[key]
    return out, info


def align_free(
    notes: list[tuple[int, float, float]], lines: list[list[str]], gap: float = 0.5, unit: float = 0.25
) -> tuple[list[tuple[str, int, float, float]], dict]:
    """Lyric lines -> melody phrases by dynamic programming (a group of 1-12 lines takes a group of
    1-4 consecutive phrases; a phrase may also stay instrumental), then morae onto the notes of each
    group. Cost: morae that do not fit the group's notes even after splitting, plus notes left over."""
    ph = phrases(notes, gap)
    units = [word_units(l) for l in lines]
    slots = [sum(max(1, round(d / unit)) for _, _, d in p) for p in ph]
    INF = float("inf")
    L, P = len(units), len(ph)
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
            for k in range(1, 13):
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
    # end: every line used; phrases after the last lyric may stay instrumental
    j_end = min(range(P + 1), key=lambda j: best[L][j] + 0.6 * sum(len(p) for p in ph[j:]))
    groups, i, j = [], L, j_end
    while (i, j) != (0, 0):
        pi, pj, kind = back[i][j]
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
        sung, src = fit_indexed(g_units, gnotes, unit)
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


def web_score(
    sung: list[tuple[str, int, float, float]], max_rest: float | None = 2.0, start: float | None = None
) -> str:
    """Score text by lyric line (lyric NOTE beats, rests as '- 0 beats'), starting at the first note.
    exact timing (max_rest=None, start=0): rests keep their length and the intro is kept, so the
    render lines up with the original MIDI at its own tempo."""
    lines, t = [], (sung[0][2] if sung else 0.0) if start is None else start
    max_rest = float("inf") if max_rest is None else max_rest
    for lyric, p, s, d in sung:
        if s - t > 0.01:
            lines.append(f"- 0 {min(s - t, max_rest):g}")
        lines.append(f"{lyric} {midi_to_note(p)} {round(d, 3):g}")
        t = s + d
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("kana")
    a.add_argument("lyrics", type=Path)
    a.add_argument("out", type=Path)
    b = sub.add_parser("tracks")
    b.add_argument("midi", type=Path)
    c = sub.add_parser("score")
    c.add_argument("midi", type=Path)
    c.add_argument("syllables", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--track", type=int, required=True)
    w = sub.add_parser("lines", aliases=["web"], help="line-aware score (lyric NOTE beats)")
    w.add_argument("midi", type=Path)
    w.add_argument("syllables", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("--track", type=int, required=True)
    w.add_argument("--gap", type=float, default=0.5, help="a rest this long (beats) ends a phrase")
    w.add_argument(
        "--exact",
        action="store_true",
        help="keep the MIDI's timing: the intro and full rests (render at the printed tempo)",
    )
    args = ap.parse_args()
    if args.cmd == "kana":
        lines = lyrics_to_syllables(args.lyrics.read_text(encoding="utf-8"))
        args.out.write_text("\n".join(" ".join(l) for l in lines) + "\n", encoding="utf-8")
        print(args.out, sum(len(l) for l in lines), "syllables in", len(lines), "lines")
    elif args.cmd == "tracks":
        for t in tracks(args.midi):
            print(t)
    elif args.cmd in ("lines", "web"):
        bpm, notes = melody(args.midi, args.track)
        lines = [l.split() for l in args.syllables.read_text(encoding="utf-8").splitlines() if l.strip()]
        sung, info = align_lines(notes, lines, args.gap)
        args.out.write_text(web_score(sung, None, 0.0) if args.exact else web_score(sung), encoding="utf-8")
        print(
            args.out,
            {
                "tempo": round(bpm, 1),
                **{k: v for k, v in info.items() if k not in ("line_spans", "unit_onsets", "units", "held")},
            },
        )
    else:
        syl = args.syllables.read_text(encoding="utf-8").split()
        text, info = score(args.midi, syl, args.track)
        args.out.write_text(text, encoding="utf-8")
        print(args.out, info)


if __name__ == "__main__":
    main()
