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

from typing import Any

import argparse
import re
from pathlib import Path

from ._midi import MidiFile
from .._audio import midi_to_note
from .._text import kata_to_hira

SMALL = set("ゃゅょぁぃぅぇぉゎ")


def kana_syllables(kana: str) -> list[str]:
    """Hiragana -> sung syllables (morae): きゃ is one, っ and ん are their own, ー holds."""
    kana = kata_to_hira(kana)
    out: list[str] = []
    for ch in kana:
        if ch in SMALL and out:
            out[-1] += ch
        elif ch == "ー" and out:
            out.append("-")
        elif "ぁ" <= ch <= "ゖ":  # any hiragana (っ and ん are their own syllables)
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
    mono: list[Any] = []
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
    for _, p, s, d in closed([("", *n) for n in notes]):
        gap = s - t
        if gap > 0.01:
            lines.append(f"R {midi_to_note(p)} {min(gap, max_rest):.6g}")
        lyric = syllables[k] if k < len(syllables) else "ー"
        lyric = "ー" if lyric == "-" else lyric  # a held vowel: "-" is a rest to engine.read_score
        k += 1
        lines.append(f"{lyric} {midi_to_note(p)} {d:.6g}")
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
    out: list[Any] = []
    src: list[Any] = []
    k = 0
    for j, (p, s, d) in enumerate(notes):
        # spread the morae evenly over the notes; notes between get the held vowel
        # (the k-th of U morae starts on note k * N // U: the first note always sings one)
        if k < len(units) and j >= k * len(notes) // len(units):
            lyric = units[k]
            src.append(last[k])
            k += 1
        else:
            lyric = held_vowel(out[-1][0]) if out else "あ"
            src.append(None)
        out.append((lyric, p, s, d))
    return out, src


from ._midi_lines import align_free, align_lines, closed, web_score  # noqa: E402,F401  (moved; the names stay)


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
