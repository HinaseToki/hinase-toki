"""Composes an original melody for lyrics (kana syllables, one line per phrase) -> Toki score files.

    python -m hinase_toki.song.auto_melody songs/mysong/syllables.txt songs/mysong/scores --lines-per-part 4

Rules: natural-minor scale around the voice's centre note, one eighth note per syllable, each line is
a phrase that rises then falls and ends on a long chord tone, a rest between lines. Lines that occur
more than once (or contain a chorus keyword) are treated as chorus: a fourth higher, longer notes.
Deterministic for a given seed. Writes one score per part (rendered and joined afterwards).
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

from .._audio import midi_to_note, note_to_midi

MINOR = [0, 2, 3, 5, 7, 8, 10]


def scale_notes(tonic: int, lo: int, hi: int) -> list[int]:
    return [m for m in range(lo, hi + 1) if (m - tonic) % 12 in MINOR]


def phrase(syl: list[str], rnd: random.Random, notes: list[int], start_idx: int, chorus: bool, tonic: int):
    """[(lyric, midi, beats)] for one line."""
    n = len(syl)
    out = []
    idx = start_idx
    peak = max(1, int(n * rnd.uniform(0.45, 0.7)))
    for i, s in enumerate(syl):
        if s == "-":
            out.append(("-", notes[idx], 0.5))
            continue
        if i < peak:
            step = rnd.choice([0, 1, 1, 2, -1]) if i else 0
        else:
            step = rnd.choice([0, -1, -1, -2, 1])
        if i and rnd.random() < 0.3:
            step = 0  # repeated notes: speech-like rap feel
        idx = max(0, min(len(notes) - 1, idx + step))
        beats = 0.5
        if chorus and i % 4 == 3:
            beats = 1.0
        out.append((s, notes[idx], beats))
    # end the line on a stable degree (tonic or fifth) held longer
    last = out[-1]
    tonic_like = [m for m in notes if (m - tonic) % 12 in (0, 7)]  # end on the tonic or fifth
    end = min(tonic_like, key=lambda m: abs(m - last[1]))
    out[-1] = (last[0], end, 2.0 if chorus else 1.5)
    return out


def compose(lines: list[list[str]], centre: str = "G4", seed: int = 7, tempo: int = 110):
    rnd = random.Random(seed)
    c = note_to_midi(centre)
    tonic = c - 7  # centre = fifth of the key (minor)
    verse = scale_notes(tonic, c - 7, c + 5)
    chorus = scale_notes(tonic, c - 2, c + 10)
    counts = Counter(" ".join(l) for l in lines)
    result = []
    for l in lines:
        is_chorus = counts[" ".join(l)] > 1 or "いのちにきらわれて" in "".join(l)
        notes = chorus if is_chorus else verse
        start = rnd.randrange(len(notes) // 3, len(notes) // 2 + 1)
        result.append((phrase(l, rnd, notes, start, is_chorus, tonic), is_chorus))
    return tempo, result


def write_parts(tempo: int, phrases, out_dir: Path, lines_per_part: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in range(0, len(phrases), lines_per_part):
        lines = [f"tempo: {tempo}"]
        for notes, is_chorus in phrases[p : p + lines_per_part]:
            lines.append(f"mode: {'power' if is_chorus else 'soft'}")
            for lyric, midi, beats in notes:
                lines.append(f"{lyric} {midi_to_note(midi)} {beats}")
            lines.append(f"R {midi_to_note(notes[-1][1])} 1")
        path = out_dir / f"part_{p // lines_per_part:02d}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def read_lines(text: str) -> list[list[str]]:
    """One phrase per line. Syllables separated by spaces are kept as written; a line with words
    (こんにちは, 今日は) is split into morae with the kana reading (particles read as sung: は -> わ)."""
    from ._ja import lyric_particles, to_kana
    from .midi_cover import kana_syllables

    def is_mora(tok: str) -> bool:
        return len(tok) == 1 or (len(tok) == 2 and tok[1] in "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")

    out = []
    for raw in text.splitlines():
        toks = raw.split()
        if not toks:
            continue
        out.append(
            toks
            if all(is_mora(t) or t in ("-", "R") for t in toks)
            # read word by word (spaces kept) so particles are found, then split into morae
            # (a long vowel is held: "-" would be a rest in the score)
            else [
                "ー" if x == "-" else x
                for x in kana_syllables(re.sub(r"[\s、。,.!?！？「」]", "", to_kana(lyric_particles(raw))))
            ]
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("syllables", type=Path, help="one line per phrase, syllables separated by spaces")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--centre", default="G4", help="the voice's centre note")
    ap.add_argument(
        "--tempo",
        type=int,
        default=110,
        help="beats per minute; at 150 a mora lasts 0.2 s and the model swallows short ones",
    )
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lines-per-part", type=int, default=4)
    a = ap.parse_args()
    lines = read_lines(a.syllables.read_text(encoding="utf-8"))
    tempo, phrases = compose(lines, a.centre, a.seed, a.tempo)
    paths = write_parts(tempo, phrases, a.out_dir, a.lines_per_part)
    print(len(paths), "parts,", sum(1 for _, c in phrases if c), "chorus lines of", len(phrases))


if __name__ == "__main__":
    main()
