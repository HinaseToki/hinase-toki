"""Score input: MIDI melodies with lyrics, tempo lines of the .txt format, kana as sung syllables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ScoreError


def meta_text(text: str) -> str:
    """A MIDI meta event's text as it was meant: the file holds bytes (UTF-8, or Shift-JIS and CP949 in older
    Japanese and Korean files) and the reader hands them over as Latin-1."""
    try:
        raw = text.encode("latin-1")
    except UnicodeEncodeError:
        return text
    for enc in ("utf-8", "cp932", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return text


def midi_tracks(path: str | Path) -> list[dict[str, Any]]:
    """What each track of a MIDI file with notes holds, and how likely it is the sung melody.

    One dict a track: index, name, notes, low and high (MIDI pitch), solo (the share of its notes that sound
    alone), words (lyric events), drums, and score (higher: more likely the melody).  The melody is one voice in
    a singer's range, and it is the track the words are written on when the file has words."""
    import mido

    try:
        mid = mido.MidiFile(str(path))
    except (OSError, ValueError, EOFError) as e:
        raise ScoreError(f"{path}: not a MIDI file ({e})") from None
    out: list[dict[str, Any]] = []
    for i, tr in enumerate(mid.tracks):
        tick, on, notes, name, words, drums = 0, {}, [], "", 0, False
        for m in tr:
            tick += m.time
            if m.type == "track_name":
                name = meta_text(str(m.name)).strip()
            elif m.type == "lyrics" and str(m.text).strip():
                words += 1
            elif m.type == "note_on" and m.velocity:
                on[m.note] = tick
                drums = drums or m.channel == 9
            elif m.type in ("note_off", "note_on") and m.note in on:
                notes.append((on.pop(m.note), tick, m.note))
        if not notes:
            continue
        notes.sort()
        alone = sum(1 for (_, e, _), (a, _, _) in zip(notes, notes[1:]) if a >= e - 1) + 1
        low, high = min(n[2] for n in notes), max(n[2] for n in notes)
        mid_pitch = sorted(n[2] for n in notes)[len(notes) // 2]
        named = any(
            k in name.lower()
            for k in ("vocal", "vox", "melody", "lead", "voice", "sing", "ボーカル", "メロ", "歌", "보컬", "멜로디")
        )
        low_name = name.lower()
        score = (
            3.0 * (alone / len(notes))
            + (2.0 if 55 <= mid_pitch <= 79 else 0.0)
            + (4.0 if words >= len(notes) / 3 else 0.0)
            + (3.0 if named else 0.0)
            + min(2.0, len(notes) / 150)  # a tune runs through the song: a handful of notes is an effect
            - (3.0 if len(notes) < 16 else 0.0)
            - (3.0 if "bass" in low_name or "ベース" in name or "베이스" in name else 0.0)
            - (10.0 if drums else 0.0)
        )
        out.append(
            {
                "index": i,
                "name": name,
                "notes": len(notes),
                "low": low,
                "high": high,
                "solo": round(alone / len(notes), 3),
                "words": words,
                "drums": drums,
                "score": round(score, 3),
            }
        )
    return out


def from_midi(cls: Any, Note: Any, path: str | Path, track: int | None, lyrics: str | None) -> Any:
    """Score.from_midi (cls: Score, Note: Note)."""
    import mido

    from ._text import hangul_to_kana

    info = midi_tracks(path)
    if not info:
        raise ScoreError(f"{path}: no notes")
    if track is None:
        track = max(info, key=lambda t: (t["score"], -t["index"]))["index"]
    elif track not in [t["index"] for t in info]:
        raise ScoreError(f"{path}: track {track} has no notes (tracks with notes: {[t['index'] for t in info]})")
    mid = mido.MidiFile(str(path))
    tr = mid.tracks[track]
    tpb, tick, on, notes_t = mid.ticks_per_beat, 0, {}, []
    words: list[tuple[int, str]] = []
    tempos: list[tuple[float, float]] = []
    for tr2 in mid.tracks:
        t2 = 0
        for m in tr2:
            t2 += m.time
            if m.type == "set_tempo":
                tempos.append((t2 / tpb, mido.tempo2bpm(m.tempo)))
    for m in tr:
        tick += m.time
        if m.type == "lyrics":
            words.append((tick, meta_text(str(m.text))))
        elif m.type == "note_on" and m.velocity:
            on[m.note] = tick
        elif m.type in ("note_off", "note_on") and m.note in on:
            notes_t.append((on.pop(m.note), tick, m.note))
    notes_t = one_voice(notes_t)
    if lyrics is not None:
        syl = syllables(hangul_to_kana(lyrics))
        given = [syl[i] if i < len(syl) else "ー" for i in range(len(notes_t))]
    elif words:
        given = words_on_notes(notes_t, words, tpb)
    else:
        given = ["ら"] * len(notes_t)  # no words anywhere: she sings it on la
    out: list[Note] = []
    pos = 0
    for (a, b, midi), ly in zip(notes_t, given):
        if a > pos:
            out.append(Note.rest((a - pos) / tpb))
        out.append(Note(ly, midi, (b - a) / tpb))
        pos = b
    return cls(out, tempo_map(tempos))


def one_voice(notes: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """A track's notes (start, end, pitch in ticks) as one voice: of notes struck together the highest is the
    tune, and a note still sounding when the next starts ends there."""
    top: dict[int, tuple[int, int, int]] = {}
    for a, b, p in notes:
        if a not in top or p > top[a][2]:
            top[a] = (a, b, p)
    line = [top[a] for a in sorted(top)]
    return [
        (a, min(b, nxt[0]) if nxt else b, p)
        for (a, b, p), nxt in zip(line, [*line[1:], None])
        if (min(b, nxt[0]) if nxt else b) > a
    ]


def words_on_notes(notes: list[tuple[int, int, int]], words: list[tuple[int, str]], tpb: int) -> list[str]:
    """The file's own lyric events as one syllable a note: a note takes the words written from an eighth before
    its start up to its end (karaoke files write them a little early), in kana; a note with no word holds the
    vowel before it.  Latin text is read as romaji where it can be."""
    from ._text import hangul_to_kana

    out: list[str] = []
    k = 0
    for i, (a, b, _) in enumerate(notes):
        end = notes[i + 1][0] if i + 1 < len(notes) else b + tpb
        text = ""
        while k < len(words) and words[k][0] < end - tpb // 8:
            if words[k][0] >= a - tpb // 2:
                text += words[k][1]
            k += 1
        syl = syllables(hangul_to_kana(romaji_to_kana(text.replace("-", "").replace("_", "").strip("/\\ \r\n\t"))))
        while syl and out and set(syl[0]) <= _SMALL:  # a lone っ or ゃ belongs to the syllable before it
            out[-1] = (out[-1] if out[-1] != "ー" else "") + syl.pop(0)
        out.append("".join(syl) if syl else "ー")
    if out and out[0] == "ー":
        out[0] = "ら"
    return out


_ROMAJI = {
    "a": "あ",
    "i": "い",
    "u": "う",
    "e": "え",
    "o": "お",
    "n": "ん",
    **{
        c + v: k
        for c, row in {
            "k": "かきくけこ",
            "s": "さしすせそ",
            "t": "たちつてと",
            "n": "なにぬねの",
            "h": "はひふへほ",
            "m": "まみむめも",
            "r": "らりるれろ",
            "g": "がぎぐげご",
            "z": "ざじずぜぞ",
            "d": "だぢづでど",
            "b": "ばびぶべぼ",
            "p": "ぱぴぷぺぽ",
        }.items()
        for v, k in zip("aiueo", row)
    },
    "ya": "や",
    "yu": "ゆ",
    "yo": "よ",
    "wa": "わ",
    "wo": "を",
    "shi": "し",
    "chi": "ち",
    "tsu": "つ",
    "fu": "ふ",
    "ji": "じ",
    **{
        c + "y" + v: k + s
        for c, k in {"k": "き", "g": "ぎ", "n": "に", "h": "ひ", "m": "み", "r": "り", "b": "び", "p": "ぴ"}.items()
        for v, s in zip("auo", "ゃゅょ")
    },
    "sha": "しゃ",
    "shu": "しゅ",
    "sho": "しょ",
    "cha": "ちゃ",
    "chu": "ちゅ",
    "cho": "ちょ",
    "ja": "じゃ",
    "ju": "じゅ",
    "jo": "じょ",
}


def romaji_to_kana(text: str) -> str:
    """One word of romaji as kana (ka -> か, shi -> し, kya -> きゃ, a doubled consonant -> っ); anything else is
    returned as it is."""
    t = text.lower()
    if not t or not t.isascii() or not t.isalpha():
        return text
    out, i = "", 0
    while i < len(t):
        if i + 1 < len(t) and t[i] == t[i + 1] and t[i] not in "aiueon":
            out += "っ"
            i += 1
            continue
        for n in (3, 2, 1):
            if t[i : i + n] in _ROMAJI:
                out += _ROMAJI[t[i : i + n]]
                i += n
                break
        else:
            return text
    return out


def tempo_map(changes: list[tuple[float, float]]) -> float | list[tuple[float, float]]:
    """A MIDI file's tempo changes [(beat, bpm)] as a Score's tempo: the last change at a beat wins, a file that
    names no tempo at beat 0 starts at MIDI's 120, and changes that change nothing are dropped."""
    at: dict[float, float] = {0.0: 120.0}
    for beat, bpm in changes:  # in file order: a later event at the same beat replaces the earlier
        at[beat] = bpm
    out: list[tuple[float, float]] = []
    for beat, bpm in sorted(at.items()):
        if not out or out[-1][1] != bpm:
            out.append((beat, bpm))
    return out if len(out) > 1 else out[0][1]


def tempo_lines(text: str) -> float | list[tuple[float, float]] | None:
    """`tempo: 120` and, for later changes, `tempo: 140 at 32` (beats)."""
    out: list[tuple[float, float]] = []
    for line in text.splitlines():
        if line.lower().startswith("tempo:"):
            v = line.split(":", 1)[1].split()
            try:
                out.append((float(v[2]) if len(v) >= 3 and v[1] == "at" else 0.0, float(v[0])))
            except (IndexError, ValueError):
                raise ScoreError(f"bad tempo line {line!r}") from None
    if not out:
        return None
    return out[0][1] if len(out) == 1 else out


_SMALL = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮっッー")


def syllables(text: str) -> list[str]:
    """Kana as sung syllables: small kana and っ join the syllable before."""
    out: list[str] = []
    for c in text:
        if c.isspace() or c in "、。！？!?・「」『』,.":
            continue
        if out and c in _SMALL:
            out[-1] += c
        else:
            out.append(c)
    return out
