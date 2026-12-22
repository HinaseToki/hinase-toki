"""Score input: MIDI melodies with lyrics, tempo lines of the .txt format, kana as sung syllables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ScoreError


def _clean_japanese(text: str) -> bool:
    """Whether text read as Shift-JIS looks like Japanese: no half-width katakana and nothing outside ASCII, kana,
    kanji and full-width forms (CP949 Hangul read as Shift-JIS is mostly half-width katakana)."""
    for c in text:
        o = ord(c)
        if o < 0x80 or 0x3000 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0xFF01 <= o <= 0xFF60 or 0xFFE0 <= o <= 0xFFEE:
            continue
        return False
    return True


def text_encoding(texts: list[str]) -> str | None:
    """The encoding of a MIDI file's meta texts, decided once for the file (a single Hangul syllable in CP949 is
    often valid Shift-JIS too, so one event cannot tell): utf-8 if every text is, else Shift-JIS if every text
    reads as clean Japanese, else CP949 if every text is, else Shift-JIS; None: leave them as they are."""
    raws = []
    for t in texts:
        try:
            raws.append(t.encode("latin-1"))
        except UnicodeEncodeError:
            return None

    def reads(enc: str) -> list[str] | None:
        try:
            return [r.decode(enc) for r in raws]
        except UnicodeDecodeError:
            return None

    if reads("utf-8") is not None:
        return "utf-8"
    jp, ko = reads("cp932"), reads("cp949")
    if jp is not None and all(_clean_japanese(t) for t in jp):
        return "cp932"
    if ko is not None:
        return "cp949"
    return "cp932" if jp is not None else None


def meta_text(text: str, encoding: str | None = None) -> str:
    """A MIDI meta event's text as it was meant: the file holds bytes (UTF-8, or Shift-JIS and CP949 in older
    Japanese and Korean files) and the reader hands them over as Latin-1. encoding: the file's (text_encoding of
    all its texts); without it this one text decides."""
    try:
        raw = text.encode("latin-1")
    except UnicodeEncodeError:
        return text
    for enc in (encoding or text_encoding([text]), "utf-8", "cp932", "cp949"):
        if enc is None:
            continue
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return text


def _file_encoding(mid: Any) -> str | None:
    kinds = ("lyrics", "text", "track_name")
    return text_encoding(
        [str(m.name if m.type == "track_name" else m.text) for tr in mid.tracks for m in tr if m.type in kinds]
    )


def _words(mid: Any, enc: str | None) -> list[tuple[int, str]]:
    """The words of tracks that hold words but no notes (a karaoke file's Words track beside its Melody): lyric
    events, or a KAR file's text events (its @ headers left out), as (tick, text) in time order."""
    out: list[tuple[int, str]] = []
    for tr in mid.tracks:
        if any(m.type == "note_on" and m.velocity for m in tr):
            continue
        tick, lyr, txt = 0, [], []
        for m in tr:
            tick += m.time
            if m.type == "lyrics" and str(m.text).strip():
                lyr.append((tick, meta_text(str(m.text), enc)))
            elif m.type == "text" and str(m.text).strip() and not str(m.text).startswith("@"):
                txt.append((tick, meta_text(str(m.text), enc)))
        out += lyr or (txt if tick > 0 and any(t > 0 for t, _ in txt) else [])
    return sorted(out, key=lambda w: w[0])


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
    enc = _file_encoding(mid)
    for i, tr in enumerate(mid.tracks):
        tick, name, words = 0, "", 0
        struck: dict[int, list[tuple[int, bool]]] = {}
        mixed = _mixed(tr)  # drums and other instruments on one track (a type-0 file): the drums are not the tune
        for m in tr:
            tick += m.time
            if m.type == "track_name":
                name = meta_text(str(m.name), enc).strip()
            elif m.type == "lyrics" and str(m.text).strip():
                words += 1
            elif mixed and m.type in ("note_on", "note_off") and m.channel == 9:
                continue
            elif m.type in ("note_on", "note_off"):
                struck.setdefault(m.note, []).append((tick, m.type == "note_on" and m.velocity > 0))
        drums = not mixed and any(m.type == "note_on" and m.velocity and m.channel == 9 for m in tr)
        notes = sorted(_paired(struck))
        if not notes:
            continue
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
    apart = len(_words(mid, enc))  # words on a track of their own belong to whichever track is sung
    if apart and not any(t["words"] for t in out):
        for t in out:
            t["words"] = apart
    return out


def _mixed(tr: Any) -> bool:
    """Whether a track holds drums (channel 10) and notes of other channels too."""
    chans = {m.channel for m in tr if m.type == "note_on" and m.velocity}
    return 9 in chans and len(chans) > 1


def _track(tr: Any, enc: str | None) -> tuple[list[tuple[int, int, int]], list[tuple[int, str]]]:
    """A track's notes (start, end, pitch in ticks) and its own lyric events (tick, text)."""
    tick, words, mixed = 0, [], _mixed(tr)
    struck: dict[int, list[tuple[int, bool]]] = {}
    for m in tr:
        tick += m.time
        if m.type == "lyrics":
            words.append((tick, meta_text(str(m.text), enc)))
        elif mixed and m.type in ("note_on", "note_off") and m.channel == 9:
            continue  # a type-0 file's drums are not the tune
        elif m.type in ("note_on", "note_off"):
            struck.setdefault(m.note, []).append((tick, m.type == "note_on" and m.velocity > 0))
    return _paired(struck), words


def _paired(struck: dict[int, list[tuple[int, bool]]]) -> list[tuple[int, int, int]]:
    """A track's notes (start, end, pitch), in the order they end, from each pitch's note_on and note_off events
    [(tick, whether it is a note_on)] in the file's order.  A pitch struck again while it sounds is another note,
    and each note_off ends the one struck first (one_voice then ends a note where the next starts).  That holds
    for a run of strikes that are all ended.  A strike that is never ended (a note_on written twice, a note of
    no length written off before on, a missing note_off) is no note, and it does not take the note_off of the
    notes after it: where the strikes still sounding are never all ended, the first of them is the one left out."""
    notes: list[tuple[int, int, int]] = []
    for pitch, events in struck.items():
        level, levels = 0, []  # strikes less note_offs after each event
        for _, on in events:
            level += 1 if on else -1
            levels.append(level)
        lowest = levels[:]  # the lowest level from each event on
        for i in range(len(levels) - 2, -1, -1):
            lowest[i] = min(lowest[i], lowest[i + 1])
        i = 0
        while i < len(events):
            before = levels[i] - 1
            if not events[i][1] or lowest[i] > before:  # a note_off with nothing sounding, or a strike never ended
                i += 1
                continue
            sounding: list[int] = []
            while True:
                tick, on = events[i]
                if on:
                    sounding.append(tick)
                else:
                    notes.append((sounding.pop(0), tick, pitch))
                i += 1
                if not sounding:
                    break
    return sorted(notes, key=lambda n: n[1])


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
    tpb = mid.ticks_per_beat
    if tpb <= 0:
        raise ScoreError(f"{path}: {tpb} ticks a beat in its header (a file timed in beats has 1 or more)")
    tempos: list[tuple[float, float]] = []
    for tr2 in mid.tracks:
        t2 = 0
        for m in tr2:
            t2 += m.time
            if m.type == "set_tempo":
                if m.tempo <= 0:
                    raise ScoreError(f"{path}: a tempo of {m.tempo} microseconds a beat at tick {t2}")
                tempos.append((t2 / tpb, mido.tempo2bpm(m.tempo)))
    enc = _file_encoding(mid)
    notes_t, words = _track(tr, enc)
    notes_t = one_voice(notes_t)
    if not any(w.strip() for _, w in words):
        words = _words(mid, enc)  # the words on a track of their own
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
    """`tempo: 120` and, for later changes, `tempo: 140 at 32` (beats). A file whose only tempo line is a change
    has no tempo at beat 0: the map is given as it is, for Score to refuse."""
    from ._score import tempo_words

    out: list[tuple[float, float]] = []
    for line in text.splitlines():
        v = tempo_words(line)
        if v is None or line.lstrip().startswith("#"):
            continue
        try:
            out.append((float(v[2]) if len(v) >= 3 and v[1] == "at" else 0.0, float(v[0])))
        except (IndexError, ValueError):
            raise ScoreError(f"bad tempo line {line!r}") from None
    if not out:
        return None
    return out[0][1] if len(out) == 1 and out[0][0] == 0 else out


_SMALL = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮっッー")


def syllables(text: str) -> list[str]:
    """Kana as sung syllables: small kana and っ join the syllable before."""
    out: list[str] = []
    for c in text:
        if c.isspace() or c in "、。！？!?・「」『』,.\ufeff":  # \ufeff: the byte order mark of a lyrics file
            continue
        if out and c in _SMALL:
            out[-1] += c
        else:
            out.append(c)
    return out
