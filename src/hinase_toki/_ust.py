"""UTAU scores (.ust) as Toki scores, and Toki scores written as UTAU scores.

A UST is written for a voicebank, and what is in its lyric field is the bank's sample names, not words: VCV
aliases ("a か"), pitch suffixes ("か D4"), breath samples (息, br2), a lone consonant that only cuts the note
before it (t, k), a vowel's release ("a R").  Toki sings syllables, so each of those is read as what it means.

A note's expression and its UST fields (written by :func:`save`, read back by :func:`read`):

    Toki                      UST                 conversion
    dyn (dB)                  Intensity           100 x 10 ^ (dyn / 20), 1..200 (100: as sung)
    vel                       Velocity            100 + 100 x log2(vel), 0..200 (as OpenUtau's VELC)
    vib, vib_rate,            VBR                 length (% of the note from vib_delay on), cycle (1000 / vib_rate
      vib_delay, vib_in,                          ms), depth (vib x 100 cents), fade in and out (vib_in, vib_out,
      vib_out                                     % of the vibrato's length)
    scoop, fall, port         PBS, PBW, PBY       pitch points (Mode2): a scoop is the third point, -scoop x 10
                                                  (tenths of a semitone), back to the note over 160 ms; the first
                                                  two, on the same moment, are the pitch of the note before it (0
                                                  after a rest); a fall is the last point, over the note's last
                                                  200 ms; port is a first point that starts on the note before
                                                  (PBS with no y), reached after port x 1000 ms
    gen                       Flags g             -gen x 100 x 5 / 12, -100..100 (as OpenUtau's GENC)
    br (dB)                   Flags B             50 + br / 0.24, 0..100 (50: as sung)

A breath is written as "AP", a rest as "R".  The file is cp932 (what UTAU reads), or UTF-8 with ``Charset=UTF-8``
when a lyric has no cp932 spelling (Korean).  Tempo changes go on the note where they happen; a note (or breath) a
tempo change falls inside is split, its later pieces "+" (held), and its expression spread over the pieces so
that it sounds where it did (:func:`_fields`); :func:`read` joins them back into one note.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

from .errors import ScoreError

log = logging.getLogger("hinase_toki")

TICKS = 480  # a UST's ticks a beat
_SUFFIX = re.compile(r"\s*[A-G]#?\d$")
_BREATH = re.compile(r"^(息|ブレス|breath|br\d*|AP)$", re.IGNORECASE)
_STOP = {"t", "k", "x", "'", "っ", "ッ", "cl", "q"}
_REST = {"", "R", "r", "-", "pau", "sil", "SP"}
HOLD = "+"  # what syllable() gives for a note that only carries the syllable before it into the next consonant
_HELD = {"+", "+~"}  # a note that holds the one before (OpenUtau's extender; save() writes it for a split note)
_VIBRATO = ("vib", "vib_rate", "vib_delay", "vib_in", "vib_out")
CARRIED = ("dyn", "vel", "gen", "br", "scoop", "scoop_ms", "fall", "port", *_VIBRATO)  # the expression a UST carries

Row = tuple[int, int, int, str, dict[str, float]]  # (start tick, ticks, pitch, syllable, expression)


def syllable(raw: str) -> str:
    """A UST lyric as what Toki sings: a kana syllable, "AP" (a breath), "っ" (a stop that cuts the note before
    it) or "" (a rest)."""
    from ._score_io import romaji_to_kana
    from ._text import kata_to_hira

    if raw.strip() in _HELD:
        return HOLD
    ly = _SUFFIX.sub("", raw.strip())
    parts = ly.split()
    ly = parts[-1] if parts else ""  # "a か" (a VCV alias) is か; "a R" (a vowel's release) is a rest
    if _BREATH.match(ly):
        return "AP"
    lone = ly.isascii() and ly.isalpha() and not set(ly.lower()) & set("aiueo")
    if len(parts) > 1 and lone and ly not in _STOP and ly not in _REST:
        return HOLD  # "a s", "a n" (a CVVC bank's vowel-to-consonant sample): the syllable before it goes on
    if ly in _REST:
        return ""
    if ly in _STOP:
        return "っ"
    return kata_to_hira(romaji_to_kana(ly))


def _number(text: str) -> float:
    return float(text.strip().replace(",", ".")) if text.strip() else 0.0


def _numbers(text: str) -> list[float]:
    return [_number(x) for x in text.split(",")] if text.strip() else []


def _bend(kv: dict[str, str]) -> dict[str, float]:
    """scoop, fall and port from a note's pitch points (Mode2: PBS x;y, then PBW widths and PBY heights)."""
    head = re.split(r"[;,]", kv.get("PBS", ""))
    if not head[0].strip():
        return {}
    x0 = _number(head[0])
    widths, ys = _numbers(kv.get("PBW", "")), _numbers(kv.get("PBY", ""))
    ys += [0.0] * (len(widths) - len(ys))
    out: dict[str, float] = {}
    if len(head) < 2 or not head[1].strip():  # no y: the bend starts on the note before (a portamento)
        if widths and x0 + widths[0] > 0:
            out["port"] = round((x0 + widths[0]) / 1000, 3)
    elif _number(head[1]):
        out["scoop"] = round(-_number(head[1]) / 10, 3)
    elif len(widths) > 2 and widths[0] == widths[1] == 0 and ys[1]:  # the note before's two points, then the scoop
        out["scoop"] = round(-ys[1] / 10, 3)
    if widths and ys[len(widths) - 1]:
        out["fall"] = round(-ys[len(widths) - 1] / 10, 3)
    return out


# UTAU's flags: a name, then a number where the flag takes one (g-10, B80, N, e).  A name is one letter, but for
# these (BRE of the breathiness flags; Moresampler's M and a letter): BRE0 is not B, Mt50 is not t.
_FLAG = re.compile(r"(BRE|M[A-Za-z]|[A-Za-z])([+-]?\d+(?:\.\d+)?)?")


def _flags(text: str) -> dict[str, float]:
    """gen and br from a note's Flags (g and B); every other flag is another resampler's business."""
    out: dict[str, float] = {}
    for name, value in _FLAG.findall(text):
        if name == "g" and value and float(value):
            out["gen"] = round(-float(value) * 12 / 5 / 100, 3)
        elif name == "B" and value and float(value) != 50:
            out["br"] = round((float(value) - 50) * 0.24, 2)
    return out


def _level(kv: dict[str, str]) -> dict[str, float]:
    level = _number(kv.get("Intensity", "100") or "100")
    return {"dyn": round(20 * math.log10(max(level, 1.0) / 100), 1)} if level != 100 else {}


def _speed(kv: dict[str, str]) -> dict[str, float]:
    speed = _number(kv.get("Velocity", "100") or "100")
    return {"vel": round(2 ** ((speed - 100) / 100), 3)} if speed != 100 else {}


def _vibrato(kv: dict[str, str], secs: float) -> dict[str, float]:
    vbr = _numbers(kv.get("VBR", "")) + [0.0] * 5
    if not (vbr[0] > 0 and vbr[2] > 0 and secs > 0):
        return {}
    span = secs * min(vbr[0], 100) / 100
    return {
        "vib": round(vbr[2] / 100, 3),
        "vib_rate": round(1000 / max(vbr[1], 1.0), 3),
        "vib_delay": round(secs - span, 3),
        "vib_in": round(max(span * vbr[3] / 100, 0.01), 3),
        "vib_out": round(max(span * vbr[4] / 100, 0.01), 3),
    }


def _expression(kv: dict[str, str], secs: float) -> dict[str, float]:
    """What a note's Intensity, Velocity, VBR, pitch points and g and B flags mean to Toki (secs: its length).
    A field a tool wrote some other way is left out, and only that field: the note is sung without it."""
    out: dict[str, float] = {}
    for field in (_level, _speed, lambda kv: _flags(kv.get("Flags", "")), lambda kv: _vibrato(kv, secs), _bend):
        try:
            got = field(kv)
        except (ValueError, OverflowError):
            continue
        if all(math.isfinite(v) for v in got.values()):
            out.update(got)
    return out


def _held(e: dict[str, float], more: dict[str, float], before: float) -> dict[str, float]:
    """A note's expression with a held piece of it ("+", `before` seconds into the note; more: the piece's own):
    a vibrato starts where its first piece has one and fades out as its last does; a fall is the last piece's."""
    out = {k: v for k, v in e.items() if k != "fall"}
    if "vib" in more and "vib" in out:
        out["vib_out"] = more["vib_out"]
    elif "vib" in more:
        out.update({k: more[k] for k in _VIBRATO}, vib_delay=round(before + more["vib_delay"], 3))
    if "fall" in more:
        out["fall"] = more["fall"]
    return out


# Syllables that make up most of written and sung Korean (a few hundred of the 2350 in EUC-KR), for _decode.
_KOREAN = frozenset(
    "가각간갈감갑값강갖같개거걱건걸검것게겠겨격견결경계고곡곤골곳공과관광괜교구국군굴궁권귀그극근글금급기긴길김깊까깨꺼께꼭꽃꿈끝"
    "나난날남낮내너널넘네녀년념노녹논놀높놓누눈눌느는늘능니님다단달담답당대더던덕데도독돈돌동돼되된될두둘뒤드든들듯등디따딱때떠떤또뜨"
    "라락란람랑래러런럼렇레려력련렬령로록론롭료루류르른를름리린림립마막만많말맘망맞매머먹먼멀며면명모목몸못무문물뭐미민믿밀및"
    "바박반받발밝밤방배백버번벌법변별병보복본볼봄부북분불비빛빠빨뿐사산살삶삼상새색생서석선설성세셔소속손송수순술숨쉬스슬습시식신실심싶"
    "싸써쓰씨아악안않알았앞애야약양어억언얼엄없었에여역연열영예오온올와완왔왜외요용우운울움워원월위유으은을음의이인일읽잃입있잊"
    "자작잔잘잠장재저적전절점정제져조족존종좋죠주죽준줄중즐지직진질집짜째쪽차착참창찾채처천철첫청체쳐초추춤충취치친침"
    "카커코크키타터테토통트티파편포표프피하학한할함합항해했행향허험혀현형호혼화확환활회후흐흔흘희히힘"
)


def _decode(data: bytes) -> str | None:
    """A UST's text: UTF-8 (a byte order mark is not part of it), else Shift-JIS (what UTAU writes), else Korean
    (cp949).  Korean bytes are almost always valid Shift-JIS too (Hangul reads as half-width katakana), so one
    that also reads as Korean of the standard set (EUC-KR; Japanese text does not) with Hangul in it is Korean
    when the Shift-JIS reading is not clean Japanese: the test the MIDI reader makes (_score_io.text_encoding).
    Where the Shift-JIS reading is half-width katakana and nothing else the bytes alone do not tell (ｶﾞ is 뜅, ｶｷ
    is 떱), and the file is Korean only if the Korean reading is Korean as it is written: Hangul only, two in
    three of its syllables among the common ones."""
    from ._score_io import _clean_japanese

    def reads(enc: str) -> str | None:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            return None

    text = reads("utf-8")
    if text is not None:
        return text.removeprefix("\ufeff")
    jp, ko = reads("cp932"), reads("euc_kr")
    if ko is None or not any("가" <= c <= "힣" for c in ko) or (jp is not None and _clean_japanese(jp)):
        return jp if jp is not None else reads("cp949")
    if jp is not None and all(c < "\x80" or "\uff61" <= c <= "\uff9f" for c in jp):
        found = {c for c in ko if c >= "\x80"}
        if any(not "가" <= c <= "힣" for c in found) or 3 * len(found & _KOREAN) < 2 * len(found):
            return jp
    return ko


_SECTION = re.compile(r"[ \t]*\[#([^\]]+)\][ \t]*")


def _sections(text: str) -> list[tuple[str, dict[str, str]]]:
    """A UST's sections [(name, {key: value})]: a section starts at a line that is "[#NAME]" and nothing else, so
    a bracket in a value (a lyric "か [k a]", a ProjectName "song[#1]") is part of the value."""
    out: list[tuple[str, dict[str, str]]] = []
    for line in text.splitlines():
        m = _SECTION.fullmatch(line)
        if m:
            out.append((m[1], {}))
        elif out and "=" in line:
            key, value = line.split("=", 1)
            out[-1][1][key] = value
    return out


def _tempo(text: str, path: str | Path) -> float:
    try:
        bpm = float(text.replace(",", "."))
    except ValueError:
        bpm = math.nan
    if not 0 < bpm < math.inf:
        raise ScoreError(f"{path}: bad tempo {text!r}")
    return bpm


def _placed(kv: dict[str, str], last: int, now: int) -> tuple[int, int]:
    """(start tick, ticks) of a note: after the note before (now) for its Length, or, where the file says Delta and
    Duration too (UST 2.0), Delta after that note's start (last) for its Duration, as OpenUtau places it."""
    length = int(float(kv["Length"]))
    if kv.get("Delta", "").strip() and kv.get("Duration", "").strip():
        now, length = last + int(float(kv["Delta"])), int(float(kv["Duration"]))
    if length < 0 or now < last:
        raise ValueError(length)
    return now, length


def _cut_at(notes: list[Row], now: int) -> None:
    """The last note ends where the next one starts, at most: one voice sings one note at a time."""
    if notes and notes[-1][0] + notes[-1][1] > now:
        start, _, *rest = notes.pop()
        if now > start:
            notes.append((start, now - start, *rest))  # type: ignore[arg-type]


def _as_sung(raw: str) -> str:
    """A UST lyric as OpenUtau takes it: without the "?" that keeps a prefix map off it, and a "!" lyric or one with
    a phonetic hint (か [k o]) as the kana that is sung so, where there is one."""
    from ._ustx import _hinted

    lyric = raw.strip().removeprefix("?").strip()
    text, hint = _hinted(f"[{lyric[1:]}]" if lyric.startswith("!") else lyric)
    return (_kana(hint) if hint else None) or text


def read(path: str | Path) -> tuple[list[Row], list[tuple[float, float]]]:
    """A UST's sung notes [(start tick, ticks, pitch, syllable, expression)] and its tempo changes [(beat, bpm)].
    expression: what the note's own fields mean to Toki (the table in this module's doc)."""
    text = _decode(Path(path).read_bytes())
    if text is None or "[#" not in text:
        raise ScoreError(f"{path}: not a UST")
    notes: list[Row] = []
    tempos: list[tuple[float, float]] = []
    last, now, bpm = 0, 0, 120.0  # where the note before starts and ends
    sung = 0.0  # seconds of the last note so far (its held pieces join it)
    for tag, kv in _sections(text):
        if tag.isdigit():
            try:
                (now, length), pitch = _placed(kv, last, now), int(kv.get("NoteNum", 60))
            except (KeyError, ValueError, OverflowError):
                raise ScoreError(f"{path}: note #{tag} has no length or pitch") from None
            last = now
            _cut_at(notes, now)
        if "Tempo" in kv and (tag == "SETTING" or tag.isdigit()):
            bpm = _tempo(kv["Tempo"], path)
            tempos.append((now / TICKS, bpm))
        if not tag.isdigit():
            continue
        lyric = _as_sung(kv.get("Lyric", ""))
        ly, secs = syllable(lyric), length * 60 / TICKS / bpm
        joined = bool(notes) and notes[-1][0] + notes[-1][1] == now
        if joined and notes[-1][3] == "AP" and lyric not in _HELD:
            joined = False  # only "+" holds a breath; a stop or a CVVC tail after one is not part of it
        if ly == HOLD and joined and lyric in _HELD and notes[-1][3] != "AP" and notes[-1][2] != pitch:
            ly = "ー"  # an extender at another pitch (a slur): the vowel held on a note of its own, as in a .ustx
        if ly == HOLD:
            if joined:
                s0, n0, p0, l0, e0 = notes[-1]
                notes[-1] = (s0, n0 + length, p0, l0, e0 if l0 == "AP" else _held(e0, _expression(kv, secs), sung))
                sung += secs
            now += length
            continue
        if ly == "っ" and joined:
            s0, n0, p0, l0, e0 = notes[-1]  # the stop belongs to the syllable before it (あ + t -> あっ)
            notes[-1] = (s0, n0 + length, p0, l0 if l0.endswith("っ") else l0 + "っ", e0)
            sung += secs
        elif ly and ly != "っ":
            notes.append((now, length, pitch, ly, _expression(kv, secs) if ly != "AP" else {}))
            sung = secs
        now += length
    if not notes:
        raise ScoreError(f"{path}: no notes")
    return notes, tempos


def shape(notes: list[Row], *, shortest: int, through: int, breath: int) -> list[Row]:
    """shortest: a syllable shorter than this (ticks) takes the difference from the note it follows (a bank's
    clipped 15-tick く is its k alone; no voice sings a syllable in that).  through: a gap of up to this many
    ticks inside a line is sung through (the note before it is held), because a bank's samples overlap where a
    singer would stop dead and start again.  breath: a breath shorter than this grows back into the rest before
    it, or is left out if there is no room."""
    start = [n[0] for n in notes]
    ticks = [n[1] for n in notes]
    for i, n in enumerate(notes):
        if i and n[3] != "AP" and ticks[i] < shortest:
            need = shortest - ticks[i]
            if start[i - 1] + ticks[i - 1] == start[i] and ticks[i - 1] - need >= 2 * shortest:
                ticks[i - 1] -= need
                start[i] -= need
                ticks[i] = shortest
    kept: list[int] = []
    for i, n in enumerate(notes):
        if n[3] == "AP" and ticks[i] < breath:
            room = start[i] - (start[kept[-1]] + ticks[kept[-1]] if kept else 0)
            grow = min(breath - ticks[i], max(0, room))
            start[i], ticks[i] = start[i] - grow, ticks[i] + grow
            if ticks[i] < breath:
                continue
        kept.append(i)
    for a, b in zip(kept, kept[1:]):
        if notes[a][3] != "AP" and 0 < start[b] - start[a] - ticks[a] <= through:
            ticks[a] = start[b] - start[a]
    return [(start[i], ticks[i], notes[i][2], notes[i][3], notes[i][4]) for i in kept]


def load(
    cls: Any, Note: Any, path: str | Path, *, shortest: float, through: float, breath: float, expression: bool = False
) -> Any:
    """Score.from_ust (cls: Score, Note: Note); the three lengths are in beats."""
    from ._score_io import tempo_map

    notes, tempos = read(path)
    notes = shape(notes, shortest=round(shortest * TICKS), through=round(through * TICKS), breath=round(breath * TICKS))
    out: list[Any] = []
    pos = 0
    for start, ticks, pitch, ly, expr in notes:
        if start > pos:
            out.append(Note.rest((start - pos) / TICKS))
        if ly == "AP":
            out.append(Note.breath(ticks / TICKS))
        else:
            out.append(Note(ly, pitch, ticks / TICKS, **(expr if expression else {})))
        pos = start + ticks
    return cls(out, tempo_map(tempos))


def _text(x: float) -> str:
    return f"{round(x, 1) + 0.0:g}"  # + 0.0: no "-0"


def _bends(e: Any, ms: float, first: float) -> tuple[list[tuple[float, float]], set[str]]:
    """A note's scoop, fall and port as pitch points [(ms from its start, tenths of a semitone)] over its length
    (ms); a port is reached within the note's first piece (first: its ms), as it starts on the note before.  And
    what had to give."""
    scoop, fall, port = (float(e.get(k, 0)) for k in ("scoop", "fall", "port"))
    told: set[str] = set()
    if not (scoop or fall or port):
        return [], told
    pts = [(0.0, -10 * scoop)]
    if scoop:
        pts.append((min(float(e.get("scoop_ms", 160.0)), ms / 2), 0.0))  # as Toki scoops: back to the note over 0.16 s
        if port:
            told.add("port on a note that also scoops (the scoop is kept)")
    elif port:
        if 1000 * port > first:
            told.add("port beyond the field's range (clipped)")
        pts.append((min(1000 * port, first), 0.0))
    if fall:
        if ms - min(200.0, ms / 2) > pts[-1][0]:
            pts.append((ms - min(200.0, ms / 2), 0.0))
        pts.append((ms, -10 * fall))
    return pts, told


def _cut(pts: list[tuple[float, float]], s: float, t: float) -> list[tuple[float, float]]:
    """The pitch points of a note's piece from s to t (ms), from the piece's start: the points inside it, and where
    the curve crosses its ends (straight between points, 0 after the last)."""

    def at(x: float) -> float:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
        return 0.0

    out = [(x, y) for x, y in pts if s <= x <= t]
    if not out or out[0][0] > s:
        out.insert(0, (s, at(s)))
    if t < pts[-1][0] and out[-1][0] < t:
        out.append((t, at(t)))
    return [(x - s, y) for x, y in out]


def _pitch_lines(pts: list[tuple[float, float]], port: bool, step: float) -> list[str]:
    """PBS, PBW and PBY (Mode2) for a piece's pitch points; port: its first point has no height (the note before).
    UTAU and OpenUtau put the first point on the note before where the two touch, whatever its height, so a piece
    that starts off its note has two more before its own, on the same moment. The second is at the pitch of the note
    before too (step: how far that lies over this one, tenths of a semitone): OpenUtau takes the note before to the
    second point's height for the few ticks up to the note."""
    if not port and all(y == 0 for _, y in pts):
        return []
    if not port and pts[0][1]:
        pts = [(pts[0][0], 0.0), (pts[0][0], step), *pts]
    first = _text(pts[0][0]) if port else f"{_text(pts[0][0])};{_text(pts[0][1])}"
    widths = ",".join(_text(b[0] - a[0]) for a, b in zip(pts, pts[1:]))
    return [f"PBS={first}", f"PBW={widths}", f"PBY={','.join(_text(p[1]) for p in pts[1:])}"]


def _vibratos(e: Any, cuts: list[float]) -> tuple[list[list[str]], set[str]]:
    """VBR for each piece of a note (cuts: their bounds in seconds from its start) that its vibrato sings in, and
    what had to give.  Toki's defaults where the note leaves them (add_vibrato's).  A vibrato a tempo change cuts
    goes on in the next piece at the phase it reached; it fades in in its first piece and out in its last."""
    secs = cuts[-1]
    out: list[list[str]] = [[] for _ in cuts[1:]]
    told: set[str] = set()
    if not e.get("vib") or secs <= 0:
        return out, told
    delay = e["vib_delay"] if "vib_delay" in e else min(0.28, secs * 0.3)
    if delay >= secs:
        told.add("vib on a note no longer than its vib_delay")
        return out, told
    rate = float(e.get("vib_rate", 5.3))
    if rate <= 0:
        told.add("vib_rate of 0 or less (the vibrato is left out)")
        return out, told
    cycle, depth = round(1000 / rate), round(abs(e["vib"]) * 100)
    if depth < 1:  # a depth of 0 is no vibrato to a reader
        told.add("vib too small for the field (left out)")
        return out, told
    if e["vib"] < 0:
        told.add("vib below 0 (written half a cycle on, read back above 0)")
    if not 10 <= cycle <= 512:
        told.add("vib_rate beyond the field's range (clipped)")
    if depth > 200:
        told.add("vib beyond the field's range (clipped)")
    cycle, depth = min(max(cycle, 10), 512), min(depth, 200)
    for k, (s, t) in enumerate(zip(cuts, cuts[1:])):
        if t <= delay:
            continue
        v = max(s, delay)
        length = min(max(round(100 * (t - v) / (t - s)), 1), 100)
        fades = []
        for key, default, here in (("vib_in", 0.35, v == delay), ("vib_out", 0.12, t == secs)):
            fade = round(100 * e.get(key, default) / (t - v)) if here else 0
            if fade > 100 and key in e:
                told.add(f"{key} beyond the field's range (clipped)")
            fades.append(min(fade, 100))
        phase = round(100 * ((v - delay) * rate + (0.5 if e["vib"] < 0 else 0))) % 100
        out[k] = [f"VBR={length},{cycle},{depth},{fades[0]},{fades[1]},{phase},0,0"]
    return out, told


def _fields(e: Any, cuts: list[float], step: float = 0.0) -> tuple[list[list[str]], set[str]]:
    """A sung note's UST fields for each of its pieces (cuts: their bounds in seconds from its start, its length
    last; more than one piece where tempo changes cut it; step: see _pitch_lines), and what had to give (clipped to a
    field's range or left out).  Intensity and the flags go on every piece; Velocity (the consonant) and a scoop or
    port on the first; a fall on the last points; a vibrato on the pieces it sings in."""
    told: set[str] = set()

    def bounded(key: str, value: float, low: int, high: int) -> int:
        if not low <= round(value) <= high:
            told.add(f"{key} beyond the field's range (clipped)")
        return int(min(max(round(value), low), high))

    volume, speed, flags = [], [], ""
    if "dyn" in e and (level := bounded("dyn", 100 * 10 ** (e["dyn"] / 20), 1, 200)) != 100:
        volume.append(f"Intensity={level}")  # from 1: UTAU's 0 is silence, and 1 reads back as -40 dB
    if "vel" in e and (v := bounded("vel", 100 + 100 * math.log2(max(e["vel"], 1e-3)), 0, 200)) != 100:
        speed.append(f"Velocity={v}")
    if e.get("gen") and (g := bounded("gen", -e["gen"] * 100 * 5 / 12, -100, 100)):
        flags += f"g{g}"
    if e.get("br") and (b := bounded("br", 50 + e["br"] / 0.24, 0, 100)) != 50:
        flags += f"B{b}"
    ms = [1000 * c for c in cuts]
    pts, bent = _bends(e, ms[-1], ms[1])
    vibratos, shaken = _vibratos(e, cuts)
    out = []
    for k, (s, t) in enumerate(zip(ms, ms[1:])):
        port = not k and bool(e.get("port")) and not e.get("scoop")
        bend = _pitch_lines(_cut(pts, s, t), port, 0.0 if k else step) if pts else []
        out.append(volume + ([] if k else speed) + ([f"Flags={flags}"] if flags else []) + bend + vibratos[k])
    return out, told | bent | shaken


def _kana(phonemes: Any) -> str | None:
    """Phonemes spelled in kana a UST reader reads back as the same sounds (k a cl -> かっ), None if there is no
    such spelling."""
    from ._text import kana_phonemes
    from ._ustx import _dictionary

    d = _dictionary()
    spell: dict[tuple[str, ...], str] = {}
    for kana, ph in d.items():  # the dictionary lists hiragana before katakana: the first spelling is kept
        spell.setdefault(tuple(ph), kana)
    out, i = "", 0
    phonemes = list(phonemes)
    while i < len(phonemes):
        for n in (2, 1):
            if tuple(phonemes[i : i + n]) in spell and i + n <= len(phonemes):
                out += spell[tuple(phonemes[i : i + n])]
                i += n
                break
        else:
            if phonemes[i] != "cl":
                return None
            out += "っ"
            i += 1
    try:
        return out if out and kana_phonemes(d, out) == phonemes and syllable(out) == out else None
    except ValueError:
        return None


def _lyric(n: Any, told: set[str]) -> str:
    """A sung note's lyric as a UST reader reads it back.  A lyric that is phonemes ("k a cl", how a .ustx carries
    what its dictionary has no entry for) would be read by its last word, a stop that cuts the note before it: it
    is spelled in kana.  One that still reads as a rest, a stop, a breath or a hold is said."""
    from ._text import kata_to_hira

    read = syllable(n.lyric)
    if read in (n.lyric, kata_to_hira(n.lyric)):
        return str(n.lyric)
    kana = _kana(n.phonemes or n.lyric.split())
    if kana is not None:
        return kana
    if read in ("", "っ", "AP", HOLD):
        told.add(f"the lyric {n.lyric!r} (a UST reader takes it for a rest, a stop, a breath or a hold)")
    return str(n.lyric)


def _bpm(x: float) -> str:
    """A tempo as UTAU writes it (120.00), or with every digit where two decimals would change it."""
    text = f"{x:.2f}"
    return text if float(text) == x else repr(float(x))


def save(score: Any, path: str | Path) -> list[str]:
    """Writes `score` (a Score) as a UST, and says what a UST has no place for (also logged as a warning):
    expression other than :data:`CARRIED`, phonemes, curves, phrase seeds, values clipped to a field's range."""
    p = Path(path)
    tmap = score.tempo_map
    changes = {round(b * TICKS): bpm for b, bpm in tmap}
    blocks: list[list[str]] = []
    told: set[str] = set()
    pos, sang = 0.0, False
    was: int | None = None  # the pitch of the note before, where it touches this one
    for n in score:
        a, b = round(pos * TICKS), round((pos + n.beats) * TICKS)
        pos += n.beats
        if b <= a:
            if n.beats > 0:
                told.add("notes shorter than a tick")
            continue
        sung = n.midi is not None and n.lyric not in ("", "AP")
        cuts = sorted({a, b} | {t for t in changes if a < t < b})
        fields: list[list[str]] = [[] for _ in cuts[1:]]
        if sung:
            sang = True
            told |= set(n.expr) - set(CARRIED)
            told |= {k for k in ("phonemes", "ph_len") if getattr(n, k)}
            secs = [score.time_at(t / TICKS) - score.time_at(a / TICKS) for t in cuts]
            fields, more = _fields(n.expr, secs, 0.0 if was is None else 10.0 * (was - int(n.midi)))
            told |= more
        was = int(n.midi) if sung else 60 if n.lyric == "AP" else None  # as NoteNum says below
        first = _lyric(n, told) if sung else n.lyric
        for k, (x, y) in enumerate(zip(cuts, cuts[1:])):
            lyric = "R" if not sung and n.lyric != "AP" else "+" if k else first  # "+": a split note held
            block = [f"Length={y - x}", f"Lyric={lyric}", f"NoteNum={n.midi if sung else 60}", "PreUtterance="]
            if x in changes or not blocks:
                block.append(f"Tempo={_bpm(changes.get(x, tmap[0][1]))}")
            blocks.append(block + fields[k])
    if any(0 < round(pos * TICKS) <= t for t in changes):
        told.add("tempo changes at or after the score's end")
    if not sang:
        told.add("a score with no sung note (a UST reader finds no notes in it)")
    if score.curves:
        told.add("curves (" + ", ".join(sorted(score.curves)) + ")")
    if score.phrase_seeds:
        told.add("phrase seeds")
    head = ["[#VERSION]", "UST Version1.2"]
    rest = ["[#SETTING]", f"Tempo={_bpm(tmap[0][1])}", "Tracks=1", f"ProjectName={p.stem}", "Mode2=True"]
    for i, block in enumerate(blocks):
        rest += [f"[#{i:04d}]", *block]
    rest.append("[#TRACKEND]")
    try:
        data = "\r\n".join(head + rest + [""]).encode("cp932")
    except UnicodeEncodeError:  # a lyric cp932 has no spelling for: UTF-8, said in the file
        data = "\r\n".join(head + ["Charset=UTF-8"] + rest + [""]).encode("utf-8")
    p.write_bytes(data)
    said = sorted(told)
    if said:
        log.warning("%s: a UST has no place for %s (a .toki.yaml keeps everything)", p, "; ".join(said))
    return said
