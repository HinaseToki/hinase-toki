"""UTAU scores (.ust) as Toki scores, and Toki scores written as UTAU scores.

A UST is written for a voicebank, and what is in its lyric field is the bank's sample names, not words: VCV
aliases ("a か"), pitch suffixes ("か D4"), breath samples (息, br2), a lone consonant that only cuts the note
before it (t, k), a vowel's release ("a R").  Toki sings syllables, so each of those is read as what it means.

A note's expression and its UST fields (written by :func:`save`, read back by :func:`read`):

    Toki                      UST                 conversion
    dyn (dB)                  Intensity           100 x 10 ^ (dyn / 20), 0..200 (100: as sung)
    vel                       Velocity            100 + 100 x log2(vel), 0..200 (as OpenUtau's VELC)
    vib, vib_rate,            VBR                 length (% of the note from vib_delay on), cycle (1000 / vib_rate
      vib_delay, vib_in,                          ms), depth (vib x 100 cents), fade in and out (vib_in, vib_out,
      vib_out                                     % of the vibrato's length)
    scoop, fall, port         PBS, PBW, PBY       pitch points (Mode2): a scoop is the first point, -scoop x 10
                                                  (tenths of a semitone), back to the note over 160 ms; a fall
                                                  is the last point, over the note's last 200 ms; port is a first
                                                  point that starts on the note before (PBS with no y), reached
                                                  after port x 1000 ms
    gen                       Flags g             -gen x 100 x 5 / 12, -100..100 (as OpenUtau's GENC)
    br (dB)                   Flags B             50 + br / 0.24, 0..100 (50: as sung)

A breath is written as "AP", a rest as "R".  The file is cp932 (what UTAU reads), or UTF-8 with ``Charset=UTF-8``
when a lyric has no cp932 spelling (Korean).  Tempo changes go on the note where they happen; a note a tempo
change falls inside is split, its second piece "+" (held).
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
CARRIED = ("dyn", "vel", "gen", "br", "scoop", "fall", "port", *_VIBRATO)  # the expression a UST carries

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
    if widths and ys[len(widths) - 1]:
        out["fall"] = round(-ys[len(widths) - 1] / 10, 3)
    return out


def _expression(kv: dict[str, str], secs: float) -> dict[str, float]:
    """What a note's Intensity, Velocity, VBR, pitch points and g and B flags mean to Toki (secs: its length)."""
    out: dict[str, float] = {}
    try:
        level = _number(kv.get("Intensity", "100") or "100")
        if level != 100:
            out["dyn"] = round(20 * math.log10(max(level, 1.0) / 100), 1)
        speed = _number(kv.get("Velocity", "100") or "100")
        if speed != 100:
            out["vel"] = round(2 ** ((speed - 100) / 100), 3)
        for name, value in re.findall(r"([A-Za-z]+)(-?\d+)", kv.get("Flags", "")):
            if name == "g" and int(value):
                out["gen"] = round(-int(value) * 12 / 5 / 100, 3)
            elif name == "B" and int(value) != 50:
                out["br"] = round((int(value) - 50) * 0.24, 2)
        vbr = _numbers(kv.get("VBR", "")) + [0.0] * 5
        if vbr[0] > 0 and vbr[2] > 0 and secs > 0:
            span = secs * min(vbr[0], 100) / 100
            out.update(
                vib=round(vbr[2] / 100, 3),
                vib_rate=round(1000 / max(vbr[1], 1.0), 3),
                vib_delay=round(secs - span, 3),
                vib_in=round(max(span * vbr[3] / 100, 0.01), 3),
                vib_out=round(max(span * vbr[4] / 100, 0.01), 3),
            )
        out.update(_bend(kv))
    except ValueError:
        return out  # a field a tool wrote some other way: the note is sung without it
    return out


def read(path: str | Path) -> tuple[list[Row], list[tuple[float, float]]]:
    """A UST's sung notes [(start tick, ticks, pitch, syllable, expression)] and its tempo changes [(beat, bpm)].
    expression: what the note's own fields mean to Toki (the table in this module's doc)."""
    data = Path(path).read_bytes()
    text = None
    for enc in ("utf-8", "cp932", "cp949"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or "[#" not in text:
        raise ScoreError(f"{path}: not a UST")
    notes: list[Row] = []
    tempos: list[tuple[float, float]] = []
    now, bpm = 0, 120.0
    for tag, body in re.findall(r"\[#([^\]]+)\]([^\[]*)", text):
        kv = dict(line.split("=", 1) for line in body.splitlines() if "=" in line)
        if "Tempo" in kv and (tag == "SETTING" or tag.isdigit()):
            try:
                bpm = float(kv["Tempo"].replace(",", "."))
            except ValueError:
                raise ScoreError(f"{path}: bad tempo {kv['Tempo']!r}") from None
            tempos.append((now / TICKS, bpm))
        if not tag.isdigit():
            continue
        try:
            length, pitch = int(float(kv["Length"])), int(kv.get("NoteNum", 60))
        except (KeyError, ValueError):
            raise ScoreError(f"{path}: note #{tag} has no length or pitch") from None
        ly = syllable(kv.get("Lyric", ""))
        joined = bool(notes) and notes[-1][0] + notes[-1][1] == now and notes[-1][3] != "AP"
        if ly == HOLD:
            if joined:
                s0, n0, p0, l0, e0 = notes[-1]
                notes[-1] = (s0, n0 + length, p0, l0, e0)
            now += length
            continue
        if ly == "っ" and joined:
            s0, n0, p0, l0, e0 = notes[-1]  # the stop belongs to the syllable before it (あ + t -> あっ)
            notes[-1] = (s0, n0 + length, p0, l0 if l0.endswith("っ") else l0 + "っ", e0)
        elif ly and ly != "っ":
            expr = _expression(kv, length * 60 / TICKS / bpm) if ly != "AP" else {}
            notes.append((now, length, pitch, ly, expr))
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
    return f"{round(x, 1):g}"


def _points(e: Any, ms: float) -> list[str]:
    """PBS, PBW and PBY (Mode2 pitch points) for a note's scoop, fall and port; ms: the note's length."""
    scoop, fall, port = float(e.get("scoop", 0)), float(e.get("fall", 0)), float(e.get("port", 0))
    if not (scoop or fall or port):
        return []
    pts = [(0.0, -10 * scoop)]
    if scoop:
        pts.append((min(160.0, ms / 2), 0.0))  # as Toki scoops: back to the note over 0.16 s
    elif port:
        pts.append((min(1000 * port, ms), 0.0))
    if fall:
        if ms - min(200.0, ms / 2) > pts[-1][0]:
            pts.append((ms - min(200.0, ms / 2), 0.0))
        pts.append((ms, -10 * fall))
    first = _text(pts[0][0]) if port and not scoop else f"{_text(pts[0][0])};{_text(pts[0][1])}"
    widths = ",".join(_text(b[0] - a[0]) for a, b in zip(pts, pts[1:]))
    return [f"PBS={first}", f"PBW={widths}", f"PBY={','.join(_text(p[1]) for p in pts[1:])}"]


def _vibrato(e: Any, secs: float) -> list[str]:
    """VBR for a note's vibrato (Toki's defaults where the note leaves them: add_vibrato's); secs: its length."""
    if not e.get("vib") or secs <= 0:
        return []
    delay = e["vib_delay"] if "vib_delay" in e else min(0.28, secs * 0.3)
    span = secs - delay
    if span <= 0:
        return []
    length = min(max(round(100 * span / secs), 1), 100)
    cycle = min(max(round(1000 / e.get("vib_rate", 5.3)), 10), 512)
    depth = min(round(abs(e["vib"]) * 100), 200)
    fade = [min(round(100 * e.get(k, d) / span), 100) for k, d in (("vib_in", 0.35), ("vib_out", 0.12))]
    return [f"VBR={length},{cycle},{depth},{fade[0]},{fade[1]},0,0,0"]


def _fields(e: Any, secs: float) -> tuple[list[str], set[str]]:
    """A sung note's UST fields for its expression, and the keys that had to be clipped to the UST's range."""
    lines: list[str] = []
    clipped: set[str] = set()

    def bounded(key: str, value: float, low: int, high: int) -> int:
        if not low <= round(value) <= high:
            clipped.add(key)
        return int(min(max(round(value), low), high))

    if "dyn" in e and (level := bounded("dyn", 100 * 10 ** (e["dyn"] / 20), 0, 200)) != 100:
        lines.append(f"Intensity={level}")
    if "vel" in e and (speed := bounded("vel", 100 + 100 * math.log2(max(e["vel"], 1e-3)), 0, 200)) != 100:
        lines.append(f"Velocity={speed}")
    flags = ""
    if e.get("gen") and (g := bounded("gen", -e["gen"] * 100 * 5 / 12, -100, 100)):
        flags += f"g{g}"
    if e.get("br") and (b := bounded("br", 50 + e["br"] / 0.24, 0, 100)) != 50:
        flags += f"B{b}"
    if flags:
        lines.append(f"Flags={flags}")
    return lines + _points(e, secs * 1000) + _vibrato(e, secs), clipped


def save(score: Any, path: str | Path) -> list[str]:
    """Writes `score` (a Score) as a UST, and says what a UST has no place for (also logged as a warning):
    expression other than :data:`CARRIED`, phonemes, curves, phrase seeds, values clipped to a field's range."""
    p = Path(path)
    tmap = score.tempo_map
    changes = {round(b * TICKS): bpm for b, bpm in tmap}
    blocks: list[list[str]] = []
    dropped: set[str] = set()
    clipped: set[str] = set()
    pos = 0.0
    for n in score:
        a, b = round(pos * TICKS), round((pos + n.beats) * TICKS)
        pos += n.beats
        if b <= a:
            if n.beats > 0:
                dropped.add("notes shorter than a tick")
            continue
        sung = n.midi is not None and n.lyric not in ("", "AP")
        if sung:
            dropped |= set(n.expr) - set(CARRIED)
            dropped |= {k for k in ("phonemes", "ph_len") if getattr(n, k)}
        cuts = sorted({a, b} | {t for t in changes if a < t < b})
        for k, (x, y) in enumerate(zip(cuts, cuts[1:])):
            lyric = ("+" if k else n.lyric) if sung else "AP" if n.lyric == "AP" else "R"
            block = [f"Length={y - x}", f"Lyric={lyric}", f"NoteNum={n.midi if sung else 60}", "PreUtterance="]
            if x in changes or not blocks:
                block.append(f"Tempo={changes.get(x, tmap[0][1]):.2f}")
            if sung and not k:
                lines, over = _fields(n.expr, score.time_at(y / TICKS) - score.time_at(x / TICKS))
                block += lines
                clipped |= over
            blocks.append(block)
    if score.curves:
        dropped.add("curves (" + ", ".join(sorted(score.curves)) + ")")
    if score.phrase_seeds:
        dropped.add("phrase seeds")
    head = ["[#VERSION]", "UST Version1.2"]
    rest = ["[#SETTING]", f"Tempo={tmap[0][1]:.2f}", "Tracks=1", f"ProjectName={p.stem}", "Mode2=True"]
    for i, block in enumerate(blocks):
        rest += [f"[#{i:04d}]", *block]
    rest.append("[#TRACKEND]")
    try:
        data = "\r\n".join(head + rest + [""]).encode("cp932")
    except UnicodeEncodeError:  # a lyric cp932 has no spelling for: UTF-8, said in the file
        data = "\r\n".join(head + ["Charset=UTF-8"] + rest + [""]).encode("utf-8")
    p.write_bytes(data)
    told = sorted(dropped) + [f"{k} beyond the field's range (clipped)" for k in sorted(clipped)]
    if told:
        log.warning("%s: a UST has no place for %s (a .toki.yaml keeps everything)", p, "; ".join(told))
    return told
