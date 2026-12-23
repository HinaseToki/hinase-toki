"""Scores: notes with per-note expression, the score file format, and phrases."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import _rough
from ._audio import FT, midi_to_note, note_to_midi, true_peak
from .errors import ScoreError

EXPRESSION = (
    "vib",
    "cents",
    "scoop",
    "fall",
    "dyn",
    "br",
    "gen",
    "ten",
    "high",
    "center",
    "vs",
    "voi",
    "flat",
    # since 0.1: consonant speed, pitch expressiveness, vibrato shape, portamento
    "vel",
    "expr",
    "vib_rate",
    "vib_delay",
    "vib_in",
    "vib_out",
    "port",
    # since 17.0: a rough voice on the note's vowels (0..1) and its kind (hinase_toki._rough.TYPES, as a number)
    "rough",
    "rough_type",
    # pitch gestures (cents; hinase_toki._pitch.gesture_pitch): quick turns and how many, a break at the note's edge,
    # an overshoot after a leap, a fall at the note's end and its length (ms)
    "kobushi",
    "kobushi_n",
    "flip",
    "ovs",
    "drop",
    "drop_ms",
    # how long a scoop takes to come up (ms; hinase_toki._pitch.shape_pitch; 160 where it is left out)
    "scoop_ms",
    # the vibrato's shape: its depth and its rate at the note's end (x), where in the note it starts (0..1)
    "vib_grow",
    "vib_ramp",
    "vib_at",
    # the level's shape (hinase_toki._curves.level_shape): with the vibrato (dB), a soft onset (ms)
    "lvib",
    "on",
    # rough over the note's first seconds alone
    "rough_len",
    # since 17.0: made from the sung audio (hinase_toki._finish): the note's level brought to its phrase's (0..1),
    # its tone brighter or darker (dB), its first consonant articulated (0..1)
    "fit",
    "tilt",
    "art",
    # the tone of the sung audio (hinase_toki._tone): presence (dB) and where its bell peaks (Hz), a pressed or
    # slack voice (dB), the breath in the vowels (dB), the hiss of the sibilants (dB)
    "pres",
    "pres_hz",
    "press",
    "asp",
    "sib",
    # written by a style (hinase_toki.styles): how much of the loudness its tone changes stays (0..1), and the
    # engine's revision its note is finished in (2: tone, consonants, level against what was asked)
    "keep",
    "rev",
    # sung exactly (0..1): the pitch straight on the note and stepping to the next (hinase_toki._pitch.exact_notes),
    # held vowels level and r, n, m a light tap (hinase_toki._exact)
    "exact",
)
LISTS = ("ph", "ph_len")  # a note's own phonemes, and their lengths (s; empty: the model's)
WRITTEN = "written"  # in a file of a score sung in a style: `Note.written`, where the note is sung longer or shorter


def written_beats(value: object) -> float:
    """`WRITTEN` as a file has it: a length in beats."""
    beats = float(value)  # type: ignore[arg-type]
    if not 0 <= beats < float("inf"):
        raise ScoreError(f"{WRITTEN}: {value!r} (a length in beats)")
    return beats


@dataclass
class Note:
    lyric: str  # "" rest, "AP" breath
    midi: int | None
    beats: float
    expr: dict[str, float] = field(default_factory=dict)
    phonemes: list[str] | None = None  # sung instead of the lyric's reading
    ph_len: list[float | None] | None = None  # seconds per phoneme (None: as the model says)
    # the expression the engine wrote on it (the performance, a score rule), not a person: never warned of
    auto: frozenset[str] = field(default=frozenset(), compare=False, repr=False)
    # the beats the score gives the note, where a performance has moved its start (hinase_toki.perform's timing;
    # None: `beats`): what a gesture that depends on the note's length is decided by (_pitch.gesture_pitch)
    written: float | None = None

    def copy(self, **changes: object) -> Note:
        """A copy (its own expression and lists), with these fields changed."""
        n = replace(
            self,
            expr=dict(self.expr),
            phonemes=list(self.phonemes) if self.phonemes is not None else None,
            ph_len=list(self.ph_len) if self.ph_len is not None else None,
        )
        return replace(n, **changes) if changes else n  # type: ignore[arg-type]

    @property
    def sung(self) -> bool:
        """A note the voice sings: not a rest, not a breath."""
        return self.midi is not None and self.lyric not in ("", "AP")


# ---------------------------------------------------------------- score
def tempo_words(line: str) -> list[str] | None:
    """The words of a tempo line after its name (`tempo: 120`, `tempo: 140 at 32`; also `Tempo 120`, `tempo:120`),
    None for any other line. The one place that says what a tempo line is: what read_score skips, tempo_lines and
    score_tempo read."""
    head, colon, rest = line.partition(":")
    if colon and head.strip().lower() == "tempo":
        return rest.split()
    p = line.split()
    return p[1:] if p and p[0].lower() == "tempo" else None


def _words(line: str) -> list[str]:
    """A score line's words; a lyric with spaces in it is in double quotes (`"k a cl" A4 1`)."""
    text = line.strip()
    end = text.find('"', 1)
    if text.startswith('"') and end > 0:
        return [text[1:end], *text[end + 1 :].split()]
    return line.split()


def read_text(path: Path) -> str:
    """A text score's text: UTF-8, with or without the byte order mark Windows editors put first."""
    return Path(path).read_text(encoding="utf-8-sig")


def read_score(path: Path) -> list[Note]:
    out = []
    for i, line in enumerate(read_text(path).splitlines(), 1):
        p = _words(line)
        if not p or line.lstrip().startswith("#") or p[0].rstrip(":").lower() in ("mode", "signature"):
            continue
        if tempo_words(line) is not None:
            continue
        if len(p) < 3:
            raise ScoreError(f"line {i}: expected 'lyric NOTE beats', got {line!r}")
        expr: dict[str, float] = {}
        ph: list[str] | None = None
        ph_len: list[float | None] | None = None
        written: float | None = None
        for kv in p[3:]:
            k, _, v = kv.partition("=")
            if k == "ph":
                ph = [x for x in v.split(",") if x]
            elif k == "ph_len":
                ph_len = [float(x) if x else None for x in v.split(",")]
            elif k == WRITTEN:
                written = written_beats(v)
            elif k == "rough_type":  # written by name: rough_type=growl
                try:
                    expr[k] = _rough.code(float(v) if v.replace(".", "", 1).isdigit() else v)
                except ValueError as e:
                    raise ScoreError(f"line {i}: {e}") from None
            elif k in EXPRESSION:
                expr[k] = float(v)
            else:
                raise ScoreError(f"line {i}: unknown expression {k!r} (one of {', '.join(EXPRESSION + LISTS)})")
        rest = p[0] in ("-", "R")
        silent = rest or p[0] == "AP"  # a breath has no pitch either: `AP 0 0.5`
        note = Note("" if rest else p[0], None if silent else note_to_midi(p[1]), float(p[2]), expr, ph, ph_len)
        note.written = written
        out.append(note)
    return out


def write_score(path: Path, notes: list[Note], tempo: float | None = None) -> None:
    lines = [f"tempo: {tempo:g}"] if tempo else []
    styled = any(n.expr.get("rev", 1) >= 2 for n in notes)
    for n in notes:
        beats, long = f"{n.beats:.6g}", n.beats if n.written is None else n.written
        if styled and float(beats) != long:  # what the score rules go by in a style, with every digit
            beats += f" {WRITTEN}={long!r}"
        kv = "".join(f" {k}={_rough.name(v) if k == 'rough_type' else format(v, 'g')}" for k, v in n.expr.items())
        if n.phonemes:
            kv += " ph=" + ",".join(n.phonemes)
        if n.ph_len:
            kv += " ph_len=" + ",".join("" if x is None else f"{x:g}" for x in n.ph_len)
        if n.midi is None:
            lines.append(f"{'AP' if n.lyric == 'AP' else '-'} 0 {beats}")
            continue
        lyric = n.lyric
        if any(c.isspace() for c in lyric):  # phonemes as a .ustx carries them ("k a cl"): quoted, or read_score
            if '"' in lyric:  # would take its second word for the pitch
                raise ScoreError(f"note {lyric!r}: a .txt has no place for a lyric with both spaces and a quote")
            lyric = f'"{lyric}"'
        lines.append(f"{lyric} {midi_to_note(n.midi)} {beats}{kv}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def score_tempo(path: Path) -> float | None:
    for line in read_text(path).splitlines():
        words = tempo_words(line)
        if words:
            return float(words[0])
    return None


# where the voice breathes (Options.breaths): the shortest rest (s) the engine puts a breath in, None for none.
# auto: before every phrase and in rests inside one; few: only in rests of 0.6 s or more; none: nowhere (a breath
# the score writes is a rest); score: only where the score writes one ("AP"), as long as it is written (a breath
# is taken before a note: one with no note after it in its phrase, before a long rest or the end, is not sung)
BREATHS: dict[str, float | None] = {"auto": 0.25, "few": 0.6, "none": None, "score": None}


def breath_len(rest_s: float, least: float = 0.25) -> float:
    """Breath before a phrase: up to 0.35 s, never more than 60 % of the rest; none in rests under `least` s."""
    return min(0.35, 0.6 * rest_s) if rest_s >= least else 0.0


def _trim(notes: list[Note]) -> list[Note]:
    notes = [n for n in notes if n.beats > 1e-6]
    while notes and notes[-1].midi is None:
        notes.pop()
    return notes


CEILING = 0.98  # a render is turned down only above this peak: no per-file normalising,
# so a retake of a few phrases has their level in the whole song


def ceiling_gain(mix: np.ndarray, styled: bool) -> float:
    """What a render is turned down by (1: not at all) so that no sample passes `CEILING`. styled: a style of
    revision 2 wrote on its notes; then what lies between the samples is held under it too (a bright, pressed
    voice peaks up to 0.2 dB higher there)."""
    peak = float(np.abs(mix).max()) if len(mix) else 0.0
    if styled and peak > 0.5 * CEILING:
        peak = max(peak, true_peak(mix))
    return CEILING / peak if peak > CEILING else 1.0


CUT_PAUSE = 0.3  # a long phrase is cut where the voice pauses at least this long (s)


def _cut(start: float, notes: list[Note], beat: float, max_seconds: float) -> list[tuple[float, list[Note]]]:
    """A phrase longer than max_seconds in two at an inner rest, again if needed: the one nearest its middle
    among the pauses of CUT_PAUSE s or more (a rest and the breath after it), else the longest pause. A cut in a
    pause shorter than the phrase's release would sing the end of one part over the start of the next."""
    length = sum(n.beats for n in notes) * beat
    rests, t = [], 0.0
    for i, n in enumerate(notes):
        inner = 0 < i < len(notes) - 1 and any(m.midi is not None for m in notes[:i])
        if inner and n.midi is None and n.lyric == "":
            pause = (n.beats + (notes[i + 1].beats if notes[i + 1].lyric == "AP" else 0)) * beat
            rests.append((i, t, pause))
        elif (
            inner and n.midi is None and n.lyric == "AP" and not (notes[i - 1].midi is None and not notes[i - 1].lyric)
        ):
            rests.append((i, t, n.beats * beat))  # a breath the score writes with no rest before it: a pause too
        t += n.beats
    if length <= max_seconds or not rests:
        return [(start, _trim(notes))]
    long = [r for r in rests if r[2] >= CUT_PAUSE - 1e-9] or [max(rests, key=lambda r: r[2])]
    i, at, _ = min(long, key=lambda r: abs(r[1] * beat - length / 2))
    if notes[i].lyric == "AP":  # the breath is taken before the notes after it: it starts their part
        return _cut(start, notes[:i], beat, max_seconds) + _cut(start + at, notes[i:], beat, max_seconds)
    return _cut(start, notes[:i], beat, max_seconds) + _cut(
        start + at + notes[i].beats, notes[i + 1 :], beat, max_seconds
    )


def _silences(notes: list[Note], breaths: str) -> list[Note]:
    """The notes with every silence as one rest: rests side by side, and with them the breaths the score writes
    where they are rests (every policy but "score").  A pause is as long as it is however it is written: split
    in two rests, or as a rest and a bank's breath sample after it, it separates phrases and takes a breath as
    the same pause in one rest does."""
    out: list[Note] = []
    for n in notes:
        if n.midi is None and (n.lyric == "" or (n.lyric == "AP" and breaths != "score")):
            if out and out[-1].midi is None and out[-1].lyric == "":
                out[-1] = Note("", None, out[-1].beats + n.beats)
            else:
                out.append(Note("", None, n.beats))
        else:
            out.append(n)
    return out


def phrases(
    notes: list[Note], beat: float, split: float = 1.0, max_seconds: float = 12.0, breaths: str = "auto"
) -> tuple[list[tuple[float, list[Note]]], float]:
    """[(start in beats, notes)] and the score's length in beats. Rests of `split` beats or more separate
    phrases; breaths ("AP") are taken from the rests as `breaths` says (BREATHS)."""
    if breaths not in BREATHS:
        raise ScoreError(f"breaths: one of {', '.join(BREATHS)}, not {breaths!r}")
    least = BREATHS[breaths]
    out: list[tuple[float, list[Note]]] = []
    # before the first note: as if a long rest (the first phrase breathes in; in a file that starts on the first note
    # that breath falls before 0 and is cut, but the phrase is sung as it would be in the song)
    cur: list[Note] = []
    t, start, rest_before = 0.0, 0.0, 10.0
    for n in _silences(notes, breaths):
        if n.lyric == "AP" and n.midi is None and breaths == "score":  # the score's own breath, where it is written
            if cur and n.beats >= split:
                out.append((start, cur))
                cur = []
            if not cur:
                start = t
            cur.append(n.copy())
        elif n.midi is None:
            if n.beats >= split:
                if cur:
                    out.append((start, cur))
                cur, rest_before = [], n.beats * beat
            elif cur:
                cur.append(Note("", None, n.beats))
            else:  # a short rest before anything is sung
                rest_before += n.beats * beat
        else:
            if not cur:  # breathe in during the rest before
                ap = breath_len(rest_before, least) if least is not None else 0.0
                start = t - ap / beat
                if ap:
                    cur.append(Note("AP", None, ap / beat))
            elif cur[-1].midi is None and cur[-1].lyric == "" and least is not None:  # a short rest inside the phrase
                ap = breath_len(cur[-1].beats * beat, least)
                if ap:
                    cur[-1].beats -= ap / beat
                    cur.append(Note("AP", None, ap / beat))
            cur.append(n.copy())
        t += n.beats
    if cur:
        out.append((start, cur))
    cut = [p for s, ns in out for p in _cut(s, ns, beat, max_seconds)]
    return [(s, ns) for s, ns in cut if any(n.midi is not None for n in ns)], t


# ---------------------------------------------------------------- durations
def frame_counts(seconds: list[float]) -> list[int]:
    """Frames per note (cumulative rounding: no drift), at least one each."""
    edges = np.round(np.concatenate([[0], np.cumsum(seconds)]) / FT).astype(int)
    return [max(1, int(b - a)) for a, b in zip(edges, edges[1:])]
