"""The performance: how a score is sung by a person, decided from the score and written into it before a note is
sung. Nothing is trained; the voice is the same, it is told more.

    from hinase_toki import perform
    done = perform.perform(score)                      # the manner chosen from the song
    done = perform.perform(score, "husky:0.6")         # a manner by name, at a strength
    done = perform.perform(score, perform.Feel("lead", elements={"vibrato": 0.3, "rough": 0}))
    done.score                                         # the score as it will be sung
    done.line                                          # one line: what was chosen
    done.save("vocal.feel.yaml")                       # every choice, to edit and give back:
    done = perform.perform(score, "vocal.feel.yaml")

`Voice.sing`, `toki sing` and `toki cover` do this by themselves (`feel="plain"` / `--feel plain`: the voice alone,
as before 17.0).  docs/performance.md is the manual.

Three levels, each over the one under it, none needed:
  0  nothing given: `choose` reads the song (tempo, how long its notes are) and takes a manner at `AUTO_STRENGTH`;
     a score that carries its own expression is sung as written (plain).
  1  a manner (`MANNERS`) and a strength 0..1: "lead", "husky:0.5".
  2  the elements (`ELEMENTS`, each 0..1), the song's sections, single notes: a `Feel`, or the file `save` writes.

The elements:
  timing    notes that follow a note start a little off the grid: strong beats late, a line's last note early,
            every note by its own few ms (never more than 35 ms, nor than an eighth of the shorter note)
  entry     scoops from below into a line's first note and after a leap up; a small overshoot after a leap down
  release   a line's last note lets go: a small fall and a fade
  vibrato   on held notes: late, growing, each note's depth and rate its own
  dynamics  the song's plan (the sung-out parts where the voice is, the last one most, the soft parts well under
            them, each part growing), each line toward its top and over its middle, its end falling away, the
            beat stressed, a held note swelling and decaying; a louder note is also brighter, less breathy and
            more voiced, and each note's level is brought to what was decided (hinase_toki._finish: the voice's
            own level wanders more than a small dynamic is wide)
  breath    how much of the breath before a line is heard: 0 none, 0.5 as the voice breathes by itself, 1 more;
            longer before a long line.  The one element the strength does not scale.
  rough     a rough voice (hinase_toki._rough) on a line's top notes and on high notes reached by a leap; in the
            manners husky and shout on every note
  diction   the words: a nasal, a flap, a voiced stop and a vowel sung again on the next note get the dip in
            level they have when spoken clearly (hinase_toki._finish), short notes most; on notes of a quarter
            second or less the vowel keeps more of the note against a long consonant after it

What a person wrote always stays: a note's own expression in the score is never replaced, and a value in a feel
file is used as written.  Everything drawn at random is drawn from (seed, the note's place), so the same score
and seed give the same performance, and a change in one place leaves the others as they were.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import _rough
from .errors import ScoreError
from .score import Curve, Note, Score

__all__ = [
    "AUTO_STRENGTH",
    "ELEMENTS",
    "MANNERS",
    "Feel",
    "Performance",
    "choose",
    "manners",
    "perform",
    "sections",
]

ELEMENTS = ("timing", "entry", "release", "vibrato", "dynamics", "breath", "rough", "diction")
AUTO_STRENGTH = 0.7  # how strongly a manner the engine chose by itself is sung
SCALED = ("entry", "vibrato", "dynamics", "rough")  # what a section's `scale` holds back or lets out
NOTE_KEYS = ("late", "scoop", "fall", "fade", "vib", "dyn", "rough", "rough_type")  # a note's line in a feel file
# a section's share of the manner: verses held back, choruses sung out, the last one most
SCALE = {"soft": 0.75, "mid": 0.9, "out": 1.0, "last": 1.15}
# dB at dynamics 1, under the manner's own level: the song's loudest part is where the voice is, the rest under it
# (the voice's own peaks lie 2 dB under full scale: there is no room over it, see `Voice.render`'s ceiling)
LEVEL = {"soft": -16.0, "mid": -9.0, "out": -2.0, "last": 0.0}
PLAN_MOST = 0.7  # the song's plan grows with dynamics up to here: past it only the lines' own shapes grow
RISE = 2.0  # dB a part of the song grows by from its start to its end, at dynamics 1
ARC_MOST = 6.0  # dB a note is asked over or under its line at most (eased toward it, not cut)
RUN, RUN_MOST = 0.25, 3.0  # notes this short (s) repeating one pitch stay within this many dB of each other
TILT = 0.35  # dB brighter (darker) per dB a note is over (under) the song's middle level
# a voice that takes tension (logit): this much per dB a note is over (under) the song's middle level, at dynamics
# 1, at most TENSION_MOST over and TENSION_UNDER under. Chosen on Toki 1.6 (docs/performance.md): the tone moves
# most on the soft side, which reaches the low end of the tension the voice was trained on. Nothing over: the
# voice's own tension already sits near the top of what it learned, and lifting it on the louder notes cost words
# (heard by a recogniser) where lowering it on the softer ones did not. A voice's toki.json may set its own:
# "tension": {"per_db": ..., "over": ..., "under": ..., "slew": ...}
TENSION, TENSION_MOST, TENSION_UNDER = 4.0, 0.0, 6.0
# logit per second the ten of two neighbouring sung notes may differ by (from one note's start to the next one's,
# rests between them counted): on fast lines the levels of neighbouring notes swing, and the tone must not swing
# with them at every note. None or 0: no limit (each note's own value, as before).
TENSION_SLEW: float | None = 8.0
TENSION_KEYS = ("per_db", "over", "under", "slew")  # what `perform(tension=)` and a voice's toki.json may set
TENSION_LINES = True  # with a limit: every note of a line first gets the line's mean ten (a line's tone, not a note's)
FIT = 1.5  # a note's fit (how far its level is brought to what dyn says) per unit of dynamics, up to FIT_MOST
FIT_MOST = 0.7
SWELL_FROM = 0.45  # a note this long (s) swells and decays inside itself
FAST, SLOW = 0.2, 0.5  # a note this short (s) is articulated in full, one this long 0.6 of it

# each element at strength 1 (breath is not scaled), the kind of rough voice, how much of `rough` every note gets
# (the rest goes to the placed notes only), the manner's level and air (dB), its vibrato rate (Hz) and the length a
# note is held from (s).
# The numbers are first guesses set against measures (hinase_toki.song.human), not chosen by ear.
MANNERS: dict[str, dict[str, Any]] = {
    "plain": dict(
        timing=0, entry=0, release=0, vibrato=0, dynamics=0, breath=0.5, rough=0, rough_type="hoarse", diction=0,
    ),
    "close": dict(
        timing=0.3, entry=0.3, release=0.5, vibrato=0.1, dynamics=0.45, breath=0.3, rough=0, rough_type="breathy",
        diction=0.5, level=-1.0, air=0.5, rate=5.0, held=0.6,
    ),
    "lead": dict(
        timing=0.4, entry=0.4, release=0.4, vibrato=0.45, dynamics=0.8, breath=0.15, rough=0.06, rough_type="hoarse",
        diction=0.7, level=0.0, air=0.0, rate=5.0, held=0.55,
    ),
    "rock": dict(
        timing=0.5, entry=0.6, release=0.5, vibrato=0.6, dynamics=1, breath=0.2, rough=0.3, rough_type="growl",
        diction=0.7, spread=0.15, level=0.6, air=-0.2, rate=5.3, held=0.55,
    ),
    "bright": dict(
        timing=0.4, entry=0.4, release=0.3, vibrato=0.4, dynamics=0.9, breath=0.15, rough=0.05, rough_type="hoarse",
        diction=0.8, level=0.3, air=-0.5, rate=5.6, held=0.55,
    ),
    "sweet": dict(
        timing=0.4, entry=0.5, release=0.6, vibrato=0.35, dynamics=0.7, breath=0.25, rough=0, rough_type="breathy",
        diction=0.6, level=-0.5, air=0.3, rate=4.8, held=0.6,
    ),
    "clear": dict(
        timing=0.15, entry=0.1, release=0.2, vibrato=0, dynamics=0.4, breath=0, rough=0, rough_type="hoarse",
        diction=1, level=0.0, air=-0.8, rate=5.0, held=0.55,
    ),
    "husky": dict(
        timing=0.4, entry=0.5, release=0.6, vibrato=0.35, dynamics=0.6, breath=0.3, rough=0.8, rough_type="breathy",
        diction=0.5, spread=0.8, level=-0.3, air=0.6, rate=5.0, held=0.55,
    ),
    "shout": dict(
        timing=0.5, entry=0.6, release=0.4, vibrato=0.45, dynamics=1, breath=0.2, rough=0.8, rough_type="shout",
        diction=0.6, spread=0.6, level=1.0, air=-0.6, rate=5.4, held=0.55,
    ),
}  # fmt: skip


def manners() -> dict[str, str]:
    """The manners by name, each in a few words."""
    return {
        "plain": "the voice alone: nothing added (the sound before 17.0)",
        "close": "at the ear: soft, a little air, straight notes",
        "lead": "carrying the song: moderate in everything (what the engine sings when unsure)",
        "rock": "over a loud band: full, the beat stressed, a growl on the top notes",
        "bright": "open and forward: less air, a quick shallow vibrato",
        "sweet": "soft-edged: a little under, a little air, a slow gentle vibrato",
        "clear": "every word plain: hardly any air, straight notes, almost on the grid",
        "husky": "a breathy, hoarse voice on every note",
        "shout": "sung out hard: the voice driven, bright, the top notes most",
    }


@dataclass
class Feel:
    """How to sing, as far as a person decided it; whatever is None or left out the engine decides.

    manner: a name in `MANNERS` (None: chosen from the song). strength: 0..1 over the manner's elements (None: 1
    for a named manner, `AUTO_STRENGTH` for a chosen one). elements: single elements set, 0..1 (`{"vibrato":
    0.3}`). rough_type: the kind of rough voice (`hinase_toki._rough.TYPES`). sections: the song's parts,
    `[{"from": beat, "to": beat, "kind": "soft" | "mid" | "out"}, ...]`, each with any element, `level` (dB),
    `scale` or `rough_type` of its own (None: found from the score). notes: single notes by the beat they start
    on in the score, `[{"beat": 12, "scoop": 0.4, "rough": 0.5, "rough_type": "growl"}, ...]` (late ms, scoop,
    fall, fade dB, vib, dyn dB, rough, or any note expression). seed: what the performance's small differences
    are drawn from (None: the song's). follow: a recording of the song sung by a person, whose scoops and levels
    are copied ([song] extra)."""

    manner: str | None = None
    strength: float | None = None
    elements: dict[str, float] = field(default_factory=dict)
    rough_type: str | None = None
    sections: list[dict[str, Any]] | None = None
    notes: list[dict[str, Any]] = field(default_factory=list)
    seed: int | None = None
    follow: str | None = None
    base: dict[str, Any] | None = None  # a file's `engine:` line: what its lines were made from (see `load`)

    def __post_init__(self) -> None:
        if self.manner == "auto":
            self.manner = None
        if self.manner is not None and self.manner not in MANNERS:
            raise ScoreError(f"feel: one of {', '.join(MANNERS)} (or a .feel.yaml file), not {self.manner!r}")
        if self.strength is not None and not 0 <= float(self.strength) <= 1:
            raise ScoreError(f"feel: a strength is 0..1, not {self.strength!r}")
        for name, value in self.elements.items():
            _element(name, value)
        if self.rough_type is not None:
            _kind(self.rough_type)

    @classmethod
    def parse(cls, text: str | Feel | Mapping[str, Any] | Path | None) -> Feel:
        """A feel from what a person gives: None or "auto", a name ("lead"), a name and a strength ("lead:0.5"), a
        .feel.yaml file, a mapping with a feel file's keys, or a Feel."""
        if text is None:
            return cls()
        if isinstance(text, Feel):
            return text
        if isinstance(text, Mapping):
            return cls.from_mapping(text)
        raw = str(text)
        if isinstance(text, Path) or raw.lower().endswith((".yaml", ".yml")):
            return cls.load(raw)
        name, _, amount = raw.partition(":")
        try:
            strength = float(amount) if amount else None
        except ValueError:
            raise ScoreError(f"feel: NAME or NAME:STRENGTH (lead:0.5), not {raw!r}") from None
        return cls(name.strip() or None, strength)

    @classmethod
    def load(cls, path: str | Path) -> Feel:
        """A feel file (what `Performance.save` and `toki sing --explain` write), with a person's changes.

        A line that still says what the engine chose stays the engine's choice: it follows the manner and the
        strength at the top of the file when those change.  A line a person changed, or added, is used as written.
        A line taken out is decided by the engine again.  (The file's `engine:` line says what its lines were made
        from; without it every line is taken as written.)"""
        import yaml

        from . import _yaml

        try:  # a note line's `on: 40` is the soft onset, not YAML's true
            raw = _yaml.load(Path(path).read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as e:
            raise ScoreError(f"{path}: {e}") from None
        if not isinstance(raw, dict):
            raise ScoreError(f"{path}: a feel file is a mapping (feel:, strength:, elements:, sections:, notes:)")
        try:
            return cls.from_mapping(raw)
        except ScoreError as e:
            raise ScoreError(f"{path}: {e}") from None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> Feel:
        unknown = set(raw) - {
            "feel",
            "strength",
            "elements",
            "rough_type",
            "sections",
            "notes",
            "seed",
            "follow",
            "engine",
        }
        if unknown:
            raise ScoreError(
                f"unknown feel settings {sorted(unknown)} (feel, strength, elements, rough_type, sections, notes, "
                "seed, follow)"
            )
        feel = raw.get("feel")
        if isinstance(feel, str) and ":" in feel:
            name, _, amount = feel.partition(":")
            feel, raw = name, {"strength": float(amount), **raw}
        rows = raw.get("sections")
        for s in rows or []:
            if not isinstance(s, Mapping) or "from" not in s or "to" not in s:
                raise ScoreError(f"sections: each is {{from: beat, to: beat, kind: soft | mid | out}}, not {s!r}")
            if s.get("kind", "mid") not in ("soft", "mid", "out"):
                raise ScoreError(f"sections: kind is soft, mid or out, not {s.get('kind')!r}")
            for k, v in s.items():
                if k in ELEMENTS:
                    _element(k, v)
                elif k == "rough_type":
                    _kind(v)
                elif k not in ("from", "to", "kind", "level", "scale"):
                    raise ScoreError(f"sections: unknown setting {k!r} (from, to, kind, level, scale, an element)")
        for n in raw.get("notes") or []:
            if not isinstance(n, Mapping) or "beat" not in n:
                raise ScoreError(f"notes: each is {{beat: where it starts, ...}}, not {n!r}")
        return cls(
            manner=feel,
            strength=raw.get("strength"),
            elements={str(k): float(v) for k, v in (raw.get("elements") or {}).items()},
            rough_type=raw.get("rough_type"),
            sections=[dict(s) for s in rows] if rows is not None else None,
            notes=[dict(n) for n in raw.get("notes") or []],
            seed=raw.get("seed"),
            follow=raw.get("follow"),
            base=dict(raw["engine"]) if isinstance(raw.get("engine"), Mapping) else None,
        )

    def with_set(self, items: Iterable[str]) -> Feel:
        """This feel with elements set from `name=value` texts (`toki sing --set vibrato=0.3 --set
        rough_type=growl`)."""
        elements, kind = dict(self.elements), self.rough_type
        for item in items:
            name, sep, value = str(item).partition("=")
            name = name.strip()
            if not sep:
                raise ScoreError(f"--set: ELEMENT=VALUE (vibrato=0.3), not {item!r}")
            if name == "rough_type":
                kind = _kind(value.strip())
                continue
            try:
                number = float(value)
            except ValueError:
                raise ScoreError(f"--set {name}: a number 0..1, not {value!r}") from None
            elements[name] = _element(name, number)
        return Feel(
            self.manner, self.strength, elements, kind, self.sections, self.notes, self.seed, self.follow, self.base
        )


def _element(name: str, value: Any) -> float:
    if name not in ELEMENTS:
        raise ScoreError(f"unknown element {name!r} (one of {', '.join(ELEMENTS)})")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
        raise ScoreError(f"{name}: 0..1, not {value!r}")
    return float(value)


def _kind(value: Any) -> str:
    try:
        return _rough.name(_rough.code(value))
    except (ValueError, TypeError) as e:
        raise ScoreError(str(e)) from None


@dataclass
class Performance:
    """A score performed: `score` is what is sung; the rest says what was decided (and `save` writes it)."""

    score: Score
    manner: str
    strength: float
    chosen: str  # why the manner was chosen from the song ("" when a person named it)
    elements: dict[str, float]
    rough_type: str
    sections: list[dict[str, Any]]
    notes: list[dict[str, Any]]  # the notes the performance touched, as a feel file lists them
    seed: int
    pinned: dict[int, set[str]] = field(default_factory=dict)  # score row -> the expression a person decided
    touched: dict[int, dict[str, float]] = field(default_factory=dict)  # score row -> what was written on it
    plain: bool = True  # nothing was added: the score is sung as it came
    feel: Feel | None = None  # the manner and strength it was sung in, with only what a person decided
    followed: str = ""  # the recording that was followed, and how well it lined up

    @property
    def line(self) -> str:
        """One line for the person singing: what was chosen and how to change it."""
        if self.chosen and self.manner == "plain":
            return f"feel: plain ({self.chosen}); --feel NAME sings it in a manner"
        said = f"{self.manner} at {self.strength:g}"
        parts = len(self.sections)
        out = sum(s["kind"] == "out" for s in self.sections)
        shape = f"{parts} sections, {out} sung out" if parts > 1 else "one section"
        why = f"chosen from the song: {self.chosen}; " if self.chosen else ""
        why += f"following {self.followed}; " if self.followed else ""
        return (
            f"feel: {said} ({why}{shape}, {len(self.notes)} notes shaped); --feel plain sings the voice alone, "
            "--explain writes every choice to edit"
        )

    def as_mapping(self) -> dict[str, Any]:
        """What a feel file holds."""
        return {
            "feel": self.manner,
            "strength": self.strength,
            "seed": self.seed,
            "elements": dict(self.elements),
            "rough_type": self.rough_type,
            "sections": [dict(s) for s in self.sections],
            "notes": [dict(n) for n in self.notes],
            "engine": {"feel": self.manner, "strength": self.strength, "seed": self.seed},
        }

    def explain(self) -> str:
        """The feel file's text: the manner and the elements, the sections, the notes that were touched."""
        m = self.as_mapping()

        def flow(d: Mapping[str, Any]) -> str:
            return "{" + ", ".join(f"{k}: {_text(v)}" for k, v in d.items()) + "}"

        why = f"   # chosen from the song: {self.chosen}" if self.chosen else ""
        lines = [
            "# How this song was sung (hinase_toki.perform). Change what you care about and sing it again with",
            "#   toki sing SCORE -o OUT.wav --feel THIS_FILE",
            "# (docs/performance.md says what every line means.)",
            "# A line you change is used as you wrote it. A line you leave follows the manner and the strength at",
            "# the top. A line you take out is decided by the engine again. Manners: " + ", ".join(MANNERS) + ".",
            f"feel: {self.manner}{why}",
            f"strength: {self.strength:g}   # 0..1 over every element",
            f"seed: {self.seed}",
            "elements:   # each 0..1 (breath: 0 none, 0.5 as the voice breathes by itself)",
            *(f"  {k}: {self.elements[k]:g}" for k in ELEMENTS),
            f"rough_type: {self.rough_type}   # {', '.join(_rough.TYPES)}",
            "sections:   # the song's parts, in beats; level in dB; scale: how much of the manner the part gets;",
            "            # a part may set any element or rough_type of its own",
            *(f"  - {flow(s)}" for s in m["sections"]),
            "notes:   # the notes that were shaped (beat: where the note starts in the score): late ms, scoop and",
            "         # fall in semitones, fade and dyn in dB, vib depth in semitones, rough 0..1",
            *(f"  - {flow(n)}" for n in m["notes"]),
            f"engine: {flow(m['engine'])}   # what the lines above were made from: leave it",
        ]
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> Path:
        """Writes the feel file (`toki sing --explain` writes it next to the song)."""
        p = Path(path)
        p.write_text(self.explain(), encoding="utf-8")
        return p


def _text(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, str) and (not v or v[0] in "-?:,[]{}#&*!|>'\"%@`" or ": " in v or v.strip() != v):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return str(v)


def _draw(seed: int, place: int, tag: str) -> float:
    """-1..1, the same for the same (seed, place, tag) whatever was drawn before."""
    h = hashlib.blake2b(f"{seed}:{place}:{tag}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**63 - 1.0


def _sung(n: Note) -> bool:
    return n.midi is not None and n.lyric not in ("", "AP")


def sections(score: Score, *, gap: float = 0.25, least: float = 8.0) -> list[tuple[float, float, str]]:
    """The song's parts as (from beat, to beat, "soft" | "mid" | "out"), found from the score alone.

    Lines are the sung notes between rests (or breaths) of `gap` s or more.  Each line is marked by how high it
    lies and how dense it is (notes a second) against the song's median line; the mark is averaged with the lines
    around it (6 s each way), and a stretch well over is sung out (a chorus: high and dense), well under is soft.
    A stretch shorter than `least` s (or a fifth of the song, if that is less) joins its neighbours.  The parts
    cover the score from beat 0 to its end; a song whose lines are all alike is one "mid" part."""
    lines: list[dict[str, float]] = []
    beat, rest = 0.0, 1e9
    cur: dict[str, float] | None = None
    for n in score:
        a, e = score.time_at(beat), score.time_at(beat + n.beats)
        if _sung(n):
            if cur is None or rest >= gap:
                cur = {"beat": beat, "a": a, "e": e, "n": 0.0, "sung": 0.0, "high": 0.0}
                lines.append(cur)
            cur["e"], cur["n"], cur["sung"] = e, cur["n"] + 1, cur["sung"] + (e - a)
            cur["high"] += (e - a) * float(n.midi)  # type: ignore[arg-type]
            rest = 0.0
        else:
            rest += e - a
        beat += n.beats
    total = beat
    if not lines:
        return [(0.0, total, "mid")] if total else []
    high = np.array([ln["high"] / max(ln["sung"], 1e-9) for ln in lines])
    dense = np.array([ln["n"] / max(ln["e"] - ln["a"], 0.25) for ln in lines])
    mark = (high - np.median(high)) / max(2.0, float(high.std())) + 0.5 * (dense - np.median(dense)) / max(
        0.5, float(dense.std())
    )
    mid = np.array([(ln["a"] + ln["e"]) / 2 for ln in lines])
    span = np.array([ln["e"] - ln["a"] for ln in lines])
    near = np.abs(mid[:, None] - mid[None, :]) <= 6.0
    weight = (near * span[None, :]).sum(1)  # 0 where every line near has no length (notes of 0 beats): its own mark
    smooth = np.where(weight > 0, (near * span[None, :] * mark[None, :]).sum(1) / np.where(weight > 0, weight, 1), mark)
    kinds = ["out" if v >= 0.4 else "soft" if v <= -0.4 else "mid" for v in smooth]
    runs: list[list[Any]] = []  # [kind, first line, last line]
    for i, k in enumerate(kinds):
        if runs and runs[-1][0] == k:
            runs[-1][2] = i
        else:
            runs.append([k, i, i])
    least = min(least, 0.2 * (lines[-1]["e"] - lines[0]["a"]))  # a short score has short parts
    while len(runs) > 1:  # a stretch too short to be a part of the song joins what is around it
        seconds = [lines[r[2]]["e"] - lines[r[1]]["a"] for r in runs]
        j = int(np.argmin(seconds))
        if seconds[j] >= least:
            break
        before, after = (runs[j - 1] if j else None), (runs[j + 1] if j + 1 < len(runs) else None)
        if before is not None and after is not None and before[0] == after[0]:
            before[2] = after[2]
            del runs[j : j + 2]
        elif before is not None and (after is None or runs[j][0] != "mid" or before[0] == "mid"):
            before[2] = runs[j][2]
            del runs[j]
        else:
            assert after is not None
            after[1] = runs[j][1]
            del runs[j]
        merged: list[list[Any]] = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][2] = r[2]
            else:
                merged.append(r)
        runs = merged
    if len(runs) == 1:  # nothing stands out against anything: one part, sung as the manner says
        runs[0][0] = "mid"
    starts = [0.0] + [lines[r[1]]["beat"] for r in runs[1:]] + [total]
    return [(float(a), float(e), str(r[0])) for r, a, e in zip(runs, starts, starts[1:])]


def choose(score: Score) -> tuple[str, str]:
    """(manner, why) for a score nobody gave a manner: conservative.  A score that carries its own expression
    (curves, or expression on a fifth of its notes) is sung as written; a slow song sweet, a fast dense one
    bright; anything else, and whenever unsure, lead."""
    sung = [n for n in score if _sung(n)]
    if not sung:
        return "plain", "nothing to sing"
    marked = sum(bool(n.expr) for n in sung)
    if score.curves or marked >= max(1.0, 0.2 * len(sung)):
        return "plain", "the score carries its own expression"
    bpm = score.tempo_map[0][1]
    beat, seconds = 0.0, []
    for n in score:
        if _sung(n):
            seconds.append(score.time_at(beat + n.beats) - score.time_at(beat))
        beat += n.beats
    length = float(np.median(seconds))
    lo, hi = min(int(n.midi) for n in sung), max(int(n.midi) for n in sung)  # type: ignore[arg-type]
    facts = f"{bpm:g} bpm, notes of {length:.2f} s, {_name(lo)}-{_name(hi)}"
    if len(sung) >= 8 and length >= 0.55:
        return "sweet", facts
    if len(sung) >= 8 and bpm >= 150 and length <= 0.22:
        return "bright", facts
    return "lead", facts


def _name(midi: int) -> str:
    from ._audio import midi_to_note

    return midi_to_note(midi)


def _add(score: Score, lane: str, points: list[tuple[float, float]]) -> None:
    """Points (seconds, dB) added to a lane of the score (on top of what it holds)."""
    if not points:
        return
    old = score.curves.get(lane)
    if old is None:
        score.curves[lane] = Curve(points, unit="dB")
        return
    times = sorted({t for t, _ in old.points} | {t for t, _ in points})

    def at(pts: Sequence[tuple[float, float]], t: float) -> float:
        if t < pts[0][0]:
            return 0.0
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t0 <= t <= t1:
                return v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v1
        return pts[-1][1]

    new = sorted(points)
    score.curves[lane] = Curve(
        [(t, at(old.points, t) + at(new, t)) for t in times], unit=old.unit, mode=old.mode, interp=old.interp
    )


def _sum(shapes: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Shapes (each its own points, 0 outside them) added up into one list of points."""
    if not shapes:
        return []
    times = np.array(sorted({round(t, 4) for sh in shapes for t, _ in sh}))
    total = np.zeros(len(times))
    for sh in shapes:
        total += np.interp(times, [t for t, _ in sh], [v for _, v in sh], left=0.0, right=0.0)
    return [(float(t), round(float(v), 2)) for t, v in zip(times, total)]


def perform(
    score: Score,
    feel: str | Feel | Mapping[str, Any] | Path | None = None,
    *,
    seed: int | None = None,
    controls: Collection[str] | None = None,
    tension: Mapping[str, float] | None = None,
    breaths: str = "auto",
) -> Performance:
    """The score performed (a new Score; the one given is not changed) and what was decided.

    feel: None (the manner chosen from the song), a name, "name:strength", a .feel.yaml file, a mapping or a
    `Feel`. seed: what the small differences are drawn from when the feel names none (default 1). controls: what
    the voice takes (`voice.info.controls`); without it only what every voice takes is written. tension: the voice's
    own `per_db`, `over`, `under` and `slew` (toki.json; see `TENSION`, `TENSION_SLEW`), each in place of the
    engine's. breaths: where the voice will breathe (`SingOptions.breaths`): with "score" the breath element shapes
    the breaths the score writes, over their whole length, not the engine's own."""
    want = Feel.parse(feel)
    use = want.seed if want.seed is not None else seed if seed is not None else 1
    if want.base is not None:  # a file: the lines that still say what the engine chose are the engine's
        base = _run(
            score,
            Feel(want.base.get("feel"), want.base.get("strength"), seed=want.base.get("seed", use)),
            int(want.base.get("seed", use)),
            controls,
            tension,
            breaths,
        )
        want = _pins(want, base)
    done = _run(score, want, int(use), controls, tension, breaths)
    if want.follow:
        done = _follow(done, want.follow)
    return done


def _pins(want: Feel, base: Performance) -> Feel:
    """The feel with only what differs from the engine's own choices (base) left in it."""
    elements = {k: v for k, v in want.elements.items() if abs(v - base.elements.get(k, -1.0)) > 1e-9}
    kind = want.rough_type if want.rough_type != base.rough_type else None
    rows: list[dict[str, Any]] | None = None
    if want.sections is not None:
        same = [(s["from"], s["to"], s.get("kind", "mid")) for s in want.sections] == [
            (s["from"], s["to"], s["kind"]) for s in base.sections
        ]
        by_start = {round(float(s["from"]), 4): s for s in base.sections}
        rows = []
        for s in want.sections:
            was = by_start.get(round(float(s["from"]), 4), {})
            kept = {k: v for k, v in s.items() if k in ("from", "to", "kind") or was.get(k) != v}
            rows.append(kept)
        if same and all(set(r) <= {"from", "to", "kind"} for r in rows):
            rows = None
    by_beat = {round(float(n["beat"]), 4): n for n in base.notes}
    notes = []
    for n in want.notes:
        was = by_beat.get(round(float(n["beat"]), 4), {})
        kept = {k: v for k, v in n.items() if k not in ("beat", "lyric") and was.get(k) != v}
        if kept:
            notes.append({"beat": n["beat"], **kept})
    return Feel(want.manner, want.strength, elements, kind, rows, notes, want.seed, want.follow)


def _run(
    score: Score,
    want: Feel,
    seed: int,
    controls: Collection[str] | None,
    tension: Mapping[str, float] | None = None,
    breaths: str = "auto",
) -> Performance:
    if score.tempo is None:  # nothing can be timed: left as it came (singing it says that it has no tempo)
        return Performance(score._with(list(score)), "plain", 0.0, "the score has no tempo", {}, "hoarse", [], [], seed)
    return _Engine(score, want, seed, controls, tension, breaths).run()


class _Engine:
    """One performance being decided: the score's rows and their times, the manner, the parts, the lines."""

    def __init__(
        self,
        score: Score,
        want: Feel,
        seed: int,
        controls: Collection[str] | None,
        tension: Mapping[str, float] | None = None,
        breaths: str = "auto",
    ) -> None:
        self.score, self.want, self.seed, self.controls, self.breaths = score, want, seed, controls, breaths
        own = dict(tension or {})
        for k, v in own.items():  # a voice's mapping: numbers, 0 or more (slew: also None, no limit)
            if k not in TENSION_KEYS:
                raise ValueError(f"tension: unknown key {k!r} (one of {', '.join(TENSION_KEYS)})")
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
            if not ok and not (k == "slew" and v is None):
                raise ValueError(f"tension: {k} is a number, 0 or more (got {v!r})")
        self.tension = (
            float(own.get("per_db", TENSION)),
            float(own.get("under", TENSION_UNDER)),
            float(own.get("over", TENSION_MOST)),
        )
        slew = own.get("slew", TENSION_SLEW)
        self.slew = float(slew) if slew else 0.0
        self.rows = list(score)
        self.starts = [0.0]
        for n in self.rows:
            self.starts.append(self.starts[-1] + n.beats)
        self.when = [score.time_at(b) for b in self.starts]
        self.manner, self.chosen = (want.manner, "") if want.manner is not None else choose(score)
        named = 1.0 if want.manner is not None else AUTO_STRENGTH
        self.strength = float(want.strength if want.strength is not None else named)
        self.m = MANNERS[self.manner]
        self.elements = {k: round(float(self.m[k]) * (1.0 if k == "breath" else self.strength), 3) for k in ELEMENTS}
        self.elements.update({k: round(float(v), 3) for k, v in want.elements.items()})
        self.kind = want.rough_type or str(self.m["rough_type"])
        self.parts: list[dict[str, Any]] = []
        self.lines: list[list[int]] = []
        self.pins: dict[float, dict[str, Any]] = {}
        self.middle = 0.0

    # ---- the song's parts
    def find_parts(self) -> None:
        want, m = self.want, self.m
        if want.sections is not None:
            parts = [dict(s) for s in sorted(want.sections, key=lambda s: float(s["from"]))]
            for s in parts:
                s["from"], s["to"], s["kind"] = float(s["from"]), float(s["to"]), s.get("kind", "mid")
        else:
            parts = [{"from": a, "to": e, "kind": k} for a, e, k in sections(self.score)]
        outs = [i for i, s in enumerate(parts) if s["kind"] == "out"]
        alone = len(parts) == 1  # one part: nothing held back, nothing let out
        for i, s in enumerate(parts):
            rank = "last" if s["kind"] == "out" and len(outs) > 1 and i == outs[-1] else s["kind"]
            s.setdefault("scale", 1.0 if alone else SCALE[rank])
            dyn = float(s.get("dynamics", self.elements["dynamics"]))
            level = float(m.get("level", 0.0)) * self.strength + (0.0 if alone else LEVEL[rank] * min(dyn, PLAN_MOST))
            s.setdefault("level", round(level, 1))
        self.parts = parts
        # the level a note's tone is told from: brighter over it, darker under it
        self.middle = float(m.get("level", 0.0)) * self.strength + (
            0.0 if alone else LEVEL["mid"] * min(self.elements["dynamics"], PLAN_MOST)
        )

    def part(self, beat: float) -> dict[str, Any]:
        for s in self.parts:
            if s["from"] <= beat < s["to"]:
                return s
        return {"from": 0.0, "to": max(self.starts[-1], 1e-9), "kind": "mid", "scale": 1.0, "level": 0.0}

    def amount(self, name: str, beat: float) -> float:
        """An element's strength at a beat: the part's own if it sets one, else the song's (held back or let out
        by the part's scale)."""
        s = self.part(beat)
        if name in s:
            return float(s[name])
        return self.elements[name] * (float(s["scale"]) if name in SCALED else 1.0)

    def find_lines(self) -> None:
        """Lines: sung notes with nothing between them.  And a person's note lines, by beat."""
        lines: list[list[int]] = [[]]
        for i, n in enumerate(self.rows):
            if _sung(n):
                lines[-1].append(i)
            elif lines[-1]:
                lines.append([])
        self.lines = [ln for ln in lines if ln]
        self.pins = {
            round(float(n["beat"]), 4): {k: v for k, v in n.items() if k not in ("beat", "lyric")}
            for n in self.want.notes
        }
        known = {round(b, 4) for i, b in enumerate(self.starts[:-1]) if _sung(self.rows[i])}
        stray = sorted(set(self.pins) - known)
        if stray:
            raise ScoreError(f"feel notes: no sung note starts on beat {stray[0]:g} of this score")

    # ---- what the engine chooses for each note, as a feel file lists it
    def choices(self) -> dict[int, dict[str, Any]]:
        pitches = sorted(int(self.rows[i].midi) for ln in self.lines for i in ln)  # type: ignore[arg-type]
        high = pitches[int(0.75 * (len(pitches) - 1))]
        auto: dict[int, dict[str, Any]] = {}
        for ln in self.lines:
            line = _Line(self, ln, high)
            for k, i in enumerate(ln):
                got = {
                    **line.late(k),
                    **line.entry(k),
                    **line.release(k),
                    **line.vib(k),
                    **line.dyn(k),
                    **line.rough(k),
                }
                if got:
                    auto[i] = got
        for i, b in enumerate(self.starts[:-1]):  # a person's lines over the engine's
            mine = self.pins.get(round(b, 4))
            if mine and _sung(self.rows[i]):
                auto[i] = {**auto.get(i, {}), **mine}
        return auto

    # ---- written into the score
    def expression(self, i: int, got: Mapping[str, Any], asked: Mapping[str, Any]) -> dict[str, float]:
        """What row i gets written on it: the choices (got) that the note's own expression leaves free."""
        n, beat, dur = self.rows[i], self.starts[i], self.when[i + 1] - self.when[i]
        own, s = set(n.expr), self.part(beat)
        new: dict[str, float] = {}
        for key in ("scoop", "fall", "vib", "rough"):
            if key in got and (key not in own or key in asked):
                new[key] = float(got[key])
        if new.get("rough") or ("rough_type" not in own and n.expr.get("rough")):  # the kind the song is sung in
            new["rough_type"] = _rough.code(str(got.get("rough_type", s.get("rough_type", self.kind))))
        if new.get("vib"):
            late = min(0.45, 0.35 * dur) * (1.0 + 0.2 * _draw(self.seed, i, "share"))  # 0.15-0.6 s in, as people do
            length = dur - late
            shape = {
                "vib_rate": round(float(self.m.get("rate", 5.2)) + 0.35 * _draw(self.seed, i, "rate"), 2),
                "vib_delay": round(late, 3),
                "vib_in": round(0.4 * length, 3),
                "vib_out": round(0.1 * length, 3),
            }
            new.update({k: v for k, v in shape.items() if k not in own})
        if "dyn" not in own:
            new.update(self.level(i, float(got.get("dyn", 0.0)), own))
        new.update({k: v for k, v in self.words(i, own).items() if k not in asked})
        for key, value in asked.items():  # any other note expression a person wrote in the file
            if key not in NOTE_KEYS:
                new[key] = float(value)
        return new

    def level(self, i: int, arc: float, own: set[str]) -> dict[str, float]:
        """A note's level (its part's, growing, and its own share of the line) and what goes with it: how far the
        sung level is brought to it (fit), and the timbre: louder is brighter (tilt), less breathy, more voiced, the
        formants a little up; softer is less tense (ten, a voice that takes it; louder more only if the voice says)."""
        beat, dur = self.starts[i], self.when[i + 1] - self.when[i]
        s, d, many = self.part(beat), self.amount("dynamics", beat), len(self.parts) > 1
        rise = RISE * d * (beat - s["from"]) / max(s["to"] - s["from"], 1e-9) if many else 0.0
        new: dict[str, float] = {}
        level = float(s["level"]) + rise + arc
        dyn = round(level, 1)
        if dyn:
            new["dyn"] = dyn
        over = level - self.middle  # how far over the song's middle level
        if d:
            fit = round(min(FIT_MOST, FIT * d), 2)
            tilt = round(float(np.clip(TILT * over, -4.0, 4.0)), 1)
            if fit and "fit" not in own:
                new["fit"] = fit
            if tilt and "tilt" not in own:
                new["tilt"] = tilt
        strain = float(s.get("dynamics", self.elements["dynamics"]))  # softer is also less tense (louder more: `over`)
        if strain and self.controls is not None and "ten" in self.controls and "ten" not in own:
            per, under, most = self.tension
            ten = round(float(np.clip(per * strain * over, -under, most)), 1)
            if ten:
                new["ten"] = ten
        if dur <= 0.25:  # a short note is the devoice rule's to whisper: its voicing and air are left to it
            return new
        air = float(self.m.get("air", 0.0)) * self.strength
        air += {"soft": 0.4, "out": -0.4}.get(s["kind"], 0.0) * d if many else 0.0
        br = round(air - 0.25 * arc, 1)
        voi = round(float(np.clip(0.15 * arc, -1.0, 1.0)), 1)
        gen = round(float(np.clip(0.012 * arc, -0.06, 0.06)), 3)
        if br and "br" not in own:
            new["br"] = br
        if voi and d and "voi" not in own:
            new["voi"] = voi
        if gen and d and "gen" not in own and self.controls is not None and "gen" in self.controls:
            new["gen"] = gen
        return new

    def settled(self, done: list[Note], own: Mapping[int, Collection[str]]) -> dict[int, float]:
        """The ten the engine wrote, made even over each line and limited in how fast it moves: {row: its new ten}
        for the rows that change. A note with a ten a person wrote (in the score, or on the note in a feel file:
        `own`, the rows' pinned keys) is left out, and left alone.

        First every note of a line gets the line's mean: the mean of its notes' ten as written (inside `under` and
        `over`), weighted by the notes' seconds, rounded to the tenth (a line that runs through two parts of the
        song: each part's own mean; `TENSION_LINES`). So the tone is a line's, not a note's. Then between two
        neighbouring sung notes the values may differ by at most `slew` logit per second from one's start to the
        next one's, as written, in whole tenths (rounded down): each note gets the middle between the lowest line
        over all the values and the highest line under them that keep to that limit, so a step between two lines
        is spread over the notes on both sides of it, and a value that holds for long enough is kept."""
        if not self.slew or self.controls is None or "ten" not in self.controls:
            return {}
        idx = [i for i, n in enumerate(self.rows) if _sung(n) and "ten" not in n.expr and "ten" not in own.get(i, ())]
        was = [round(10 * float(done[i].expr.get("ten", 0.0))) for i in idx]  # in tenths: whole numbers, exact
        if not any(was):
            return {}
        new, place = list(was), {i: k for k, i in enumerate(idx)}
        for ln in self.lines if TENSION_LINES else []:
            groups: dict[float, list[int]] = {}
            for i in ln:
                if i in place:
                    groups.setdefault(float(self.part(self.starts[i])["from"]), []).append(i)
            for g in groups.values():
                secs = [self.when[i + 1] - self.when[i] for i in g]
                mean = round(sum(new[place[i]] * w for i, w in zip(g, secs)) / max(sum(secs), 1e-9))
                for i in g:
                    new[place[i]] = mean
        step = [int(10 * self.slew * (self.when[b] - self.when[a]) + 1e-9) for a, b in zip(idx, idx[1:])]
        over, under = list(new), list(new)
        for k in range(1, len(idx)):
            over[k] = max(over[k], over[k - 1] - step[k - 1])
            under[k] = min(under[k], under[k - 1] + step[k - 1])
        for k in range(len(idx) - 2, -1, -1):
            over[k] = max(over[k], over[k + 1] - step[k])
            under[k] = min(under[k], under[k + 1] + step[k])
        new = [-((-(o + u)) // 2) for o, u in zip(over, under)]  # the middle; a half goes up, toward no change
        return {i: n / 10 for i, w, n in zip(idx, was, new) if n != w}

    def words(self, i: int, own: set[str]) -> dict[str, float]:
        """diction on a note: how much its first consonant is articulated (short notes most), and on a short note
        the share of it the vowel keeps."""
        beat, dur = self.starts[i], self.when[i + 1] - self.when[i]
        q = self.amount("diction", beat)
        if not q:
            return {}
        new: dict[str, float] = {}
        art = round(q * (0.6 + 0.4 * float(np.clip((SLOW - dur) / (SLOW - FAST), 0.0, 1.0))), 2)
        if art >= 0.05 and "art" not in own:
            new["art"] = art
        if dur <= 0.25 and "vs" not in own:
            new["vs"] = round(0.5 + 0.2 * q, 2)
        return new

    def swell(self, i: int, last: bool) -> list[tuple[float, float]]:
        """Points (s, dB) of a held note's own shape: it starts under its level, swells past it and decays (a
        line's last note is left to its release)."""
        a, e = self.when[i], self.when[i + 1]
        d = self.amount("dynamics", self.starts[i])
        if not d or e - a < SWELL_FROM or "dyn" in self.rows[i].expr:
            return []
        size = d * min(1.0, (e - a) / 0.9)
        pts = [(a - 0.03, 0.0), (a + 0.01, -1.5 * size), (a + 0.4 * (e - a), 1.5 * size)]
        return pts + ([(e - 0.31, 0.0)] if last and e - a > 0.6 else [(e - 0.01, -2.5 * size), (e + 0.03, 0.0)])

    def run(self) -> Performance:
        rows, starts, when, want = self.rows, self.starts, self.when, self.want
        if not any(_sung(n) for n in rows):
            return Performance(
                self.score._with(rows), self.manner, self.strength, self.chosen, self.elements, self.kind, [], [],
                self.seed, feel=want,
            )  # fmt: skip
        self.find_parts()
        self.find_lines()
        auto = self.choices()
        out_rows = list(rows)
        pinned: dict[int, set[str]] = {}
        touched: dict[int, dict[str, float]] = {}
        shift = [0.0] * len(rows)  # beats a note's start moves by
        fades: list[tuple[float, float]] = []
        for i, n in enumerate(rows):
            if not _sung(n):
                continue
            got, asked = auto.get(i, {}), self.pins.get(round(starts[i], 4), {})
            if n.expr or asked:
                pinned[i] = set(n.expr) | {k for k in asked if k not in ("late", "fade")}
            dur = when[i + 1] - when[i]
            try:
                new = self.expression(i, got, asked)
                if new:  # what no person decided is marked as the engine's (Note._by_engine)
                    out_rows[i] = n.replace(**new)._by_engine(set(new) - pinned.get(i, set()))
                    touched[i] = dict(new)
            except (ScoreError, TypeError, ValueError) as e:
                raise ScoreError(f"feel notes, beat {starts[i]:g}: {e}") from None
            if got.get("late") and i and _sung(rows[i - 1]) and dur > 0:
                shift[i] = round(float(got["late"]) / 1000.0 * n.beats / dur, 6)
                touched.setdefault(i, {})["late"] = float(got["late"])
            if got.get("fade"):
                span, end = min(0.3, 0.4 * dur), when[i + 1]
                fades += [
                    (round(end - span, 4), 0.0),
                    (round(end - 0.01, 4), -float(got["fade"])),
                    (round(end + 0.05, 4), 0.0),
                ]
                touched.setdefault(i, {})["fade"] = float(got["fade"])
        for i, ten in self.settled(out_rows, pinned).items():  # the engine's still (Note._by_engine), not a person's
            out_rows[i] = out_rows[i].replace(ten=ten or None)._by_engine({"ten"})
            if ten:
                touched.setdefault(i, {})["ten"] = ten
            elif i in touched:
                touched[i].pop("ten", None)
                if not touched[i]:
                    del touched[i]
        for i, by in enumerate(shift):  # a note that starts late is that much shorter, the one before it longer
            for j, more in ((i - 1, by), (i, -by)) if by else ():  # (each still known by the length it was written)
                was = out_rows[j]
                out_rows[j] = was.replace(beats=was.beats + more)._as_written(
                    was.beats if was._written is None else was._written
                )
        out = self.score._with(out_rows)
        points = _breaths(rows, when, self.lines, self.amount, starts, self.breaths)
        ends = {ln[-1] for ln in self.lines}
        swells = [self.swell(i, i in ends) for ln in self.lines for i in ln]
        _add(out, "dynamics", _sum([s for s in swells if s]))
        _add(out, "dynamics", sorted(dict(fades).items()))
        _add(out, "dynamics", sorted(dict(points).items()))
        listed = [
            {"beat": round(starts[i], 4), "lyric": rows[i].lyric, **{k: got[k] for k in NOTE_KEYS if k in got}}
            for i, got in sorted(auto.items())
            if any(k in got for k in NOTE_KEYS)
        ]
        shown = [
            {
                "from": round(s["from"], 4),
                "to": round(s["to"], 4),
                **{k: v for k, v in s.items() if k not in ("from", "to")},
            }
            for s in self.parts
        ]
        said = Feel(
            self.manner, self.strength, dict(want.elements), want.rough_type, want.sections, want.notes, self.seed,
            want.follow,
        )  # fmt: skip
        plain = not touched and not points and not fades and not any(swells)
        return Performance(
            out, self.manner, self.strength, self.chosen, self.elements, self.kind, shown, listed, self.seed, pinned,
            touched, plain, said,
        )  # fmt: skip


class _Line:
    """One line (sung notes with nothing between them) and the rules that read a note's place in it."""

    def __init__(self, eng: _Engine, ln: list[int], high: int) -> None:
        self.eng, self.ln, self.high = eng, ln, high
        rows, when = eng.rows, eng.when
        self.mids = [int(rows[i].midi) for i in ln]  # type: ignore[arg-type]
        self.lo, self.hi = min(self.mids), max(self.mids)
        self.a, self.e = when[ln[0]], when[ln[-1] + 1]
        self.top = max(ln, key=lambda i: (int(rows[i].midi), when[i + 1] - when[i]))  # type: ignore[arg-type]
        self.after = _rest_after(rows, when, ln[-1])
        self.before = _rest_before(rows, when, ln[0])
        self.shares: list[float] | None = None  # each note's share of the dynamics, once asked for

    def at(self, k: int) -> tuple[int, float, float, int]:
        """(row, beat, seconds, the leap into it in semitones) of the line's k-th note."""
        i = self.ln[k]
        return (
            i,
            self.eng.starts[i],
            self.eng.when[i + 1] - self.eng.when[i],
            self.mids[k] - self.mids[k - 1] if k else 0,
        )

    def u(self, k: int, tag: str) -> float:
        return _draw(self.eng.seed, self.ln[k], tag)

    def beat(self, k: int) -> tuple[bool, bool]:
        """(on a beat, on a strong one)."""
        b = self.eng.starts[self.ln[k]]
        on = abs(b - round(b)) < 0.01
        return on, on and round(b) % 2 == 0

    def late(self, k: int) -> dict[str, Any]:
        """timing: only a note that follows a note moves (a rest's length decides breaths and phrases)."""
        i, beat, dur, _ = self.at(k)
        t = self.eng.amount("timing", beat)
        if not k or not t:
            return {}
        on, strong = self.beat(k)
        ahead = 16.0 if i == self.ln[-1] else 0.0  # a line's last note comes early
        late = t * ((30.0 if strong else 12.0 if on else 0.0) + 30.0 * self.u(k, "late") - ahead)
        room = min(35.0, 1000 * 0.12 * min(dur, self.eng.when[i] - self.eng.when[i - 1]))
        late = float(np.clip(late, -room, room))
        return {"late": int(late)} if abs(late) >= 3 else {}  # whole ms, never past the room

    def entry(self, k: int) -> dict[str, Any]:
        _, beat, dur, leap = self.at(k)
        e = self.eng.amount("entry", beat)
        if not e or dur < 0.18:
            return {}
        size = 0.8 + 0.3 * self.u(k, "scoop")
        scoop = 0.0
        fresh = k == 0 and self.before >= 0.2  # a line after a real pause, not a piece between tiny rests
        if (fresh and dur >= 0.25 and self.u(k, "first") < 0.2 + 0.6 * e) or (
            leap >= 3 and self.u(k, "leap") < 0.4 + 0.6 * e
        ):
            scoop = e * min(2.0, 1.0 + 0.15 * max(leap, 0)) * size  # from below
        elif leap <= -4 and self.u(k, "leap") < 0.5 * e:
            scoop = e * 0.5 * size  # past the note, then up to it
        elif leap >= 7 and dur >= 0.3 and self.u(k, "over") < 0.5 * e:
            scoop = -e * 0.4 * size  # over the note, then down
        return {"scoop": round(scoop, 2)} if abs(scoop) >= 0.05 else {}

    def release(self, k: int) -> dict[str, Any]:
        i, beat, dur, _ = self.at(k)
        r = self.eng.amount("release", beat)
        if not r or i != self.ln[-1] or dur < 0.3 or self.after < 0.12:
            return {}
        fall = round(r * (0.4 + 0.2 * self.u(k, "fall")), 2)
        return {**({"fall": fall} if fall >= 0.05 else {}), "fade": round(6.0 * r, 1)}

    def vib(self, k: int) -> dict[str, Any]:
        _, beat, dur, _ = self.at(k)
        eng = self.eng
        v, held = eng.amount("vibrato", beat), float(eng.m.get("held", 0.55))
        if dur < held:
            return {}
        if not v:  # a person asked for none: the voice's own late vibrato is left out too
            return {"vib": 0.0} if "vibrato" in eng.want.elements or "vibrato" in eng.part(beat) else {}
        depth = round(v * 0.5 * (1.0 + 0.15 * self.u(k, "depth")) * (1 + 0.3 * min(1.0, dur - held)), 2)
        return {"vib": depth} if depth >= 0.03 else {}

    def arc(self, k: int) -> float:
        """A note's share of its line (dB at dynamics 1): toward the line's top, over its middle, the beat
        stressed, the line's end falling away."""
        i, _, dur, _ = self.at(k)
        dyn = 10.0 * (self.mids[k] - self.lo) / max(self.hi - self.lo, 7)  # a narrow line has a narrow arc
        if len(self.ln) >= 3:
            dyn += 5.0 * float(np.sin(np.pi * (self.eng.when[i] + dur / 2 - self.a) / max(self.e - self.a, 1e-9)))
        if len(self.ln) >= 4:
            dyn -= {len(self.ln) - 1: 5.0, len(self.ln) - 2: 2.0}.get(k, 0.0)
        on, strong = self.beat(k)
        return dyn + (5.0 if strong else 2.0 if on else -3.0 if dur < 0.2 else -1.25)

    def dyn(self, k: int) -> dict[str, Any]:
        """dynamics: the note's share of its line, around the line's own mean (the line as a whole is as loud as
        its part of the song says), never far from it (ARC_MOST); short notes repeating one pitch are kept close
        to each other (RUN_MOST): no note of such a run is pushed far from the next."""
        if self.shares is None:
            n = len(self.ln)
            spans = [self.at(j)[2] for j in range(n)]
            arcs = [self.arc(j) for j in range(n)]
            # a line of notes without length (a score's only note of 0 beats) has no weights: each counts the same
            mean = float(np.average(arcs, weights=spans if sum(spans) > 0 else None))
            amount = [self.eng.amount("dynamics", self.eng.starts[i]) for i in self.ln]
            out = [ARC_MOST * float(np.tanh(d * (a - mean) / ARC_MOST)) for d, a in zip(amount, arcs)]
            j = 0
            while j < n:
                e = j + 1
                while e < n and self.mids[e] == self.mids[j] and spans[e] <= RUN and spans[j] <= RUN:
                    e += 1
                wide = max(out[j:e]) - min(out[j:e])
                if e - j >= 3 and wide > RUN_MOST:
                    mid = float(np.mean(out[j:e]))
                    out[j:e] = [mid + (v - mid) * RUN_MOST / wide for v in out[j:e]]
                j = e
            self.shares = [round(v, 1) for v in out]
        dyn = self.shares[k]
        return {"dyn": dyn} if abs(dyn) >= 0.1 else {}

    def rough(self, k: int) -> dict[str, Any]:
        """rough: where singers put it (a line's top note, a high note reached by a leap; fry at a line's ends)."""
        i, beat, dur, leap = self.at(k)
        eng = self.eng
        g, part = eng.amount("rough", beat), eng.part(beat)
        mine = str(part.get("rough_type", eng.kind))
        if not g or dur < 0.12:
            return {}
        spread = 1.0 if "rough" in part else float(eng.m.get("spread", 0.0))
        if mine == "fry":
            placed = i in (self.ln[0], self.ln[-1]) and dur >= 0.25
        else:
            peak = i == self.top and (self.hi > self.lo or (len(self.ln) == 1 and dur >= 0.5))
            placed = dur >= 0.25 and (peak or (leap >= 5 and self.mids[k] >= self.high))
        rough = round(g * ((0.85 + 0.15 * self.u(k, "rough")) if placed else spread), 2)
        if rough < 0.02:
            return {}
        return {"rough": rough, **({"rough_type": mine} if mine != eng.kind else {})}


def _rest_after(rows: list[Note], when: list[float], i: int) -> float:
    """Seconds of rest and breath after row i (a long one at the score's end)."""
    out, j = 0.0, i + 1
    while j < len(rows) and not _sung(rows[j]):
        out += when[j + 1] - when[j]
        j += 1
    return out if j < len(rows) else 10.0


def _rest_before(rows: list[Note], when: list[float], i: int) -> float:
    """Seconds of rest and breath before row i (a long one at the score's start)."""
    out, j = 0.0, i - 1
    while j >= 0 and not _sung(rows[j]):
        out += when[j + 1] - when[j]
        j -= 1
    return out if j >= 0 else 10.0


def _breath_span(rows: list[Note], when: list[float], first: int, policy: str) -> tuple[float, float] | None:
    """(start, length in s) of the breath the voice takes before the line whose first note is row `first`, None
    for none.  The engine's own (auto, and the other policies as far as they breathe): the last 0.35 s, or 60 %,
    of a rest of 0.25 s or more; before the score's first note it breathes as before any line, and what of that
    falls before 0 is cut, so there is a breath to shape only when the score starts with a rest.  With "score"
    the voice breathes where the score writes a breath, as long as it is written."""
    j = first - 1
    if policy == "score":
        while j >= 0 and rows[j].midi is None and rows[j].lyric == "AP":
            j -= 1
        return (when[j + 1], when[first] - when[j + 1]) if j + 1 < first else None
    rest = 0.0
    while j >= 0 and not _sung(rows[j]):
        rest += when[j + 1] - when[j]
        j -= 1
    if j < 0:
        return (when[first] - min(0.35, rest), min(0.35, rest)) if rest > 0 else None
    return (when[first] - min(0.35, 0.6 * rest), min(0.35, 0.6 * rest)) if rest >= 0.25 else None


def _breaths(
    rows: list[Note], when: list[float], lines: list[list[int]], amount: Any, starts: list[float], policy: str = "auto"
) -> list[tuple[float, float]]:
    """Points for the dynamics curve over the breath the voice takes before each line (_breath_span): how much of
    it is heard, by the breath element, the breath's length and the length of the line it is for.  0.5 leaves the
    breath as the voice takes it."""
    pts: list[tuple[float, float]] = []
    for ln in lines:
        first = ln[0]
        span = _breath_span(rows, when, first, policy)
        if span is None:
            continue
        b = amount("breath", starts[first])
        if abs(b - 0.5) < 1e-9:
            continue
        a0 = when[first]
        start, end = span[0], a0 - 0.12  # the line's first consonant sounds in the last of it
        if end - start < 0.04:
            continue
        need = min(1.0, (when[ln[-1] + 1] - a0) / 5.0)  # a long line needs more air
        gain = -40.0 if b < 0.01 else (-18.0 * (0.5 - b) / 0.5 if b < 0.5 else 4.0 * (b - 0.5) / 0.5)
        gain = round(gain + (2.0 * (need - 0.5) if b >= 0.01 else 0.0), 1)
        pts += [
            (round(max(start - 0.02, 0.0), 4), 0.0),
            (round(start, 4), round(gain - 6.0 * (1 - need), 1)),
            (round(end - 0.03, 4), gain),
            (round(end, 4), 0.0),
        ]
    return pts


def _follow(done: Performance, recording: str) -> Performance:
    """The performance with a person's recording followed: its scoops and levels on the notes the engine and the
    score left free (hinase_toki.song.style; needs the [song] extra)."""
    from ._audio import SR, read_wav
    from .song import judge as jd
    from .song import style as sy

    score = done.score
    tempo, notes = score._for_engine()
    beat = 60 / tempo
    y, sr = read_wav(Path(recording))
    if sr != SR:
        raise ScoreError(f"{recording}: a {sr} Hz file; --follow reads {SR} Hz recordings")
    t, mm, _, db = jd.track(y, SR)
    shift, fit = sy.align(notes, beat, t, mm)
    if fit < 0.5:
        raise ScoreError(
            f"{recording}: it does not line up with the score ({fit:.0%} of its notes on the score's): not followed"
        )
    for i, n in enumerate(notes):  # the person's scoop replaces the engine's guess; a scoop in the score stays
        if "scoop" in done.touched.get(i, {}) and "scoop" not in done.pinned.get(i, set()):
            n.expr.pop("scoop", None)
    levels, _ = sy.follow(notes, beat, t, mm, db, shift)
    rows = list(score)
    for i, (n, old) in enumerate(zip(notes, rows)):
        new: dict[str, float] = {}
        if "scoop" in n.expr and "scoop" not in done.pinned.get(i, set()):
            new["scoop"] = float(n.expr["scoop"])
        elif "scoop" in old.expr and "scoop" not in n.expr:
            rows[i] = old.replace(scoop=None)
        if i in levels and "dyn" not in done.pinned.get(i, set()):
            new["dyn"] = round(old.expr.get("dyn", 0.0) + 0.5 * levels[i], 1)
        if new:
            rows[i] = rows[i].replace(**new)._by_engine(new)
            done.touched.setdefault(i, {}).update(new)
    done.score = score._with(rows)
    done.followed, done.plain = f"{Path(recording).name} (fit {fit:.0%})", False
    return done
