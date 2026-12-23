"""The performance: how a score is sung by a person, decided from the score and written into it before a note is
sung. Nothing is trained; the voice is the same, it is told more.

    from hinase_toki import perform
    done = perform.perform(score)                      # `DEFAULT`: exact
    done = perform.perform(score, "auto")              # the manner chosen from the song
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

Revision 2 ("shout@2", "husky:0.6@2", `rev: 2` in a feel file) sings a manner as a style (hinase_toki.styles): what
the model is told, the tone, the level's range and the gestures come from the style's entry. Without it everything
is as in revision 1.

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
            manners husky and shout on every note (a style says by its `spread` how far)
  diction   the words: a nasal, a flap, a voiced stop and a vowel sung again on the next note get the dip in
            level they have when spoken clearly (hinase_toki._finish), short notes most; on notes of a quarter
            second or less the vowel keeps more of the note against a long consonant after it

What a person wrote always stays: a note's own expression in the score is never replaced, and a value in a feel
file is used as written.  Everything drawn at random is drawn from (seed, the note's place), so the same score
and seed give the same performance, and a change in one place leaves the others as they were.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _limits, _rough, rules, styles
from ._score import CUT_PAUSE
from .errors import ScoreError
from .score import Curve, Note, Score

if TYPE_CHECKING:
    from .options import SingOptions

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

log = logging.getLogger("hinase_toki")
ELEMENTS = ("timing", "entry", "release", "vibrato", "dynamics", "breath", "rough", "diction")
# at revision 2 a note this long (s) that gets no vibrato is told so (`vib: 0`): left out, the voice would sing its own
# late one from 0.62 s (SingOptions.vibrato), and `toki cover` would mark one from 0.5 s
STRAIGHT_FROM = 0.45
# the length that goes with a gesture at revision 2: on a feel file's line whose gesture a person changed, theirs too
LENGTH_OF = {"scoop": "scoop_ms", "drop": "drop_ms", "rough": "rough_len"}
# what of a style goes with a gesture, and is left out where a person wrote that gesture on the note
BESIDE = {
    "scoop": ("scoop_ms", "ovs"),
    "fall": ("drop", "drop_ms"),
    "drop": ("fall", "drop_ms"),
    "rough": ("rough_len",),
}
BEATS = ("beat", "from", "to")  # a feel file's places in the song: beat 102.6667 is not beat 102.667
NEAR = 0.01  # at revision 2: a note this near (beats) to where a part of the song starts is the part's first
SHAKEN = ("vib_rate", "vib_delay", "vib_in", "vib_out", "vib_at", "vib_grow", "vib_ramp")  # a vibrato's shape
DEFAULT = "exact"  # what is sung where nobody names a way of singing ("auto": chosen from the song, as before 17.4)
AUTO_STRENGTH = 0.7  # how strongly a manner the engine chose by itself is sung
SCALED = ("entry", "vibrato", "dynamics", "rough")  # what a section's `scale` holds back or lets out
NOTE_KEYS = ("late", "scoop", "fall", "fade", "vib", "dyn", "rough", "rough_type")  # a note's line in a feel file
STYLE_KEYS = ("scoop_ms", "on", "ovs", "drop", "drop_ms", "cents", "center", "rough_len")  # at revision 2 also these
# a section's share of the manner: verses held back, choruses sung out, the last one most
SCALE = {"soft": 0.75, "mid": 0.9, "out": 1.0, "last": 1.15}
# dB at dynamics 1, under the manner's own level: the song's loudest part is where the voice is, the rest under it
# (the voice's own peaks lie 2 dB under full scale: there is no room over it, see `Voice.render`'s ceiling)
LEVEL = {"soft": -16.0, "mid": -9.0, "out": -2.0, "last": 0.0}
# dB at revision 2: how far over its part's level (over 0, where that lies under it) a note is asked at most, eased
# toward it from 0 on. The voice's own peaks lie 2 dB under full scale; a pressed, forward tone brings them 1 dB
# nearer, a growl 0.7 dB more. A line's top asked 4 dB over the voice had the ceiling turn a whole song down by 3 dB
ROOM = 1.0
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
        "exact": "on the beat and on the note: straight steps, every syllable voiced (revision 2 only)",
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
    are copied ([song] extra). rev: the engine's revision, 1 or 2; at 2 the manner is sung as a style
    (hinase_toki.styles). style: at revision 2, blocks of a style laid over the named one's (`{"tone": {"pres":
    2}}`)."""

    manner: str | None = None
    strength: float | None = None
    elements: dict[str, float] = field(default_factory=dict)
    rough_type: str | None = None
    sections: list[dict[str, Any]] | None = None
    notes: list[dict[str, Any]] = field(default_factory=list)
    seed: int | None = None
    follow: str | None = None
    base: dict[str, Any] | None = None  # a file's `engine:` line: what its lines were made from (see `load`)
    rev: int = 1
    style: dict[str, Any] | None = None
    unsaid: bool = field(default=False, compare=False, repr=False)  # nobody named the manner: it is `DEFAULT`

    def __post_init__(self) -> None:
        if self.manner == "auto":
            self.manner = None
        if self.manner is not None and self.manner not in _known():
            raise ScoreError(f"feel: one of {', '.join(_known())} (or a .feel.yaml file), not {self.manner!r}")
        if isinstance(self.rev, bool) or self.rev not in REVISIONS:
            raise ScoreError(f"feel: rev is 1 or 2 (shout@2), not {self.rev!r}")
        self.rev = int(self.rev)
        if self.manner is not None and self.manner not in MANNERS:  # a style with no manner under it
            self.rev = styles.REV
        if self.style is not None:
            styles.validate(self.style, whole=False)
            if self.rev < styles.REV or self.manner == "plain":
                raise ScoreError("feel: style: is read at revision 2 of a manner only (feel: shout, rev: 2)")
        if self.strength is not None and not 0 <= _amount(self.strength, "feel: a strength is 0..1") <= 1:
            raise ScoreError(f"feel: a strength is 0..1, not {self.strength!r}")
        for name, value in self.elements.items():
            _element(name, value)
        if self.rough_type is not None:
            _kind(self.rough_type)

    @classmethod
    def parse(cls, text: str | Feel | Mapping[str, Any] | Path | None) -> Feel:
        """A feel from what a person gives: None (`DEFAULT`; a score that carries its own expression is sung as
        written), "auto" (chosen from the song), a name ("lead"), a name and a strength ("lead:0.5"), either at
        revision 2 ("lead@2", "lead:0.5@2"), a .feel.yaml file, a mapping with a feel file's keys, or a Feel."""
        if text is None:
            return cls(DEFAULT, unsaid=True)
        if isinstance(text, Feel):
            return text
        if isinstance(text, Mapping):
            return cls.from_mapping(text)
        raw = str(text)
        if isinstance(text, Path) or raw.lower().endswith((".yaml", ".yml")):
            return cls.load(raw)
        name, strength, rev = _named(raw)
        return cls(name, strength, rev=rev or 1)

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
            "rev",
            "style",
        }
        if unknown:
            raise ScoreError(
                f"unknown feel settings {sorted(unknown, key=str)} (feel, strength, elements, rough_type, sections, "
                "notes, seed, follow, rev, style)"
            )
        feel = raw.get("feel")
        if isinstance(feel, str) and (":" in feel or "@" in feel):
            feel, strength, rev = _named(feel)
            said = {k: v for k, v in (("strength", strength), ("rev", rev)) if v is not None}
            if raw.get("rev") is not None:
                rev = raw["rev"]
            # an empty `rev:` says nothing, and at revision 2 no more does any other (at revision 1 an empty
            # `strength:` still takes away the one beside the name)
            empty = {k for k, v in raw.items() if v is None and (k == "rev" or rev == styles.REV)}
            raw = {**said, **{k: v for k, v in raw.items() if k not in empty}}
        notes = raw.get("notes") or []
        if not isinstance(notes, (list, tuple)):
            raise ScoreError(f"notes: a list of {{beat: where it starts, ...}}, not {notes!r}")
        for n in notes:
            if not isinstance(n, Mapping) or "beat" not in n:
                raise ScoreError(f"notes: each is {{beat: where it starts, ...}}, not {n!r}")
            _amount(n["beat"], "notes: beat is a number")
            for k in ("late", "fade"):
                if n.get(k) is not None:
                    _amount(n[k], f"notes, beat {n['beat']}: {k} is a number")
        if raw.get("seed") is not None:
            _whole(raw["seed"])
        base = dict(raw["engine"]) if isinstance(raw.get("engine"), Mapping) else None
        if base is not None:
            try:
                _made_from(base, 1, None)
                _whole(base.get("seed", 1))
            except ScoreError as e:
                raise ScoreError(f"engine: {e}") from None
        return cls(
            manner=feel,
            strength=raw.get("strength"),
            elements=_elements(raw.get("elements")),
            rough_type=raw.get("rough_type"),
            sections=_sections(raw.get("sections")),
            notes=[dict(n) for n in notes],
            seed=raw.get("seed"),
            follow=raw.get("follow"),
            base=base,
            rev=1 if raw.get("rev") is None else raw["rev"],
            style=raw.get("style"),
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
        return replace(self, elements=elements, rough_type=kind)


REVISIONS = (1, styles.REV)


def _known() -> list[str]:
    """Every name a feel may have: the manners, and the styles that are no manner."""
    return [*MANNERS, *(k for k in styles.STYLES if k not in MANNERS)]


def _named(text: str) -> tuple[str | None, float | None, int | None]:
    """NAME, NAME:STRENGTH, NAME@2 or NAME:STRENGTH@2 taken apart (what is not said: None)."""
    said, at, rev = text.partition("@")
    name, _, amount = said.partition(":")
    try:
        strength, number = float(amount) if amount else None, int(rev) if at else None
    except ValueError:
        raise ScoreError(f"feel: NAME or NAME:STRENGTH (lead:0.5), at revision 2 NAME@2, not {text!r}") from None
    return name.strip() or None, strength, number


def _element(name: str, value: Any) -> float:
    if name not in ELEMENTS:
        raise ScoreError(f"unknown element {name!r} (one of {', '.join(ELEMENTS)})")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
        raise ScoreError(f"{name}: 0..1, not {value!r}")
    return float(value)


def _amount(value: Any, says: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ScoreError(f"{says}, not {value!r}") from None


def _whole(seed: Any) -> int:
    try:
        return int(seed)
    except (TypeError, ValueError, OverflowError):
        raise ScoreError(f"seed: a whole number, not {seed!r}") from None


def _elements(raw: Any) -> dict[str, float]:
    """A file's elements as numbers (`Feel` says which there are, and how far they go)."""
    if raw and not isinstance(raw, Mapping):
        raise ScoreError(f"elements: a mapping ({{vibrato: 0.3}}), not {raw!r}")
    return {str(k): _amount(v, f"elements: {k} is a number 0..1") for k, v in (raw or {}).items()}


def _sections(rows: Any) -> list[dict[str, Any]] | None:
    """A file's sections, each looked over."""
    if rows is None:
        return None
    if not isinstance(rows, (list, tuple)):
        raise ScoreError(f"sections: a list of {{from: beat, to: beat, kind: soft | mid | out}}, not {rows!r}")
    for s in rows:
        if not isinstance(s, Mapping) or "from" not in s or "to" not in s:
            raise ScoreError(f"sections: each is {{from: beat, to: beat, kind: soft | mid | out}}, not {s!r}")
        if s.get("kind", "mid") not in ("soft", "mid", "out"):
            raise ScoreError(f"sections: kind is soft, mid or out, not {s.get('kind')!r}")
        for k, v in s.items():
            if k in ELEMENTS:
                _element(k, v)
            elif k == "rough_type":
                _kind(v)
            elif k in ("from", "to", "level", "scale"):
                _amount(v, f"sections: {k} is a number")
            elif k != "kind":
                raise ScoreError(f"sections: unknown setting {k!r} (from, to, kind, level, scale, an element)")
    return [dict(s) for s in rows]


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
    # the voice's options a style asks for (`sing_options`); `score` keeps them too (its meta's `style_options`)
    options: dict[str, float] = field(default_factory=dict)
    made_for: dict[str, Any] = field(default_factory=dict)  # at revision 2: the voice it was decided for

    @property
    def rev(self) -> int:
        """The engine's revision that made it."""
        return self.feel.rev if self.feel is not None else 1

    def sing_options(self, options: SingOptions | None = None) -> SingOptions | None:
        """These options with the ones the style asks for where they leave the voice's own (at revision 1, and for a
        style that asks for none: these options). For singing the performed score with `feel="plain"`; `Voice.sing`
        and `Voice.plan` do it themselves when they perform."""
        from .options import SingOptions

        opts = options or SingOptions()
        ask = {k: v for k, v in self.options.items() if getattr(opts, k) is None}
        return opts.replace(**ask) if ask else options

    @property
    def line(self) -> str:
        """One line for the person singing: what was chosen and how to change it."""
        if self.chosen and self.manner == "plain":
            return f"feel: plain ({self.chosen}); --feel NAME sings it in a manner"
        said = f"{self.manner}{f'@{self.rev}' if self.rev > 1 else ''} at {self.strength:g}"
        parts = len(self.sections)
        out = sum(s["kind"] == "out" for s in self.sections)
        shape = f"{parts} sections, {out} sung out" if parts > 1 else "one section"
        why = f"chosen from the song: {self.chosen}; " if self.chosen else ""
        why += f"following {self.followed}; " if self.followed else ""
        return (
            f"feel: {said} ({why}{shape}, {len(self.notes)} notes shaped); --feel plain sings the voice alone, "
            "--explain writes every choice to edit"
        )

    def set_by_hand(self) -> dict[str, Any]:
        """At revision 2, what a person set for the whole song or a part of it: the note lines of a feel file were
        chosen with it, so they are read back as the engine's own (`_pins`)."""
        if self.rev == 1 or self.feel is None:
            return {}
        said = {"elements": self.feel.elements, "rough_type": self.feel.rough_type}
        parts = {} if self.feel.sections is None else {"sections": self.feel.sections}
        return copy.deepcopy({**{k: v for k, v in said.items() if v}, **parts})

    def as_mapping(self) -> dict[str, Any]:
        """What a feel file holds."""
        said: dict[str, Any] = {} if self.rev == 1 else {"rev": self.rev}
        if self.feel is not None and self.feel.style:
            said["style"] = self.feel.style
        follow = {"follow": str(self.feel.follow)} if self.feel is not None and self.feel.follow else {}
        return {
            "feel": self.manner,
            "strength": self.strength,
            **said,
            "seed": self.seed,
            **follow,
            "elements": dict(self.elements),
            "rough_type": self.rough_type,
            "sections": [dict(s) for s in self.sections],
            "notes": [dict(n) for n in self.notes],
            "engine": {
                **{"feel": self.manner, "strength": self.strength, "seed": self.seed, **said, **self.made_for},
                **self.set_by_hand(),
            },
        }

    def explain(self) -> str:
        """The feel file's text: the manner and the elements, the sections, the notes that were touched."""
        m, styled = self.as_mapping(), self.rev >= styles.REV

        def flow(d: Mapping[str, Any]) -> str:
            return _text(d, quote=styled)

        why = f"   # chosen from the song: {self.chosen}" if self.chosen else ""
        lines = [
            "# How this song was sung (hinase_toki.perform). Change what you care about and sing it again with",
            "#   toki sing SCORE -o OUT.wav --feel THIS_FILE",
            "# (docs/performance.md says what every line means.)",
            "# A line you change is used as you wrote it. A line you leave follows the manner and the strength at",
            "# the top. A line you take out is decided by the engine again. Manners: " + ", ".join(MANNERS) + ".",
            f"feel: {self.manner}{why}",
            f"strength: {_number(self.strength, styled)}   # 0..1 over every element",
            *([f"rev: {self.rev}   # the engine's revision: at 2 the manner is a style"] if "rev" in m else []),
            *([f"style: {flow(m['style'])}   # laid over the named style"] if "style" in m else []),
            f"seed: {self.seed}",
            *([f"follow: {_text(m['follow'], quote=True)}   # whose scoops are copied"] if "follow" in m else []),
            "elements:   # each 0..1 (breath: 0 none, 0.5 as the voice breathes by itself)",
            *(f"  {k}: {self.elements[k]:g}" for k in ELEMENTS),
            f"rough_type: {self.rough_type}   # {', '.join(_rough.TYPES)}",
            "sections:   # the song's parts, in beats; level in dB; scale: how much of the manner the part gets;",
            "            # a part may set any element or rough_type of its own",
            *(f"  - {flow(s)}" for s in m["sections"]),
            "notes:   # the notes that were shaped (beat: where the note starts in the score): late ms, scoop and",
            "         # fall in semitones, fade and dyn in dB, vib depth in semitones, rough 0..1",
            *(["         # (drop, ovs and cents in cents, scoop_ms, drop_ms and on in ms)"] if "rev" in m else []),
            *(f"  - {flow(n)}" for n in m["notes"]),
            f"engine: {flow(m['engine'])}   # what the lines above were made from: leave it",
        ]
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> Path:
        """Writes the feel file (`toki sing --explain` writes it next to the song)."""
        p = Path(path)
        p.write_text(self.explain(), encoding="utf-8")
        return p


def _number(v: float, exact: bool) -> str:
    """A number in a feel file: in six digits, or (exact) in as many as it takes to read back as the same number."""
    short = f"{v:g}"
    if not exact:
        return short
    text = short if float(short) == v else repr(float(v))
    return text.replace("e", ".0e") if "e" in text and "." not in text else text  # YAML reads 1e-05 as a word


def _text(v: Any, *, quote: bool = False, key: bool = False) -> str:
    """A value as a feel file writes it, in one line. quote: any text YAML would not read back as the same text is
    quoted, and numbers are exact (revision 2, whose file holds a voice's name and what a person set; the file of
    revision 1 is written as it always was, but for its places in the song: `BEATS`). key: it is a mapping's key."""
    if isinstance(v, Mapping):
        rows = (
            (_text(k, quote=quote, key=True), _number(x, True) if k in BEATS and isinstance(x, float) else
             _text(x, quote=quote))
            for k, x in v.items()
        )  # fmt: skip
        return "{" + ", ".join(f"{k}: {x}" for k, x in rows) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_text(x, quote=quote) for x in v) + "]"
    if v is None:
        return "null"
    if isinstance(v, float):
        return _number(v, quote)
    if quote and isinstance(v, str):
        return _quoted(v, key)
    if isinstance(v, str) and (not v or v[0] in "-?:,[]{}#&*!|>'\"%@`" or ": " in v or v.strip() != v):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return str(v)


@lru_cache(maxsize=4096)
def _quoted(text: str, key: bool) -> str:
    """Text as YAML reads it back inside {}: bare where that is the same text, else in quotes."""
    import yaml

    from . import _yaml

    try:
        got = _yaml.load(f"{{{text}: 0}}" if key else f"{{a: {text}}}")
    except yaml.YAMLError:
        got = None
    if got == ({text: 0} if key else {"a": text}):
        return text
    return str(yaml.safe_dump(text, default_style='"', allow_unicode=True, width=float("inf"))).rstrip("\n")


def _draw(seed: int, place: int, tag: str) -> float:
    """-1..1, the same for the same (seed, place, tag) whatever was drawn before."""
    h = hashlib.blake2b(f"{seed}:{place}:{tag}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**63 - 1.0


def _sung(n: Note) -> bool:
    return n.midi is not None and n.lyric not in ("", "AP")


def eased(level: float, knee: float) -> float:
    """A level (dB) as it is asked for at revision 2: what lies over `knee` eased toward `ROOM` dB over it."""
    over = level - knee
    return level if over <= 0 else knee + ROOM * float(np.tanh(over / ROOM))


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
    singer: styles.Singer | None = None,
) -> Performance:
    """The score performed (a new Score; the one given is not changed) and what was decided.

    feel: None (`DEFAULT`, exact; a score that carries its own expression is sung as written), "auto" (the manner
    chosen from the song), a name, "name:strength", a .feel.yaml file, a mapping or a `Feel`. seed: what the small
    differences are drawn from when the feel names none (default 1). controls: what the voice takes
    (`voice.info.controls`); without it only what every voice takes is written. tension: the voice's own `per_db`,
    `over`, `under` and `slew` (toki.json; see `TENSION`, `TENSION_SLEW`), each in place of the engine's. breaths:
    where the voice will breathe (`SingOptions.breaths`): with "score" the breath element shapes the breaths the
    score writes, over their whole length, not the engine's own. singer: at revision 2, the voice a style is sung
    by."""
    want = Feel.parse(feel)
    if (
        want.unsaid and score.tempo is not None and choose(score)[0] == "plain"
    ):  # drawn by hand: not for a default to straighten
        want = replace(want, manner=None, rev=1, unsaid=False)
    use = want.seed if want.seed is not None else seed if seed is not None else 1
    if want.base is not None:  # a file: the lines that still say what the engine chose are the engine's
        was, sung_by = _made_from(want.base, use, controls)
        seeded, who = int(want.base.get("seed", use)), _singer_of(want.base)
        base = _run(score, was, seeded, sung_by, tension, breaths, who)
        others: list[Performance] = []
        if want.rev >= styles.REV and any(n.expr for n in score):
            others.append(_unowned(score, lambda s: _run(s, was, seeded, sung_by, tension, breaths, who)))
        if was.rev < styles.REV <= want.rev:  # its `engine:` line does not say what a person had set: the file does
            was, base, more = _set_before(
                score, want, base, was, lambda f: _run(score, f, seeded, sung_by, tension, breaths, who)
            )
            others += more
        want = _pins(want, base, was, others)
    done = _run(score, want, int(use), controls, tension, breaths, singer)
    if want.follow:
        done = _follow(done, want.follow)
    return done


def _made_from(
    base: Mapping[str, Any], seed: int, controls: Collection[str] | None
) -> tuple[Feel, Collection[str] | None]:
    """What a feel file's `engine:` line says its lines were made from: the feel, and the controls of the voice it
    was for (at revision 2 some lines depend on whether it takes tension)."""
    was = Feel(
        base.get("feel"), base.get("strength"), seed=base.get("seed", seed), rev=base.get("rev", 1),
        style=base.get("style"),
    )  # fmt: skip
    if was.rev > 1:  # (revision 1 writes no more than that)
        was = replace(
            was, elements=_elements(base.get("elements")), rough_type=base.get("rough_type"),
            sections=_sections(base.get("sections")),
        )  # fmt: skip
    if was.rev > 1 and "ten" in base:
        others = {c for c in controls or () if c not in ("ten", "tension")}
        controls = {*others, "ten", "tension"} if base["ten"] else others
    return was, controls


def _singer_of(base: Mapping[str, Any]) -> styles.Singer:
    return styles.Singer(name=str(base.get("voice", "")), openutau=bool(base.get("openutau", False)))


def _unowned(score: Score, run: Callable[[Score], Performance]) -> Performance:
    """What the engine chooses of the keys the notes' own expression leaves out (`_Engine.left_free`), were it not
    there. A file written before the score had it lists them: they are the engine's still, and the score wins."""
    done, at, own = run(score._with(n.replace(**dict.fromkeys(n.expr)) for n in score)), 0.0, {}
    for n in score:
        own[round(at, 4)] = {"beat", *n.expr, *(k for key in n.expr for k in BESIDE.get(key, ()))}
        at += n.beats
    done.notes = [{k: v for k, v in line.items() if k in own[line["beat"]]} for line in done.notes]
    return done


def _set_before(
    score: Score, want: Feel, base: Performance, was: Feel, run: Callable[[Feel], Performance]
) -> tuple[Feel, Performance, list[Performance]]:
    """What a person had set in a file of revision 1 that is now sung at revision 2, taken from its elements, rough
    voice and sections where the engine's own (base) differ; the performance made with them; and others the file may
    come from (made before they were set; with a note on a part's edge in the part before): the note lines that say
    what one of them says are the engine's."""
    first, others = was, [base]
    was = replace(
        was, elements={k: v for k, v in want.elements.items() if abs(v - base.elements.get(k, -1.0)) > 1e-9},
        rough_type=want.rough_type if want.rough_type != base.rough_type else None,
    )  # fmt: skip
    more = run(was)
    if want.sections is None:
        return was, more, others
    starts = np.cumsum([0.0, *(n.beats for n in score)])

    def exact(beat: float) -> float:
        """The beat a file's four digits stand for: revision 1 takes a part's edges to the last digit."""
        near = float(starts[np.argmin(np.abs(starts - beat))])
        return near if abs(near - beat) < NEAR else beat

    rows = [{**s, "from": exact(float(s["from"])), "to": exact(float(s["to"]))} for s in want.sections]
    # what the engine lists of a part by itself: its place, its kind and what it chose for it (level, scale)
    bare = [{k: v for k, v in s.items() if k not in ("level", "scale")} for s in rows]
    if [{**s, "from": round(s["from"], 4), "to": round(s["to"], 4)} for s in bare] != [
        {k: s[k] for k in ("from", "to", "kind")} for s in more.sections
    ]:
        was = replace(was, sections=bare)
        more = run(was)
        others.append(run(replace(first, sections=bare)))
    listed = _by_start(want.sections, more, others)
    said = [
        {k: v for k, v in s.items() if k in b or all(x.get(round(s["from"], 4), {}).get(k) != v for x in listed)}
        for s, b in zip(rows, bare)
    ]
    if said != bare:  # a level or a scale of its own
        was = replace(was, sections=said)
        more = run(was)
    if was.sections is None:
        return was, more, others
    over = [{**s, "from": s["from"] + 1e-9 if s["from"] else 0.0, "to": s["to"] + 1e-9} for s in was.sections]
    return was, more, [*others, run(replace(was, sections=over))]


def _by_start(
    said: list[dict[str, Any]], base: Performance, others: Sequence[Performance]
) -> list[dict[float, dict[str, Any]]]:
    """The parts, by their start, a file's sections (said) are held against: those of base, and of any other the file
    has every level and scale of (one level that happens to be another's is a person's)."""
    out = [{round(float(s["from"]), 4): s for s in done.sections} for done in (base, *others)]
    keys = [(round(float(s["from"]), 4), k, s[k]) for s in said for k in ("level", "scale") if k in s]
    return [x for i, x in enumerate(out) if not i or all(x.get(at, {}).get(k) == v for at, k, v in keys)]


def _pins(want: Feel, base: Performance, was: Feel, others: Sequence[Performance] = ()) -> Feel:
    """The feel with only what differs from the engine's own choices (base) left in it, and what a person had set
    before those were made (was). others: more choices the engine may have made (`_set_before`)."""
    elements = {
        k: v for k, v in want.elements.items() if k in was.elements or abs(v - base.elements.get(k, -1.0)) > 1e-9
    }
    kind = want.rough_type if was.rough_type or want.rough_type != base.rough_type else None
    rows: list[dict[str, Any]] | None = None
    if want.sections is not None:
        same = [(s["from"], s["to"], s.get("kind", "mid")) for s in want.sections] == [
            (s["from"], s["to"], s["kind"]) for s in base.sections
        ]
        by_start = _by_start(want.sections, base, others)
        by_hand = {round(float(s["from"]), 4): s for s in was.sections or []}
        rows = []
        for s in want.sections:
            at = round(float(s["from"]), 4)
            own = {"from", "to", "kind", *by_hand.get(at, {})}
            kept = {k: v for k, v in s.items() if k in own or all(x.get(at, {}).get(k) != v for x in by_start)}
            rows.append(kept)
        if was.sections is None and same and all(set(r) <= {"from", "to", "kind"} for r in rows):
            rows = None
    by_beat = [{round(float(n["beat"]), 4): n for n in done.notes} for done in (base, *others)]
    notes = []
    for n in want.notes:
        lines = [by.get(round(float(n["beat"]), 4), {}) for by in by_beat]
        kept = {k: v for k, v in n.items() if k not in ("beat", "lyric") and all(x.get(k) != v for x in lines)}
        for gesture, length in LENGTH_OF.items() if want.rev >= styles.REV else ():
            if gesture in kept and length in n:  # a gesture changed: the length on its line is the person's as well
                kept[length] = n[length]
        if want.rev >= styles.REV and n.get("vib") == 0 and set(SHAKEN) & set(kept):
            kept["vib"] = n["vib"]  # straight beside a vibrato's shape: said, not left to the engine (_Engine.shaken)
        if kept:
            notes.append({"beat": n["beat"], **kept})
    return Feel(
        want.manner, want.strength, elements, kind, rows, notes, want.seed, want.follow, rev=want.rev, style=want.style
    )


def _run(
    score: Score,
    want: Feel,
    seed: int,
    controls: Collection[str] | None,
    tension: Mapping[str, float] | None = None,
    breaths: str = "auto",
    singer: styles.Singer | None = None,
) -> Performance:
    if score.tempo is None:  # nothing can be timed: left as it came (singing it says that it has no tempo)
        return Performance(score._with(list(score)), "plain", 0.0, "the score has no tempo", {}, "hoarse", [], [], seed)
    return _Engine(score, want, seed, controls, tension, breaths, singer).run()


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
        singer: styles.Singer | None = None,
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
        self.singer = singer or styles.Singer()
        self.style: dict[str, Any] | None = None  # at revision 2: the style as this voice sings it
        if want.rev >= styles.REV and self.manner in styles.STYLES:
            self.style = styles.resolved(self.manner, want.style, self.singer)
        self.tense = controls is not None and "ten" in controls and not self.singer.openutau  # it takes `ten`
        self.m = MANNERS[self.manner] if self.style is None else _manner_of(self.style)
        # what the named style has of each element by itself: what an element laid over it is a share of
        self.full = self.m if self.style is None else _manner_of(styles.get(self.manner))
        self.spreads: str | None = None  # the only kind of rough voice its `spread` is for (None: any)
        if self.style is not None and not MANNERS[str(self.style["base"])].get("spread"):
            if "spread" not in styles.laid(want.style, self.singer).get("rough", {}):
                self.spreads = str(_manner_of(styles.resolved(self.manner, None, self.singer))["rough_type"])
        self.elements = {k: round(float(self.m[k]) * (1.0 if k == "breath" else self.strength), 3) for k in ELEMENTS}
        self.elements.update({k: round(float(v), 3) for k, v in want.elements.items()})
        self.kind = want.rough_type or str(self.m["rough_type"])
        self.parts: list[dict[str, Any]] = []
        self.lines: list[list[int]] = []
        self.pins: dict[float, dict[str, Any]] = {}
        self.middle = 0.0
        self.set_level: list[bool] = []  # whether a person set the level a part has, or what it is made from
        self.gets: list[float] = []  # how much of a style's model and tone each part gets

    def length(self, i: int) -> float:
        """Row i's length in seconds. At revision 2 to the microsecond: the times are sums, and equal notes must fall
        on the same side of a length a style names (a quarter at 100 bpm is 0.6 s, wherever in the song it is)."""
        dur = self.when[i + 1] - self.when[i]
        return dur if self.style is None else round(dur, 6)

    # ---- the song's parts
    def find_parts(self) -> None:
        want, m = self.want, self.m
        wide = float(self.style.get("level", {}).get("range", 1.0)) if self.style is not None else 1.0
        if want.sections is not None:
            parts = [dict(s) for s in sorted(want.sections, key=lambda s: float(s["from"]))]
            for s in parts:
                s["from"], s["to"], s["kind"] = float(s["from"]), float(s["to"]), s.get("kind", "mid")
                self.set_level.append("level" in s or "dynamics" in s or "dynamics" in want.elements)
        else:
            # (revision 2: a rest just as long as the least one between two lines is one, wherever it stands)
            found = sections(self.score, gap=0.25 if self.style is None else 0.25 - 1e-6)
            parts = [{"from": a, "to": e, "kind": k} for a, e, k in found]
            self.set_level = ["dynamics" in want.elements] * len(parts)
        if self.style is not None:  # as a feel file writes them: read back, a part starts and ends where it did
            for s in parts:
                s["from"], s["to"] = round(s["from"], 4), round(s["to"], 4)
        outs = [i for i, s in enumerate(parts) if s["kind"] == "out"]
        alone = len(parts) == 1  # one part: nothing held back, nothing let out
        for i, s in enumerate(parts):
            rank = "last" if s["kind"] == "out" and len(outs) > 1 and i == outs[-1] else s["kind"]
            s.setdefault("scale", 1.0 if alone else SCALE[rank])
            dyn = float(s.get("dynamics", self.elements["dynamics"]))
            level = float(m.get("level", 0.0)) * self.strength + (
                0.0 if alone else LEVEL[rank] * wide * min(dyn, PLAN_MOST)
            )
            s.setdefault("level", round(level, 1))
            self.gets.append(self.share_of(rank, alone, float(s["scale"])))
        self.parts = parts
        # the level a note's tone is told from: brighter over it, darker under it
        self.middle = float(m.get("level", 0.0)) * self.strength + (
            0.0 if alone else LEVEL["mid"] * wide * min(self.elements["dynamics"], PLAN_MOST)
        )

    def part(self, beat: float) -> dict[str, Any]:
        near = 0.0 if self.style is None else NEAR  # (revision 1 takes them to the last digit)
        for s in self.parts:
            if s["from"] - near <= beat < s["to"] - near:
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
        beats = [round(float(n["beat"]), 4) for n in self.want.notes]
        for beat in sorted({b for b in beats if beats.count(b) > 1}):
            log.warning("feel notes: more than one line for beat %g: only the last is used", beat)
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
            line = _Line(self, ln, high) if self.style is None else _StyledLine(self, ln, high)
            for k, i in enumerate(ln):
                got = {
                    **line.late(k),
                    **line.entry(k),
                    **line.release(k),
                    **line.vib(k),
                    **line.dyn(k),
                    **line.rough(k),
                }
                if got.get("vib") == 0 and self.shaken(i):
                    del got["vib"]
                if got:
                    auto[i] = got
        for i, b in enumerate(self.starts[:-1]):  # a person's lines over the engine's
            mine = self.pins.get(round(b, 4))
            if mine and _sung(self.rows[i]):
                auto[i] = {**auto.get(i, {}), **mine}
        return auto

    def shaken(self, i: int) -> bool:
        """Whether a style's "straight" is not for row i: a person shaped a vibrato on it without saying how deep, so
        the voice's own is meant. Unless they asked for none, in the whole song or in this part of it."""
        beat = self.starts[i]
        if self.style is None or not set(SHAKEN) & {*self.rows[i].expr, *self.pins.get(round(beat, 4), {})}:
            return False
        said = "vibrato" in self.want.elements or "vibrato" in self.part(beat)
        return not (said and self.amount("vibrato", beat) == 0)

    # ---- written into the score
    def expression(self, i: int, got: Mapping[str, Any], asked: Mapping[str, Any]) -> dict[str, float]:
        """What row i gets written on it: the choices (got) that the note's own expression leaves free."""
        n, beat, dur = self.rows[i], self.starts[i], self.length(i)
        own, s = set(n.expr), self.part(beat)
        new: dict[str, float] = {}
        for key in ("scoop", "fall", "vib", "rough"):
            if key in got and (key not in own or key in asked):
                new[key] = float(got[key])
        free = "rough_type" not in own  # to give it the kind the song is sung in
        # (revision 1 gives it over the score's own where it adds the rough; revision 2 does not)
        over = free or self.style is None or "rough_type" in asked
        if (new.get("rough") and over) or (free and n.expr.get("rough")):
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
        if self.style is not None:
            if "drop" in own | set(asked) and "fall" not in asked:  # it lets go as the person wrote
                new.pop("fall", None)
            new.update(self.gestures(i, got, own, asked, new))
            new.update(self.styled(i, float(got.get("dyn", 0.0)), own, asked))
        elif "dyn" not in own:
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
        beat, dur = self.starts[i], self.length(i)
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

    # ---- at revision 2: the style
    def share_of(self, rank: str, alone: bool, scale: float) -> float:
        """How much of the style's model and tone a part gets: the style's `parts` (a song of one part: all of it),
        more or less as the part's own `scale` is over or under what such a part has by itself."""
        if self.style is None or alone:
            return scale
        return float(self.style.get("parts", {}).get(rank, SCALE[rank])) * scale / SCALE[rank]

    def gotten(self, beat: float) -> float:
        """How much of the style's model and tone a note at this beat gets: the strength times its part's share."""
        s = self.part(beat)
        return self.strength * next((g for g, p in zip(self.gets, self.parts) if p is s), 1.0)

    def asks(self, name: str, beat: float) -> bool:
        """Whether a person set this element, in the whole song (also laid over the style) or in this part of it."""
        laid = (self.want.style or {}).get("elements", {})
        return name in self.want.elements or name in laid or name in self.part(beat)

    def of_style(self, name: str, beat: float) -> float:
        """An element at a beat as a share of what the named style has of it at strength 1 (1: the style's numbers as
        they are; an element set by a person, with `--set` or laid over the style, more or less than that). An
        element the style has none of: the element itself."""
        full = float(self.full[name])
        return self.amount(name, beat) / full if full else self.amount(name, beat)

    def block(self, name: str, inner: str | None = None) -> dict[str, Any]:
        """A block of the style (pitch's: `inner`), {} where it has none."""
        got = (self.style or {}).get(name, {})
        if inner is not None:
            got = got.get(inner, {})
        return dict(got)

    def gestures(
        self, i: int, got: Mapping[str, Any], own: set[str], asked: Mapping[str, Any], new: Mapping[str, float]
    ) -> dict[str, float]:
        """The style's own note keys (`STYLE_KEYS`) as chosen, but for what goes with a gesture the person wrote: a
        note with a scoop, a fall or a drop of its own gets none of the style's, and its own rough is not cut to the
        style's length; and the vibrato's shape."""
        gone = own | set(asked)
        out = {k: float(got[k]) for k in STYLE_KEYS if k in got and k not in own}
        for theirs, ours in BESIDE.items():
            if theirs in gone and theirs != "drop":
                out = {k: v for k, v in out.items() if k not in ours or k in asked}
        if "drop" in gone and "drop" not in asked:
            out.pop("drop_ms", None)
        shape, dur = self.block("pitch", "vib"), self.length(i)
        said: dict[str, Any] = {
            **self.rows[i].expr,
            **asked,
        }  # the person's own: a start they wrote is the vibrato's start
        if "vib_delay" in said:
            shape.pop("at", None)
        if not new.get("vib") or not shape or "vib" in own:
            return out
        vib: dict[str, float] = {}
        if "rate" in shape:
            vib["vib_rate"] = round(float(shape["rate"]) + 0.35 * _draw(self.seed, i, "rate"), 2)
        if "delay" in shape:
            late = float(shape["delay"]) * (1.0 + 0.2 * _draw(self.seed, i, "share"))
            vib["vib_delay"] = round(min(late, 0.8 * dur), 3)
        for key, name in (("at", "vib_at"), ("grow", "vib_grow"), ("ramp", "vib_ramp"), ("lvib", "lvib")):
            if key in shape and shape[key] != {"grow": 1.0, "ramp": 1.0, "lvib": 0.0}.get(key):
                vib[name] = float(shape[key])
        at = dict(vib)
        at.update({k: float(said[k]) for k in ("vib_at", "vib_delay") if k in said})
        start = min(at["vib_at"] * dur if "vib_at" in at else at.get("vib_delay", 0.35 * dur), dur)
        vib.update(vib_in=round(0.4 * (dur - start), 3), vib_out=round(0.1 * (dur - start), 3))
        return {**out, **{k: v for k, v in vib.items() if k not in own}}

    def left_free(self, auto: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
        """The choices as a feel file lists them: at revision 2 without the ones a note's own expression left out, and
        what goes with those. Read back, they would be a person's lines, over the score."""
        if self.style is None:
            return auto
        out = {}
        for i, got in auto.items():
            own, asked = set(self.rows[i].expr), self.pins.get(round(self.starts[i], 4), {})
            said = own | set(asked)
            gone = own.union(*(BESIDE[k] for k in said if k in BESIDE)) - set(asked)
            if "drop" in asked and "fall" not in said:  # its length is the style's still (`gestures`)
                gone.discard("drop_ms")
            out[i] = {k: v for k, v in got.items() if k not in gone}
        return out

    def listed(self, auto: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        """The notes' lines of a feel file, with whatever else a person's line says of the note (its vib_rate, its
        br)."""
        keys = NOTE_KEYS if self.style is None else (*NOTE_KEYS, *STYLE_KEYS)
        out = []
        for i, got in sorted(self.left_free(auto).items()):
            line = {k: got[k] for k in keys if k in got}
            line.update({k: v for k, v in self.pins.get(round(self.starts[i], 4), {}).items() if k not in line})
            if line:
                out.append({"beat": round(self.starts[i], 4), "lyric": self.rows[i].lyric, **line})
        return out

    def styled(self, i: int, arc: float, own: set[str], asked: Collection[str] = ()) -> dict[str, float]:
        """`level` at revision 2: the note's level and how far the sung one is brought to it, what the model is told
        and the tone, each `amount x the style's value + slope x how far the note is over the song's middle level`,
        inside the style's limits. The level the engine chose is held to the room there is over the voice (`eased`);
        the tone goes on from there. A level the person wrote on the note is the level, and the dB they wrote on its
        line of a feel file are all added to its part's. What goes with a tone key
        (pres_hz with pres, keep with any of them) is written only where the style wrote that key (asked: what a
        feel file's line says of the note)."""
        beat, dur = self.starts[i], self.length(i)
        s, d, many = self.part(beat), self.amount("dynamics", beat), len(self.parts) > 1
        new: dict[str, float] = {"rev": float(styles.REV)}
        if "dyn" in own:
            level = float(self.rows[i].expr["dyn"])
            over = (level - self.middle) * self.strength
        else:
            rise = RISE * d * (beat - s["from"]) / max(s["to"] - s["from"], 1e-9) if many else 0.0
            level = float(s["level"]) + rise + arc  # the tone follows this; the level itself, what there is room for
            full = arc if "dyn" in asked else 0.0  # a person's dB are asked in full, whatever they lie over
            held = round(eased(level - full, max(0.0, float(s["level"]))) + full, 1)
            if held:
                new["dyn"] = held
            # what the engine chose is smaller at a lower strength; of what a person set, the tone follows as much less
            part = next((x for x, p in zip(self.set_level, self.parts) if p is s), False)
            line = "dyn" in asked or "dynamics" in s or "dynamics" in self.want.elements
            over = level - self.middle
            over -= (1.0 - self.strength) * ((float(s["level"]) - self.middle) * part + (rise + arc) * line)
        fit = round(float(self.block("level").get("fit", FIT_MOST)) * self.strength, 2)
        if d and fit:
            new["fit"] = fit
        amount = self.gotten(beat)
        tone, slope = self.block("tone"), self.block("slope")
        said = {k: amount * float(tone.get(k, 0.0)) for k in styles.TONE}
        most = styles.SLOPE_MOST
        for k, per in slope.items():
            said[k] += float(np.clip(float(per) * over, -most, most))
        said.update(self.told(amount, dur))
        if "ten" in said and not self.tense:
            said["press"] -= styles.TEN_TO_PRESS * abs(said.pop("ten"))
        # each key inside its own limit; what two of them do to one harmonic is held to 6 dB where it is made (_tone)
        new.update({k: round(v, 3 if k in ("gen", "vel") else 2) for k, v in _limits.clamp(said, total=None).items()})
        if "vel" in new and new["vel"] == 1.0:
            del new["vel"]
        mine = {k for k in styles.TONE if new.get(k) and k not in own and k not in asked}
        if "pres_hz" in tone and "pres" in mine:
            new["pres_hz"] = float(tone["pres_hz"])
        keep = float((self.style or {}).get("keep", 0.0))
        if keep and mine - {"sib"}:
            new["keep"] = keep
        exact = round(float((self.style or {}).get("exact", 0.0)) * self.strength, 2)
        if exact:
            new["exact"] = exact
            if self.rows[i].lyric in rules.DEVOICE:
                new.setdefault("voi", 0.0)  # said: the devoice rule leaves it voiced
        return {k: v for k, v in new.items() if k not in own and (v or k == "dyn" or (exact and k == "voi"))}

    def told(self, amount: float, dur: float) -> dict[str, float]:
        """What the model is told on a note of this length, as far as the voice takes it. A note of a quarter second
        or less keeps its breathiness, voicing and gender (the devoice rule's to whisper). Tension is a line's, not
        a note's (`settled`): every note gets it, so that a line of short and long notes has the style's own."""
        model, takes = self.block("model"), self.controls or ()
        out: dict[str, float] = {}
        if "vel" in takes and "vel" in model:
            out["vel"] = 1.0 + amount * (float(model["vel"]) - 1.0)
        if "ten" in model:
            out["ten"] = amount * float(model["ten"])
        if dur <= 0.25:
            return out
        for key in ("br", "voi", "gen"):
            if key in model and (key != "gen" or key in takes):
                out[key] = amount * float(model[key])
        return out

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
        beat, dur = self.starts[i], self.length(i)
        q = self.amount("diction", beat)
        more = self.gotten(beat) * float(self.block("model").get("vs", 0.0))  # a style's: added to the vowel's share
        more = _limits.clamp({"vs": more})["vs"]
        if not q and not more:
            return {}
        new: dict[str, float] = {}
        art = round(q * (0.6 + 0.4 * float(np.clip((SLOW - dur) / (SLOW - FAST), 0.0, 1.0))), 2)
        if q and self.style is not None:
            art = max(art, round(self.of_style("diction", beat) * float(self.block("level").get("art", 0.0)), 2))
        if art >= 0.05 and "art" not in own:
            new["art"] = min(art, 1.0) if self.style is not None else art
        if dur <= 0.25 and "vs" not in own and (q or self.singer.vowel_share is not None):
            new["vs"] = round((0.5 + 0.2 * q if q else float(self.singer.vowel_share or 0.0)) + more, 2)
        elif more and self.singer.vowel_share is not None and "vs" not in own:
            new["vs"] = round(self.singer.vowel_share + more, 2)
        return new

    def swell(self, i: int, last: bool) -> list[tuple[float, float]]:
        """Points (s, dB) of a held note's own shape: it starts under its level, swells past it and decays (a
        line's last note is left to its release)."""
        a, e, dur = self.when[i], self.when[i + 1], self.length(i)
        d = self.amount("dynamics", self.starts[i])
        if not d or dur < SWELL_FROM or "dyn" in self.rows[i].expr:
            return []
        size = d * min(1.0, (e - a) / 0.9)
        pts = [(a - 0.03, 0.0), (a + 0.01, -1.5 * size), (a + 0.4 * (e - a), 1.5 * size)]
        return pts + ([(e - 0.31, 0.0)] if last and dur > 0.6 else [(e - 0.01, -2.5 * size), (e + 0.03, 0.0)])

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
            follows = i and (_sung(rows[i - 1]) or self.style is not None)  # a style's line may start late as well
            if got.get("late") and follows and dur > 0:
                shift[i] = self.moved(i, float(got["late"]))
                touched.setdefault(i, {})["late"] = float(got["late"])
            if got.get("fade"):
                span, end = min(float(self.block("level").get("fade_s", 0.3)), 0.4 * dur), when[i + 1]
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
        listed = self.listed(auto)
        own = self.style is None and want.sections is not None  # revision 1 takes an edge to the last digit: a
        shown = [  # person's is written with every one
            {
                "from": s["from"] if own else round(s["from"], 4),
                "to": s["to"] if own else round(s["to"], 4),
                **{k: v for k, v in s.items() if k not in ("from", "to")},
            }
            for s in self.parts
        ]
        said = Feel(
            self.manner, self.strength, dict(want.elements), want.rough_type, want.sections, want.notes, self.seed,
            want.follow, rev=want.rev, style=want.style if self.style is not None else None,  # none: sung plain
        )  # fmt: skip
        plain = not touched and not points and not fades and not any(swells)
        return Performance(
            out, self.manner, self.strength, self.chosen, self.elements, self.kind, shown, listed, self.seed, pinned,
            touched, plain, said, options=self.options(out), made_for=self.made_for(),
        )  # fmt: skip

    def options(self, out: Score) -> dict[str, float]:
        """The voice's options the style asks for, under those a performance before this one left in the score. They
        are kept with the performed score (out): sung again as it is (feel plain), it is the same take."""
        mine = {k: float(v) for k, v in self.block("options").items()} if self.strength else {}
        mine.update(self.score.meta.get(styles.OPTIONS) or {})
        if mine:
            out.meta[styles.OPTIONS] = dict(mine)
        return mine

    def moved(self, i: int, ms: float) -> float:
        """The beats row i's start moves by when it is sung `ms` late."""
        return round(ms / 1000.0 * self.rows[i].beats / (self.when[i + 1] - self.when[i]), 6)

    def made_for(self) -> dict[str, Any]:
        """What a feel file's `engine:` line says of the voice, at revision 2."""
        if self.want.rev < styles.REV:
            return {}
        who = {"voice": self.singer.name} if self.singer.name else {}
        return {**who, "ten": self.tense, **({"openutau": True} if self.singer.openutau else {})}


class _Line:
    """One line (sung notes with nothing between them) and the rules that read a note's place in it."""

    def __init__(self, eng: _Engine, ln: list[int], high: int) -> None:
        self.eng, self.ln, self.high = eng, ln, high
        rows, when = eng.rows, eng.when
        self.mids = [int(rows[i].midi) for i in ln]  # type: ignore[arg-type]
        self.lo, self.hi = min(self.mids), max(self.mids)
        self.a, self.e = when[ln[0]], when[ln[-1] + 1]
        self.top = max(ln, key=lambda i: (int(rows[i].midi), eng.length(i)))  # type: ignore[arg-type]
        self.after = _rest_after(rows, when, ln[-1])
        self.before = _rest_before(rows, when, ln[0])
        self.shares: list[float] | None = None  # each note's share of the dynamics, once asked for

    def at(self, k: int) -> tuple[int, float, float, int]:
        """(row, beat, seconds, the leap into it in semitones) of the line's k-th note."""
        i = self.ln[k]
        return (
            i,
            self.eng.starts[i],
            self.eng.length(i),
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
        room = min(35.0, 1000 * 0.12 * min(dur, self.eng.length(i - 1)))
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

    def spread(self, kind: str) -> float:
        """How much of the rough voice the notes get where singers would not put it."""
        return float(self.eng.m.get("spread", 0.0))

    def rough(self, k: int) -> dict[str, Any]:
        """rough: where singers put it (a line's top note, a high note reached by a leap; fry at a line's ends)."""
        i, beat, dur, leap = self.at(k)
        eng = self.eng
        g, part = eng.amount("rough", beat), eng.part(beat)
        mine = str(part.get("rough_type", eng.kind))
        if not g or dur < 0.12:
            return {}
        spread = 1.0 if "rough" in part else self.spread(mine)
        if mine == "fry":
            placed = i in (self.ln[0], self.ln[-1]) and dur >= 0.25
        else:
            peak = i == self.top and (self.hi > self.lo or (len(self.ln) == 1 and dur >= 0.5))
            placed = dur >= 0.25 and (peak or (leap >= 5 and self.mids[k] >= self.high))
        rough = round(g * ((0.85 + 0.15 * self.u(k, "rough")) if placed else spread), 2)
        if rough < 0.02:
            return {}
        return {"rough": rough, **({"rough_type": mine} if mine != eng.kind else {})}


def _manner_of(style: Mapping[str, Any]) -> dict[str, Any]:
    """The manner a style is sung in: its base with the style's own elements, rough voice, level and vibrato."""
    m = {**MANNERS[style["base"]], **style.get("elements", {})}
    rough, vib = style.get("rough", {}), style.get("pitch", {}).get("vib", {})
    if vib.get("depth") and not m["vibrato"] and "vibrato" not in style.get("elements", {}):
        m["vibrato"] = 1.0  # a vibrato written for a style whose manner has none: sung as deep as it says
    return {
        **m,
        "level": style.get("level", {}).get("offset", 0.0),
        "rough": rough.get("amount", 0.0),
        "rough_type": rough.get("kind", m["rough_type"]),
        "spread": rough.get("spread", 0.0),
        "rate": vib.get("rate", m["rate"]),
        "held": vib.get("min_dur", m["held"]),
    }


class _StyledLine(_Line):
    """A line at revision 2: the same places as at revision 1, how often and how much from the style. A gesture's
    share grows and shrinks with its element (strength, section, `--set`), its size stays the style's: a scoop at
    half strength is as deep, and on half as many notes."""

    def __init__(self, eng: _Engine, ln: list[int], high: int) -> None:
        super().__init__(eng, ln, high)
        self.time = eng.block("time")
        self.rest = self.before  # as it is timed: what a late line adds to it is weighed against the phrases' edges
        self.before, self.after = round(self.before, 6), round(self.after, 6)  # as a note's length (_Engine.length)
        self.scooped = self._scoops()

    def _scoops(self) -> set[int]:
        """The notes of the line that are scooped into: as many as the style's share of them says (a line's part of
        a note is drawn), line starts first, then notes after a leap up, then the line's top, then any."""
        scoop = self.eng.block("pitch", "scoop")
        if "share" not in scoop:
            return set()
        n = len(self.ln)
        share = float(np.mean([self.eng.of_style("entry", self.eng.starts[i]) for i in self.ln]))
        count = int(min(1.0, float(scoop["share"]) * share) * n + 0.5 + 0.5 * self.u(0, "scoops"))

        def place(k: int) -> tuple[int, float]:
            i, _, _, leap = self.at(k)
            first = k == 0 and self.before >= 0.2
            return (0 if first else 1 if leap >= 3 else 2 if i == self.top else 3), self.u(k, "scoop at")

        room = sorted((k for k in range(n) if self.at(k)[2] >= 0.18), key=place)
        return set(room[:count])

    def late(self, k: int) -> dict[str, Any]:
        """timing: inside a line `late_mid` of it; and the line itself `late` ms late, unless the longer rest before
        it would be breathed in or end the phrase where the written one does not."""
        if k:
            mid = self.time.get("late_mid", styles.LATE_MID_TENSE if self.eng.tense else 1.0)
            by = round(super().late(k).get("late", 0) * float(mid))
            return {"late": by} if abs(by) >= 3 else {}
        i, beat, dur, _ = self.at(0)
        by = round(float(self.time.get("late", 0.0)) * self.eng.of_style("timing", beat))
        by = min(by, int(1000 * 0.12 * dur))
        if by < 3 or not i or dur <= 0:
            return {}
        # the rest before the line, in the beats the phrases are counted in (the first tempo's), by exactly what its
        # last row will grow by: that row alone and all the rests side by side (one silence, unless the score's own
        # breaths are sung). One that comes out on an edge is over it, and so is one written on it: the times are
        # sums, and a rest of a beat must not be under a beat or over it by where in the song it stands
        eng, eps, j = self.eng, 1e-5, i - 1
        while j and not _sung(eng.rows[j - 1]):
            j -= 1
        end, per = eng.score.time_at(eng.starts[i] + eng.moved(i, by)), eng.score.tempo_map[0][1] / 60
        rest, more = self.rest, by / 1000
        if any(rest + eps < edge <= rest + more + eps for edge in (0.25, CUT_PAUSE, 0.6)):
            return {}
        if any((eng.when[i] - a) * per + eps < 1.0 <= (end - a) * per + eps for a in (eng.when[i - 1], eng.when[j])):
            return {}
        return {"late": by}

    def entry(self, k: int) -> dict[str, Any]:
        eng, (_, beat, dur, leap) = self.eng, self.at(k)
        scoop, ovs, center = (eng.block("pitch", name) for name in ("scoop", "ovs", "center"))
        out: dict[str, Any] = {}
        if not scoop:
            out = super().entry(k)
        elif k in self.scooped:
            size = float(scoop.get("cents", 100.0)) * (1.0 + 0.15 * self.u(k, "scoop"))
            out = {"scoop": round(size / 100.0, 2)}
            if "ms" in scoop:
                out["scoop_ms"] = float(scoop["ms"])
        if ovs and "scoop" not in out and dur >= 0.18:
            way, least = ovs.get("way", "both"), float(ovs.get("leap", 4.0))
            asked = (leap >= least and way != "down") or (leap <= -least and way != "up")
            if asked and self.u(k, "ovs") < 2.0 * eng.of_style("entry", beat) - 1.0:
                out["ovs"] = float(ovs.get("cents", 0.0))
        on = min(60.0, float(self.time.get("on", 0.0)) * eng.strength)
        if k == 0 and self.before > 0 and on >= 5:
            out["on"] = round(on)
        if center and dur >= float(center.get("min_dur", 0.0)) and eng.strength:
            out["center"] = float(center.get("limit", 0.35))
        sharp = round(float(eng.block("pitch").get("sharp", 0.0)) * eng.strength)
        if sharp and self.ln[k] == self.top and self.hi > self.lo:
            out["cents"] = sharp
        return out

    def release(self, k: int) -> dict[str, Any]:
        eng, beat = self.eng, self.at(k)[1]
        out = super().release(k)
        if not out:
            return {}
        share, drop = eng.of_style("release", beat), eng.block("pitch", "drop")
        if "fade" in eng.block("level"):
            out["fade"] = round(float(eng.block("level")["fade"]) * share, 1)
        if drop:  # in place of the small fall of revision 1
            out.pop("fall", None)
            if self.u(k, "drop") < 2.0 * float(drop.get("share", 1.0)) * share - 1.0:
                out["drop"] = float(drop.get("cents", 200.0))
                out["drop_ms"] = float(drop.get("ms", 130.0))
        return out

    def vib(self, k: int) -> dict[str, Any]:
        """The style's vibrato on the notes it holds long enough; every other long note is sung straight (0), not
        with the voice's own late vibrato. At no strength the voice is left alone. Where a style has none (`depth` 0)
        and a person asks for the element, it is the manner's."""
        depth, (_, beat, dur, _) = self.eng.block("pitch", "vib").get("depth"), self.at(k)
        if not depth and self.eng.asks("vibrato", beat):
            depth = None
        if depth is None or not self.eng.amount("vibrato", beat):
            out = super().vib(k)
        else:  # whether there is one is asked of the style's own depth, not of a note's drawn share of it
            size = float(depth) * self.eng.of_style("vibrato", beat)
            held = dur >= float(self.eng.m["held"]) and size >= 0.03 - 1e-9
            out = {"vib": round(size * (1.0 + 0.15 * self.u(k, "depth")), 2)} if held else {}
        return {"vib": 0.0} if not out and dur >= STRAIGHT_FROM and self.eng.strength else out

    def arc(self, k: int) -> float:
        return super().arc(k) * float(self.eng.block("level").get("range", 1.0))

    def spread(self, kind: str) -> float:
        """The style's own, for the kind of rough voice it is written for (the air of `sweet` and `close` lies on
        every note). Another kind, chosen by a person, goes where singers put it, unless they said how far it
        spreads or the style's manner is rough all through (husky)."""
        return super().spread(kind) if self.eng.spreads is None or kind == self.eng.spreads else 0.0

    def rough(self, k: int) -> dict[str, Any]:
        out, span = super().rough(k), float(self.eng.block("rough").get("span", 0.0))
        return {**out, "rough_len": span} if out and span else out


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
    rows = list(score)
    for i, n in enumerate(notes):  # the person's scoop replaces the engine's guess; a scoop in the score stays
        if "scoop" in done.touched.get(i, {}) and "scoop" not in done.pinned.get(i, set()):
            n.expr.pop("scoop", None)
        for key in ("scoop_ms", "ovs"):  # a style's way into the note goes with it
            if key in done.touched.get(i, {}) and key not in done.pinned.get(i, set()):
                n.expr.pop(key, None)
                rows[i] = rows[i].replace(**{key: None})
                del done.touched[i][key]
    levels, _ = sy.follow(notes, beat, t, mm, db, shift)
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
