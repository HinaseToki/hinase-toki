"""The styles: a manner of hinase_toki.perform told in full, at revision 2 of the engine.

    from hinase_toki import perform, styles
    perform.perform(score, "shout@2")        # the style; "shout" alone is revision 1, as it always was
    styles.get("shout")                      # what it is made of
    styles.limits()                          # how far a style may go on a note, by key

A manner (`perform.MANNERS`) is the strength of eight elements. A style starts from one (`base`) and says besides
what is told to the model on every note (breathiness, tension, ...), how the sung tone is balanced (presence, a
pressed voice, ...), how wide the levels spread and which gestures are sung. It is used only when revision 2 is
asked for (`--feel shout@2`, `rev: 2` in a feel file).

The numbers started from published measures and estimates and were then set by the style bench (tools/style_bench.py)
on takes of two voices, Toki 1.5 and Toki 1.6, by small moves towards each style's targets. Most are met there, some
are not, and some only just (docs/style-meter.md, "What the styles read"). That is measured, not judged by ear: nobody
has listened to them yet, so nothing is said of how they sound, and they may still change.

No style writes `gen`: neither voice answers to it (0.2 moves no formant; docs/data/README.md). A style may still say
it, for a voice that does. Breathiness (`br`) past 4 dB added nothing either: the curve is then at the end of what the
voices were trained on, so a style that needs more air than that takes a little of the `breathy` rough voice.

One entry (every block may be left out; the numbers are those at strength 1):

  base      the manner whose element strengths it starts from
  about     a few words
  elements  element strengths of its own (`perform.ELEMENTS`). Laid over a style, one is read against what the named
            style has of it, as `--set` is: twice its vibrato is a vibrato twice the style's `depth`, twice its
            entry twice the `share` of scoops. rough is another name for the rough block's amount
  model     told to the model on a note: br, voi (dB), gen, ten (logit), vel (x), vs (added to the vowel's share)
  options   the voice's options, where the caller left them alone: attack (s). A performed score keeps them
  tone      made after singing (hinase_toki._tone): pres, press, asp, sib (dB), pres_hz (Hz)
  slope     pres, press, asp: dB more for every dB a note is asked over the song's middle level, 2 dB at most
  exact     0..1: sung exactly: the pitch straight on each note and stepping to the next, held vowels level, r, n
            and m a light tap, and no short syllable whispered (hinase_toki._exact, _pitch.exact_notes)
  keep      0..1: how much of the loudness the tone changes stays (0: as loud as it was sung)
  level     range: x on the song's plan and on the lines' arcs; fit: how far a note's level is brought to what was
            asked (0..1); offset: dB; fade, fade_s: a line end's fade (dB) and its length (s); art: the least a
            consonant is articulated (0..1)
  pitch     vib: depth (semitones each way; 0: none), rate (Hz), delay (s), min_dur (s), at (0..1), grow, ramp (x),
            lvib (dB); scoop: share of the notes, cents, ms; ovs: cents past the note after a leap of `leap`
            semitones `way` (down, up, both); drop: share of the line ends, cents, ms; center: limit (semitones),
            min_dur (s); sharp: cents on a line's top note
  time      late: ms a line starts late; late_mid: how much of the lateness inside a line is kept (0..1); on: ms a
            line's first vowel takes to rise
  rough     amount, kind, spread (0..1: how much of it the notes get that are not placed), span (s: only so long
            from a note's start; 0: all of it)
  parts     how much of model and tone the song's parts get: soft, mid, out, last
  mix       for the mix: ratio, follow. Kept with the style; nothing reads it yet
  targets   what a take is held against (toki style check and tools/style_bench.py, by the same numbers:
            docs/style-meter.md, "What the targets are read on"). crest_mix needs the [song] extra
  guards    what no take may lose for it: cer, pitch_cents, mos
  per_voice, openutau   blocks laid over these for one voice (by its name), and for `toki bake`

What a style writes on a note stays inside `limits()`; what a person wrote always wins and is never cut.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import _limits, _rough
from .errors import ScoreError

__all__ = ["REV", "STYLES", "Singer", "get", "limits", "validate"]

REV = 2  # the engine's revision that sings the styles
# dB of `press` a unit of `ten` under 0 becomes on a voice that takes no tension (Toki 1.5, every bake): not
# measured yet, so nothing
TEN_TO_PRESS = 0.0
OPTIONS = "style_options"  # where a performed score keeps the options its style asked for (`Score.meta`)
SLOPE_MOST = 2.0  # dB a note's level moves its tone by at most
LATE_MID_TENSE = 0.3  # `late_mid` left out: on a voice with tension (timing costs it words); on others 1

MODEL = ("br", "voi", "gen", "ten", "vel", "vs")
TONE = ("pres", "press", "asp", "sib")
STAGE_B = ("body", "shine", "fmt", "drive", "atk")  # known, not made yet
_ELEMENTS = ("timing", "entry", "release", "vibrato", "dynamics", "breath", "rough", "diction")
_UNIT = (0.0, 1.0)
_TONE_RANGES = {**{k: _limits.STYLE[k] for k in TONE}, "pres_hz": (2600.0, 3800.0)}
# block -> what it holds: a (lowest, highest) for a number, the words allowed, or a block of the same
_BLOCKS: dict[str, Any] = {
    "elements": dict.fromkeys(_ELEMENTS, _UNIT),
    "model": {k: _limits.STYLE[k] for k in MODEL},
    "options": {"attack": (0.02, 0.5)},
    "tone": _TONE_RANGES,
    "slope": dict.fromkeys(("pres", "press", "asp"), (-1.0, 1.0)),
    "keep": _UNIT,
    "exact": _UNIT,
    "level": {
        "range": (0.0, 2.0),
        "fit": _UNIT,
        "offset": (-12.0, 6.0),
        "fade": (0.0, 24.0),
        "fade_s": (0.02, 1.0),
        "art": _UNIT,
    },
    "pitch": {
        "vib": {
            "depth": (0.0, 2.0),
            "rate": (3.0, 9.0),
            "delay": (0.0, 3.0),
            "min_dur": (0.1, 5.0),
            "at": _UNIT,
            "grow": (0.0, 4.0),
            "ramp": (0.5, 2.0),
            "lvib": (0.0, 6.0),
        },
        "scoop": {"share": _UNIT, "cents": (0.0, 400.0), "ms": (30.0, 400.0)},
        "ovs": {"cents": (0.0, 200.0), "leap": (1.0, 24.0), "way": ("down", "up", "both")},
        "drop": {"share": _UNIT, "cents": (0.0, 1200.0), "ms": (30.0, 600.0)},
        "center": {"limit": (0.0, 2.0), "min_dur": (0.0, 5.0)},
        "sharp": (-50.0, 50.0),
    },
    "time": {"late": (0.0, 100.0), "late_mid": _UNIT, "on": (0.0, 60.0)},
    "rough": {"amount": _UNIT, "kind": _rough.TYPES, "spread": _UNIT, "span": (0.0, 5.0)},
    "parts": dict.fromkeys(("soft", "mid", "out", "last"), (0.0, 1.5)),
    "mix": {"ratio": (1.0, 10.0), "follow": _UNIT},
    "guards": {"cer": _UNIT, "pitch_cents": (0.0, 1200.0), "mos": (0.0, 5.0)},
}
_OVER = tuple(k for k in _BLOCKS if k not in ("mix", "guards"))  # what per_voice and openutau may hold
BASES = ("close", "lead", "rock", "bright", "sweet", "clear", "husky", "shout")  # the manners a style starts from
_TARGET = ("measure", "min", "max", "must", "abs", "control", "guard")

_SLOPE = dict(pres=0.45, press=0.30, asp=-0.30)
_PARTS = dict(soft=0.6, mid=0.85, out=1.0, last=1.1)
_WHOLE = dict(soft=1.0, mid=1.0, out=1.0, last=1.0)  # a voice that is no less breathy in a verse
_GUARDS = dict(cer=0.09, pitch_cents=50, mos=None)  # mos None: the band of the calibration


def _t(measure: str, least: float | None = None, most: float | None = None, **more: Any) -> dict[str, Any]:
    """A target as the style bench reads it: the styled take less the plain one (abs=True: the take's own)."""
    return {
        "measure": measure,
        **({"min": least} if least is not None else {}),
        **({"max": most} if most is not None else {}),
        **more,
    }


STYLES: dict[str, dict[str, Any]] = {
    "lead": dict(
        base="lead",
        about="carrying the song: a little forward, a full vibrato on the held notes",
        model=dict(br=-0.5, voi=0.0, ten=0.0, vel=1.0, vs=0.0),
        tone=dict(pres=0.0, press=0.5, asp=-1.0, sib=-1.0),
        slope=_SLOPE,
        level=dict(range=0.5, fit=0.7, offset=0.0),
        pitch=dict(
            vib=dict(depth=0.34, rate=5.0, delay=0.35, min_dur=0.5, grow=1.3, ramp=1.1),
            scoop=dict(share=0.22, cents=100, ms=110),
            ovs=dict(cents=30, leap=4, way="down"),
        ),
        rough=dict(amount=0.06, kind="hoarse", spread=0.0),
        parts=_PARTS,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("vib_recall", 0.7, must=True),
            _t("vib_cents", 30, 50, must=True, abs=True, control="vib"),
            _t("vib_rate", 4.7, 5.6, must=True, abs=True, control="vib"),
            _t("level_range", 3.0, control="range"),
            _t("gesture.scoop.gain", 0.6, 1.2),
            _t("presence", -1.5, 1.5),
            _t("follows_res", most=1.5, abs=True, control="fit"),
        ],
        guards=_GUARDS,
    ),
    "sweet": dict(
        base="sweet",
        about="soft-edged: a slack, airy voice, scoops and fades",
        model=dict(br=3.0, voi=-1.0, ten=-2.0, vel=1.0, vs=0.0),
        tone=dict(pres=-1.5, press=-3.5, asp=3.0, sib=-2.0),
        slope=_SLOPE,
        level=dict(range=0.4, fit=0.7, offset=0.0, fade=6.0, fade_s=0.2),
        pitch=dict(
            vib=dict(depth=0.32, rate=4.9, delay=0.42),
            scoop=dict(share=0.35, cents=80, ms=160),
        ),
        time=dict(on=60),
        rough=dict(amount=0.2, kind="breathy", spread=1.0),
        parts=_PARTS,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("h1h2", 2.0, must=True, control="press"),
            _t("presence", -3.0, -1.5, control="pres"),
            _t("hnr", -6.0, -2.0, control="br"),
            _t("attack", 15, control="on"),
            _t("vib_rate", 4.6, 5.3, abs=True, control="vib"),
            _t("release_fade", 3.0, control="fade"),
        ],
        guards=_GUARDS,
        # its tension does part of the tone
        per_voice={"toki-1.6": dict(tone=dict(pres=-1.2, press=-2.0))},
    ),
    "bright": dict(
        base="bright",
        about="open and forward: little air, a quick shallow vibrato",
        model=dict(br=-0.5, voi=0.0, ten=0.0, vel=1.0, vs=0.0),
        tone=dict(pres=4.0, press=3.0, asp=-2.5, sib=-1.0),
        slope=_SLOPE,
        level=dict(range=0.3, fit=0.7, offset=0.0),
        pitch=dict(vib=dict(depth=0.28, rate=5.6), scoop=dict(share=0.15, cents=80, ms=90)),
        rough=dict(amount=0.0),
        parts=_PARTS,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("presence", 2.5, must=True, control="pres"),
            _t("h1h2", most=-2.0, control="press"),
            _t("noise_rel", most=-1.5, control="asp"),
            _t("sibilance", most=0.5, control="sib"),
            _t("vib_rate", 5.4, 6.0, abs=True, control="vib"),
        ],
        guards=_GUARDS,
    ),
    "rock": dict(
        base="rock",
        about="over a loud band: pressed and forward, a growl on the top notes, dropped line ends",
        elements=dict(dynamics=0.6),
        model=dict(br=-1.5, voi=0.0, ten=0.0, vel=1.15, vs=0.0),
        tone=dict(pres=4.0, press=4.0, asp=-1.0, sib=-2.0),
        slope=_SLOPE,
        level=dict(range=0.25, fit=0.85, offset=0.0),
        pitch=dict(
            vib=dict(depth=0.50, delay=0.45, min_dur=0.6),
            scoop=dict(share=0.25, cents=150, ms=110),
            drop=dict(share=1.0, cents=300, ms=200),
        ),
        rough=dict(amount=0.45, kind="growl", spread=0.0),
        parts=_PARTS,
        mix=dict(ratio=2.5, follow=0.6),
        targets=[
            _t("presence", 2.5, must=True, control="pres"),
            _t("sub", 10.0, must=True, control="rough"),
            _t("am_x", 3.0, must=True, control="rough"),  # the swing of the level, as a ratio to plain's
            _t("h1h2", most=-3.0, control="press"),
            _t("level_sd", most=3.0, abs=True, control="range"),
            _t("gesture.drop.gain", 0.6, 1.2),
            _t("hnr", -2.0, 2.0),
            # 2 dB under what rock at revision 1 reads after the mix (15.6). Not held against plain's: that sings a
            # flat score flat (12.3), and 2 dB under it is about the crest of a single note
            _t("crest_mix", most=13.5, abs=True, control="mix"),
        ],
        guards=_GUARDS,
    ),
    "shout": dict(
        base="shout",
        about="sung out hard: bright and forward, near one level",
        elements=dict(vibrato=0.25, dynamics=0.4),
        model=dict(br=0.0, voi=0.0, ten=0.0, vel=1.0, vs=0.05),
        options=dict(attack=0.05),
        tone=dict(pres=4.0, press=4.0, asp=-3.0, sib=-3.0),
        slope=_SLOPE,
        keep=0.5,
        level=dict(range=0.35, fit=0.9, offset=0.0),
        pitch=dict(
            vib=dict(depth=0.15, rate=5.4, delay=0.7, min_dur=0.8, grow=1.0, ramp=1.1, lvib=0.0),
            scoop=dict(share=0.20, cents=120, ms=90),
            drop=dict(share=1.0, cents=200, ms=120),
            sharp=15,
        ),
        time=dict(late=0, late_mid=0.0, on=0),
        rough=dict(amount=0.25, kind="hoarse", spread=0.0, span=0.0),
        parts=dict(soft=0.8, mid=0.95, out=1.0, last=1.1),
        mix=dict(ratio=2.5, follow=0.6),
        targets=[
            _t("presence", 3.0, must=True, control="pres"),
            # its own spread, not a share of plain's: on a score without dynamics plain has next to none (1.6-2.4 dB).
            # The 6 is no measured bar, only about what shout read when it was set (docs/data/styles_rev2.md)
            _t("level_range", most=6.0, must=True, abs=True, control="range"),
            _t("h1h2", most=-2.5, control="press"),
            # its own: plain's is at 13 to 17 ms, there is no 10 ms to take off. No control tried moves it on both
            # voices (the `attack` option is the pitch's): that is `atk`'s to do, which is not made yet (`STAGE_B`)
            _t("attack", most=15, abs=True, control="atk"),
            _t("hnr", 15.0, abs=True, control="rough"),
            _t("noise_rel", most=-2.0, control="asp"),
        ],
        guards=_GUARDS,
    ),
    "close": dict(
        base="close",
        about="at the ear: slack and airy, soft onsets, lines a little late",
        model=dict(br=4.0, voi=-1.0, ten=-3.0, vel=1.0, vs=0.0),
        tone=dict(pres=-4.0, press=-4.0, asp=5.0, sib=-3.0),
        slope=_SLOPE,
        level=dict(range=0.45, fit=0.7, offset=-0.3),  # at 0 one take on Toki 1.5 had the ceiling turn it down by 1 dB
        pitch=dict(vib=dict(depth=0.0)),  # straight: the voice's own late vibrato is left out too
        time=dict(late=20, on=60),
        rough=dict(amount=0.25, kind="breathy", spread=1.0),
        parts=_WHOLE,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("presence", most=-2.5, must=True, control="pres"),
            _t("h1h2", 3.0, must=True, control="press"),
            _t("hnr", -8.0, -4.0, control="br"),
            _t("vib_share", most=0.2, abs=True, control="vib"),
            _t("attack", 20, control="on"),
            _t("loudness", -3.0, -1.0, control="offset"),
        ],
        guards=_GUARDS,
        # its tension does part of the tone
        per_voice={"toki-1.6": dict(tone=dict(pres=-3.5, press=-2.0), rough=dict(amount=0.2))},
    ),
    "clear": dict(
        base="clear",
        about="every word plain: hardly any air, straight notes on the grid",
        elements=dict(timing=0.1),
        model=dict(br=-2.5, voi=0.0, ten=0.0, vel=1.0, vs=-0.04),
        tone=dict(pres=1.5, press=1.0, asp=-4.0, sib=0.0),
        slope=_SLOPE,
        level=dict(range=0.5, fit=0.7, offset=0.0, art=1.0),
        pitch=dict(scoop=dict(share=0.03), center=dict(limit=0.35, min_dur=0.25)),
        time=dict(late_mid=0.0),
        parts=_PARTS,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("vib_share", most=0.1, must=True, abs=True, control="vib"),
            _t("onset_sd", most=10, abs=True, control="timing"),
            _t("noise_rel", most=-2.0, control="asp"),
            _t("hnr", 2.0, control="asp"),
            # no more of them than plain has by itself; fewer is what it is for (planned: 0.05 either way)
            _t("scoop_share", most=0.05, control="scoop"),
        ],
        guards={**_GUARDS, "cer": 0.0},
    ),
    "exact": dict(  # no manner of revision 1 has this name: `exact` alone is the style
        base="clear",
        about="on the beat and on the note: a step from pitch to pitch, every syllable voiced, no breath",
        elements=dict(timing=0.0, entry=0.0, release=0.4, dynamics=0.6),
        model=dict(br=-2.5, voi=0.0, ten=0.0, vel=1.0, vs=-0.04),
        tone=dict(pres=1.5, press=1.0, asp=-4.0, sib=0.0),
        slope=_SLOPE,
        exact=1.0,
        level=dict(range=0.55, fit=1.0, offset=0.0, fade=5.0, fade_s=0.06, art=1.0),
        pitch=dict(drop=dict(share=0.0)),  # a line's end does not fall either
        time=dict(late_mid=0.0),
        parts=_PARTS,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("vib_share", most=0.1, must=True, abs=True, control="vib"),
            _t("onset_sd", most=10, abs=True, control="timing"),
            _t("noise_rel", most=-2.0, control="asp"),
            _t("hnr", 2.0, control="asp"),
            _t("scoop_share", most=0.05, control="scoop"),
        ],
        guards={**_GUARDS, "cer": 0.0},
    ),
    "husky": dict(
        base="husky",
        about="a breathy, hoarse voice on every note",
        model=dict(br=4.0, voi=-3.0, ten=-2.0, vel=1.0, vs=0.0),
        tone=dict(pres=-4.0, press=-4.0, asp=6.0, sib=-1.0),
        slope={**_SLOPE, "press": 0.0},
        level=dict(range=0.5, fit=0.7, offset=-0.5),
        pitch=dict(vib=dict(depth=0.35)),
        time=dict(on=45),
        rough=dict(amount=0.45, kind="hoarse", spread=1.0),
        parts=_WHOLE,
        mix=dict(ratio=2.0, follow=0.6),
        targets=[
            _t("hnr", most=-6.0, must=True, control="br"),
            _t("h1h2", 3.0, control="press"),
            _t("cpp", most=-3.0, control="rough"),
            _t("noise_rel", 5.0, control="asp"),
            _t("jitter", 0.8, 2.0, abs=True, control="rough"),
        ],
        guards=_GUARDS,
    ),
}


@dataclass(frozen=True)
class Singer:
    """Who sings a performance, as far as a style asks. name: the voice's (`per_voice`). vowel_share: the least
    share of a note its vowels keep (the voice's option; what `vs` is added to). openutau: the performance is
    baked, so OpenUtau sings it (no tension; the style's `openutau` block)."""

    name: str = ""
    vowel_share: float | None = None
    openutau: bool = False


def get(name: str) -> dict[str, Any]:
    """The style of this name (a copy: change it and nothing else changes)."""
    if name not in STYLES:
        raise ScoreError(f"no style {name!r} (one of {', '.join(STYLES)})")
    return copy.deepcopy(STYLES[name])


def limits() -> dict[str, tuple[float, float]]:
    """How far a style may go on one note, by key: (lowest, highest). dB, but for gen, ten (logit), vel (x), vs
    (a share) and pres_hz (Hz). What a person writes is not held to these."""
    return {**{k: _limits.STYLE[k] for k in MODEL}, **_TONE_RANGES}


def validate(style: Mapping[str, Any], *, whole: bool = True) -> None:
    """Raises ScoreError for a block or key a style does not have (naming the ones it has) and for a value that is
    not one (naming its range). whole=False: a part of a style, as a feel file's `style:` gives (no base)."""
    if not isinstance(style, Mapping):
        raise ScoreError(f"style: a mapping of blocks ({', '.join(_BLOCKS)}), not {style!r}")
    own = ("base", "about") if whole else ()
    known = (*own, *_BLOCKS, "targets", "per_voice", "openutau")
    for name, value in style.items():
        if name == "tone_b":
            raise ScoreError(f"style: tone_b ({', '.join(STAGE_B)}) is not made yet: the tone keys are {_names(TONE)}")
        if name not in known:
            raise ScoreError(f"style: unknown block {name!r} (one of {', '.join(known)})")
        if name in own:
            if name == "base" and value not in BASES:
                raise ScoreError(f"style: base is one of {_names(BASES)} (a manner), not {value!r}")
            if not isinstance(value, str) or not value:
                raise ScoreError(f"style: {name} is a few words, not {value!r}")
        elif name == "targets":
            _targets(value)
        elif name == "per_voice":
            if not isinstance(value, Mapping):
                raise ScoreError(f"style: per_voice is {{voice name: blocks}}, not {value!r}")
            for voice, part in value.items():
                if not isinstance(voice, str):  # `1.5:` in a file is a number, and no voice is called that
                    raise ScoreError(f"style: per_voice: {voice!r} is no name: write the voice's name in quotes")
                _over(f"per_voice: {voice}", part)
        elif name == "openutau":
            _over(name, value)
        else:
            _check(name, value, _BLOCKS[name])
    _once("", style)
    if whole and "base" not in style:
        raise ScoreError("style: base (the manner it starts from) is missing")


def _names(keys: Any) -> str:
    return ", ".join(keys)


def _over(where: str, part: Any) -> None:
    if not isinstance(part, Mapping):
        raise ScoreError(f"style: {where} is a mapping of blocks ({_names(_OVER)}), not {part!r}")
    for name, value in part.items():
        if name not in _OVER:
            raise ScoreError(f"style: {where}: unknown block {name!r} (one of {_names(_OVER)})")
        _check(f"{where}: {name}", value, _BLOCKS[name])
    _once(f"{where}: ", part)


def _once(where: str, part: Mapping[str, Any]) -> None:
    """elements: rough and rough: amount are the same number: not two of them."""
    one, two = part.get("elements", {}).get("rough"), part.get("rough", {}).get("amount")
    if one is not None and two is not None and one != two:
        raise ScoreError(f"style: {where}rough is said twice (elements: rough {one:g}, rough: amount {two:g})")


def _check(where: str, value: Any, form: Any) -> None:
    """One value against its form: a range, a choice of words, or a block of them."""
    if isinstance(form, dict):
        if not isinstance(value, Mapping):
            raise ScoreError(f"style: {where} is a mapping ({_names(form)}), not {value!r}")
        for key, inner in value.items():
            if key in STAGE_B and where.endswith("tone"):
                raise ScoreError(f"style: {where}: {key} is not made yet (one of {_names(form)})")
            if key not in form:
                raise ScoreError(f"style: {where}: unknown key {key!r} (one of {_names(form)})")
            _check(f"{where}: {key}", inner, form[key])
        return
    if isinstance(form[0], str):
        if value not in form:
            raise ScoreError(f"style: {where} is one of {_names(form)}, not {value!r}")
        return
    if value is None and where == "guards: mos":  # the band of the calibration
        return
    lo, hi = form
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ScoreError(f"style: {where} is a number from {lo:g} to {hi:g}, not {value!r}")


def _targets(value: Any) -> None:
    if not isinstance(value, (list, tuple)):
        raise ScoreError(f"style: targets is a list of {{measure: ..., min: ..., max: ...}}, not {value!r}")
    for t in value:
        if not isinstance(t, Mapping) or not isinstance(t.get("measure"), str) or not {"min", "max"} & set(t):
            raise ScoreError(f"style: a target is {{measure: a name, min: and/or max: a number}}, not {t!r}")
        if set(t) - set(_TARGET):
            raise ScoreError(f"style: target {t['measure']}: unknown key {min(set(t) - set(_TARGET), key=str)!r}")
        for key in ("min", "max"):
            v = t.get(key, 0.0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
                raise ScoreError(f"style: target {t['measure']}: {key} is a number, not {v!r}")


def merged(style: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """A style with another's values laid over it, block by block and key by key."""
    out = dict(style)
    for key, value in over.items():
        mine = out.get(key)
        out[key] = merged(mine, value) if isinstance(mine, Mapping) and isinstance(value, Mapping) else value
    return out


def _laid(style: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """`merged`, with an element strength of `rough` as what it is: the rough block's amount."""
    rough = over.get("elements", {}).get("rough")
    return merged(merged(style, {} if rough is None else {"rough": {"amount": rough}}), over)


def kept_options(value: Any) -> dict[str, float]:
    """The options a performed score keeps (`OPTIONS`) as a file gives them, or a ScoreError."""
    _check("options", value, _BLOCKS["options"])
    return {str(k): float(v) for k, v in value.items()}


def resolved(name: str, over: Mapping[str, Any] | None = None, singer: Singer | None = None) -> dict[str, Any]:
    """The style as it is sung: the named one, what it says for this voice and for a bake, and `over` (what a feel
    file's `style:` says, which has the last word)."""
    style: dict[str, Any] = {}
    for said in (get(name), over or {}):
        for blocks in _said(said, singer or Singer()):
            style = _laid(style, blocks)
    out: dict[str, Any] = copy.deepcopy(style)
    return out


def laid(over: Mapping[str, Any] | None, singer: Singer | None = None) -> dict[str, Any]:
    """What a feel file's `style:` says for this voice and for a bake, by itself."""
    out: dict[str, Any] = {}
    for blocks in _said(over or {}, singer or Singer()):
        out = _laid(out, blocks)
    return out


def _said(style: Mapping[str, Any], singer: Singer) -> list[Mapping[str, Any]]:
    """The blocks of a style that hold for this singer, the last over the ones before it."""
    # a bake is sung by Toki 1.5's voicebank, whatever voice plans it
    voice = "toki-1.5" if singer.openutau else singer.name
    return [
        {k: v for k, v in style.items() if k not in ("per_voice", "openutau")},
        (style.get("per_voice") or {}).get(voice, {}),
        (style.get("openutau") or {}) if singer.openutau else {},
    ]


for _name, _style in STYLES.items():  # a wrong number here fails on import, not in somebody's song
    validate(_style)
