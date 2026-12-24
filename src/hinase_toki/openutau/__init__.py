"""A score baked for OpenUtau: what Toki's engine decides, written into a `.ustx` so OpenUtau's own DiffSinger
renderer sings it with the play button.

OpenUtau and Toki run the same graphs, but OpenUtau does not run Toki's engine: it draws its own base pitch from
the notes, adds the PITD curve, predicts breathiness and voicing itself and adds the drawn curves to them. So
everything the engine computes is put where OpenUtau reads it (read from OpenUtau's source, DiffSingerRenderer and
RenderPhrase):

    the score rules, breaths      notes (っ, the breaths the engine takes as AP notes)
    pitch                         every note's own pitch points flat and its vibrato off, so OpenUtau's base is the
                                  notes as steps; PITD is Toki's whole pitch line minus those steps (cents)
    dynamics                      DYN (0.1 dB)
    breathiness, voicing          BREC, VOIC: what the engine adds to the model's own curves (0.12 dB a step)
    gender, velocity              GENC (-100 is the voice's whole range up), VELC (100 + 100 log2)
    consonant lengths             phoneme offsets: where the engine's limits moved a consonant from where the
                                  duration model had it, and what a .ustx had moved by hand already

What cannot be written, because OpenUtau has no place for it: the takes' noise (a seed), a voicing raised above
the model's (VOIC only lowers, by 12 dB at most: the floor on sung vowels and a whisper below -12 dB are cut
short), the gate on rests and breaths, and the engine's own phrase edges. `steps` and `depth` are OpenUtau
preferences: the project's comment names the values to set.

A performance (`feel=`) also asks for what only Toki's own renderer does after or beside the model: the tone and
level of each note (`tilt`, `fit`, `art`, the tone keys), a rough voice, tension. None of it reaches OpenUtau, so
the baked project sounds plainer (often darker) than the library's take. `VoicePart.dropped` (and the report of
`bake(..., dropped=True)`, which `toki bake` prints) names each of them with the notes it was on and its size, so
that this is never silent.

    from hinase_toki import openutau
    openutau.bake(voice, score, "song.ustx")

A project of several tracks (voice parts from :func:`bake_part`, a backing as a wave part, volume and pan) is
built with :class:`Project` (hinase_toki.openutau.project).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import _limits, _ustx, _voice
from .. import plan as _plan
from .._audio import FT
from .._text import VOWELS, last_vowel
from ..options import SingOptions
from ..plan import Plan
from ..score import Note, Score
from ..voice import RuleSwitch, Voice
from .project import Project, Track, VoicePart, WavePart

__all__ = [
    "BREATH_STEP",
    "GENDER_RANGE",
    "PITCH_TICKS",
    "Project",
    "Track",
    "VoicePart",
    "WavePart",
    "bake",
    "bake_part",
]

# what a performed note may carry that OpenUtau's renderer has no place for: key -> unit (the tone keys of the
# styles are listed before the engine writes them, so that none is ever lost without a row in the report)
DROPPED = {
    "tilt": "dB",
    "fit": "share",
    "art": "share",
    "exact": "share",
    "rough": "amount",
    "ten": "logit",
    "pres": "dB",
    "press": "dB",
    "asp": "dB",
    "sib": "dB",
    "body": "dB",
    "shine": "dB",
    "fmt": "%",
    "drive": "amount",
    "atk": "amount",
}
DROPPED_CURVES = {"roughness": "amount", "tension": "logit"}

PITCH_TICKS = 5  # OpenUtau samples its pitch and curves every 5 ticks
BREATH_STEP = 0.12  # dB a step of BREC / VOIC (DiffSingerUtils.VarianceDeltaFunctions: 100 is 12 dB)
GENDER_RANGE = 5.0  # semitones of the voice's key-shift range (dsconfig augmentation_args; GENC 100 is 12 down)


def _thin(xs: np.ndarray, ys: np.ndarray, within: float = 0.5) -> tuple[list[int], list[int]]:
    """A sampled curve with the points a straight line already gives (to `within`) left out."""
    if len(xs) < 3:
        return [int(x) for x in xs], [int(y) for y in ys]
    keep = [0]
    for i in range(1, len(xs) - 1):
        a = keep[-1]
        line = np.interp(xs[a + 1 : i + 1], [xs[a], xs[i + 1]], [ys[a], ys[i + 1]])
        if np.abs(line - ys[a + 1 : i + 1]).max() > within:
            keep.append(i)
    keep.append(len(xs) - 1)
    return [int(xs[i]) for i in keep], [int(ys[i]) for i in keep]


def _draw(
    xs: np.ndarray,
    secs: np.ndarray,
    base: np.ndarray,
    frames: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    plan: Plan,
) -> list[dict[str, Any]]:
    """The curves of the part: every phrase's values at OpenUtau's ticks, in OpenUtau's units and ranges."""
    limits = {"pitd": (-1200, 1200), "dyn": (-240, 120), "brec": (-100, 100), "voic": (0, 100), "genc": (-100, 100)}
    limits["velc"] = (0, 200)
    rest = {"pitd": 0.0, "dyn": 0.0, "brec": 0.0, "voic": 100.0, "genc": 0.0, "velc": 100.0}
    sampled = {lane: np.full(len(xs), v) for lane, v in rest.items()}
    done = -1.0  # where the phrase before stops singing (s)
    for (t, draw), p in zip(frames, plan.phrases):
        # a phrase owns the ticks from its first frame to its last, but neither the end of the phrase before it
        # (its own first frames are a silent margin that lies over that) nor past where the next one's notes begin
        nxt = p.next_start if p.next_start is not None else float("inf")
        own = (secs >= max(t[0], done)) & (secs <= min(t[-1], nxt - 0.02))
        done = t[0] + _voice.PAD + sum(n.beats for n in p._plan.notes[1:-1]) * 60 / plan.tempo
        if not own.any():
            continue
        sampled["pitd"][own] = (np.interp(secs[own], t, draw["pitch"]) - base[own]) * 100
        sampled["dyn"][own] = np.interp(secs[own], t, draw["dyn"]) * 10
        for lane in ("brec", "voic", "genc", "velc"):
            if lane in draw:
                sampled[lane][own] = np.interp(secs[own], t, draw[lane])
    curves: list[dict[str, Any]] = []
    for lane, ys in sampled.items():
        lo, hi = limits[lane]
        ys = np.clip(np.round(ys), lo, hi)
        if np.all(ys == rest[lane]):
            continue
        cx, cy = _thin(xs, ys)
        curves.append({"xs": cx, "ys": cy, "abbr": lane})
    return curves


def _not_carried(pl: _voice.Plan, voic: np.ndarray, sung: np.ndarray, sizes: dict[str, list[float]]) -> None:
    """Adds to `sizes` what one phrase asks for that the project has no place for: each note's DROPPED keys, and
    the dB by which the engine raised a note's voicing over the model's (VOIC only lowers)."""
    owner = np.repeat(pl.ph_note, pl.durs)[: len(voic)]
    up = np.where(sung[: len(voic)], np.clip(voic - 100, 0, None) * BREATH_STEP, 0.0)
    for i in np.unique(owner[up > BREATH_STEP]):
        sizes.setdefault("voicing_raise", []).append(float(up[owner == i].max()))
    for n in pl.notes[1:-1]:
        if n.midi is None or n.lyric == "AP":
            continue
        for key in DROPPED:
            if n.expr.get(key):
                sizes.setdefault(key, []).append(float(n.expr[key]))


def _dropped(sizes: dict[str, list[float]], plan: Plan) -> dict[str, dict[str, Any]]:
    """The report's `dropped`: per key the notes it was on, its median size (how much a note loses, whichever
    way it was written: a key written up on some notes and down on others does not cancel to nothing), its
    largest size (signed: which way the largest went), its unit;
    and the song's curves that OpenUtau's renderer does not take."""
    dropped: dict[str, dict[str, Any]] = {}
    for key, got in sizes.items():
        most: float = max(got, key=abs)
        dropped[key] = {
            "notes": len(got),
            "median": round(float(np.median(np.abs(got))), 2),
            "most": round(most, 2),
            "unit": "dB" if key == "voicing_raise" else DROPPED[key],
        }
    for lane, unit in DROPPED_CURVES.items():
        if lane in plan.lanes:
            vals = [v for _, v in plan.lanes[lane].points]
            dropped[f"{lane}_curve"] = {"points": len(vals), "most": round(float(max(vals, key=abs)), 2), "unit": unit}
    return dropped


def _too_high(name: str, singer: str, tones: list[int]) -> dict[str, Any] | None:
    """The notes the voicebank that sings the project does not hold its pitch on (Toki 1.5's, whatever voice
    planned them, fails from C6), with a warning unless the voice is the bank's own (`Voice.plan` said so)."""
    bank = "toki-" + singer.split("_", 1)[1] if singer.startswith("HinaseToki_") else ""
    high = _limits.too_high(bank, tones)
    if high and bank != name:
        _voice.log.warning(
            "%d notes at %s or above (the highest %s): %s sings them in OpenUtau and loses its pitch there",
            high["notes"],
            high["from"],
            high["highest"],
            singer,
        )
    return high


def bake(
    voice: Voice,
    score: Score,
    path: str | Path,
    *,
    tempo: float | None = None,
    lyrics: str | None = None,
    rules: RuleSwitch = True,
    options: SingOptions | None = None,
    seed: int | None = None,
    feel: Any = "plain",
    dropped: bool = False,
    singer: str | None = None,
) -> dict[str, Any]:
    """Plans `score` with the engine (same arguments as :meth:`Voice.plan`) and writes it as an OpenUtau project.
    Returns what was written and what had to be cut short: notes, breaths, curve points, consonants moved, and
    the dB of voicing OpenUtau cannot carry. feel: a performance (hinase_toki.perform) written into the project
    with the rest; the default bakes the voice alone, and a rough voice is never baked (OpenUtau's renderer has
    none). dropped=True: the report also has `dropped`, every key the score asks for that OpenUtau's renderer has
    no place for (`VoicePart.dropped`; `toki bake` prints it)."""
    part = bake_part(
        voice, score, tempo=tempo, lyrics=lyrics, rules=rules, options=options, seed=seed, feel=feel, singer=singer
    )
    sigs = score.meta.get("time_signatures") or [[0, 4, 4]]
    song = Project(part.tempo_map or [], time_signatures=sigs, comment=part.comment)
    song.add_voice(part)
    song.save(path)
    return {"path": str(path), **part.report, **({"dropped": part.dropped} if dropped else {})}


def bake_part(
    voice: Voice,
    score: Score,
    *,
    tempo: float | None = None,
    lyrics: str | None = None,
    rules: RuleSwitch = True,
    options: SingOptions | None = None,
    seed: int | None = None,
    feel: Any = "plain",
    singer: str | None = None,
) -> VoicePart:
    """`score` baked as :func:`bake` bakes it, as one voice part at tick 0 to place in a :class:`Project` (its
    ticks counted in the score's tempo, or `tempo`). The part's `report` is what :func:`bake` returns; its
    `dropped` is what the score asks for that the project cannot hold (see the module's notes). singer: the
    voicebank the track names (`HinaseToki_1.6`, made by `toki voicebank`); None: the newest published one."""
    done = voice.perform(score, feel, tempo=tempo, seed=seed, options=options, _openutau=True)
    score, options = done.score, done.sing_options(options)
    plan = voice.plan(score, tempo=tempo, lyrics=lyrics, rules=rules, options=options, seed=seed, feel="plain")
    beat = 60 / plan.tempo
    timed = score if tempo is None else Score(list(score), tempo)  # the tempo the ticks are counted in

    def tick(seconds: float) -> int:
        return _ustx._ticks_at(timed, max(0.0, seconds))

    by_hand: dict[str, dict[str, int]] = score.meta.get("openutau_offsets") or {}
    notes: list[dict[str, Any]] = []
    spans: list[tuple[int, int, int]] = []  # (start tick, end tick, tone) of every note written
    sung_tones: list[int] = []  # the tone of every note written that is sung (a breath takes its neighbour's)
    frames: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []  # per phrase: frame times, what to draw there
    moved = cut_voicing = 0
    lost = 0.0
    sizes: dict[str, list[float]] = {}  # what is not carried, by key: its size on every note that has it
    voice._engine._ranged.clear()  # a curve outside the trained range is said once per bake
    prev = "a"
    for p in plan.phrases:
        engine = _plan._voice_for(voice._engine, p, plan)
        pl = p._plan
        feeds, dyn = engine.conditions(pl, plan.options)
        t = p.start - _voice.PAD + np.arange(len(p.pitch)) * FT
        draw = {
            "pitch": np.asarray(p.pitch, float),
            "dyn": np.asarray(dyn[0], float),
            "brec": (feeds["breathiness"][0] - pl.curves["breathiness"][0]) / BREATH_STEP,
            "voic": 100 + (feeds["voicing"][0] - pl.curves["voicing"][0]) / BREATH_STEP,
        }
        if "gender" in feeds:
            draw["genc"] = -np.asarray(feeds["gender"][0], float) * 100 * GENDER_RANGE / 12
        if "velocity" in feeds:
            draw["velc"] = 100 + 100 * np.log2(np.maximum(np.asarray(feeds["velocity"][0], float), 1e-3))
        sung_frames = np.repeat([x in VOWELS and x not in ("AP", "SP", "cl") for x in pl.ph], pl.durs)
        over = np.clip(draw["voic"] - 100, 0, None) + np.clip(-draw["voic"], 0, None)
        lost = max(lost, float((over * BREATH_STEP)[sung_frames[: len(over)]].max(initial=0.0)))
        cut_voicing += int((over[sung_frames[: len(over)]] > 1).sum())
        frames.append((t, draw))
        _not_carried(pl, draw["voic"], sung_frames, sizes)

        # where the engine's limits moved each phoneme from where the duration model had it (s)
        raw = pl.raw_durs or pl.durs
        was = p.start - _voice.PAD + np.cumsum([0, *raw[:-1]]) * FT  # each phoneme's start as the model had it
        now = p.start - _voice.PAD + np.cumsum([0, *pl.durs[:-1]]) * FT  # and as it is sung
        mids = _voice.fill_rests([n.midi for n in pl.notes])
        at = p.start - _voice.PAD
        for i, n in enumerate(pl.notes):
            start, end = at, at + n.beats * beat
            at = end
            if i in (0, len(pl.notes) - 1) or (n.midi is None and n.lyric != "AP"):
                continue  # the margins, and rests inside the phrase
            a, b = tick(start), tick(end)
            if b - a < 15:
                continue
            item: dict[str, Any] = {
                "position": a,
                "duration": b - a,
                "tone": int(mids[i]),
                "lyric": "AP",
                # flat points on the note's own start: OpenUtau's base pitch is then the notes as steps
                "pitch": {
                    "data": [{"x": 0, "y": 0, "shape": "l"}, {"x": 1, "y": 0, "shape": "l"}],
                    "snap_first": False,
                },
                "vibrato": {
                    "length": 0,
                    "period": 175,
                    "depth": 25,
                    "in": 10,
                    "out": 10,
                    "shift": 0,
                    "drift": 0,
                    "vol_link": 0,
                },
                "phoneme_expressions": [],
                "phoneme_overrides": [],
            }
            if n.midi is not None:
                lyric, hints, sung = _ustx._ustx_lyric(Note._from_engine(n), prev)
                prev = last_vowel(sung) or prev
                item["lyric"] = lyric
                over_ph: dict[int, dict[str, Any]] = {j: {"index": j, "phoneme": x} for j, x in enumerate(hints or [])}
                mine = [k for k, owner in enumerate(pl.ph_note) if owner == i]
                for j, k in enumerate(mine):
                    by = tick(float(now[k])) - tick(float(was[k]))
                    if pl.ph[k] not in VOWELS and abs(by) >= PITCH_TICKS:
                        over_ph.setdefault(j, {"index": j})["offset"] = int(by)
                        moved += 1
                for j_, by_ in (by_hand.get(str(a)) or {}).items():  # and what was moved by hand in OpenUtau
                    slot = over_ph.setdefault(int(j_), {"index": int(j_)})
                    slot["offset"] = int(slot.get("offset", 0)) + int(by_)
                item["phoneme_overrides"] = [over_ph[j] for j in sorted(over_ph)]
            notes.append(item)
            spans.append((a, b, int(mids[i])))
            if n.sung:
                sung_tones.append(int(mids[i]))

    # OpenUtau's base pitch at a tick: the tone of the first note that has not ended yet
    end_tick = max((b for _, b, _ in spans), default=0)
    # every 5 ticks, and the tick before and the tick of each note's end: OpenUtau's base steps to the next note's
    # tone exactly there, on a 5-tick grid of its own that starts wherever the phrase does, so the PITD that takes
    # the step out must jump between those two ticks and nowhere else (a slope over 5 ticks left up to half the
    # step in the pitch for a few milliseconds wherever a note does not end on a multiple of 5)
    edges = [x for _, b, _ in spans for x in (b - 1, b)]
    xs = np.unique(np.concatenate([np.arange(0, end_tick + PITCH_TICKS, PITCH_TICKS), np.array(edges, int)]))
    xs = xs[xs >= 0]
    ends = np.array([b for _, b, _ in spans])
    tones = np.array([tone for _, _, tone in spans], float)
    base = (
        tones[np.minimum(np.searchsorted(ends, xs, side="right"), len(tones) - 1)] if len(spans) else np.zeros(len(xs))
    )
    secs = np.array([timed.time_at(float(x) / _ustx.RESOLUTION) for x in xs])
    curves = _draw(xs, secs, base, frames, plan)

    o = plan.options
    name = voice.info.name
    singer = singer or _ustx.singer_for(name)  # toki-1.6 has no voicebank of its own: Toki 1.5's sings its notes
    comment = (
        f"baked by hinase-toki from {name}: OpenUtau Preferences > DiffSinger: steps {o.steps}, "
        f"depth {o.depth:g}, pitch and variance steps {o.vsteps}. Do not use Load Rendered Pitch: PITD is Toki's line."
    )
    if name.startswith("toki-") and singer != "HinaseToki_" + name.split("-", 1)[1]:
        comment += f" {name} has no OpenUtau voicebank: {singer} sings these notes, in its own timbre."
    high = _too_high(name, singer, sung_tones)
    report = {
        "voice": name,
        "singer": singer,
        "notes": sum(1 for n in notes if n["lyric"] != "AP"),
        "breaths": sum(1 for n in notes if n["lyric"] == "AP"),
        "curves": {str(c["abbr"]): len(c["xs"]) for c in curves},
        "consonants_moved": moved,
        "voicing_cut_short": {"frames": cut_voicing, "most_db": round(lost, 1)},
        **({"too_high": high} if high else {}),
        "set_in_openutau": {"steps": o.steps, "depth": o.depth, "pitch_and_variance_steps": o.vsteps},
    }
    return VoicePart(
        notes,
        curves,
        duration=end_tick + _ustx.RESOLUTION,
        name="Toki (baked)",
        comment=comment,
        tempo_map=timed.tempo_map,
        report=report,
        dropped=_dropped(sizes, plan),
    )
