"""An exported voice (acoustic/, variance/, vocoder/) and the graphs that sing one phrase."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import _exact, _finish, _limits, _rough, _tone
from ._audio import FT, Array
from ._curves import (
    LEVEL_KEYS,
    clamp_durations,
    dynamics_gain,
    fast_velocity,
    floor_vowels,
    gate,
    head_window,
    high_notes,
    let_go,
    level_shape,
    phoneme_curve,
    scale_durations,
    set_lengths,
    vowel_breath,
)
from ._lanes import Lane, frame_times, per_note
from ._lanes import apply as apply_lane
from ._pitch import (
    GESTURES,
    add_vibrato,
    center_notes,
    consonant_tails,
    exact_notes,
    flatten_notes,
    gesture_pitch,
    lift_attacks,
    own_vibrato,
    shape_pitch,
    sing_long,
    steady_notes,
)
from ._score import Note, frame_counts
from ._session import (  # noqa: F401
    NOISE_GRAPHS,
    Session,
    SessionFactory,
    _flags,
    _noise_shape,
    _one,
    _set_seed,
    ort_sessions,
)
from ._text import SUNG, VOWELS, kana_phonemes, last_vowel, read_dictionary
from ._types import Options, Phrase, Plan  # noqa: F401
from .errors import LyricError, NotAVoice

log = logging.getLogger("hinase_toki")
PAD = 0.3  # silence around each phrase in its own pass
TEN_RAMP = 8  # frames a note's own tension moves over at its edges (wider than the other curves': no step heard)
# the tension (logit) a voice with a tension predictor was trained on, where its toki.json names no "range": the
# 5th and 95th percentile of Toki 1.6's training data (the one range, `_limits.TRAINED`). The ten the engine wrote
# on a note never takes the tension sung out of it; a ten a person wrote is sung as written, and warned about.
TEN_RANGE = _limits.TRAINED["tension"]
TEN_MAP = ("per_db", "over", "under", "slew")  # a voice's own mapping of level to ten (`perform(tension=)`)


def within(own: Array, ten: Array, span: tuple[float, float] | None) -> Array:
    """The tension sung: the voice's own curve (predictor and bias) plus the engine's ten, where the ten is cut so
    that it never takes the sum out of span (low, high). The voice's own curve is never changed: where it is
    outside span by itself a ten may bring it nearer (or leave it), not further. span None: the plain sum."""
    fed = own + ten
    if span is not None:
        low, high = span
        fed = np.where(ten < 0, np.maximum(fed, np.minimum(own, low)), np.minimum(fed, np.maximum(own, high)))
    return np.asarray(fed, np.float32)


def _without_ten(n: Note) -> Note:
    return n.copy(expr={k: v for k, v in n.expr.items() if k != "ten"}) if "ten" in n.expr else n


def _amount(x: object) -> bool:
    """A number that is 0 or more (not NaN, not infinite, not true or false)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def _styled(notes: list[Note], key: str = "") -> bool:
    """Whether a style (revision 2 of the performance) wrote on any of these notes; key: wrote this expression."""
    return any(n.expr.get("rev", 1) >= 2 and (not key or (key in n.auto and key in n.expr)) for n in notes)


HELD = ("br", "voi", "vel")  # what a style wrote of these is kept in a range, and what a person wrote is not


def held_keys(n: Note) -> tuple[str, ...]:
    """The expression on this note that is sung differently because a style wrote it (the phrase cache's name for a
    take reads it: `plan.phrase_key`)."""
    return tuple(f"a style's {k}" for k in HELD if _styled([n], k))


def _by_style(notes: list[Note], key: str) -> list[Note]:
    """The notes with this expression only where a style wrote it."""
    return [n if _styled([n], key) else n.copy(expr={}) for n in notes]


class _Ranged:
    """The curves already said to leave the trained range: one warning per curve and render, also when phrases
    are sung side by side (every seed's voice and every phrase's copy shares this). Sung one after the other, a
    curve is said at the first phrase that leaves the range. Side by side (`clear(hold=True)`) what is found is
    kept, the lowest phrase of each curve, and said by `flush` when all are sung: the same line, naming the same
    phrase, however many sing at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._said: set[str] = set()
        self._held: dict[str, tuple[int, tuple[float, float], tuple[float, float] | None]] | None = None

    def clear(self, hold: bool = False) -> None:
        """A new render (hold: nothing is said before `flush`)."""
        with self._lock:
            self._said.clear()
            self._held = {} if hold else None

    def due(self, name: str, phrase: int) -> bool:
        """Whether this phrase may still be the one the curve's warning names."""
        with self._lock:
            if self._held is None:
                return name not in self._said
            return name not in self._held or phrase < self._held[name][0]

    def say(self, name: str, phrase: int, out: tuple[float, float], span: tuple[float, float] | None = None) -> None:
        """The curve leaves the range in this phrase (out: `_limits.beyond`; span: the range, None: the one of
        `_limits.TRAINED`): said now, or kept for `flush`."""
        with self._lock:
            if self._held is not None:
                if name not in self._held or phrase < self._held[name][0]:
                    self._held[name] = (phrase, out, span)
                return
            if name in self._said:
                return
            self._said.add(name)
            _out_of_range(name, phrase, out, span)

    def flush(self) -> None:
        """Says what was kept, each curve once, and holds nothing more."""
        with self._lock:
            held, self._held = self._held or {}, None
            for name in _limits.KEYS:
                if name in held and name not in self._said:
                    self._said.add(name)
                    _out_of_range(name, *held[name])


def _out_of_range(name: str, phrase: int, out: tuple[float, float], span: tuple[float, float] | None = None) -> None:
    if out[0] != out[0]:  # a NaN in the score
        log.warning(
            "%s is not a number where the score sets it in phrase %d: nothing the voice was trained on "
            "(sung as written)",
            name,
            phrase,
        )
        return
    log.warning(
        "%s reaches %.1f to %.1f %s where the score sets it in phrase %d: outside what the voice was trained "
        "on (%g to %g) and further than the voice goes there by itself; its tone there is a guess (sung as "
        "written)",
        name,
        *out,
        _limits.UNITS[name],
        phrase,
        *(span or _limits.TRAINED[name]),
    )


class Voice:
    """An export folder (acoustic/, variance/, vocoder/) ready to sing.

    seed: the take. An export whose graphs take their noise as an input (toki.json ``"noise_inputs": true``, see
    hinase_toki.export) gets noise drawn from (seed, phrase, graph): the same phrase sings the same whatever ran
    before it, in any order or process. Older exports draw from onnxruntime's process-wide seed, set before each
    graph loads.
    """

    def __init__(self, onnx_dir: Path, session: SessionFactory | None = None, seed: int | None = None) -> None:
        self._make: SessionFactory = session or ort_sessions()
        self._seeded: dict[int, Voice] = {}
        self.dir = Path(onnx_dir)
        self.var_dir = self.dir / "variance"
        self.seed = seed  # set again whenever this voice loads a graph
        if seed is not None:
            _set_seed(seed)
        self._sessions: dict[str, Session] = {}
        self.timing: dict[str, float] = {}  # seconds spent in each graph
        ac = self.dir / "acoustic"
        self.ids: dict[str, int] = json.loads(_one(ac, "*.phonemes.json").read_text(encoding="utf-8"))
        self.flags = {**_flags(ac), **_flags(self.var_dir)}
        self._told: set[str] = set()
        self._ranged = _Ranged()  # the curves already said to leave the trained range (once per render)
        self.dict = read_dictionary(ac / "dictionary-ja.txt")
        meta = self.dir / "toki.json"
        raw = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        self.noise_inputs = bool(raw.get("noise_inputs"))
        # a second variance model that predicts tension (toki.json "tension": {"folder": ..., "bias": logit}), run
        # after the voice's own on the same lengths and pitch; the bias is added to all it predicts
        ten = raw.get("tension") or {}
        self.ten_dir: Path | None = self.dir / ten["folder"] if ten else None
        self.ten_bias = float(ten.get("bias", 0.0))
        # how the performance turns a note's asked level into tension, where the voice says (`perform(tension=)`)
        self.ten_map: dict[str, float] = {}
        for k in TEN_MAP:
            if ten.get(k) is not None:
                if not _amount(ten[k]):
                    raise NotAVoice(f'{meta}: "tension": "{k}" is a number, 0 or more (got {ten[k]!r})')
                self.ten_map[k] = float(ten[k])
        if "slew" in ten and not ten["slew"]:
            self.ten_map["slew"] = 0.0  # null or 0: no limit on how fast the notes' ten moves
        # the tension the voice was trained on ("range": [low, high]; null: any): what the engine's ten is kept
        # inside, and what a person's ten is held against for the warning
        span = ten.get("range", TEN_RANGE) if ten else None
        if span is not None and not (
            isinstance(span, (list, tuple))
            and len(span) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in span)
            and span[0] <= span[1]
        ):
            raise NotAVoice(f'{meta}: "tension": "range" is [low, high] or null (got {span!r})')
        self.ten_range: tuple[float, float] | None = (float(span[0]), float(span[1])) if span is not None else None
        known = sorted(self.ten_dir.glob("*.phonemes.json")) if self.ten_dir is not None else []
        if known and json.loads(known[0].read_text(encoding="utf-8")) != self.ids:
            raise NotAVoice(f"{self.ten_dir}: its phonemes are not the acoustic model's")
        self.phrase = 0  # the phrase being sung (render sets it): part of the noise's key
        self.lanes: dict[str, Lane] = {}  # curves over the song (Score.curves), by lane
        self.t0 = 0.0  # where the phrase's first frame is in the song (s); render sets it

    def _session(self, kind: str) -> Session:
        if kind not in self._sessions:
            where = {"acoustic": ("acoustic", "*.onnx"), "vocoder": ("vocoder", "*.onnx")}
            if self.ten_dir is not None:
                folder = str(self.ten_dir.relative_to(self.dir))
                where |= {"ten_linguistic": (folder, "*.linguistic.onnx"), "ten": (folder, "*.variance.onnx")}
            folder, pattern = where.get(kind, ("", f"*.{kind}.onnx"))
            if self.seed is not None:  # the seed is process-wide: a voice made after this
                _set_seed(self.seed)  # one must not hand its seed to these graphs
            self._sessions[kind] = self._make(_one(self.dir / folder if folder else self.var_dir, pattern))
        return self._sessions[kind]

    def warm(self, kinds: tuple[str, ...]) -> None:
        """Loads these graphs now (before threads share them)."""
        for kind in kinds:
            self._session(kind)

    def run(self, kind: str, feeds: dict[str, Array]) -> list[Array]:
        """Runs one graph (linguistic, dur, pitch, variance, acoustic, vocoder), loading it the first time."""
        session = self._session(kind)
        if kind in NOISE_GRAPHS and "noise" not in feeds:
            shape = _noise_shape(session, feeds, kind)
            if shape is not None:
                feeds = {**feeds, "noise": self.noise(kind, shape)}
        t = time.perf_counter()
        out: list[Array] = session.run(None, feeds)
        self.timing[kind] = self.timing.get(kind, 0.0) + time.perf_counter() - t
        return out

    def noise(self, kind: str, shape: tuple[int, ...]) -> Array:
        """The standard normal noise of one graph run, from (seed, phrase, graph)."""
        rng = np.random.default_rng([self.seed if self.seed is not None else 0, self.phrase, NOISE_GRAPHS[kind]])
        return rng.standard_normal(shape).astype(np.float32)

    def with_seed(self, seed: int | None) -> Voice:
        """This voice with another seed (made once, then kept): a phrase can be sung with its own seed. With noise
        inputs the graphs are shared (their noise is fed in); else each seed loads its own."""
        if seed is None or seed == self.seed:
            return self
        if seed not in self._seeded:
            v = Voice(self.dir, self._make, seed=seed)
            v.timing = self.timing
            v._ranged = self._ranged
            if self.noise_inputs:
                v._sessions = self._sessions
            self._seeded[seed] = v
        return self._seeded[seed]

    def kana_phonemes(self, text: str, prev_vowel: str = "a") -> list[str]:
        return kana_phonemes(self.dict, text, prev_vowel)

    def sing_phrase(self, notes: list[Note], beat: float, o: Options) -> Phrase:
        return self.voice_phrase(self.plan_phrase(notes, beat, o), o)

    def _phonemes(self, notes: list[Note]) -> tuple[list[list[str]], list[str], list[int]]:
        """Words (a note's leading consonants belong to the word before), phonemes, and the note of each."""
        words: list[list[str]] = [[]]
        ph: list[str] = []
        ph_note: list[int] = []
        prev = "a"
        for i, n in enumerate(notes):  # a note's leading consonants belong to the previous word
            if n.phonemes:
                p = list(n.phonemes)
            else:
                p = ["AP"] if n.lyric == "AP" else self.kana_phonemes(n.lyric, prev) if n.lyric else ["SP"]
            prev = last_vowel(p) or prev
            k = next((j for j, x in enumerate(p) if x in VOWELS), len(p))
            if k == len(p):
                raise LyricError(f"{n.lyric!r} has no vowel to sing")
            if i:
                words[-1] += p[:k]
                words.append(p[k:])
            else:
                words[0] += p[k:]
            ph += p if i else p[k:]
            ph_note += [i] * (len(p) if i else len(p) - k)
        return words, ph, ph_note

    def plan_phrase(self, notes: list[Note], beat: float, o: Options) -> Plan:
        """The cheap part of singing a phrase: phonemes, their lengths, the melody and the voice curves (the
        linguistic, duration, pitch and variance graphs). voice_phrase sings it."""
        notes = [Note("", None, PAD / beat), *notes, Note("", None, PAD / beat)]
        nf = frame_counts([n.beats * beat for n in notes])
        mids = fill_rests([n.midi for n in notes])
        words, ph, ph_note = self._phonemes(notes)

        def i64(x: Any) -> Array:
            return np.array([x], np.int64)

        tokens, div, wdur = i64([self.ids[x] for x in ph]), i64([len(w) for w in words]), i64(nf)
        enc, mask = self.run("linguistic", {"tokens": tokens, "word_div": div, "word_dur": wdur})
        pred = self.run(
            "dur",
            {
                "encoder_out": enc,
                "x_masks": mask,
                "ph_midi": i64([mids[i] for i in ph_note]),
                "word_div": div,
                "word_dur": wdur,
            },
        )[0][0]
        durs, k = [], 0
        for w, f in zip(words, nf):
            durs += scale_durations(pred[k : k + len(w)], f)
            k += len(w)
        raw_durs = list(durs)
        if o.clamp:
            durs = clamp_durations(ph, durs, words, o.vowel_share, [n.expr.get("vs") for n in notes])
        if any(n.ph_len for n in notes):  # the note's own phoneme lengths win over the model's and clamp's
            durs = set_lengths(ph, durs, words, ph_note, notes)
        ph_dur, n_frames = i64(durs), sum(durs)
        base = np.concatenate([np.full(f, m, np.float32) for f, m in zip(nf, mids)])[None]
        note_midi, note_rest, note_dur = rest_notes(notes, nf)
        times = frame_times(self.t0, int(base.shape[1]), FT)
        expr = per_note(nf, [n.expr.get("expr", 1.0) for n in notes])
        expr = apply_lane(expr, self.lanes.get("expr"), times)
        pitch = self.run(
            "pitch",
            {
                "encoder_out": enc,
                "ph_dur": ph_dur,
                "note_midi": np.array([note_midi], np.float32),
                "note_rest": np.array([note_rest]),
                "note_dur": i64(note_dur),
                "pitch": base,
                "expr": expr.astype(np.float32),
                "retake": np.ones(base.shape, bool),
                "steps": np.array(o.vsteps, np.int64),
            },
        )[0]
        raw_pitch = np.array(pitch, copy=True)
        pitch, vib = self.shaped(pitch, base, notes, nf, o, beat, consonant_tails(words, durs, ph_note))
        z = np.zeros((1, n_frames), np.float32)
        kinds = self._kinds()
        curves = dict(
            zip(
                kinds,
                self.run(
                    "variance",
                    {
                        "encoder_out": enc,
                        "ph_dur": ph_dur,
                        "pitch": pitch,
                        **{k: z for k in kinds},
                        "retake": np.ones((1, n_frames, len(kinds)), bool),
                        "steps": np.array(o.vsteps, np.int64),
                    },
                ),
            )
        )
        if self.ten_dir is not None:
            curves["tension"] = self.tension(ph, durs, pitch, o)
        return Plan(notes, nf, ph, durs, ph_note, words, pitch, curves, raw_pitch, raw_durs, beat, vib)

    def vibratos(self, notes: list[Note], nf: list[int], o: Options) -> Array | None:
        """The notes' own vibratos as `shape` puts them into the pitch, [1, n], each a share of its depth
        (hinase_toki._pitch.own_vibrato): what a level that follows the vibrato (lvib) moves with. Kept with the plan
        (Plan.vib), so that it stays the vibrato of the pitch that is sung when phoneme lengths are changed by hand
        (both are stretched alike) and where the pitch is predicted again. None: no note asks for such a level.
        (With the option hold_late the pitch's vibrato is limited after it is added: `shaped` gives what is left.)"""
        if not any(n.expr.get("lvib") for n in notes):
            return None
        return own_vibrato(nf, notes, o.vib_jitter).astype(np.float32)[None]

    def tension(
        self,
        ph: list[str],
        durs: list[int],
        pitch: Array,
        o: Options,
        keep: Array | None = None,
        redo: Array | None = None,
    ) -> Array:
        """The tension predictor's curve [1, n] plus the voice's bias. keep / redo: a curve already sung (bias
        included) and the frames [n] to predict again around it (None: all of it)."""
        tokens, ph_dur, n = np.array([[self.ids[x] for x in ph]], np.int64), np.array([durs], np.int64), sum(durs)
        enc = self.run("ten_linguistic", {"tokens": tokens, "ph_dur": ph_dur})[0]
        was = np.zeros((1, n), np.float32) if keep is None else (keep - self.ten_bias).astype(np.float32)
        got = self.run(
            "ten",
            {
                "encoder_out": enc,
                "ph_dur": ph_dur,
                "pitch": pitch.astype(np.float32),
                "tension": was,
                "retake": (np.ones((1, n, 1), bool) if redo is None else redo[None, :, None].astype(bool)),
                "steps": np.array(o.vsteps, np.int64),
            },
        )[0]
        return (got + self.ten_bias).astype(np.float32)

    def shaped(
        self,
        pitch: Array,
        base: Array,
        notes: list[Note],
        nf: list[int],
        o: Options,
        beat: float | None = None,
        tails: list[int] | None = None,
    ) -> tuple[Array, Array | None]:
        """The pitch model's line as it is sung (`shape`), and with it the notes' own vibratos as they are in that
        line (`vibratos`; None where no note asks for a level that follows its vibrato): what a plan keeps as
        Plan.vib."""
        wave = self.vibratos(notes, nf, o)
        left = [] if wave is None else [wave]
        line = self.shape(pitch, base, notes, nf, o, beat, left, tails)
        return line, left[0] if left else None

    def shape(
        self,
        pitch: Array,
        base: Array,
        notes: list[Note],
        nf: list[int],
        o: Options,
        beat: float | None = None,
        left: list[Array] | None = None,
        tails: list[int] | None = None,
    ) -> Array:
        """The pitch model's line [1, n] as it is sung: notes kept on pitch, held level, vibrato, each note's own
        scoop / fall / cents / portamento and gestures (kobushi, flip, ovs, drop), then the song's pitch lane. One
        chain for a first plan and for every prediction after it (replan, retake), so a phrase predicted again is
        shaped like the rest. beat: the seconds of a beat (the notes' written lengths, for the gestures). left:
        the notes' own vibratos (`vibratos`) in a list, where a level follows them; the list is given what a hold
        that comes after the vibrato (hold_late) leaves of them instead. tails: the frames at each note's end that hold
        the next note's consonants (consonant_tails), where the gestures at a note's end stop."""
        limits = [n.expr.get("center") for n in notes]
        if o.center is not None or any(x is not None for x in limits):
            pitch = center_notes(
                pitch,
                nf,
                [n.midi for n in notes],
                o.center,
                limits=limits,
                shortest=max(6, round(o.center_min / FT)) if o.center_min else 6,
            )
        if o.natural:
            pitch = lift_attacks(pitch, nf, [n.midi for n in notes])
        if any("flat" in n.expr for n in notes):  # long notes held level (no slow sag), vibrato kept
            pitch = flatten_notes(pitch, nf, notes)
        if any(n.expr.get("exact") for n in notes):  # straight on the note: what a note asks for comes after
            pitch = exact_notes(pitch, nf, notes)
        if not o.hold_late:  # before vibrato and sing_long: hold limits the model's own
            pitch = steady_notes(pitch, nf, notes, o.attack, o.hold)  # fall, not their movement (2026-12-02)
        if o.vibrato or any("vib" in n.expr for n in notes):
            pitch = add_vibrato(
                pitch, nf, notes, min_len=0.62 if o.vibrato and not o.natural else float("inf"), jitter=o.vib_jitter
            )
        if o.natural:
            pitch = sing_long(pitch, nf, notes, jitter=o.vib_jitter)
        if o.hold_late:
            held = steady_notes(pitch, nf, notes, o.attack, o.hold)
            if left:  # the hold has taken from the vibratos: what is left of each, as a share of its depth
                size = per_note(nf, [abs(n.expr.get("vib", 0.0)) if n.midi is not None else 0.0 for n in notes])
                bare = steady_notes(pitch - left[0] * size, nf, notes, o.attack, o.hold)
                left[0] = np.where(size > 0, (held - bare) / np.maximum(size, 1e-9), 0.0).astype(np.float32)
            pitch = held
        pitch = shape_pitch(pitch, nf, notes)
        if any(n.expr.keys() & GESTURES for n in notes):  # kobushi, flip, ovs, drop
            pitch = gesture_pitch(pitch, nf, notes, beat, tails)
        lane = self.lanes.get("pitch")
        shaped: Array = apply_lane(
            pitch,
            lane,
            frame_times(self.t0, int(pitch.shape[1]), FT),
            0.01 if lane is not None and lane.mode == "add" else 1.0,
            base,
        )
        return shaped

    def _kinds(self) -> list[str]:
        return [
            k for k in ("energy", "breathiness", "voicing", "tension") if self.flags.get(f"predict_{k}", k != "tension")
        ]

    def repredict(self, plan: Plan, o: Options, pitch: Array | None, curves: Array | None) -> Plan:
        """The plan with its pitch (frames where `pitch` [n] is True) and its voice curves (where `curves` [n] is
        True) predicted again around what is kept; None: kept as they are. The phonemes and their lengths stay."""
        from ._repredict import repredict

        return repredict(self, plan, o, pitch, curves)

    def voice_phrase(self, plan: Plan, o: Options) -> Phrase:
        """The expensive part: the acoustic graph and the vocoder on a plan."""
        mel, f0, dyn = self.acoustic(plan, o)
        wav = self.vocode(mel, f0)
        if _tone.wanted(plan.notes):  # first, on the vocoder's own output: there the harmonic split is best
            keep = [n.expr.get("keep", 0.0) for n in plan.notes]  # the share of its loudness change each note keeps
            more: dict[str, Any] = {"keep": keep} if any(keep) else {}
            wav = _tone.apply(wav, f0[0], plan.ph, plan.durs, plan.ph_note, plan.notes, **more)
        if _finish.wanted(plan.notes):  # each note's level, tone and consonants, before its dyn
            finish = _finish.apply_styled if _styled(plan.notes) else _finish.apply  # revision 2: the level last
            wav = finish(wav, plan.ph, plan.durs, plan.ph_note, plan.notes)
        gain = dynamics_gain(dyn[0])[: len(wav)]
        wav = wav * np.pad(gain, (0, len(wav) - len(gain)), constant_values=1.0)
        if _exact.wanted(plan.notes):  # held vowels level, r and n a light tap: what the level has become by now
            wav = _exact.apply(wav, plan.ph, plan.durs, plan.ph_note, plan.notes)
        rough = self.roughness(plan)
        if rough:  # after the level, before the gate: the vowels made rough, nothing else touched
            wav = _rough.apply(wav, f0[0], rough, seed=self.rough_seed()).astype(np.float32)
        if o.gate and _styled(plan.notes):  # revision 2: no breath out in the rest after the line
            wav = let_go(wav, plan.ph, plan.durs)
        return Phrase(
            0.0, gate(wav, plan.ph, plan.durs, o.gate_soft) if o.gate else wav, plan.ph, plan.durs, plan.pitch[0]
        )

    def rough_seed(self) -> int:
        """What a phrase's rough voice draws from: (seed, phrase), as its noise does."""
        return (self.seed if self.seed is not None else 0) * 100003 + self.phrase

    def roughness(self, plan: Plan) -> dict[str, Array]:
        """How rough each frame of a plan is sung, by kind (hinase_toki._rough.TYPES): the notes' `rough` on their
        vowels, each with its own `rough_type`, under the song's roughness lane. Empty: nothing is rough."""
        lane = self.lanes.get("roughness")
        if lane is None and not any(n.expr.get("rough") for n in plan.notes):
            return {}
        ph, durs, ph_note, notes = plan.ph, plan.durs, plan.ph_note, plan.notes
        n = int(sum(durs))
        amount = phoneme_curve(ph, durs, ph_note, notes, "rough", True)[None]
        if lane is not None:
            sung = np.concatenate([np.full(d, float(p in SUNG), np.float32) for p, d in zip(ph, durs)])
            amount = apply_lane(amount, lane, frame_times(self.t0, n, FT)) * sung
        amount = np.clip(amount[0], 0.0, 1.0)
        if any("rough_len" in n.expr for n in notes):  # rough over the note's first rough_len seconds alone
            amount = amount * head_window(ph, durs, ph_note, notes, "rough_len")
        if not amount.any():
            return {}
        default = _rough.code(_rough.DEFAULT)
        kind = np.concatenate([np.full(d, notes[k].expr.get("rough_type", default)) for d, k in zip(durs, ph_note)])
        out = {name: np.where(kind == i + 1, amount, 0.0) for i, name in enumerate(_rough.TYPES)}
        if out["fry"].any():  # at the notes' starts and ends
            spans, pos = [], 0
            for p, d in zip(ph, durs):
                if p in SUNG:
                    spans.append((pos, d))
                pos += d
            out["fry"] = _rough.fry_edges(out["fry"], spans)
        return out

    def vocode(self, mel: Array, f0: Array) -> Array:
        """The waveform of a mel spectrogram and its f0 [1, n] (Hz)."""
        return np.asarray(self.run("vocoder", {"mel": mel, "f0": f0})[0][0], np.float32)

    def conditions(self, plan: Plan, o: Options) -> tuple[dict[str, Array], Array]:
        """What the acoustic graph is given for a plan (tokens, durations, f0, breathiness and voicing after the
        engine's own shaping, gender, velocity ...) and the dynamics (dB per frame). Nothing is run: the same values
        are sung by :meth:`acoustic` and written into an OpenUtau project by hinase_toki.openutau."""
        notes, nf, ph, durs, ph_note, pitch, curves = (
            plan.notes,
            plan.nf,
            plan.ph,
            plan.durs,
            plan.ph_note,
            plan.pitch,
            plan.curves,
        )
        tokens, ph_dur, n_frames = (
            np.array([[self.ids[x] for x in ph]], np.int64),
            np.array([durs], np.int64),
            sum(durs),
        )

        def curve(key: str, vo: bool = False) -> Array:
            return phoneme_curve(ph, durs, ph_note, notes, key, vo)[None]

        shaped = self._shaped(plan, o, notes, self.lanes)
        times = frame_times(self.t0, n_frames, FT)
        f0 = (440 * 2 ** ((pitch - 69) / 12)).astype(np.float32)
        extra = {}
        if self.flags.get("use_key_shift_embed"):
            extra["gender"] = apply_lane(curve("gen"), self.lanes.get("gender"), times)
        if self.flags.get("use_speed_embed"):
            vel = fast_velocity(nf, o.speed) if o.speed != 1.0 else np.ones((1, n_frames), np.float32)
            if any("vel" in n.expr for n in notes):
                if _styled(notes):  # revision 2: over a note's own phonemes (its first consonant is sung in the
                    more = [n.copy(expr={"vel": n.expr.get("vel", 1.0) - 1.0}) for n in notes]  # frames before it),
                    sped = vel * (1.0 + phoneme_curve(ph, durs, ph_note, more, "vel")[None])  # eased between notes
                    mine = np.repeat([_styled([notes[k]], "vel") for k in ph_note], durs)[None]
                    vel = np.where(mine, within(vel, sped - vel, _limits.VELOCITY), sped)
                else:
                    vel = vel * per_note(nf, [n.expr.get("vel", 1.0) for n in notes])
            extra["velocity"] = apply_lane(vel, self.lanes.get("velocity"), times).astype(np.float32)
        if self.flags.get("use_energy_embed"):
            extra["energy"] = curves["energy"].astype(np.float32)
        if "tension" in shaped:
            extra["tension"] = shaped["tension"]
        for key, flag in (("gen", "use_key_shift_embed"), ("ten", "use_tension_embed")):
            if not self.flags.get(flag) and key not in self._told and any(n.expr.get(key) for n in notes):
                self._told.add(key)
                log.warning("this export has no control for %s: ignored", key)
        feeds = {
            **extra,
            "tokens": tokens,
            "durations": ph_dur,
            "f0": f0,
            "breathiness": shaped["breathiness"],
            "voicing": shaped["voicing"],
            "depth": np.array(o.depth, np.float32),
            "steps": np.array(o.steps, np.int64),
        }
        self._ranges(plan, o, feeds)
        dyn = apply_lane(curve("dyn"), self.lanes.get("dynamics"), times)
        if any(n.expr.keys() & LEVEL_KEYS for n in notes):  # a soft onset (on), a level that follows the vibrato (lvib)
            dyn = (dyn + self.level(plan, o)[None]).astype(dyn.dtype)
        return feeds, dyn

    def _shaped(self, plan: Plan, o: Options, notes: list[Note], lanes: Mapping[str, Any]) -> dict[str, Array]:
        """Breathiness, voicing and (a voice that takes it) tension as the acoustic graph is given them: the voice's
        own prediction with these notes' br, voi and ten, the options' shaping and these curves over the song."""
        nf, ph, durs, ph_note, curves = plan.nf, plan.ph, plan.durs, plan.ph_note, plan.curves
        breath, voicing = curves["breathiness"], curves["voicing"]
        if o.floor is not None:
            voicing = floor_vowels(ph, durs, voicing, o.floor, o.floor_release)

        def curve(key: str, vo: bool = False) -> Array:
            return phoneme_curve(ph, durs, ph_note, notes, key, vo)[None]

        breath = breath + curve("br", True)
        if o.vowel_br:
            breath = vowel_breath(ph, durs, breath, o.vowel_br)
        if o.high is not None or any("high" in n.expr for n in notes):
            breath, voicing = high_notes(ph, durs, ph_note, notes, nf, breath, voicing, o.high, o.high_br, o.high_floor)
        if any("voi" in n.expr for n in notes):  # a note's own voicing (dB, vowels only), after the floor:
            voicing = voicing + curve("voi", True)  # voi=-30 whispers it (a devoiced く of ぼくは, なくて)
        if o.dyn_timbre:  # louder is also a fuller, less airy voice
            d = curve("dyn", True)
            voicing, breath = voicing + o.dyn_timbre * d, breath - o.dyn_timbre * d
        breath = self._held("breathiness", breath, plan, notes)  # what a style wrote stays in the trained range
        voicing = self._held("voicing", voicing, plan, notes)
        times = frame_times(self.t0, sum(durs), FT)
        out = {
            "breathiness": apply_lane(breath, lanes.get("breathiness"), times).astype(np.float32),
            "voicing": apply_lane(voicing, lanes.get("voicing"), times).astype(np.float32),
        }
        if self.flags.get("use_tension_embed"):
            # the ten the engine wrote is kept inside the range the voice knows; a ten a person wrote and a lane
            # (the song's own curve) are sung as written, and `_ranges` warns of them
            mine = [n if "ten" in n.auto else _without_ten(n) for n in notes]
            theirs = [_without_ten(n) if "ten" in n.auto else n for n in notes]
            fed = within(
                curves["tension"], phoneme_curve(ph, durs, ph_note, mine, "ten", ramp=TEN_RAMP)[None], self.ten_range
            )
            fed = fed + phoneme_curve(ph, durs, ph_note, theirs, "ten", ramp=TEN_RAMP)[None]
            out["tension"] = apply_lane(fed, lanes.get("tension"), times).astype(np.float32)
        return {k: np.clip(v, *_limits.SOUND[k]) for k, v in out.items()}

    @staticmethod
    def _held(name: str, fed: Array, plan: Plan, notes: list[Note]) -> Array:
        """Breathiness or voicing with what a style wrote on these notes kept from taking it out of the range the
        voices were trained on; what a person wrote, and a curve no style wrote on, is as it came. (The engine's
        tension is kept in it at either revision: `within`.)"""
        key = _limits.KEYS[name]
        if not _styled(notes, key):
            return fed
        more = phoneme_curve(plan.ph, plan.durs, plan.ph_note, _by_style(notes, key), key, True)[None]
        return within(fed - more, more, _limits.TRAINED[name])

    def ranges(self, plan: Plan, o: Options) -> None:
        """The warning of :meth:`conditions` for a plan that is not sung again (a phrase taken from the phrase
        cache is the same take, so it is said of it too). Nothing is run."""
        self._ranges(plan, o, None)

    def _ranges(self, plan: Plan, o: Options, feeds: dict[str, Array] | None) -> None:
        """One warning per curve and render where what a person wrote (a note's br, voi or ten, a curve over the
        song) takes breathiness, voicing or tension on the sung vowels out of the range the voices were trained on
        (hinase_toki._limits.TRAINED), further than it would be without. What the voice predicts by itself and
        what the engine wrote (the performance, a score rule, the options) is not the score's and is never
        reported. Nothing is changed: a score is sung as written. feeds: what the graph is given (None: worked
        out here, and only when a person wrote on one of these curves)."""
        names = [
            name
            for name, key in _limits.KEYS.items()
            if (name != "tension" or self.flags.get("use_tension_embed"))
            and self._ranged.due(name, self.phrase)
            and (self.lanes.get(name) is not None or any(n.expr.get(key) and key not in n.auto for n in plan.notes))
        ]
        if not names:
            return
        if feeds is None:
            feeds = self._shaped(plan, o, plan.notes, self.lanes)
        keys = {_limits.KEYS[name] for name in names}  # the same curves again, without what a person wrote
        notes = [n.copy(expr={k: v for k, v in n.expr.items() if k not in keys or k in n.auto}) for n in plan.notes]
        base = self._shaped(plan, o, notes, {k: v for k, v in self.lanes.items() if k not in names})
        sung = np.repeat([p in SUNG for p in plan.ph], plan.durs)  # on a consonant the voice's own is far outside
        for name in names:
            span = self.ten_range if name == "tension" else None  # the voice's own range, where it names one
            out = _limits.beyond(name, feeds[name], base[name], sung, span)
            if out is None:
                continue
            self._ranged.say(name, self.phrase, out, span)

    def level(self, plan: Plan, o: Options) -> Array:
        """What the notes' `on` and `lvib` add to a plan's dynamics (dB per frame; hinase_toki._curves.level_shape).
        The level vibrato moves with the vibrato that is in the plan's pitch (Plan.vib); a plan that does not carry
        it (its notes were given the key afterwards) with the vibrato its notes ask for on the frames they have."""
        wave, kept = None, plan.vib
        if any(n.expr.get("lvib") for n in plan.notes):
            fits = kept is not None and kept.shape == (1, sum(plan.durs))
            wave = kept[0] if kept is not None and fits else own_vibrato(plan.nf, plan.notes, o.vib_jitter)
        return level_shape(plan.ph, plan.durs, plan.ph_note, plan.notes, wave)

    def acoustic(self, plan: Plan, o: Options) -> tuple[Array, Array, Array]:
        """The mel spectrogram, f0 [1, n] (Hz) and the dynamics (dB per frame) of a plan (its notes' br, dyn, gen and
        ten are read here, so changing them needs no new plan)."""
        feeds, dyn = self.conditions(plan, o)
        mel = self.run("acoustic", feeds)[0]
        return mel, feeds["f0"], dyn


def fill_rests(mids: list[int | None]) -> list[int]:
    """Rests take the pitch of the next sung note (or the last one, at the end)."""
    out: list[int | None] = list(mids)
    for i in reversed(range(len(out))):
        if out[i] is None and i + 1 < len(out):
            out[i] = out[i + 1]
    for i, m in enumerate(out):
        if m is None:
            out[i] = out[i - 1] if i else 60
    return [int(m) for m in out if m is not None]


def rest_notes(notes: list[Note], nf: list[int]) -> tuple[list[int], list[bool], list[int]]:
    """The notes as the pitch graph is told them (its note_midi, note_rest and note_dur): each run of silences (a
    rest, a breath) takes the pitch of the sung note nearest to it, as DiffSinger's training data and OpenUtau have
    it: its first half the note before, the rest of it the note after. A silence alone between two notes is told in
    two halves. So the voice leaves a note on that note's pitch, and is on the next one's before it starts."""
    midi: list[int] = []
    rest: list[bool] = []
    dur: list[int] = []
    i = 0
    while i < len(notes):
        own = notes[i].midi
        if own is not None:
            midi, rest, dur = [*midi, own], [*rest, False], [*dur, nf[i]]
            i += 1
            continue
        j = next((k for k in range(i, len(notes)) if notes[k].midi is not None), len(notes))
        before, after = notes[i - 1].midi if i else None, notes[j].midi if j < len(notes) else None
        spans = list(nf[i:j])
        if len(spans) == 1 and before is not None and after is not None and spans[0] > 1:
            spans = [spans[0] // 2, spans[0] - spans[0] // 2]
        for k, f in enumerate(spans):
            near = [before, after] if 2 * k < len(spans) else [after, before]
            midi.append(next((m for m in near if m is not None), 60))
            rest.append(True)
            dur.append(f)
        i = j
    return midi, rest, dur


__all__ = [
    "NOISE_GRAPHS",
    "PAD",
    "Options",
    "Phrase",
    "Plan",
    "Session",
    "SessionFactory",
    "Voice",
    "fill_rests",
    "log",
    "ort_sessions",
    "rest_notes",
]
