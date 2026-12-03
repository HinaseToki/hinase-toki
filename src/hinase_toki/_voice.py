"""An exported voice (acoustic/, variance/, vocoder/) and the graphs that sing one phrase."""

from __future__ import annotations

import json
import logging
import os
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ._audio import FT, Array
from ._curves import (
    clamp_durations,
    dynamics_gain,
    fast_velocity,
    floor_vowels,
    gate,
    high_notes,
    phoneme_curve,
    scale_durations,
    set_lengths,
    vowel_breath,
)
from ._lanes import Lane, frame_times, per_note
from ._lanes import apply as apply_lane
from ._pitch import add_vibrato, center_notes, flatten_notes, lift_attacks, shape_pitch, sing_long, steady_notes
from ._score import Note, frame_counts
from ._text import VOWELS, kana_phonemes, last_vowel, read_dictionary

log = logging.getLogger("hinase_toki")
PAD = 0.3  # silence around each phrase in its own pass


@dataclass
class Options:
    steps: int = 50  # acoustic sampling steps
    vsteps: int = 20  # pitch / variance sampling steps
    clamp: bool = True  # consonants, ん and っ keep an audible length
    split: float = 1.0  # rests this long (beats) separate phrases
    max_seconds: float = 12.0  # longer phrases are cut at an inner rest
    center: float | None = 0.35  # notes further off than this (semitones) are moved onto the score
    center_min: float | None = None  # only notes at least this long (s); shorter ones keep the model's line
    vibrato: bool = True
    floor: float | None = 4.0  # sung vowels stay within this many dB of the phrase's voicing
    depth: float = 0.6
    vowel_share: float | None = None  # a vowel keeps at least this share of its note (see clamp_durations)
    attack: float | None = None  # a note reached from the one before is on its pitch by then (s); see steady_notes
    hold: float | None = None  # a phrase's last note falls at most this far into the rest (semitones)
    natural: bool = False  # flat note starts lifted, long notes sung like a singer (sing_long)
    speed: float = 1.0  # notes under FAST_NOTE s get the acoustic model's speed input up to this (fast_velocity)
    high: int | None = None  # notes at this MIDI number or above, held HIGH_HOLD s or more: their vowels
    high_br: float = -6.0  # less breathy by high_br dB and voiced within high_floor dB of the phrase
    high_floor: float = 2.0  # (high_notes); consonants and short notes untouched
    vowel_br: float | None = None  # every sung vowel (and ん) this many dB less breathy; consonants keep their breath
    hold_late: bool = False  # attack/hold after vibrato and sing_long (the order before 2026-12-02; to compare)
    # candidates for the sound (2026-12-02), off by default until a listening test picks them:
    floor_release: float | None = None  # floor_vowels leaves this last share of a vowel before a rest to fade
    vib_jitter: bool = False  # vibratos with a drifting rate and depth (add_vibrato, sing_long)
    dyn_timbre: float | None = None  # a note's dyn also on its vowels' voicing (+) and breathiness (-), per dB
    gate: bool = True  # gate(): silent margins, quiet inner rests, softer breaths
    gate_soft: bool = False  # gate()'s inner rests eased in and out (cosine) instead of linear steps


@dataclass
class Phrase:
    start: float  # seconds from the start of the song
    wav: np.ndarray
    ph: list[str]
    durs: list[int]
    pitch: np.ndarray  # MIDI units per frame
    settings: dict[str, Any] = field(default_factory=dict)  # the part settings it was sung with (render's per_phrase)


@dataclass
class Plan:
    """A phrase planned by Voice.plan_phrase: its notes (with the silent margins), frames per note, phonemes,
    their frames, the note of each phoneme, the words, the pitch curve [1, n] (MIDI) and the variance curves."""

    notes: list[Note]
    nf: list[int]
    ph: list[str]
    durs: list[int]
    ph_note: list[int]
    words: list[list[str]]
    pitch: np.ndarray
    curves: dict[str, np.ndarray]
    raw_pitch: np.ndarray | None = None  # the pitch graph's own line, before the engine shaped it


# ---------------------------------------------------------------- the exported voice
Session = Any
NOISE_GRAPHS = {"pitch": 1, "variance": 2, "acoustic": 3}  # graphs that draw noise, and their part of its key


def _noise_shape(session: Session, feeds: dict[str, Array], kind: str) -> tuple[int, ...] | None:
    """[1, C, B, frames] when the graph takes its noise as an input (None: it draws its own)."""
    inputs = getattr(session, "get_inputs", None)
    if inputs is None:
        return None
    spec = next((i for i in inputs() if i.name == "noise"), None)
    if spec is None:
        return None
    frames = int((feeds["f0"] if kind == "acoustic" else feeds["pitch"]).shape[1])
    return (*(int(d) for d in spec.shape[:-1]), frames)


SessionFactory = Callable[[Path], Session]


def _set_seed(seed: int) -> None:
    import onnxruntime as ort

    ort.set_seed(seed)


def ort_sessions(providers: Sequence[str] | None = None, threads: int | None = None) -> SessionFactory:
    """A factory of onnxruntime sessions.

    providers: execution providers in order of preference; None is the CPU (and CUDA where it is installed).
    ``"CoreMLExecutionProvider"`` runs only the vocoder on CoreML (the other graphs have dynamic shapes it cannot
    run); if CoreML fails the vocoder falls back to the CPU with a warning. threads: intra-op threads
    (default ``$TOKI_THREADS``, else onnxruntime's own choice).
    """
    if threads is None and os.environ.get("TOKI_THREADS"):
        threads = max(1, int(os.environ["TOKI_THREADS"]))
    coreml = os.environ.get("TOKI_COREML") == "vocoder" or (
        providers is not None and "CoreMLExecutionProvider" in providers
    )

    def make(path: Path) -> Session:
        import onnxruntime as ort

        have = ort.get_available_providers()
        if coreml and "vocoder" in Path(path).parts and "CoreMLExecutionProvider" in have:
            try:
                core = ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL", "ModelFormat": "MLProgram"})
                return ort.InferenceSession(str(path), providers=[core, "CPUExecutionProvider"])
            except Exception as e:  # noqa: BLE001 (any CoreML failure: the CPU instead)
                warnings.warn(f"CoreML could not load {path.name} ({e}); using the CPU", RuntimeWarning, stacklevel=2)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        wanted = [
            p
            for p in (providers or ("CUDAExecutionProvider", "CPUExecutionProvider"))
            if p != "CoreMLExecutionProvider"
        ]
        chosen = [p for p in wanted if p in have] or ["CPUExecutionProvider"]
        return ort.InferenceSession(str(path), so, providers=chosen)

    return make


def _one(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise ValueError(f"{folder}: expected one {pattern}, found {len(hits)} (is this a DiffSinger export folder?)")
    return hits[0]


def _flags(folder: Path) -> dict[str, bool]:
    """use_* / predict_* switches of an export's dsconfig.yaml (which inputs its graphs take)."""
    f = folder / "dsconfig.yaml"
    if not f.exists():
        return {}
    rows = (line.split(":", 1) for line in f.read_text(encoding="utf-8").splitlines() if ":" in line)
    return {k.strip(): v.strip() == "true" for k, v in rows if k.startswith(("use_", "predict_"))}


class Voice:
    """An export folder (acoustic/, variance/, vocoder/) ready to sing.

    seed: the take. An export whose graphs take their noise as an input (toki.json ``"noise_inputs": true``, see
    tools/noise_inputs.py) gets noise drawn from (seed, phrase, graph): the same phrase sings the same whatever ran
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
        self.dict = read_dictionary(ac / "dictionary-ja.txt")
        meta = self.dir / "toki.json"
        self.noise_inputs = bool(meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("noise_inputs"))
        self.phrase = 0  # the phrase being sung (render sets it): part of the noise's key
        self.lanes: dict[str, Lane] = {}  # curves over the song (Score.curves), by lane
        self.t0 = 0.0  # where the phrase's first frame is in the song (s); render sets it

    def run(self, kind: str, feeds: dict[str, Array]) -> list[Array]:
        """Runs one graph (linguistic, dur, pitch, variance, acoustic, vocoder), loading it the first time."""
        if kind not in self._sessions:
            where = {"acoustic": ("acoustic", "*.onnx"), "vocoder": ("vocoder", "*.onnx")}
            folder, pattern = where.get(kind, ("", f"*.{kind}.onnx"))
            if self.seed is not None:  # the seed is process-wide: a voice made after this
                _set_seed(self.seed)  # one must not hand its seed to these graphs
            self._sessions[kind] = self._make(_one(self.dir / folder if folder else self.var_dir, pattern))
        session = self._sessions[kind]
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
                raise ValueError(f"{n.lyric!r} has no vowel to sing")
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
        if o.clamp:
            durs = clamp_durations(ph, durs, words, o.vowel_share, [n.expr.get("vs") for n in notes])
        if any(n.ph_len for n in notes):  # the note's own phoneme lengths win over the model's and clamp's
            durs = set_lengths(ph, durs, words, ph_note, notes)
        ph_dur, n_frames = i64(durs), sum(durs)
        base = np.concatenate([np.full(f, m, np.float32) for f, m in zip(nf, mids)])[None]
        times = frame_times(self.t0, int(base.shape[1]), FT)
        expr = per_note(nf, [n.expr.get("expr", 1.0) for n in notes])
        expr = apply_lane(expr, self.lanes.get("expr"), times)
        pitch = self.run(
            "pitch",
            {
                "encoder_out": enc,
                "ph_dur": ph_dur,
                "note_midi": np.array([mids], np.float32),
                "note_rest": np.array([[n.midi is None for n in notes]]),
                "note_dur": wdur,
                "pitch": base,
                "expr": expr.astype(np.float32),
                "retake": np.ones(base.shape, bool),
                "steps": np.array(o.vsteps, np.int64),
            },
        )[0]
        raw_pitch = np.array(pitch, copy=True)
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
        if not o.hold_late:  # before vibrato and sing_long: hold limits the model's own
            pitch = steady_notes(pitch, nf, notes, o.attack, o.hold)  # fall, not their movement (2026-12-02)
        if o.vibrato or any("vib" in n.expr for n in notes):
            pitch = add_vibrato(
                pitch, nf, notes, min_len=0.62 if o.vibrato and not o.natural else float("inf"), jitter=o.vib_jitter
            )
        if o.natural:
            pitch = sing_long(pitch, nf, notes, jitter=o.vib_jitter)
        if o.hold_late:
            pitch = steady_notes(pitch, nf, notes, o.attack, o.hold)
        pitch = shape_pitch(pitch, nf, notes)
        pitch = apply_lane(
            pitch,
            self.lanes.get("pitch"),
            frame_times(self.t0, int(pitch.shape[1]), FT),
            0.01 if self.lanes.get("pitch") is not None and self.lanes["pitch"].mode == "add" else 1.0,
            base,
        )
        z = np.zeros((1, n_frames), np.float32)
        kinds = [
            k for k in ("energy", "breathiness", "voicing", "tension") if self.flags.get(f"predict_{k}", k != "tension")
        ]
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
        return Plan(notes, nf, ph, durs, ph_note, words, pitch, curves, raw_pitch)

    def _kinds(self) -> list[str]:
        return [
            k for k in ("energy", "breathiness", "voicing", "tension") if self.flags.get(f"predict_{k}", k != "tension")
        ]

    def repredict(self, plan: Plan, o: Options, pitch: Array | None, curves: Array | None) -> Plan:
        """The plan with its pitch (frames where `pitch` [n] is True) and its voice curves (where `curves` [n] is
        True) predicted again around what is kept; None: kept as they are. The phonemes and their lengths stay."""
        idx = np.array([self.ids[x] for x in plan.ph], np.int64)[None]
        div = np.array([[len(w) for w in plan.words]], np.int64)
        wdur = np.array([plan.nf], np.int64)
        enc, _ = self.run("linguistic", {"tokens": idx, "word_div": div, "word_dur": wdur})
        ph_dur = np.array([plan.durs], np.int64)
        n = int(sum(plan.durs))
        mids = fill_rests([x.midi for x in plan.notes])
        new_pitch = np.array(plan.pitch, copy=True)
        if pitch is not None and pitch.any():
            times = frame_times(self.t0, n, FT)
            expr = per_note(plan.nf, [x.expr.get("expr", 1.0) for x in plan.notes])
            expr = apply_lane(expr, self.lanes.get("expr"), times)
            got = self.run(
                "pitch",
                {
                    "encoder_out": enc,
                    "ph_dur": ph_dur,
                    "note_midi": np.array([mids], np.float32),
                    "note_rest": np.array([[x.midi is None for x in plan.notes]]),
                    "note_dur": wdur,
                    "pitch": plan.pitch.astype(np.float32),
                    "expr": expr.astype(np.float32),
                    "retake": pitch[None].astype(bool),
                    "steps": np.array(o.vsteps, np.int64),
                },
            )[0]
            new_pitch[0, pitch] = got[0, pitch]
        new_curves = {k: np.array(v, copy=True) for k, v in plan.curves.items()}
        if curves is not None and curves.any():
            kinds = self._kinds()
            got_c = self.run(
                "variance",
                {
                    "encoder_out": enc,
                    "ph_dur": ph_dur,
                    "pitch": new_pitch.astype(np.float32),
                    **{k: plan.curves[k].astype(np.float32) for k in kinds},
                    "retake": np.repeat(curves[None, :, None], len(kinds), axis=2).astype(bool),
                    "steps": np.array(o.vsteps, np.int64),
                },
            )
            for k, v in zip(kinds, got_c):
                new_curves[k][0, curves] = v[0, curves]
        return replace(plan, pitch=new_pitch, curves=new_curves)

    def voice_phrase(self, plan: Plan, o: Options) -> Phrase:
        """The expensive part: the acoustic graph and the vocoder on a plan."""
        mel, f0, dyn = self.acoustic(plan, o)
        wav = self.vocode(mel, f0)
        gain = dynamics_gain(dyn[0])[: len(wav)]
        wav = wav * np.pad(gain, (0, len(wav) - len(gain)), constant_values=1.0)
        return Phrase(
            0.0, gate(wav, plan.ph, plan.durs, o.gate_soft) if o.gate else wav, plan.ph, plan.durs, plan.pitch[0]
        )

    def vocode(self, mel: Array, f0: Array) -> Array:
        """The waveform of a mel spectrogram and its f0 [1, n] (Hz)."""
        return np.asarray(self.run("vocoder", {"mel": mel, "f0": f0})[0][0], np.float32)

    def acoustic(self, plan: Plan, o: Options) -> tuple[Array, Array, Array]:
        """The mel spectrogram, f0 [1, n] (Hz) and the dynamics (dB per frame) of a plan (its notes' br, dyn, gen and
        ten are read here, so changing them needs no new plan)."""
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
        times = frame_times(self.t0, n_frames, FT)
        breath = apply_lane(breath, self.lanes.get("breathiness"), times)
        voicing = apply_lane(voicing, self.lanes.get("voicing"), times)
        f0 = (440 * 2 ** ((pitch - 69) / 12)).astype(np.float32)
        extra = {}
        if self.flags.get("use_key_shift_embed"):
            extra["gender"] = apply_lane(curve("gen"), self.lanes.get("gender"), times)
        if self.flags.get("use_speed_embed"):
            vel = fast_velocity(nf, o.speed) if o.speed != 1.0 else np.ones((1, n_frames), np.float32)
            if any("vel" in n.expr for n in notes):
                vel = vel * per_note(nf, [n.expr.get("vel", 1.0) for n in notes])
            extra["velocity"] = apply_lane(vel, self.lanes.get("velocity"), times).astype(np.float32)
        if self.flags.get("use_energy_embed"):
            extra["energy"] = curves["energy"].astype(np.float32)
        if self.flags.get("use_tension_embed"):
            extra["tension"] = (curves["tension"] + curve("ten")).astype(np.float32)
        for key, flag in (("gen", "use_key_shift_embed"), ("ten", "use_tension_embed")):
            if not self.flags.get(flag) and key not in self._told and any(n.expr.get(key) for n in notes):
                self._told.add(key)
                log.warning("this export has no control for %s: ignored", key)
        mel = self.run(
            "acoustic",
            {
                **extra,
                "tokens": tokens,
                "durations": ph_dur,
                "f0": f0,
                "breathiness": breath.astype(np.float32),
                "voicing": voicing.astype(np.float32),
                "depth": np.array(o.depth, np.float32),
                "steps": np.array(o.steps, np.int64),
            },
        )[0]
        return mel, f0, apply_lane(curve("dyn"), self.lanes.get("dynamics"), times)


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
