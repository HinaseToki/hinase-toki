"""The engine's data: how to sing (Options), a sung phrase (Phrase), a planned phrase (Plan)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._score import Note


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
    breaths: str = "auto"  # where she breathes: auto, few, none or score (_score.BREATHS)
    tail: bool = False  # a phrase is silent 30 ms after its last sung frame (_render.place): no hum left in the rest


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
    raw_durs: list[int] | None = None  # the duration graph's lengths fitted to the notes, before clamp and ph_len
    beat: float | None = None  # seconds a beat: a note's written length (a gesture that asks how long a note is)
    # the notes' own vibratos as they are in `pitch`, [1, n], each a share of its depth (_pitch.own_vibrato): kept
    # where a note asks for a level that follows its vibrato (lvib), and stretched and predicted again with the pitch
    vib: np.ndarray | None = None
