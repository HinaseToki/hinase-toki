"""The engine under the one name song making has always used (`en`)."""

from __future__ import annotations

from .._audio import FT, HOP, SR, midi_to_note, note_to_midi  # noqa: F401
from .._curves import (  # noqa: F401
    FAST_NOTE,
    HIGH_HOLD,
    MAX_CONS,
    MIN_CONS,
    MIN_DUR,
    MIN_VOWEL,
    clamp_durations,
    dynamics_gain,
    fast_velocity,
    floor_vowels,
    gate,
    high_notes,
    mark_high,
    phoneme_curve,
    scale_durations,
    vowel_breath,
)
from .._pitch import (  # noqa: F401
    add_vibrato,
    center_notes,
    flatten_notes,
    lift_attacks,
    shape_pitch,
    sing_long,
    steady_notes,
)
from .._render import PHRASE_KEYS, Song, end_cut, phrase_options, render  # noqa: F401
from .._score import (  # noqa: F401
    CEILING,
    CUT_PAUSE,
    EXPRESSION,
    Note,
    breath_len,
    frame_counts,
    phrases,
    read_score,
    score_tempo,
    write_score,
)
from .._text import SUNG, VOWELS, kana_phonemes, last_vowel, read_dictionary  # noqa: F401
from .._voice import PAD, Options, Phrase, Plan, Voice, fill_rests  # noqa: F401
