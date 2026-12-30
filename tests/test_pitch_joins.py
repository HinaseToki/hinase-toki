"""Pitch corrections that leave no step, no half vibrato and no slide past the note they come from."""

import numpy as np

from hinase_toki._audio import FT
from hinase_toki._pitch import flatten_notes, shape_pitch, steady_notes
from hinase_toki._score import Note


def test_a_held_note_made_level_has_no_step_where_the_levelling_starts_and_ends():
    """A 2 s note that sags 1.6 semitones: its middle is taken level, and joined to its ends within 60 ms."""
    n = round(2 / FT)
    sag = 69 - 0.8 + 0.8 * np.cos(np.linspace(0, 2 * np.pi, n))
    got = flatten_notes(sag[None].astype("float32"), [n], [Note("ら", 69, 4, {"flat": 1.0})])[0]
    middle = got[round(0.3 / FT) : -round(0.3 / FT)]
    assert np.ptp(middle) < 0.1  # level
    assert np.abs(np.diff(got)).max() < 0.2  # it was 0.68 between two frames


def test_the_last_notes_vibrato_keeps_both_its_halves():
    """hold keeps a last note from falling; it is no limit on the lower half of its vibrato."""
    n, rest = round(1.5 / FT), 20
    t = np.arange(n + rest) * FT
    line = 69 + 0.5 * np.sin(2 * np.pi * 5.5 * t)
    notes = [Note("ら", 69, 3), Note("", None, 1)]
    got = steady_notes(line[None].astype("float32"), [n, rest], notes, None, 0.0)[0]
    late = slice(round(n * 0.6), n - 10)
    assert got[late].max() - 69 > 0.45 and 69 - got[late].min() > 0.4  # it was 0.13


def test_a_last_notes_fall_is_still_held():
    n, rest = round(1.0 / FT), 20
    line = np.full(n + rest, 69.0)
    k = round(0.2 / FT)
    line[n - k :] -= np.minimum(np.arange(k + rest) / k, 1) * 4
    notes = [Note("ら", 69, 2), Note("", None, 1)]
    got = steady_notes(line[None].astype("float32"), [n, rest], notes, None, 0.0)[0]
    assert 69 - got.min() < 1.6  # of 4 semitones
    assert got.max() < 69 + 1e-3  # and nothing is lifted over the note before the fall begins


def test_a_portamento_starts_on_the_note_before_and_not_past_it():
    """The pitch model glides by itself: the slide asked for takes its place, it is not laid on top."""
    a = b = 40
    x = np.clip((np.arange(a + b) - (a - 4)) / 8, 0, 1)
    line = 60 + 7 * (3 * x**2 - 2 * x**3)
    notes = [Note("ら", 60, 1), Note("ら", 67, 1, {"port": 0.15})]
    got = shape_pitch(line[None].astype("float32"), [a, b], notes)[0]
    assert got.min() > 60 - 1e-3  # it was 56.5
    assert abs(got[a] - 60) < 0.3 and abs(got[-1] - 67) < 1e-3
    assert np.abs(np.diff(got[a:])).max() < 1.0
