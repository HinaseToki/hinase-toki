"""The reference vocal: onsets, offset, phrase shift, onset snap, score issues (ai/cover/reference.py)."""

import numpy as np
import pytest

from hinase_toki.song import reference as rf
from hinase_toki.song import spec as sp
from hinase_toki.song import _en as en
from test_cover import SR

BEAT = 0.5


def burst(times, total=3.0, dur=0.2):
    y = np.zeros(int(total * SR))
    for t in times:
        a = int(t * SR)
        k = np.arange(int(dur * SR)) / SR
        y[a : a + len(k)] += 0.3 * np.sin(2 * np.pi * 330 * k)
    return y


def track_of(notes, beat, shift_beats=None, off=0.0, total=None):
    """A reference pitch track (t, m) singing `notes`, phrase p moved by shift_beats[p] beats."""
    total = total or sum(n.beats for n in notes) * beat + 3
    t = np.arange(0, total, 0.005)
    m = np.full(len(t), np.nan)
    pos, p, gap = 0.0, 0, False
    for n in notes:
        if n.midi is None and n.beats >= 2:
            if not gap:
                p += 1
            gap = True
        elif n.midi is not None:
            gap = False
            s = shift_beats[p] if shift_beats else 0
            a, b = off + (pos + s) * beat, off + (pos + s + n.beats) * beat
            m[(t >= a) & (t < b)] = n.midi
        pos += n.beats
    return t, m


def song():
    return [
        en.Note("", None, 1),
        en.Note("か", 69, 1),
        en.Note("ら", 71, 1),
        en.Note("", None, 3),
        en.Note("さ", 72, 1),
        en.Note("た", 74, 1),
        en.Note("", None, 3),
    ]


def test_onsets_are_found_where_the_level_rises():
    got = rf.onsets(burst([0.5, 1.0, 1.7]), SR)
    assert len(got) == 3 and np.allclose(got, [0.5, 1.0, 1.7], atol=0.015)


def test_offset_lines_the_reference_up_with_the_score():
    score = np.array([0.5, 1.0, 1.25, 2.0, 2.6])
    ref = np.r_[score + 0.31, 3.9]
    assert rf.offset(ref, score) == pytest.approx(0.31, abs=0.01)


def test_a_phrase_sung_half_a_beat_later_is_moved_there():
    ns = song()
    t, m = track_of(ns, BEAT, shift_beats=[0, 0.5])
    out, shifts = rf.shift_phrases(ns, BEAT, t, m, 0.0)
    assert shifts == [0, 0.5] and sum(n.beats for n in out) == pytest.approx(sum(n.beats for n in ns))
    assert out[3].beats == pytest.approx(3.5) and out[6].beats == pytest.approx(2.5)


def test_a_shift_no_better_than_zero_leaves_the_phrase():
    ns = song()
    t = np.arange(0, 10, 0.005)
    out, shifts = rf.shift_phrases(ns, BEAT, t, np.full(len(t), 70.0), 0.0)
    assert shifts == [0, 0] and [n.beats for n in out] == [n.beats for n in ns]


def test_snap_moves_a_start_at_most_60_ms_and_keeps_the_length():
    ns = song()
    out, moved = rf.snap(ns, BEAT, np.array([0.54, 1.05, 3.7]), 0.0)
    assert moved == 2 and out[0].beats == pytest.approx(1.08) and out[1].beats == pytest.approx(1.02)
    assert out[2].beats == pytest.approx(0.9) and out[4].beats == pytest.approx(1) and out[5].beats == pytest.approx(1)
    assert sum(n.beats for n in out) == pytest.approx(sum(n.beats for n in ns))
    assert rf.targets(ns, BEAT, np.array([0.54]), 0.0) == pytest.approx([0.54, 1.0, 3.0, 3.5])


def test_issues_name_a_wrong_note_and_a_sung_rest():
    ns = song()
    t, m = track_of(ns, BEAT)
    m[(t >= 0.5) & (t < 1.0)] = 71  # か sung a tone higher
    m[(t >= 1.6) & (t < 2.1)] = 70  # voice inside the 3-beat rest
    got = rf.issues(ns, BEAT, t, m, 0.0)
    kinds = sorted((g["kind"], round(g["at"], 1)) for g in got)
    assert kinds == [("missing", 1.6), ("pitch", 0.5)]


def test_no_reference_no_separation(tmp_path, monkeypatch):
    (tmp_path / "s.txt").write_text("か A4 1\n", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("score: s.txt\ntempo: 120\n", encoding="utf-8")
    from hinase_toki.song import band as bd

    monkeypatch.setattr(bd, "separate", lambda *a: pytest.fail("separated"))
    assert rf.vocal(sp.load(tmp_path / "a.yaml")) is None


def test_a_given_reference_vocal_is_used_as_it_is(tmp_path):
    (tmp_path / "s.txt").write_text("か A4 1\n", encoding="utf-8")
    (tmp_path / "v.wav").write_bytes(b"")
    (tmp_path / "a.yaml").write_text("score: s.txt\ntempo: 120\nreference_vocal: v.wav\n", encoding="utf-8")
    assert rf.vocal(sp.load(tmp_path / "a.yaml")) == tmp_path / "v.wav"
