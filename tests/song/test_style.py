import numpy as np

from hinase_toki.song import _en as en
from hinase_toki.song import style as sy

BEAT = 60 / 185


def _notes():
    return [
        en.Note("", None, 2),
        en.Note("か", 64, 1),
        en.Note("ら", 72, 2),
        en.Note("い", 72, 0.25, {"dyn": -2}),
        en.Note("", None, 2),
        en.Note("す", 60, 0.5),
    ]


def test_push_makes_held_notes_fuller_high_notes_louder_and_keeps_what_a_note_already_has():
    ns = _notes()
    sy.push(ns, BEAT)
    held_low, held_high, short_set, short_low = ns[1].expr, ns[2].expr, ns[3].expr, ns[5].expr
    assert held_low["br"] == -3 and held_low["dyn"] == 0 and "high" not in held_low  # 1 + LOW_DB
    assert held_high["br"] == -6 and held_high["high"] == 1 and held_high["dyn"] == 4 and held_high["vib"] == sy.VIB
    assert short_set == {"dyn": -2}  # its own level stays
    assert "br" not in short_low and short_low["dyn"] == -1  # under PUSH_HOLD s


def test_levels_are_smoothed_within_a_phrase_only():
    ns = [
        en.Note("か", 64, 1, {"dyn": 0}),
        en.Note("ら", 64, 1, {"dyn": 4}),
        en.Note("", None, 2),
        en.Note("す", 64, 1, {"dyn": -4}),
    ]
    sy.smooth_levels(ns)
    assert ns[0].expr["dyn"] == 1.0 and ns[1].expr["dyn"] == 3.0 and ns[3].expr["dyn"] == -4


def _reference(ns, shift, scoop_note=2):
    """A pitch track that sings the notes `shift` s late, note `scoop_note` from a semitone below, louder."""
    t = np.arange(0, 12, 0.005)
    m, db = np.full(len(t), np.nan), np.full(len(t), -30.0)
    pos = 0.0
    for i, n in enumerate(ns):
        a, b = pos + shift, pos + shift + n.beats * BEAT
        if n.midi is not None:
            w = (t >= a + 0.03) & (t < b - 0.01)
            m[w] = n.midi
            if i == scoop_note:
                m[(t >= a + 0.03) & (t < a + 0.08)] = n.midi - 1
                db[w] = -22.0
        pos += n.beats * BEAT
    return t, m, db


def test_follow_finds_where_the_reference_sings_and_copies_its_scoops_and_levels():
    ns = _notes()
    t, m, db = _reference(ns, 0.5)
    shift, fit = sy.align(ns, BEAT, t, m, lo=-1, hi=2)
    assert abs(shift - 0.5) < 0.051 and fit > 0.8
    levels, scoops = sy.follow(ns, BEAT, t, m, db, shift)
    assert scoops == 1 and ns[2].expr["scoop"] == 1.2  # 1 st x 1.5, capped
    assert levels[2] > levels[1] and set(levels) == {1, 2, 3, 5}


def test_push_writes_only_the_parts_asked_for():
    from hinase_toki.song import _en as en, style

    notes = [en.Note("あ", 72, 2), en.Note("い", 60, 2)]
    style.push(notes, 0.5, parts=("dyn", "vib"))
    assert all("br" not in n.expr and "high" not in n.expr for n in notes)
    assert all("dyn" in n.expr and "vib" in n.expr for n in notes)
    full = [en.Note("あ", 72, 2)]
    style.push(full, 0.5)
    assert set(full[0].expr) == {"br", "dyn", "high", "vib"}
