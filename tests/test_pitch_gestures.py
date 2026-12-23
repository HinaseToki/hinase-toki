"""Pitch gestures a note asks for (kobushi, flip, ovs, drop) and the shape of its vibrato (vib_grow, vib_ramp,
vib_at): each curve's size and timing, that it comes back to the note, and that it is sung and baked as written."""

import numpy as np
import pytest
import yaml

import hinase_toki as toki
from hinase_toki import _pitch, _ustx, _voice, openutau
from hinase_toki._audio import FT
from hinase_toki._score import Note, frame_counts

N = toki.Note
NO_BREATHS = toki.SingOptions(breaths="none")  # the phrase's notes are the score's: no breath before them
CENTS = 5.0  # a gesture's size is within this of what was asked
SECONDS = 0.010  # and its timing within this


def _curve(*notes, beat=0.5, fn=_pitch.gesture_pitch, **more):
    """The cents a function of _pitch adds over each note of a line (a beat is `beat` s), and the notes' frames."""
    frames = frame_counts([n.beats * beat for n in notes])
    added = fn(np.zeros((1, sum(frames)), np.float32), frames, list(notes), **more)[0] * 100
    edges = np.cumsum([0, *frames])
    return [added[a:b].astype(float) for a, b in zip(edges, edges[1:])], frames


def _crossing(y, level, last=False):
    """The time (s) a curve first (or last) crosses `level`, between frames."""
    over = np.flatnonzero((y[:-1] - level) * (y[1:] - level) <= 0)
    i = int(over[-1] if last else over[0])
    return float((i + (level - y[i]) / (y[i + 1] - y[i])) * FT)


def _tops(y):
    return [i for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] > 1.0]


# ---------------------------------------------------------------- kobushi
@pytest.mark.parametrize("count", [1, 2, 3])
def test_a_kobushi_is_that_many_turns_of_the_size_asked_and_comes_back_to_the_note(count):
    (y,), (n,) = _curve(Note("ら", 69, 2, {"kobushi": 80, "kobushi_n": count}))
    tops = _tops(y)
    assert len(tops) == count
    for j, i in enumerate(tops):
        assert y[i] == pytest.approx(80, abs=CENTS)
        assert i * FT == pytest.approx(0.35 * n * FT + 0.045 + 0.12 * j, abs=SECONDS)  # 90 ms each, 30 ms apart
    first, last = tops[0] * FT - 0.045, tops[-1] * FT + 0.045
    t = np.arange(n) * FT
    assert np.all(y[(t < first - SECONDS) | (t > last + SECONDS)] == 0)  # the note itself everywhere else
    assert y[0] == 0 and y[-1] == 0 and y.min() >= 0
    if count > 1:  # between two turns the pitch is back on the note
        between = y[tops[0] : tops[1]]
        assert between.min() == pytest.approx(0, abs=CENTS)


def test_a_kobushi_alone_is_one_turn_and_downward_when_asked_so():
    (y,), _ = _curve(Note("ら", 69, 2, {"kobushi": -60}))
    assert len(_tops(-y)) == 1 and y.min() == pytest.approx(-60, abs=CENTS) and y.max() == 0


def test_a_kobushi_is_left_out_of_a_short_note_and_fits_inside_one_just_long_enough():
    (short,), _ = _curve(Note("ら", 69, 0.8, {"kobushi": 80}))  # 0.4 s
    assert not short.any()
    (y,), _ = _curve(Note("ら", 69, 0.92, {"kobushi": 80, "kobushi_n": 3}))  # 0.46 s
    assert len(_tops(y)) == 3 and y[0] == 0 and y[-1] == 0


def test_more_than_three_turns_are_three():
    (y,), _ = _curve(Note("ら", 69, 4, {"kobushi": 80, "kobushi_n": 9}))
    assert len(_tops(y)) == 3


def _turned(added, frames):
    """Per note of a line: whether the cents added over it hold a turn."""
    edges = np.cumsum([0, *frames])
    return [bool(np.abs(added[a:b]).max() > 1.0) for a, b in zip(edges, edges[1:])]


def test_notes_of_one_written_length_all_get_their_kobushi_however_their_frames_fall():
    """A dotted eighth at tempo 100 is 0.45 s: 38.76 frames, so 38 for some of a row of them and 39 for the rest."""
    beat = 0.6
    notes = [Note("ら", 69, 0.75, {"kobushi": 80}) for _ in range(12)]
    frames = frame_counts([n.beats * beat for n in notes])
    assert set(frames) == {38, 39}
    added = _pitch.gesture_pitch(np.zeros((1, sum(frames)), np.float32), frames, notes, beat)[0] * 100
    assert _turned(added, frames) == [True] * 12
    assert [round(float(y.max())) for y in np.split(added, np.cumsum(frames)[:-1])] == [80] * 12
    # and a note written just under 0.45 s has none, also where its frames are as many as the longer note's
    under = [Note("ら", 69, 0.745, {"kobushi": 80}) for _ in range(12)]  # 0.447 s: 38.5 frames
    frames = frame_counts([n.beats * beat for n in under])
    assert set(frames) == {38, 39}
    added = _pitch.gesture_pitch(np.zeros((1, sum(frames)), np.float32), frames, under, beat)[0] * 100
    assert _turned(added, frames) == [False] * 12


def test_a_note_whose_frames_are_not_its_written_length_s_is_as_long_as_its_frames():
    """Phoneme lengths changed by hand: the note is what is sung, not what the score says."""
    stretched, cut = Note("ら", 69, 0.8, {"kobushi": 80}), Note("ら", 69, 1.2, {"kobushi": 80})  # written 0.4, 0.6 s
    frames = [52, 30]  # sung 0.6 s and 0.35 s
    added = _pitch.gesture_pitch(np.zeros((1, 82), np.float32), frames, [stretched, cut], 0.5)[0] * 100
    assert _turned(added, frames) == [True, False]


def test_every_note_of_0_45_s_in_a_sung_line_gets_its_kobushi(voice):
    row = [N("ら", "A4", 0.75) for _ in range(12)]
    plain, _ = _sung_pitch(voice, toki.Score([*row, N.rest(2)], 100))
    bent, p = _sung_pitch(voice, toki.Score([*(n.replace(kobushi=80) for n in row), N.rest(2)], 100))
    pl = p._plan
    assert set(pl.nf[1:-1]) == {38, 39}
    got = _turned((bent - plain) * 100, pl.nf)
    assert got == [False, *[True] * 12, False]

    # the pitch predicted again around the lengths kept: the same notes
    def again(notes):
        plan = voice.plan(toki.Score([*notes, N.rest(2)], 100), options=NO_BREATHS)
        return np.asarray(voice.replan(plan, keep="durations").phrases[0].pitch, float)

    assert _turned((again(n.replace(kobushi=80) for n in row) - again(row)) * 100, pl.nf) == got


@pytest.mark.parametrize("feel", ["lead", "sweet", "rock"])
@pytest.mark.parametrize(
    "tempo, beats, turned", [(100, 0.75, True), (133, 1.0, True), (98, 0.75, True), (101, 0.75, False)]
)
def test_a_performance_that_moves_note_starts_leaves_the_kobushi_to_the_written_lengths(
    performer, tmp_path, feel, tempo, beats, turned
):
    """The performance's timing starts notes a few ms early or late, so a row of notes written 0.45 s is sung as
    notes of 0.43 to 0.48 s: all of them have their turn all the same, and a row written just under 0.45 s none."""
    score = toki.Score([*(N("ら", "A4", beats) for _ in range(12)), N.rest(2)], tempo)
    asked = "".join(f"  - {{beat: {i * beats}, kobushi: 80}}\n" for i in range(12))
    (tmp_path / "k.feel.yaml").write_text(f"feel: {feel}\nnotes:\n{asked}", encoding="utf-8")
    (tmp_path / "plain.feel.yaml").write_text(f"feel: {feel}\n", encoding="utf-8")
    bent, still = (
        performer.plan(score, feel=str(tmp_path / name), options=NO_BREATHS).phrases[0]
        for name in ("k.feel.yaml", "plain.feel.yaml")
    )
    pl = bent._plan
    assert pl.nf == still._plan.nf
    sung = [n.beats * 60 / tempo for n in pl.notes[1:-1]]
    assert min(sung[:12]) < 0.45 - FT < 0.45 + FT < max(sung[:12])  # the timing has moved them across the limit
    added = (np.asarray(bent.pitch, float) - np.asarray(still.pitch, float)) * 100
    assert _turned(added, pl.nf)[1:13] == [turned] * 12
    # the same line from the performed score (what a project or a retake sings from), and predicted again
    done = performer.perform(score, str(tmp_path / "k.feel.yaml")).score
    again = performer.plan(done, feel="plain", options=NO_BREATHS)
    assert np.array_equal(np.asarray(again.phrases[0].pitch), np.asarray(bent.pitch))
    kept = performer.replan(again, keep="durations").phrases[0]
    flat = performer.replan(
        performer.plan(score, feel=str(tmp_path / "plain.feel.yaml"), options=NO_BREATHS), keep="durations"
    )
    redone = (np.asarray(kept.pitch, float) - np.asarray(flat.phrases[0].pitch, float)) * 100
    assert _turned(redone, pl.nf)[1:13] == [turned] * 12


def test_a_note_moved_by_a_performance_is_known_by_its_written_length_until_its_length_is_changed(performer):
    score = toki.Score([*(N("ら", "A4", 0.75, kobushi=80) for _ in range(12)), N.rest(2)], 100)
    done = performer.perform(score, "lead").score
    moved = [n for n in done if n.beats not in (0.75, 2.0)]
    assert len(moved) > 6 and all(n._written == 0.75 for n in moved)
    assert sum(n.beats for n in done) == pytest.approx(sum(n.beats for n in score))
    n = moved[0]
    same = N("ら", "A4", n.beats, **n.expr)  # what the note is does not include it
    assert same._written is None and n == same and hash(n) == hash(same) and repr(n) == repr(same)
    assert n.replace(flip=50)._written == 0.75 and n.replace(pitch="C4")._written == 0.75
    assert n.replace(beats=2)._written is None and n.replace(beats=2)._engine().written is None
    assert n._engine().written == 0.75 and N._from_engine(n._engine())._written == 0.75
    assert N("ら", "A4", 1)._engine().written is None  # a note as written has nothing to remember
    assert performer.perform(done, "lead").score[done._notes.index(n)]._written == 0.75  # performed once more
    # at a tempo map the engine's beats are the first tempo's: the written length is measured in them too
    mapped = toki.Score(list(done), [(0, 100), (3, 50)])
    _, notes = mapped._for_engine()
    late = [(e, o) for e, o in zip(notes, mapped) if o._written is not None][-1]
    assert late[0].written == pytest.approx(0.75 * 2) and late[0].beats == pytest.approx(late[1].beats * 2)
    # and the lengths decide: a note sung 0.47 s that was written 0.44 s has no turn, one the other way has
    short, long = (
        Note("ら", 69, 0.94, {"kobushi": 80}, written=0.88),
        Note("ら", 69, 0.86, {"kobushi": 80}, written=0.9),
    )
    frames = frame_counts([short.beats * 0.5, long.beats * 0.5])
    added = _pitch.gesture_pitch(np.zeros((1, sum(frames)), np.float32), frames, [short, long], 0.5)[0] * 100
    assert _turned(added, frames) == [False, True]


@pytest.mark.parametrize("count, turns", [(float("inf"), 3), (float("-inf"), 1), (float("nan"), 1), (2.4, 2), (0, 1)])
def test_a_kobushi_n_that_is_no_number_of_turns_is_brought_into_1_to_3(voice, count, turns):
    (y,), _ = _curve(Note("ら", 69, 4, {"kobushi": 80, "kobushi_n": count}))
    assert len(_tops(y)) == turns
    song = voice.sing(_line(kobushi=50, kobushi_n=count))  # and nothing raw comes out of the planning
    assert np.isfinite(song.audio).all()


# ---------------------------------------------------------------- flip
def test_a_flip_breaks_upward_over_the_note_s_last_40_ms():
    (y,), (n,) = _curve(Note("ら", 69, 2, {"flip": 150}))
    end = (n - 1) * FT
    assert y[-1] == pytest.approx(150, abs=CENTS)
    assert np.all(y[np.arange(n) * FT < end - 0.04 - SECONDS] == 0)
    assert _crossing(y, 75) == pytest.approx(end - 0.02, abs=SECONDS)  # halfway up, halfway through
    assert np.all(np.diff(y) >= 0)


def test_a_flip_below_zero_enters_from_above_over_the_note_s_first_30_ms():
    (y,), (n,) = _curve(Note("ら", 69, 2, {"flip": -150}))
    assert y[0] == pytest.approx(150, abs=CENTS)
    assert np.all(y[np.arange(n) * FT > 0.03 + SECONDS] == 0)
    assert _crossing(y, 75) == pytest.approx(0.015, abs=SECONDS)
    assert np.all(np.diff(y) <= 0)


# ---------------------------------------------------------------- overshoot
@pytest.mark.parametrize("before, sign", [(64, 1), (76, -1)])
def test_an_overshoot_goes_past_the_note_in_the_leap_s_direction_and_dies_away(before, sign):
    (_, y), (_, n) = _curve(Note("か", before, 2), Note("ら", 69, 2, {"ovs": 40}))
    top = int(np.argmax(sign * y))
    assert sign * y[top] == pytest.approx(40, abs=CENTS)
    assert top * FT == pytest.approx(_pitch.OVS_RISE, abs=SECONDS)
    t = np.arange(n) * FT
    assert np.all(y[t > top * FT + 0.12 + SECONDS] == 0)  # a raised cosine over 120 ms, then the note
    assert _crossing(sign * y[top:], 20) + top * FT == pytest.approx(top * FT + 0.06, abs=SECONDS)
    assert y[0] == 0 and np.all(sign * y >= 0)  # no step where the note starts
    assert np.abs(np.diff(y)).max() < 25  # and none inside


def test_an_overshoot_needs_a_leap():
    for line in (
        [Note("ら", 69, 2, {"ovs": 40})],  # no note before
        [Note("か", 69, 2), Note("ら", 69, 2, {"ovs": 40})],  # the same pitch again
        [Note("か", 64, 2), Note("", None, 1), Note("ら", 69, 2, {"ovs": 40})],  # after a rest
    ):
        ys, _ = _curve(*line)
        assert not ys[-1].any()


# ---------------------------------------------------------------- drop
@pytest.mark.parametrize("ms", [None, 60, 250])
def test_a_drop_falls_by_the_cents_asked_over_the_note_s_last_stretch(ms):
    (y,), (n,) = _curve(Note("ら", 69, 2, {"drop": 200, **({"drop_ms": ms} if ms else {})}))
    took = (ms or 130) / 1000
    end = (n - 1) * FT
    assert y[-1] == pytest.approx(-200, abs=CENTS)
    assert np.all(y[np.arange(n) * FT < end - took - SECONDS] == 0)
    assert _crossing(y, -100) == pytest.approx(end - took / 2, abs=SECONDS)  # a cosine: half the fall at half time
    assert np.all(np.diff(y) <= 0)


def test_a_drop_takes_at_most_half_of_a_short_note():
    (y,), (n,) = _curve(Note("ら", 69, 0.3, {"drop": 200}))  # 0.15 s
    assert y[-1] == pytest.approx(-200, abs=CENTS) and np.all(y[: n // 2 - 1] == 0)


# ---------------------------------------------------------------- the next note's consonant
def test_the_frames_at_a_note_s_end_that_hold_the_next_note_s_consonants_are_counted():
    words = [["SP", "k"], ["a", "r"], ["a", "N", "t"], ["o"], ["SP"]]  # か ら(n) と, as the engine lays them out
    ph_note = [0, 1, 1, 2, 2, 2, 3, 3, 4]
    assert _pitch.consonant_tails(words, [13, 13, 72, 14, 60, 12, 14, 86, 26], ph_note) == [13, 14, 14, 0, 0]


@pytest.mark.parametrize("tail", [14, 4])
def test_a_flip_and_a_drop_end_where_the_next_note_s_consonant_starts(tail):
    """A note's last frames hold the consonant of the note after it: the break and the fall are sung on the vowel
    before it, whole, and the consonant stays where they end."""
    for key, size, took in (("flip", 150, 0.04), ("drop", -200, 0.13)):
        line = [Note("ら", 69, 2, {key: abs(size)}), Note("と", 69, 2)]
        (y, after), (n, _) = _curve(*line, tails=[tail, 0])
        (alone,), _ = _curve(Note("ら", 69, 2, {key: abs(size)}))
        vowel = n - tail
        assert y[vowel - 1] == pytest.approx(size, abs=CENTS)  # all of it by the vowel's last frame
        assert np.allclose(y[:vowel], alone[tail:], atol=1e-3)  # the same curve, that much earlier
        assert np.all(y[np.arange(n) * FT < (vowel - 1) * FT - took - SECONDS] == 0)
        assert np.all(y[vowel:] == y[vowel - 1]) and not after.any()  # no step inside the note, none after it


def test_turns_that_fit_before_the_next_note_s_consonant_are_sung_before_it():
    (y, _), (n, _) = _curve(Note("ら", 69, 0.92, {"kobushi": 80, "kobushi_n": 3}), Note("と", 69, 2), tails=[4, 0])
    assert len(_tops(y)) == 3 and not y[n - 4 - 2 :].any()
    # where they do not fit there (a long consonant after a note just long enough) they have the whole note
    (y, _), (n, _) = _curve(Note("ら", 69, 0.92, {"kobushi": 80, "kobushi_n": 3}), Note("と", 69, 2), tails=[14, 0])
    assert len(_tops(y)) == 3 and y[-1] == 0


@pytest.mark.parametrize("expr", [{"flip": 150}, {"drop": 200}], ids=lambda e: "+".join(e))
def test_the_voice_sings_a_note_s_last_gesture_on_its_own_vowel(voice, expr):
    plain, _ = _sung_pitch(voice, _line())
    bent, p = _sung_pitch(voice, _line(**expr))
    pl = p._plan
    assert pl.ph[3:6] == ["r", "a", "t"]  # ら's vowel, then と's consonant inside ら's frames
    a = sum(pl.durs[:4])
    vowel, cons = slice(a, a + pl.durs[4]), slice(a + pl.durs[4], a + pl.durs[4] + pl.durs[5])
    assert cons.stop == sum(pl.nf[:3])
    got = np.abs(bent - plain) * 100
    size = max(expr.values())
    assert got[vowel][-1] == pytest.approx(size, abs=CENTS)
    assert (got[vowel] > 1).sum() >= 3 and np.all(np.diff(got[vowel]) >= -1e-3)
    assert np.allclose(got[cons], got[vowel][-1], atol=0.05)
    assert not got[: vowel.start].any() and not got[cons.stop :].any()
    # and where the pitch is predicted again around the lengths kept
    again = voice.replan(voice.plan(_line(**expr), options=NO_BREATHS), keep="durations").phrases[0]
    still = voice.replan(voice.plan(_line(), options=NO_BREATHS), keep="durations").phrases[0]
    redone = np.abs(np.asarray(again.pitch, float) - np.asarray(still.pitch, float)) * 100
    assert redone[vowel][-1] >= size - CENTS


# ---------------------------------------------------------------- written long, sung short
@pytest.mark.parametrize("frames, turns", [(31, 3), (30, 2), (21, 2), (20, 1), (10, 1), (9, 0), (3, 0)])
def test_a_note_written_long_and_sung_short_gets_the_turns_that_fit_and_none_is_cut_off(frames, turns):
    """A start or an end moved by hand (the feel file's `late`) leaves the note its written length, which decides
    whether it has a kobushi; the turns are then laid out on what is sung, and only whole ones."""
    beat = 0.6
    note = Note("ら", 69, frames * FT / beat, {"kobushi": 80, "kobushi_n": 3}, written=0.75)
    line = [note, Note("ら", 69, 2)]
    counts = [frames, frame_counts([2 * beat])[0]]
    added = _pitch.gesture_pitch(np.zeros((1, sum(counts)), np.float32), counts, line, beat)[0] * 100
    y = added[:frames]
    assert len(_tops(y)) == turns and (not turns or y.max() == pytest.approx(80, abs=CENTS))
    assert y[0] == 0 and y[-1] == 0 and not added[frames:].any()  # back on the note before it ends


@pytest.mark.parametrize("late, turns", [(-35, 3), (-150, 2), (-250, 1)])
def test_a_kobushi_on_a_note_a_feel_file_cuts_short_is_over_before_the_note_ends(performer, tmp_path, late, turns):
    score = toki.Score([N("ら", "A4", 1), N("ら", "A4", 0.75), N("ら", "A4", 2), N.rest(2)], 100)
    moved = f"  - {{beat: 1.75, late: {late}}}\n"
    (tmp_path / "k.feel.yaml").write_text(
        f"feel: lead\nnotes:\n  - {{beat: 1, kobushi: 80, kobushi_n: 3}}\n{moved}", encoding="utf-8"
    )
    (tmp_path / "plain.feel.yaml").write_text(f"feel: lead\nnotes:\n{moved}", encoding="utf-8")
    bent, still = (
        performer.plan(score, feel=str(tmp_path / name), options=NO_BREATHS).phrases[0]
        for name in ("k.feel.yaml", "plain.feel.yaml")
    )
    pl = bent._plan
    assert pl.nf == still._plan.nf and pl.notes[2].written == 0.75
    assert pl.nf[2] * FT < 0.45 - (0.02 if late < -100 else 0)  # sung shorter than a kobushi's shortest note
    added = (np.asarray(bent.pitch, float) - np.asarray(still.pitch, float)) * 100
    a = sum(pl.nf[:2])
    y = added[a : a + pl.nf[2]]
    assert len(_tops(y)) == turns and y.max() == pytest.approx(80, abs=CENTS)
    assert y[0] == 0 and y[-1] == 0 and not added[:a].any() and not added[a + pl.nf[2] :].any()


def test_gestures_add_up_and_leave_the_other_notes_alone():
    both = {"ovs": 40, "kobushi": 50, "flip": 100}
    line = [Note("か", 64, 2, {"drop": 100}), Note("ら", 69, 2, both), Note("", None, 1)]
    ys, _ = _curve(*line)
    alone = [
        _curve(line[0], Note("ら", 69, 2, {key: line[1].expr[key]}), line[2])[0][1]
        for key in ("ovs", "kobushi", "flip")
    ]
    assert np.allclose(ys[1], np.sum(alone, axis=0), atol=1e-3)
    assert ys[0][-1] == pytest.approx(-100, abs=CENTS) and not ys[2].any()
    rest, _ = _curve(Note("", None, 2, {"drop": 100, "kobushi": 50, "flip": 100}))
    assert not rest[0].any()  # a rest has no pitch to bend


def test_zero_asks_for_nothing():
    (y,), _ = _curve(Note("ら", 69, 2, {"kobushi": 0, "flip": 0, "ovs": 0, "drop": 0}))
    assert not y.any()


# ---------------------------------------------------------------- vibrato shape
def _vib(**expr):
    """A 2 s note's vibrato (cents per frame) with a square envelope, so that only the keys under test shape it."""
    e = {"vib": 0.5, "vib_rate": 5.0, "vib_delay": 0.4, "vib_in": 0.001, "vib_out": 0.001, **expr}
    (y,), (n,) = _curve(Note("ら", 69, 4, e), fn=_pitch.add_vibrato)
    return y, np.arange(n) * FT


def _zeros(y, t):
    """The times the vibrato crosses the note upward."""
    return np.array([t[i] + FT * -y[i] / (y[i + 1] - y[i]) for i in range(len(y) - 1) if y[i] < 0 <= y[i + 1]])


def test_vib_grow_scales_the_depth_from_one_at_the_vibrato_s_start_to_the_factor_at_the_note_s_end():
    base, t = _vib()
    grown, _ = _vib(vib_grow=1.8)
    on = np.abs(base) > 5
    ratio = grown[on] / base[on]
    want = 1 + 0.8 * (t[on] - 0.4) / (2.0 - 0.4)
    assert np.allclose(ratio, want, atol=0.01)
    assert np.abs(grown[t > 1.8]).max() == pytest.approx(50 * 1.8, abs=CENTS)  # +-90 cents by the end
    assert np.abs(grown[(t > 0.4) & (t < 0.6)]).max() == pytest.approx(50, abs=CENTS + 5)
    assert not grown[t < 0.4 - FT].any()


def test_vib_ramp_speeds_the_vibrato_up_to_the_factor_at_the_note_s_end():
    y, t = _vib(vib_ramp=1.15)
    z = _zeros(y, t)
    rate, at = 1 / np.diff(z), (z[:-1] + z[1:]) / 2
    want = 5.0 * (1 + 0.15 * (at - 0.4) / (2.0 - 0.4))
    assert np.allclose(rate, want, atol=0.2)  # Hz
    assert rate[-1] == pytest.approx(5.0 * 1.15, abs=0.2) and rate[0] == pytest.approx(5.0, abs=0.2)
    assert np.abs(y[t > 0.5]).max() == pytest.approx(50, abs=CENTS)  # the depth is as asked
    plain, _ = _vib()
    assert len(_zeros(plain, t)) < len(z)


def test_vib_at_starts_the_vibrato_at_that_share_of_the_note_whatever_its_delay():
    y, t = _vib(vib_at=0.6)
    assert not y[t < 1.2 - FT].any()
    assert _zeros(y, t)[0] == pytest.approx(1.2 + 1 / 5.0, abs=SECONDS)  # one cycle in: it started on the note
    assert np.flatnonzero(np.abs(y) > 5)[0] * FT == pytest.approx(1.2, abs=2 * SECONDS)
    assert np.abs(y[t > 1.3]).max() == pytest.approx(50, abs=CENTS)
    moved, _ = _vib(vib_delay=0.6 * len(t) * FT)
    assert np.allclose(y, moved, atol=0.01)


def test_the_three_shape_one_vibrato_together_also_with_a_drifting_one():
    for jitter in (False, True):
        frames = frame_counts([2.0])
        note = Note("ら", 69, 4, {"vib": 0.3, "vib_at": 0.25, "vib_grow": 1.5, "vib_ramp": 1.1})
        y = _pitch.add_vibrato(np.zeros((1, frames[0]), np.float32), frames, [note], jitter=jitter)[0] * 100
        t = np.arange(frames[0]) * FT
        assert not y[t < 0.5 - FT].any() and np.abs(y).max() == pytest.approx(45, abs=10 if jitter else CENTS)
        z = _zeros(y, t)
        assert 1 / np.diff(z)[-1] > 1 / np.diff(z)[0]


def test_a_long_note_s_own_vibrato_takes_the_same_shape_under_the_natural_option():
    frames = frame_counts([2.0])

    def sung(**expr):
        y = _pitch.sing_long(np.zeros((1, frames[0]), np.float32), frames, [Note("ら", 69, 4, expr), Note("", None, 1)])
        return y[0, : frames[0]] * 100

    t = np.arange(frames[0]) * FT
    plain, late, grown, fast = sung(), sung(vib_at=0.5), sung(vib_grow=2.0), sung(vib_ramp=1.2)
    held = t < 1.6  # before the phrase's last note falls
    assert not late[t < 1.0 - FT].any() and np.abs(late[held]).max() == pytest.approx(25, abs=CENTS)
    assert np.abs(grown[held]).max() > np.abs(plain[held]).max() * 1.5
    assert _zeros(fast[held], t[held])[-1] < _zeros(plain[held], t[held])[-1] - 0.05  # the cycles come sooner


# ---------------------------------------------------------------- sung and baked
def _line(**expr):
    return toki.Score([N("か", "E4", 2), N("ら", "A4", 2, **expr), N("と", "A4", 2), N.rest(2)], 120)


def _sung_pitch(voice, score):
    """The pitch line (MIDI per frame) the voice plans for the score's first phrase, and the phrase."""
    p = voice.plan(score, options=NO_BREATHS).phrases[0]
    return np.asarray(p.pitch, float), p


@pytest.mark.parametrize(
    "size, expr",
    [
        (80, {"kobushi": 80, "kobushi_n": 2}),
        (150, {"flip": 150}),
        (150, {"flip": -150}),
        (40, {"ovs": 40}),
        (200, {"drop": 200, "drop_ms": 100}),
    ],
    ids=lambda e: "+".join(e) if isinstance(e, dict) else "",
)
def test_the_voice_sings_the_gesture_on_the_pitch_line(voice, size, expr):
    plain, _ = _sung_pitch(voice, _line())
    bent, p = _sung_pitch(voice, _line(**expr))
    pl = p._plan
    got = (bent - plain) * 100
    a = pl.nf[0] + pl.nf[1]  # the margin and か
    tails = _pitch.consonant_tails(pl.words, pl.durs, pl.ph_note)  # ら's last frames hold と's consonant
    assert tails[2] > 0
    (_, want, _, _), _ = _curve(*(Note(n.lyric, n.midi, n.beats, dict(n.expr)) for n in _line(**expr)), tails=tails[1:])
    assert len(want) == pl.nf[2]
    assert np.allclose(got[a : a + pl.nf[2]], want, atol=0.05)  # float32 on a line around MIDI 69
    assert np.abs(want).max() == pytest.approx(size, abs=CENTS)
    assert not got[:a].any() and not got[a + pl.nf[2] :].any()  # the notes around it sing as before


def test_a_score_without_the_keys_never_reaches_the_new_code(voice, monkeypatch):
    score = toki.Score([N("か", "E4", 2, scoop=0.3), N("ら", "A4", 4, vib=0.3, fall=0.5, dyn=-2), N.rest(2)], 120)
    want = voice.plan(score)
    feeds, dyn = voice._engine.conditions(want.phrases[0]._plan, want.options)

    def never(*a, **k):
        raise AssertionError("read without its key")

    monkeypatch.setattr(_voice, "gesture_pitch", never)
    monkeypatch.setattr(_voice, "level_shape", never)
    monkeypatch.setattr(_voice, "own_vibrato", never)
    got = voice.plan(score)
    again, dyn2 = voice._engine.conditions(got.phrases[0]._plan, got.options)
    assert np.array_equal(got.phrases[0].pitch, want.phrases[0].pitch)
    assert np.array_equal(again["f0"], feeds["f0"]) and np.array_equal(dyn2, dyn)


def test_a_pitch_predicted_again_keeps_the_gestures(voice):
    score = _line(drop=200, kobushi=80)
    bent = voice.replan(voice.plan(score), keep="durations").phrases[0]
    plain = voice.replan(voice.plan(_line()), keep="durations").phrases[0]
    got = (np.asarray(bent.pitch, float) - np.asarray(plain.pitch, float)) * 100
    # (the stand-in pitch graph answers with the line it is given, so what it is shaped from holds them already)
    assert got.min() <= -200 + CENTS and got.max() >= 80 - CENTS


def test_a_baked_gesture_reads_back_within_a_cent(voice, tmp_path):
    """OpenUtau's pitch (the notes as steps plus PITD, on its 5-tick grid) against the line the engine sings."""
    from test_openutau import openutau_pitch

    score = toki.Score(
        [
            N("か", "E4", 2, drop=120, drop_ms=160),
            N("ら", "A4", 3, ovs=40, kobushi=80, kobushi_n=3),
            N("と", "A4", 2, flip=-100, vib=0.3, vib_at=0.4, vib_grow=1.5, vib_ramp=1.12),
            N("あ", "G4", 2, flip=120),
            N.rest(2),
        ],
        100,
    )
    openutau.bake(voice, score, tmp_path / "g.ustx")
    part = yaml.safe_load((tmp_path / "g.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    p = voice.plan(score).phrases[0]
    t = p.start - 0.3 + np.arange(len(p.pitch)) * FT
    sung = np.asarray(p.pitch, float)
    # on OpenUtau's own grid: what it computes is the engine's line there, to the cent PITD is written in
    grid = np.arange(0, 9 * 480, 5)
    there = np.interp(grid / 480 * 0.6, t, sung)
    assert np.abs(openutau_pitch(part, 100, grid) - there).max() < 0.01
    assert (np.abs(there - np.round(there - 0.2) - 0.2) > 0.3).sum() > 40  # and the gestures are on it
    # at the engine's frames, between OpenUtau's points: within the 5 cents a gesture may be off
    inside = (t > p.start + 0.02) & (t < p.start + 9 * 0.6 - 0.02)
    ticks = np.array([_ustx._ticks_at(score, float(x)) for x in t[inside]])
    fine = np.arange(ticks.min() // 5 * 5, ticks.max() + 10, 5)
    got = np.interp(ticks, fine, openutau_pitch(part, 100, fine))
    want = sung[inside]
    # where the stand-in steps from note to note within a frame the two grids read different sides of the step
    jump = np.abs(np.diff(want, prepend=want[0])) > 0.5
    steady = ~(jump | np.roll(jump, 1) | np.roll(jump, -1) | np.roll(jump, 2) | np.roll(jump, -2))
    assert steady.mean() > 0.9
    assert np.abs(got - want)[steady].max() < CENTS / 100


# ---------------------------------------------------------------- the keys
KEYS = ("kobushi", "kobushi_n", "flip", "ovs", "drop", "drop_ms", "vib_grow", "vib_ramp", "vib_at", "lvib", "on")


def test_the_keys_are_note_expression_every_voice_has(voice, tmp_path):
    assert set(KEYS) | {"rough_len"} <= set(toki.score.EXPRESSION)
    assert set(KEYS) | {"rough_len"} <= set(voice.info.controls)
    note = N("ら", "A4", 2, **dict.fromkeys(KEYS, 1.0), rough_len=0.2)
    score = toki.Score([note, N.rest(1)], 120)
    for name in ("s.toki.yaml", "s.txt"):
        score.save(tmp_path / name)
        assert toki.Score.load(tmp_path / name)[0] == note


def test_the_performance_keeps_the_keys_a_note_carries(performer):
    written = dict(kobushi=80.0, drop=200.0, vib=0.3, vib_grow=1.5, vib_at=0.4, lvib=1.0, rough_len=0.2)
    score = toki.Score([N("か", "E4", 2, on=40), N("ら", "A4", 4, **written), N.rest(2)], 120)
    for feel in (None, "lead", "shout"):
        ka, ra = (n for n in performer.perform(score, feel).score if n.lyric in ("か", "ら"))
        assert ka.expr["on"] == 40 and {k: ra.expr[k] for k in written} == written


def test_on_written_bare_in_a_yaml_file_is_the_key_not_true(tmp_path):
    path = tmp_path / "s.toki.yaml"
    path.write_text("tempo: 120\nnotes:\n  - [ら, A4, 2, {on: 40, lvib: 1}]\n", encoding="utf-8")
    assert dict(toki.Score.load(path)[0].expr) == {"on": 40.0, "lvib": 1.0}


@pytest.mark.parametrize("keys", ["{1: 5}", "{yes: 5}", "{true: 5, dyn: -2}", "{On: 5}", "{off: 5}"])
def test_only_the_word_on_is_the_key_a_mistyped_one_is_still_refused(tmp_path, keys):
    path = tmp_path / "s.toki.yaml"
    path.write_text(f"tempo: 120\nnotes:\n  - [ら, A4, 2, {keys}]\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match=r"notes\[0\]"):
        toki.Score.load(path)


def test_on_as_a_value_is_still_yaml_s_true_and_a_quoted_key_is_the_key(tmp_path):
    from hinase_toki import _yaml

    assert _yaml.load("a: on\nb: [on, off]\n'on': 3\n") == {"a": True, "b": [True, False], "on": 3}
    assert _yaml.load("on: 40\nlist:\n  - {beat: 0, on: 40}\n  - on: 20\n    yes: 1\n") == {
        "on": 40,
        "list": [{"beat": 0, "on": 40}, {"on": 20, True: 1}],
    }
    assert _yaml.load("") is None
    with pytest.raises(yaml.YAMLError):
        _yaml.load("a: [1")


@pytest.mark.parametrize(
    "line", ["  - {beat: 0, lyric: か, on: 40}", "  - beat: 0\n    lyric: か\n    on: 40", "  - {beat: 0, 'on': 40}"]
)
def test_on_can_be_written_in_a_feel_file_s_note_line_like_any_other_expression(performer, tmp_path, line):
    from hinase_toki import perform

    score = toki.Score([N("か", "E4", 2), N("ら", "A4", 4), N.rest(2)], 120)
    path = tmp_path / "a.feel.yaml"
    path.write_text(f"feel: lead\nnotes:\n{line}\n", encoding="utf-8")
    ka, ra = (n for n in performer.perform(score, perform.Feel.load(path)).score if n.lyric in ("か", "ら"))
    assert ka.expr["on"] == 40 and "on" not in ra.expr
    assert all(isinstance(k, str) for n in performer.perform(score, str(path)).score for k in n.expr)
    # a key that is not a word is still refused there
    path.write_text("feel: lead\nnotes:\n  - {beat: 0, yes: 40}\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match="feel notes, beat 0"):
        performer.perform(score, perform.Feel.load(path))


def test_on_can_be_written_in_a_song_s_feel_settings(tmp_path):
    from hinase_toki.song import spec

    (tmp_path / "s.txt").write_text("か E4 2\nら A4 4\n", encoding="utf-8")
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\nband: {source: none}\nfeel:\n  feel: lead\n  notes:\n    - {beat: 0, on: 40}\n",
        encoding="utf-8",
    )
    assert spec.load(tmp_path / "song.yaml").feel["notes"] == [{"beat": 0, "on": 40}]


def test_a_scoop_comes_up_in_the_time_it_is_given():
    def bend(**e):
        return _pitch.shape_pitch(
            np.full((1, 200), 60.0, "float32"), [200], [Note("か", 60, 1.0, {"scoop": 1.0, **e})]
        )[0]

    assert np.array_equal(bend(), bend(scoop_ms=160))
    at = {ms: int(np.argmax(bend(scoop_ms=ms) > 59.99)) * FT * 1000 for ms in (90, 160, 300)}
    assert at[90] < at[160] < at[300] <= 312
    assert np.isfinite(bend(scoop_ms=0)).all()
