"""The performance engine's dynamics and diction: what it writes into a score, and that a voice then sings it."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import perform
from hinase_toki._audio import FT
from hinase_toki._voice import PAD

N = toki.Note
SUNG = lambda s: [n for n in s if n.midi is not None and n.lyric not in ("", "AP")]  # noqa: E731


def _line(midi, per_beat, lyric="ら"):
    return [N(lyric, midi + (i % 3), 1 / per_beat) for i in range(8 * per_beat)] + [N.rest(2)]


def _song():
    """Three low slow lines, three high dense ones, twice: verse, chorus, verse, chorus."""
    return toki.Score(_line(60, 1) * 3 + _line(69, 2) * 3 + _line(60, 1) * 3 + _line(70, 2) * 3, 120)


def _starts(score):
    return np.cumsum([0.0] + [n.beats for n in score])[:-1]


def _in(done, part):
    """The sung notes of a performance that start in a part of the song."""
    return [n for n, b in zip(done.score, _starts(done.score)) if n.midi is not None and part["from"] <= b < part["to"]]


def test_the_soft_parts_are_sung_well_under_the_sung_out_ones_and_nothing_much_over_the_voice():
    for feel in ("auto", "lead", "bright:0.7", "sweet:0.7"):  # what the engine picks by itself, and at its strength
        done = perform.perform(_song(), feel)
        soft, out = (
            np.mean([n.expr.get("dyn", 0.0) for s in done.sections if s["kind"] == kind for n in _in(done, s)])
            for kind in ("soft", "out")
        )
        assert out - soft >= 5.0, feel
        levels = [s["level"] for s in done.sections]
        assert max(levels) <= 0.5 and levels[3] > levels[1] > levels[0]  # built downward: the last chorus on top
        asked = [n.expr.get("dyn", 0.0) for n in SUNG(done.score)]
        assert np.std(asked) >= 3.0 and max(asked) <= perform.ARC_MOST + perform.RISE, feel
    last = perform.perform(_song(), "lead").sections[-1]
    notes = _in(perform.perform(_song(), "lead"), last)
    assert np.mean([n.expr.get("dyn", 0.0) for n in notes[-16:]]) > np.mean(
        [n.expr.get("dyn", 0.0) for n in notes[:16]]
    )  # a part grows


def test_inside_a_line_the_beat_is_stressed_the_top_is_louder_and_the_end_falls_away():
    line = [N("ら", m, 0.5) for m in (60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60)]
    done = perform.perform(toki.Score(line, 60), perform.Feel("lead", elements={"timing": 0}))
    dyn = [n.expr.get("dyn", 0.0) for n in done.score]
    assert dyn[4] > dyn[2] > dyn[3]  # a strong beat, a beat, between the beats
    assert dyn[4] - dyn[5] >= 2.0  # heard, not a fraction of a dB
    assert dyn[-1] < dyn[-3] < dyn[-5] and dyn[-1] == min(dyn)  # the line's end falls away
    arch = [N("ら", m, 1) for m in (60, 64, 67, 72, 67, 64, 60, 60)]
    done = perform.perform(toki.Score(arch, 120), perform.Feel("lead", elements={"timing": 0}))
    dyn = [n.expr.get("dyn", 0.0) for n in done.score]
    assert int(np.argmax(dyn)) in (2, 3, 4) and dyn[3] > dyn[1]  # toward the line's top
    weak, strong = (
        np.std([n.expr.get("dyn", 0.0) for n in perform.perform(toki.Score(arch, 120), f"lead:{s}").score])
        for s in (0.3, 1.0)
    )
    assert strong > 2.5 * weak  # the strength scales it


def test_a_louder_note_is_brighter_and_every_note_is_fitted_to_its_level():
    done = perform.perform(_song(), "lead")
    notes = SUNG(done.score)
    dyn = np.array([n.expr.get("dyn", 0.0) for n in notes])
    tilt = np.array([n.expr.get("tilt", 0.0) for n in notes])
    assert np.corrcoef(dyn, tilt)[0, 1] > 0.98 and tilt.max() > 1.0 and tilt.min() < -1.0
    assert abs(tilt).max() <= 4.0
    assert all(
        n.expr["fit"] == pytest.approx(min(perform.FIT_MOST, perform.FIT * 0.8)) for n in _in(done, done.sections[-1])
    )
    assert all(0 < n.expr["fit"] <= perform.FIT_MOST for n in notes)


def test_a_held_note_swells_and_decays_inside_itself():
    score = toki.Score([N("ら", 60, 0.5), N("ら", 60, 0.5), N("ら", 64, 4), N("ら", 62, 1), N("ら", 60, 4)], 120)
    done = perform.perform(score, perform.Feel("lead", elements={"timing": 0, "breath": 0.5, "release": 0}))
    lane = done.score.curves["dynamics"]._lane()
    at = lambda *t: lane.values(np.array(t))[0]  # noqa: E731
    start, peak, end = at(0.52, 0.5 + 0.4 * 2.0, 2.48)  # the second note: 0.5 .. 2.5 s
    assert start < -0.5 and peak > 0.5 and end < start  # under its level, over it, then away
    assert at(0.1, 0.3) == pytest.approx([0.0, 0.0], abs=0.05)  # a short note has no shape of its own
    assert not perform.perform(
        score, perform.Feel("lead", elements={"dynamics": 0, "breath": 0.5, "release": 0})
    ).score.curves


def test_dynamics_at_zero_writes_none_of_it_and_a_persons_own_values_stay():
    done = perform.perform(_song(), perform.Feel("lead", elements={"dynamics": 0}))
    assert not any(k in n.expr for n in done.score for k in ("dyn", "fit", "tilt"))
    mine = _song()._with([n.replace(dyn=-2.0) if i == 3 else n for i, n in enumerate(_song())])
    kept = perform.perform(mine, "lead").score[3]
    assert kept.expr["dyn"] == -2.0 and "fit" not in kept.expr and "tilt" not in kept.expr
    told = perform.perform(_song(), perform.Feel("lead", notes=[{"beat": 2, "dyn": 5.0, "tilt": -1.0, "art": 0.9}]))
    got = told.score[2]
    assert (
        got.expr["art"] == 0.9
        and got.expr["tilt"] == -1.0
        and got.expr["dyn"] != perform.perform(_song(), "lead").score[2].expr["dyn"]
    )
    own = _song()._with(
        [n.replace(art=0.1, vs=0.4, tilt=2.0, fit=0.0) if i == 30 else n for i, n in enumerate(_song())]
    )
    kept = perform.perform(own, "lead").score[30]
    assert (kept.expr["art"], kept.expr["vs"], kept.expr["tilt"], kept.expr["fit"]) == (0.1, 0.4, 2.0, 0.0)


# ---------------------------------------------------------------- diction
def test_diction_is_one_element_from_0_to_1_set_like_the_others():
    assert "diction" in perform.ELEMENTS and all("diction" in m for m in perform.MANNERS.values())
    done = perform.perform(_song(), "auto")
    assert done.elements["diction"] == pytest.approx(0.7 * perform.MANNERS["lead"]["diction"])
    assert perform.perform(_song(), "clear").elements["diction"] == 1.0
    assert perform.perform(_song(), "plain").elements["diction"] == 0.0
    more = perform.perform(_song(), perform.Feel("lead").with_set(["diction=1"]))
    assert more.elements["diction"] == 1.0
    assert perform.perform(_song(), {"feel": "lead", "elements": {"diction": 0.2}}).elements["diction"] == 0.2
    for bad in (2, -0.1, "much"):
        with pytest.raises(toki.ScoreError, match="diction"):
            perform.Feel("lead", elements={"diction": bad})
    with pytest.raises(toki.ScoreError, match="diction"):
        perform.Feel("lead").with_set(["diction=3"])


def test_diction_articulates_short_notes_most_and_keeps_their_vowels_long():
    fast = [N("な", 60 + i % 3, 0.25) for i in range(16)]  # 0.125 s each
    slow = [N("な", 60 + i % 3, 2) for i in range(4)]  # 1 s each
    done = perform.perform(toki.Score([*fast, N.rest(2), *slow], 120), "lead")
    q = done.elements["diction"]
    quick, held = SUNG(done.score)[:16], SUNG(done.score)[16:]
    assert all(n.expr["art"] == pytest.approx(q, abs=0.006) for n in quick)
    assert all(n.expr["art"] == pytest.approx(0.6 * q, abs=0.006) for n in held)
    assert all(n.expr["vs"] == pytest.approx(0.5 + 0.2 * q, abs=0.006) for n in quick)  # the vowel's share of the note
    assert not any("vs" in n.expr for n in held)
    none = perform.perform(toki.Score([*fast, N.rest(2), *slow], 120), perform.Feel("lead", elements={"diction": 0}))
    assert not any("art" in n.expr or "vs" in n.expr for n in none.score)
    full = perform.perform(toki.Score(fast, 120), perform.Feel("lead", elements={"diction": 1}))
    assert all(n.expr["art"] == 1.0 and n.expr["vs"] == 0.7 for n in SUNG(full.score))


def test_a_section_can_have_its_own_diction_and_dynamics():
    base = perform.perform(_song(), "lead")
    own = [dict(s) for s in base.sections]
    own[0].update(diction=1.0, dynamics=0.0)
    done = perform.perform(_song(), perform.Feel("lead", sections=own))
    first, rest = _in(done, done.sections[0]), _in(done, done.sections[1])
    was = _in(base, base.sections[0])
    assert all(n.expr["art"] > o.expr["art"] for n, o in zip(first, was))
    assert rest == _in(base, base.sections[1])
    assert all("fit" not in n.expr for n in first) and all("fit" in n.expr for n in rest)


def test_the_feel_file_lists_diction_and_an_older_file_without_it_still_sings(tmp_path):
    done = perform.perform(_song(), "lead:0.6")
    f = done.save(tmp_path / "vocal.feel.yaml")
    text = f.read_text(encoding="utf-8")
    assert f"  diction: {done.elements['diction']:g}" in text and "  dynamics:" in text
    again = perform.perform(_song(), f)
    assert list(again.score) == list(done.score) and again.elements == done.elements
    f.write_text(text.replace(f"  diction: {done.elements['diction']:g}", "  diction: 1"), encoding="utf-8")
    louder = perform.perform(_song(), f)
    assert louder.elements["diction"] == 1.0 and SUNG(louder.score)[30].expr["art"] > SUNG(done.score)[30].expr["art"]
    old = "\n".join(ln for ln in text.splitlines() if "diction" not in ln and not ln.startswith("engine:")) + "\n"
    f.write_text(old, encoding="utf-8")  # a file from before the element: the engine decides it
    assert perform.perform(_song(), f).elements["diction"] == done.elements["diction"]


# ---------------------------------------------------------------- sung
def test_what_is_asked_is_what_is_sung(performer):
    """The stand-in voice sings every note at one level: with the engine each comes out as loud as it was asked."""
    from hinase_toki.song import diction

    song = performer.sing(_song(), feel="lead")
    score = song.plan.performance.score
    rep = diction.evenness(song.audio, score)
    assert rep["follows"] > 0.95 and rep["note_sd"] >= 3.0 and rep["contrast"] >= 5.0
    assert rep["asked_sd"] == pytest.approx(rep["note_sd"], abs=0.8)
    assert np.abs(song.audio).max() <= 0.98 + 1e-6  # the ceiling: louder is never clipped
    plain = performer.sing(_song(), feel="plain")
    assert diction.evenness(plain.audio, score)["note_sd"] < 0.5  # the voice alone: every note alike


# ---------------------------------------------------------------- the level's shape: a soft onset, a level vibrato


def _phrase(voice, notes, breaths="none", **experimental):
    """The plan of a score's first phrase (its notes between two margins), and the whole plan."""
    plan = voice.plan(toki.Score(notes, 120), options=toki.SingOptions(breaths=breaths), _experimental=experimental)
    return plan.phrases[0]._plan, plan


def _frames_of(pl, lyric_index, sung=True):
    """The frames of a note's vowels (or, sung=False, of its consonants) in a phrase's plan."""
    from hinase_toki._text import SUNG as VOICED

    pos, out = 0, []
    for p, d, k in zip(pl.ph, pl.durs, pl.ph_note):
        if k == lyric_index and (p in VOICED) == sung:
            out += range(pos, pos + d)
        pos += d
    return np.array(out)


def test_a_soft_onset_rises_from_6_db_under_to_the_note_s_level_over_the_time_asked(voice):
    from hinase_toki._audio import FT
    from hinase_toki._curves import level_shape

    pl, _ = _phrase(voice, [N("か", "A4", 2, on=40), N("ら", "A4", 2), N.rest(2)])
    got = level_shape(pl.ph, pl.durs, pl.ph_note, pl.notes)
    vowel, consonant = _frames_of(pl, 1), _frames_of(pl, 1, sung=False)
    assert got[vowel[0]] == pytest.approx(-6.0)  # not from -12: that is a fader
    t = (vowel - vowel[0]) * FT
    assert np.all(got[vowel[t >= 0.04]] == 0) and np.all(np.diff(got[vowel]) >= 0)
    half = np.interp(-3.0, got[vowel[:6]], t[:6])  # a raised cosine: half the way at half the time
    assert half == pytest.approx(0.02, abs=0.003)
    assert len(consonant) and not got[consonant].any()  # the k before it is as loud as ever
    assert not np.delete(got, vowel).any()


def test_a_soft_onset_is_at_most_60_ms_and_is_not_read_inside_a_line():
    from hinase_toki._audio import FT
    from hinase_toki._curves import level_shape
    from hinase_toki._score import Note

    soft = {"on": 40.0}
    notes = [
        Note("", None, 1),
        Note("か", 69, 2, {"on": 500.0}),  # the line's first note
        Note("ら", 69, 2, dict(soft)),  # inside the line
        Note("AP", None, 1, dict(soft)),  # a breath has no onset
        Note("と", 69, 2, dict(soft)),  # after the breath: a line starts
        Note("", None, 1, dict(soft)),
        Note("あ", 69, 2, dict(soft)),  # after a rest
        Note("", None, 1),
    ]
    ph = ["SP", "k", "a", "r", "a", "AP", "t", "o", "SP", "a", "SP"]
    ph_note = [0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7]
    durs = [20, 6, 40, 6, 40, 20, 6, 40, 20, 40, 20]
    got = level_shape(ph, durs, ph_note, notes)
    at = np.cumsum([0, *durs])
    ka, ra, to, a = (got[at[k] : at[k + 1]] for k in (2, 4, 7, 9))
    t = np.arange(40) * FT
    assert ka[0] == pytest.approx(-6.0) and np.all(ka[t >= 0.06] == 0) and ka[t < 0.05].max() < 0  # 60 ms, not 500
    assert not ra.any()
    for onset in (to, a):
        assert onset[0] == pytest.approx(-6.0) and np.all(onset[t >= 0.04] == 0) and onset[1] < 0
    assert not np.concatenate([got[at[k] : at[k + 1]] for k in (0, 1, 3, 5, 6, 8, 10)]).any()
    assert not level_shape(ph, durs, ph_note, [n.copy(expr={}) for n in notes]).any()
    assert not level_shape(ph, durs, ph_note, [n.copy(expr={"on": 0.0}) for n in notes]).any()


def _rise(ms, frames):
    """A soft onset as asked: the raised cosine from -6 dB to 0 over `ms`, frame by frame."""
    from hinase_toki._audio import FT

    x = np.clip(np.arange(frames) * FT / (ms / 1000), 0.0, 1.0)
    return -6.0 * (0.5 + 0.5 * np.cos(np.pi * x))


def test_a_soft_onset_longer_than_its_vowel_goes_on_through_what_follows_with_no_step():
    from hinase_toki._curves import level_shape
    from hinase_toki._score import Note

    soft = {"on": 60.0}
    # か of two frames and then ら; か with a 4-frame vowel and its own N; a 1-frame vowel before a rest
    for ph, ph_note, durs, notes in (
        (
            ["SP", "k", "a", "r", "a", "SP"],
            [0, 1, 1, 2, 2, 3],
            [20, 8, 2, 3, 60, 20],
            [Note("", None, 1), Note("か", 69, 0.125, dict(soft)), Note("ら", 69, 2), Note("", None, 1)],
        ),
        (
            ["SP", "k", "a", "N", "r", "a", "SP"],
            [0, 1, 1, 1, 2, 2, 3],
            [20, 8, 4, 11, 6, 60, 20],
            [Note("", None, 1), Note("か", 69, 0.25, dict(soft)), Note("ら", 69, 2), Note("", None, 1)],
        ),
    ):
        got = level_shape(ph, durs, ph_note, notes)
        at = int(np.cumsum(durs)[1])  # the first vowel's first frame
        assert np.allclose(got[at : at + 10], _rise(60, 10), atol=1e-6)  # the whole rise, over the time asked
        assert got[at] == pytest.approx(-6.0) and not got[:at].any() and not got[at + 6 :].any()
        assert np.diff(got[at:]).max() < 1.9  # the cosine's own steepest frame: no step where the vowel ends
        for none in (float("nan"), -5.0):  # no length, no onset (and nothing raw comes out)
            assert not level_shape(ph, durs, ph_note, [n.copy(expr={"on": none}) for n in notes]).any()
    # a pause ends it: nothing is written on a rest or a breath
    for pause in ("SP", "AP"):
        ph, ph_note, durs = ["SP", "a", pause, "r", "a", "SP"], [0, 1, 2, 3, 3, 4], [20, 2, 30, 6, 60, 20]
        notes = [
            Note("", None, 1),
            Note("あ", 69, 0.1, dict(soft)),
            Note("", None, 1),
            Note("ら", 69, 2),
            Note("", None, 1),
        ]
        got = level_shape(ph, durs, ph_note, notes)
        assert np.allclose(got[20:22], _rise(60, 2), atol=1e-6) and not got[22:].any()


def test_a_short_first_vowel_is_sung_with_the_whole_soft_onset(voice):
    for first, beats in (
        (N("か", "A4", 0.25, on=60, phonemes=["k", "a", "N"]), 0.25),
        (N("か", "A4", 0.125, on=60), 0.125),
    ):
        pl, plan = _phrase(voice, [first, N("ら", "A4", 2), N.rest(2)])
        still, _ = _phrase(voice, [first.replace(on=None), N("ら", "A4", 2), N.rest(2)])
        added = (voice._engine.conditions(pl, plan.options)[1] - voice._engine.conditions(still, plan.options)[1])[0]
        vowel = _frames_of(pl, 1)
        assert pl.ph[pl.ph_note.index(1) + 1] == "a" and pl.durs[pl.ph_note.index(1) + 1] < 6  # shorter than 60 ms
        at = int(vowel[0])
        assert np.allclose(added[at : at + 10], _rise(60, 10), atol=1e-5)
        assert not added[:at].any() and not added[at + 6 :].any() and np.diff(added).max() < 1.9


def _vibrato_and_level(voice, longer, keep):
    """A line whose second note has a vibrato and a level vibrato, the first note's vowel made `longer` frames
    longer by hand and planned again: the pitch vibrato (cents) and the level (dB) as they are then sung, and the
    phrase's plan."""

    def planned(**expr):
        plan = voice.plan(toki.Score([N("か", "E4", 2), N("ら", "A4", 6, **expr), N.rest(2)], 120))
        phrase = plan.phrases[0]
        phrase.durations[phrase.phonemes.index("a")] += longer
        return voice.replan(plan, keep=keep) if longer else plan

    plan, still = planned(vib=0.5, lvib=2), planned(vib=0)
    p = plan.phrases[0]
    level = voice._engine.conditions(p._plan, plan.options)[1][0]
    return (np.asarray(p.pitch, float) - np.asarray(still.phrases[0].pitch, float)) * 100, level, p._plan


@pytest.mark.parametrize("longer", [0, 3, 7, 12, 20])
def test_a_level_vibrato_stays_with_the_pitch_vibrato_when_lengths_are_changed_by_hand(voice, longer):
    """The note has no vib_rate of its own: the engine's rate depends on where the note starts, and after the
    edit the note starts elsewhere while the pitch kept is the one planned before."""
    pitch, level, pl = _vibrato_and_level(voice, longer, "pitch")
    assert np.abs(pitch).max() == pytest.approx(50, abs=5) and np.abs(level).max() == pytest.approx(2.0, abs=0.1)
    assert np.corrcoef(pitch, level)[0, 1] > 0.999
    vowel = _frames_of(pl, 3)[6:-6]  # (a breath, か, ら) away from the vowel's edges, where the level eases in
    assert np.allclose(level[vowel], 2.0 * pitch[vowel] / 50, atol=0.01)  # louder as it rises, by the dB asked
    assert not np.delete(level, _frames_of(pl, 3)).any()


@pytest.mark.parametrize("longer", [3, 12])
def test_a_level_vibrato_follows_a_pitch_that_is_predicted_again(voice, longer):
    """keep="durations": the pitch is predicted and shaped again on the notes' new frames, and its vibrato is the
    one the level follows. (The stand-in pitch graph answers with the line it is given, the old vibrato still on
    it, so the level is held against the vibrato that shaping adds, not against the stand-in's sum.)"""
    from hinase_toki._curves import level_shape
    from hinase_toki._pitch import own_vibrato

    _, level, pl = _vibrato_and_level(voice, longer, "durations")
    want = level_shape(pl.ph, pl.durs, pl.ph_note, pl.notes, own_vibrato(pl.nf, pl.notes))
    assert np.abs(want).max() == pytest.approx(2.0, abs=0.1) and np.allclose(level, want, atol=1e-5)


def test_a_level_vibrato_follows_a_retake_of_part_of_the_line(voice):
    """The first note's vowel is made longer by hand first, so the vibrato the plan keeps (stretched with the
    pitch) is not the one its notes would be given now: after the retake the frames predicted again carry the
    vibrato of the line shaped again, the others the one kept."""
    from hinase_toki._curves import level_shape
    from hinase_toki._pitch import own_vibrato

    plan = voice.plan(toki.Score([N("か", "E4", 2), N("ら", "A4", 6, vib=0.5, lvib=2), N.rest(2)], 120))
    phrase = plan.phrases[0]
    phrase.durations[phrase.phonemes.index("a")] += 12
    song = voice.render(voice.replan(plan, keep="pitch"))
    was = song.plan.phrases[0]._plan
    kept, fresh = np.array(was.vib[0], copy=True), own_vibrato(was.nf, was.notes).astype(np.float32)
    at = (1.5, 2.5)
    pl = voice.retake(song, at=at).plan.phrases[0]._plan
    times = song.plan.phrases[0].start - PAD + np.arange(len(kept)) * FT
    inside, outside = (times >= at[0] + 0.05) & (times < at[1] - 0.05), (times < at[0] - 0.05) | (times > at[1] + 0.05)
    assert np.abs(kept - fresh)[inside].max() > 0.5 and np.abs(kept - fresh)[outside].max() > 0.5  # the test bites
    assert np.array_equal(pl.vib[0][inside], fresh[inside]) and np.array_equal(pl.vib[0][outside], kept[outside])
    level = voice._engine.conditions(pl, song.plan.options)[1][0]
    assert np.allclose(level, level_shape(pl.ph, pl.durs, pl.ph_note, pl.notes, pl.vib[0]), atol=1e-5)
    assert np.abs(level[inside]).max() == pytest.approx(2.0, abs=0.1)


def test_a_level_vibrato_follows_the_vibrato_a_late_hold_leaves(voice):
    """The option to compare with (hold_late) limits a phrase's last note after its vibrato is in the pitch: the
    vibrato stays whole (it lost its lower half), and the level moves with it."""

    def planned(late, **expr):
        notes = [N("か", "E4", 2), N("ら", "A4", 6, **expr), N.rest(2)]
        plan = voice.plan(toki.Score(notes, 120), _experimental={"hold_late": late})
        return plan.phrases[0]._plan, voice._engine.conditions(plan.phrases[0]._plan, plan.options)[1][0]

    for shape in ({}, dict(vib_grow=2, vib_ramp=1.2, vib_at=0.5)):
        for late in (False, True):
            (pl, level), (still, flat) = planned(late, vib=0.5, lvib=2, **shape), planned(late, vib=0, **shape)
            pitch, level = (pl.pitch[0] - still.pitch[0]).astype(float) * 100, level - flat
            vowel = _frames_of(pl, 3)[6:-6]  # (a breath, か, ら)
            end = vowel[len(vowel) * 2 // 3 :]  # late in the note, where the hold is: it leaves the vibrato whole
            assert pitch[end].max() > 45 and pitch[end].min() < -45
            assert np.allclose(level[vowel], 2.0 * pitch[vowel] / 50, atol=0.02)
            assert np.corrcoef(pitch[vowel], level[vowel])[0, 1] > 0.999


def test_a_plan_keeps_the_vibrato_only_where_a_note_asks_for_its_level(voice):
    with_level = voice.plan(toki.Score([N("か", "E4", 2), N("ら", "A4", 6, vib=0.5, lvib=2), N.rest(2)], 120))
    without = voice.plan(toki.Score([N("か", "E4", 2), N("ら", "A4", 6, vib=0.5), N.rest(2)], 120))
    kept = with_level.phrases[0]._plan.vib
    assert kept is not None and kept.shape == with_level.phrases[0]._plan.pitch.shape and kept.dtype == np.float32
    assert without.phrases[0]._plan.vib is None
    assert voice.replan(without, keep="durations").phrases[0]._plan.vib is None
    # a plan that does not carry it (made by hand, or its notes given the key afterwards) is sung from its notes
    bare = voice.replan(with_level, keep="pitch")
    bare.phrases[0]._plan.vib = None
    a, b = (voice._engine.conditions(p.phrases[0]._plan, p.options)[1] for p in (with_level, bare))
    assert np.allclose(a, b, atol=1e-6) and np.abs(a).max() == pytest.approx(2.0, abs=0.1)


def test_a_level_vibrato_moves_with_the_pitch_vibrato_by_the_db_asked(voice):
    from hinase_toki._curves import level_shape
    from hinase_toki._pitch import own_vibrato

    shape = dict(vib=0.3, vib_rate=5.5, vib_at=0.3, vib_grow=1.6, vib_ramp=1.1)
    for jitter in (False, True):
        notes = [N("か", "A4", 2), N("ら", "A4", 6, lvib=1.5, **shape), N.rest(2)]
        pl, plan = _phrase(voice, notes, vib_jitter=jitter)
        still, _ = _phrase(voice, [notes[0], notes[1].replace(vib=0.0), notes[2]], vib_jitter=jitter)
        wave = own_vibrato(pl.nf, pl.notes, jitter)
        got = level_shape(pl.ph, pl.durs, pl.ph_note, pl.notes, wave)
        vowel = _frames_of(pl, 2)[6:-6]  # away from the vowel's edges, where the level eases in
        pitch = (pl.pitch[0] - still.pitch[0])[vowel]  # the vibrato as it is sung, semitones
        assert np.abs(pitch).max() == pytest.approx(0.3 * 1.6, abs=0.1)
        assert np.allclose(got[vowel], 1.5 * pitch / 0.3, atol=0.01)  # in phase, same start, growth and rate
        assert np.corrcoef(got[vowel], pitch)[0, 1] > 0.999
        assert not got[_frames_of(pl, 1)].any() and not got[_frames_of(pl, 2, sung=False)].any()
        # without the wave, or without a vibrato of its own, the note's level stays where it is
        assert not level_shape(pl.ph, pl.durs, pl.ph_note, pl.notes).any()
        none = own_vibrato(still.nf, still.notes)
        assert not none.any() and not level_shape(still.ph, still.durs, still.ph_note, still.notes, none).any()


def test_the_level_s_shape_is_part_of_the_dynamics_the_voice_sings_and_bakes(voice, tmp_path):
    import yaml

    from hinase_toki import openutau

    plain = [N("か", "A4", 2, dyn=-3), N("ら", "A4", 6, vib=0.3, vib_rate=5.0, vib_delay=0.5), N.rest(2)]
    shaped = [plain[0].replace(on=60), plain[1].replace(lvib=2.0), plain[2]]
    (a, pa), (b, pb) = _phrase(voice, plain), _phrase(voice, shaped)
    (fa, da), (fb, db) = voice._engine.conditions(a, pa.options), voice._engine.conditions(b, pb.options)
    assert all(np.array_equal(fa[k], fb[k]) for k in fa)  # the level alone: what the model is given stays
    assert db.dtype == da.dtype and db.shape == da.shape
    from hinase_toki._curves import level_shape
    from hinase_toki._pitch import own_vibrato

    want = level_shape(b.ph, b.durs, b.ph_note, b.notes, own_vibrato(b.nf, b.notes))
    assert np.allclose(db[0] - da[0], want, atol=1e-5) and np.abs(want).max() == pytest.approx(6.0, abs=0.01)
    vowel = _frames_of(b, 2)
    assert (db[0] - da[0])[vowel].max() == pytest.approx(2.0, abs=0.1)
    assert (db[0] - da[0])[vowel].min() == pytest.approx(-2.0, abs=0.1)
    # sung: quieter at the soft onset, louder and quieter with the vibrato
    loud, soft = (voice._engine.voice_phrase(x, pa.options).wav for x in (a, b))
    onset = _frames_of(b, 1)[0] * 512
    first = slice(onset + 256, onset + 512)  # a frame's level is reached at its middle
    assert np.abs(soft[first]).max() < 0.6 * np.abs(loud[first]).max()
    later = slice(onset + 8 * 512, onset + 16 * 512)
    assert np.array_equal(soft[later], loud[later])
    held = slice(vowel[60] * 512, vowel[-20] * 512)
    assert np.abs(soft[held]).max() > 1.2 * np.abs(loud[held]).max()
    # baked: DYN (0.1 dB) carries it with no change to the bake
    openutau.bake(voice, toki.Score(shaped, 120), tmp_path / "s.ustx")
    part = yaml.safe_load((tmp_path / "s.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    dyn = next(c for c in part["curves"] if c["abbr"] == "dyn")
    on_ka = [y for x, y in zip(dyn["xs"], dyn["ys"]) if x < 2 * 480]
    on_ra = [y for x, y in zip(dyn["xs"], dyn["ys"]) if 3 * 480 < x < 7 * 480]
    assert min(on_ka) == pytest.approx(-90, abs=6)  # -3 dB and the onset's -6 dB
    assert max(on_ra) == pytest.approx(20, abs=2) and min(on_ra) == pytest.approx(-20, abs=2)
