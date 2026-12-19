"""The performance engine's dynamics and diction: what it writes into a score, and that a voice then sings it."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import perform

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
    for feel in (None, "lead", "bright:0.7", "sweet:0.7"):  # what the engine picks by itself, and at its strength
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
    done = perform.perform(_song())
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
