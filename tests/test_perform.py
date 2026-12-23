"""The performance engine: what it decides from a score, what a person can decide instead, and what it must not do."""

import json

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn, make_voice_dir
from hinase_toki import _yaml, cli, perform
from hinase_toki._audio import FT
from hinase_toki.errors import ScoreError

N = toki.Note
SUNG = lambda s: [n for n in s if n.midi is not None and n.lyric not in ("", "AP")]  # noqa: E731


def _song(tempo=120):
    """Two lines, a long rest, the first line again: steps, a leap of a sixth, held last notes."""
    line = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 0.5), N("あ", 65, 0.5), N("わ", 72, 3)]
    return toki.Score([*line, N.rest(2), N("て", 67, 1), N("な", 65, 1), N("す", 64, 2), N.rest(2), *line], tempo)


def _times(score):
    out, beat = [], 0.0
    for n in score:
        out.append(score.time_at(beat))
        beat += n.beats
    return out


# ---------------------------------------------------------------- level 0: nothing given
def test_plain_is_the_score_as_it_came():
    s = _song()
    done = perform.perform(s, "plain")
    assert done.plain and list(done.score) == list(s) and done.score.curves == {} and done.touched == {}
    assert s == _song()  # the score given is never changed


def test_nothing_given_is_sung_exactly_and_a_score_with_its_own_expression_as_written():
    done = perform.perform(_song())
    assert (done.manner, done.strength, done.rev, done.chosen) == ("exact", 1.0, 2, "")
    assert done.score == perform.perform(_song(), perform.DEFAULT).score
    own = toki.Score([n.replace(vib=0.2) if i < 4 else n for i, n in enumerate(_song())], 120)
    for feel in (None, perform.Feel.parse(None).with_set([])):  # as Python gives it, and as the command does
        assert perform.perform(own, feel).plain
    assert not perform.perform(own, "exact").plain  # asked for by name: sung so
    assert perform.perform(_song(), perform.Feel.parse(None).with_set(["dynamics=0.2"])).elements["dynamics"] == 0.2


def test_auto_a_moderate_manner_is_chosen_and_said_in_one_line():
    done = perform.perform(_song(), "auto")
    assert (done.manner, done.strength) == ("lead", perform.AUTO_STRENGTH) and not done.plain
    assert "\n" not in done.line and "lead at 0.7" in done.line and "120 bpm" in done.line
    assert "--feel plain" in done.line and "--explain" in done.line
    assert done.elements["vibrato"] == pytest.approx(0.45 * 0.7) and done.elements["breath"] == 0.15
    assert all(0 <= v <= 1 for v in done.elements.values()) and set(done.elements) == set(perform.ELEMENTS)


def test_the_manner_is_chosen_from_the_song_and_a_score_with_its_own_expression_is_left_alone():
    slow = toki.Score([N("ら", 60 + i % 5, 2) for i in range(10)], 70)
    fast = toki.Score([N("ら", 60 + i % 5, 0.5) for i in range(40)], 170)
    assert perform.choose(slow)[0] == "sweet" and perform.choose(fast)[0] == "bright"
    assert perform.choose(_song())[0] == "lead"  # nothing stands out: the moderate one
    own = toki.Score([n.replace(vib=0.2) if i < 4 else n for i, n in enumerate(_song())], 120)
    done = perform.perform(own)
    assert done.manner == "plain" and done.plain and "its own expression" in done.line
    curved = _song()
    curved.curves["pitch"] = toki.Curve([(0.0, 0), (1.0, 30)], unit="cents")
    assert perform.perform(curved).plain
    assert perform.perform(toki.Score([N("あ", 60, 1)])).plain  # no tempo: nothing to time, left as it came


# ---------------------------------------------------------------- level 1: a manner and a strength
def test_a_strength_scales_every_element_but_breath():
    full, half = perform.perform(_song(), "rock"), perform.perform(_song(), "rock:0.5")
    for name in perform.ELEMENTS:
        want = full.elements[name] if name == "breath" else full.elements[name] / 2
        assert half.elements[name] == pytest.approx(want, abs=1e-3)
    top = lambda d: max(n.expr.get("vib", 0) for n in d.score)  # noqa: E731
    assert 0 < top(half) < top(full)
    assert perform.perform(_song(), "rock:0").elements["dynamics"] == 0


def test_husky_and_shout_are_rough_on_every_note_and_the_default_hardly_at_all():
    amounts = lambda d: [n.expr.get("rough", 0.0) for n in SUNG(d.score)]  # noqa: E731
    kinds = lambda d: {toki.perform._rough.name(n.expr["rough_type"]) for n in SUNG(d.score) if n.expr.get("rough")}  # noqa: E731
    husky, shout, auto = (perform.perform(_song(), f) for f in ("husky", "shout", None))
    assert min(amounts(husky)) >= 0.2 and kinds(husky) == {"breathy"}
    assert min(amounts(shout)) >= 0.2 and max(amounts(shout)) >= 0.4 and kinds(shout) == {"shout"}
    assert max(amounts(auto)) <= 0.06 and sum(a > 0 for a in amounts(auto)) <= 3  # a line's top note, lightly
    assert amounts(perform.perform(_song(), "sweet")) == [0.0] * len(SUNG(_song()))


def test_an_unknown_manner_strength_or_element_is_said():
    with pytest.raises(toki.ScoreError, match="one of plain, close, lead"):
        perform.perform(_song(), "loudly")
    with pytest.raises(toki.ScoreError, match="strength is 0..1"):
        perform.perform(_song(), "lead:2")
    with pytest.raises(toki.ScoreError, match="unknown element 'volume'"):
        perform.Feel("lead").with_set(["volume=0.3"])
    with pytest.raises(toki.ScoreError, match="0..1"):
        perform.Feel("lead").with_set(["vibrato=3"])
    with pytest.raises(toki.ScoreError, match="rough_type: one of breathy"):
        perform.Feel("lead").with_set(["rough_type=loud"])


# ---------------------------------------------------------------- level 2: elements, sections, notes
def test_single_elements_can_be_set_and_zero_means_none():
    done = perform.perform(_song(), perform.Feel("lead").with_set(["vibrato=0", "rough=0", "timing=0", "entry=1"]))
    assert all(n.expr.get("vib", 0.0) == 0.0 for n in done.score) and all("rough" not in n.expr for n in done.score)
    assert [n.expr.get("vib") for n in SUNG(done.score) if n.beats >= 2] == [
        0.0,
        0.0,
        0.0,
    ]  # not the voice's own either
    assert [n.beats for n in done.score] == [n.beats for n in _song()]  # timing 0: on the grid
    assert max(n.expr.get("scoop", 0) for n in done.score) > max(
        n.expr.get("scoop", 0) for n in perform.perform(_song(), "lead").score
    )
    growl = perform.perform(_song(), perform.Feel("rock").with_set(["rough_type=fry", "rough=0.8"]))
    assert {n.expr["rough_type"] for n in growl.score if n.expr.get("rough")} == {3.0}


def test_sections_are_found_held_back_and_let_out_and_a_person_can_move_them():
    def line(midi, per_beat):
        return [N("ら", midi + (i % 3), 1 / per_beat) for i in range(8 * per_beat)] + [N.rest(2)]

    score = toki.Score(line(60, 1) * 3 + line(69, 2) * 3 + line(60, 1) * 3 + line(70, 2) * 3, 120)
    done = perform.perform(score, "lead")
    kinds = [s["kind"] for s in done.sections]
    assert kinds == ["soft", "out", "soft", "out"]
    levels = [s["level"] for s in done.sections]
    assert levels[0] < levels[1] < levels[3] and done.sections[3]["scale"] > done.sections[1]["scale"]  # the last most
    moved = [dict(s) for s in done.sections]
    moved[0]["to"] = moved[1]["from"] = moved[0]["to"] + 10  # the first chorus starts a line later
    again = perform.perform(score, perform.Feel("lead", sections=moved))
    at = lambda d, beat: next(n for n, t in zip(d.score, np.cumsum([0] + [n.beats for n in d.score])) if t >= beat)  # noqa: E731
    assert at(again, 31).expr["dyn"] < at(done, 31).expr["dyn"]  # that line is still the verse now
    own = [dict(s) for s in done.sections]
    own[1].update(rough=0.5, rough_type="growl", vibrato=0)
    third = perform.perform(score, perform.Feel("lead", sections=own))
    inside = [
        n for n, t in zip(third.score, np.cumsum([0] + [n.beats for n in third.score])) if 31 <= t < 58 and n.midi
    ]
    assert all(n.expr.get("rough", 0) >= 0.4 and n.expr["rough_type"] == 4.0 for n in inside if n.beats >= 0.3)
    assert all(n.expr.get("rough", 0) < 0.1 for n in SUNG(third.score)[:8])


def test_a_note_line_decides_that_note_and_nothing_else():
    base = perform.perform(_song(), "lead")
    mine = perform.Feel("lead", notes=[{"beat": 3, "scoop": 0.9, "rough": 0.7, "rough_type": "growl", "cents": -15}])
    done = perform.perform(_song(), mine)
    got = done.score[4]  # わ, on beat 3
    assert got.expr["scoop"] == 0.9 and got.expr["rough"] == 0.7 and got.expr["rough_type"] == 4.0
    assert got.expr["cents"] == -15  # any note expression can be written there
    others = [(a, b) for a, b in zip(base.score, done.score) if b is not got]
    assert all(a == b for a, b in others)
    assert {"scoop", "rough", "cents"} <= done.pinned[4]
    with pytest.raises(toki.ScoreError, match="no sung note starts on beat 3.25"):
        perform.perform(_song(), perform.Feel("lead", notes=[{"beat": 3.25, "scoop": 0.5}]))


def test_what_a_person_wrote_in_the_score_is_never_replaced():
    notes = list(_song())
    notes[4] = notes[4].replace(vib=0.5, scoop=0.0, dyn=-3.0, rough=0.4)
    done = perform.perform(toki.Score(notes, 120), "rock")
    kept = done.score[4]
    assert (kept.expr["vib"], kept.expr["scoop"], kept.expr["dyn"], kept.expr["rough"]) == (0.5, 0.0, -3.0, 0.4)
    assert kept.expr["rough_type"] == 4.0  # the kind was left open: the song's
    assert {"vib", "scoop", "dyn", "rough"} <= done.pinned[4]
    assert "br" not in kept.expr and "voi" not in kept.expr  # its level is the person's: no timbre added to it


# ---------------------------------------------------------------- the feel file
def test_the_feel_file_sings_the_same_and_follows_the_top_until_a_line_is_changed(tmp_path):
    score = _song()
    done = perform.perform(score, "lead:0.8")
    path = done.save(tmp_path / "vocal.feel.yaml")
    text = path.read_text(encoding="utf-8")
    assert text.index("feel: lead") < text.index("elements:") < text.index("sections:") < text.index("notes:")
    same = perform.perform(score, path)
    assert list(same.score) == list(done.score) and same.score.curves == done.score.curves
    assert same.explain() == done.explain()  # written again, it is the same file
    # the strength changed at the top: every line the person left follows it
    path.write_text(text.replace("strength: 0.8", "strength: 0.4", 1), encoding="utf-8")
    weaker = perform.perform(score, path)
    assert list(weaker.score) == list(perform.perform(score, "lead:0.4").score)
    # one note line changed: it stays whatever the top says; a line taken out is the engine's again
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("- {beat: 3,"))
    edited = text.replace(line, "  - {beat: 3, lyric: わ, scoop: 1.1, vib: 0.4}").replace(
        "strength: 0.8", "strength: 0.4", 1
    )
    edited = "\n".join(ln for ln in edited.splitlines() if "beat: 9," not in ln and "vibrato:" not in ln) + "\n"
    path.write_text(edited, encoding="utf-8")
    got = perform.perform(score, path)
    assert got.score[4].expr["scoop"] == 1.1 and got.score[4].expr["vib"] == 0.4
    rest = [(a, b) for i, (a, b) in enumerate(zip(weaker.score, got.score)) if i != 4]
    assert all(a == b for a, b in rest) and got.elements == weaker.elements
    assert "scoop: 1.1" in got.explain() and "strength: 0.4" in got.explain()
    assert list(perform.perform(score, got.save(tmp_path / "second.feel.yaml")).score) == list(got.score)


def test_a_feel_file_with_no_engine_line_is_taken_as_written_and_a_bad_one_is_said(tmp_path):
    f = tmp_path / "mine.feel.yaml"
    f.write_text("feel: sweet\nelements: {vibrato: 0.9}\nnotes:\n  - {beat: 3, fall: 0.8}\n", encoding="utf-8")
    done = perform.perform(_song(), f)
    assert done.manner == "sweet" and done.elements["vibrato"] == 0.9 and done.score[4].expr["fall"] == 0.8
    f.write_text("feel: sweet\nvolume: 3\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match="unknown feel settings"):
        perform.perform(_song(), f)
    f.write_text("sections:\n  - {from: 0, to: 8, kind: loud}\n", encoding="utf-8")
    with pytest.raises(toki.ScoreError, match="soft, mid or out"):
        perform.perform(_song(), f)
    with pytest.raises(toki.ScoreError):
        perform.perform(_song(), tmp_path / "none.feel.yaml")
    inline = perform.perform(_song(), {"feel": "husky:0.5", "elements": {"rough": 0.2}})
    assert inline.manner == "husky" and inline.strength == 0.5 and inline.elements["rough"] == 0.2


# ---------------------------------------------------------------- what stays the same, what differs
def test_the_same_score_and_seed_perform_the_same_and_an_edit_leaves_the_rest_alone():
    a, b = perform.perform(_song(), "lead", seed=4), perform.perform(_song(), "lead", seed=4)
    assert list(a.score) == list(b.score) and a.score.curves == b.score.curves
    other = perform.perform(_song(), "lead", seed=5)
    assert list(other.score) != list(a.score)
    notes = list(_song())
    notes[-1] = notes[-1].replace(lyric="ら", cents=10)  # another word and a detune on the last note
    edited = perform.perform(toki.Score(notes, 120), "lead", seed=4)
    assert list(edited.score)[:-1] == list(a.score)[:-1]  # every other note is what it was


def test_a_repeated_line_is_not_sung_identically():
    done = perform.perform(_song(), "rock")
    first, again = list(done.score)[:5], list(done.score)[-5:]
    assert [n.lyric for n in first] == [n.lyric for n in again]
    assert [dict(n.expr) for n in first] != [dict(n.expr) for n in again]


# ---------------------------------------------------------------- what it must not do
def test_timing_moves_only_notes_that_follow_a_note_and_never_far():
    score = _song()
    done = perform.perform(score, perform.Feel("rock", elements={"timing": 1.0}))
    was, now = _times(score), _times(done.score)
    moved = [1000 * (b - a) for a, b in zip(was, now)]
    assert any(abs(m) >= 3 for m in moved) and max(abs(m) for m in moved) <= 35.0 + 1e-6
    for i, n in enumerate(score):
        if n.midi is None or i == 0 or score[i - 1].midi is None:
            assert (
                abs(moved[i]) < 1e-6
            )  # a rest's edges and a line's first note stay: breaths and phrases depend on them
        else:
            shorter = min(n.beats, score[i - 1].beats) * 0.5
            assert abs(moved[i]) <= 120.0 * shorter + 1e-6  # an eighth of the shorter note at most
    assert sum(n.beats for n in done.score) == pytest.approx(sum(n.beats for n in score))
    assert [n.beats for n in done.score if n.midi is None] == [n.beats for n in score if n.midi is None]


def test_a_short_note_is_left_to_the_devoice_rule(performer):
    score = toki.Score([N("く", 64, 0.25), N("て", 65, 0.25), N("く", 64, 0.25), N("と", 62, 2)], 120)
    done = perform.perform(score, "rock")
    assert all("voi" not in n.expr and "br" not in n.expr for n in list(done.score)[:3])
    ruled = performer.apply_rules(done.score)
    assert ruled[0].expr["voi"] == -30.0 and ruled[2].expr["voi"] == -30.0  # whispered as without the engine


def test_repeated_short_notes_on_one_pitch_get_no_shaping_that_bends_them():
    """A run of short notes on one pitch sags when anything pulls at it: no scoop, no fall, no vibrato inside it."""
    run = [N("た", 67, 0.5) for _ in range(8)]
    score = toki.Score([N("あ", 60, 1), *run, N("あ", 67, 2), N.rest(2)], 150)
    for manner in ("lead", "rock", "husky", "shout"):
        done = perform.perform(score, manner)
        inner = list(done.score)[2:9]  # the run after its first note
        assert all(not {"scoop", "fall", "vib", "cents"} & set(n.expr) for n in inner), manner
        levels = [n.expr.get("dyn", 0.0) for n in inner]
        assert max(levels) - min(levels) <= 3.0, manner  # the beat stressed, no note pushed far from the next


def test_very_short_notes_keep_their_pitch_and_their_place():
    quick = [N("た", 60 + (i * 5) % 12, 0.125) for i in range(16)]  # 62 ms each at 120
    score = toki.Score([*quick, N.rest(1)], 120)
    done = perform.perform(score, perform.Feel("shout", elements={"timing": 1.0, "entry": 1.0}))
    assert all(not {"scoop", "fall", "vib", "rough"} & set(n.expr) for n in SUNG(done.score))
    moved = [1000 * abs(b - a) for a, b in zip(_times(score), _times(done.score))]
    assert max(moved) <= 0.12 * 62.5 + 1e-6


def test_a_line_cut_by_many_tiny_rests_is_not_shaped_as_many_lines():
    cut = []
    for i in range(12):
        cut += [N("ら", 62 + i % 4, 0.8), N.rest(0.2)]  # 0.1 s between the notes
    score = toki.Score(cut, 120)
    done = perform.perform(score, perform.Feel("rock", elements={"entry": 1.0, "release": 1.0}))
    sung = SUNG(done.score)
    assert sum("scoop" in n.expr for n in sung[1:]) <= 4  # only the leaps up, not every piece
    assert sum("fall" in n.expr for n in sung[:-1]) == 0  # no release into a tiny rest: only the last note lets go
    assert all(t > 5.5 for t, v in done.score.curves["dynamics"].points if v < 0)
    assert sum(n.expr.get("rough", 0.0) >= 0.2 for n in sung) <= 4  # the top notes, not every piece
    assert [n.beats for n in done.score] == [n.beats for n in score]  # every rest as written


# ---------------------------------------------------------------- the voice
def test_a_voice_performs_by_default_and_plain_is_the_voice_alone(performer, voice):
    score = _song()
    song = performer.sing(score)
    done = song.plan.performance
    assert done.manner == "exact" and not done.plain and done.score != score
    old = voice.sing(score)  # the shared fixture: feel="plain"
    assert old.plan.performance.plain
    plain = performer.sing(score, feel="plain")
    assert np.array_equal(plain.audio, old.audio)
    assert not np.array_equal(song.audio[: len(old.audio)], old.audio[: len(song.audio)])
    named = performer.sing(score, feel="husky:0.5")
    assert named.plan.performance.manner == "husky" and named.plan.performance.strength == 0.5
    assert performer.perform(score, "rock").manner == "rock"


def test_a_retake_from_a_changed_score_is_performed_as_the_song_was(performer):
    score = _song()
    song = performer.sing(score, feel="rock", seed=2)
    notes = list(score)
    notes[7] = notes[7].replace(cents=-20)  # な of the second line
    again = performer.retake(song, phrase=1, score=toki.Score(notes, 120))
    assert next(n for n in again.plan.phrases[1]._plan.notes if n.lyric == "な").expr["cents"] == -20
    a, b = song.plan.phrases[1]._plan.notes, again.plan.phrases[1]._plan.notes
    assert [n.beats for n in a] == [n.beats for n in b]  # the same timing: the same performance
    assert np.array_equal(again.phrases[0].wav, song.phrases[0].wav)


def test_the_pitch_the_engine_shapes_stays_within_reach_of_the_score(performer):
    """Scoops, falls and vibrato move a note's edges and wobble it; its held part stays on the note."""
    score = _song()
    for manner in ("lead", "rock", "shout", "husky"):
        plan = performer.plan(score, feel=manner, rules=False)
        for p in plan:
            pos = 0
            for n, frames in zip(p._plan.notes, p._plan.nf):
                if n.midi is not None and frames * FT >= 0.3:
                    mid = p.pitch[pos + frames // 3 : pos + 2 * frames // 3]
                    assert abs(float(np.median(mid)) - 0.2 - n.midi) < 0.3, (manner, n)  # the stand-in sings 0.2 sharp
                pos += frames


class Inp:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class Noisy(StandIn):
    """Graphs that take their noise as an input: the same phrase sings the same in any run."""

    def get_inputs(self):
        dims = {"pitch": [1, 1, 64, "n"], "variance": [1, 3, 24, "n"], "acoustic": [1, 1, 128, "n"]}
        return [Inp("noise", dims[self.kind])] if self.kind in dims else []


def _noisy(tmp_path):
    folder = make_voice_dir(tmp_path / "noisy")
    meta = json.loads((folder / "toki.json").read_text(encoding="utf-8"))
    (folder / "toki.json").write_text(json.dumps({**meta, "noise_inputs": True}), encoding="utf-8")
    return toki.voice.Voice(folder, _session=Noisy)


def test_a_song_sung_again_after_an_edit_sings_only_the_phrases_that_changed(tmp_path):
    v, cache = _noisy(tmp_path), tmp_path / "phrases"
    score = _song()
    first = v.render(v.plan(score, feel="lead"), cache=cache)
    assert first.reused == 0 and len(list(cache.glob("*.npy"))) == 3
    StandIn.calls = []
    same = v.render(v.plan(score, feel="lead"), cache=cache)
    assert same.reused == 3 and np.array_equal(same.audio, first.audio)
    assert not [k for k, _ in StandIn.calls if k in ("acoustic", "vocoder")]  # nothing was sung
    mine = perform.Feel("lead", notes=[{"beat": 9, "scoop": 0.8}])  # な, in the second phrase
    edited = v.render(v.plan(score, feel=mine), cache=cache)
    assert edited.reused == 2
    a, b = (int(p.start * 44100) for p in first.plan.phrases[1:])
    assert np.array_equal(edited.audio[: a - 20000], first.audio[: a - 20000])  # the first phrase: the same samples
    assert np.array_equal(edited.audio[b:], first.audio[b:]) and not np.array_equal(edited.audio, first.audio)
    assert v.render(v.plan(score, feel="lead")).reused == 0  # no cache asked: every phrase sung
    plain = toki.voice.Voice(make_voice_dir(tmp_path / "old"), _session=StandIn)  # an export without noise inputs
    assert plain.render(plain.plan(score), cache=tmp_path / "never").reused == 0 and not (tmp_path / "never").exists()


# ---------------------------------------------------------------- toki sing
def _cli(monkeypatch):
    from hinase_toki.voice import Voice

    real = Voice.__init__
    monkeypatch.setattr(Voice, "__init__", lambda self, folder, **kw: real(self, folder, **{**kw, "_session": StandIn}))


def test_toki_sing_performs_by_default_says_one_line_and_plain_says_nothing(tmp_path, voice_dir, monkeypatch, capsys):
    _cli(monkeypatch)
    _song().save(tmp_path / "s.txt")
    args = ["sing", str(tmp_path / "s.txt"), "-o", str(tmp_path / "v.wav"), "--voice", str(voice_dir), "--json"]
    assert cli.main(args) == 0
    got = capsys.readouterr()
    lines = [ln for ln in got.err.splitlines() if ln.startswith("feel:")]
    assert len(lines) == 1 and "exact@2 at 1" in lines[0] and "--feel plain" in lines[0]
    assert json.loads(got.out)["feel"] == {"manner": "exact", "strength": 1.0, "chosen": None}
    assert cli.main([*args, "--feel", "auto"]) == 0
    got = capsys.readouterr()
    assert "lead at 0.7" in got.err and json.loads(got.out)["feel"] == {
        "manner": "lead",
        "strength": 0.7,
        "chosen": "120 bpm, notes of 0.50 s, C4-C5",
    }
    auto = (tmp_path / "v.wav").read_bytes()
    assert cli.main([*args, "--feel", "plain"]) == 0
    got = capsys.readouterr()
    assert "feel:" not in got.err and json.loads(got.out)["feel"]["manner"] == "plain"
    plain = (tmp_path / "v.wav").read_bytes()
    assert plain != auto
    from hinase_toki.voice import Voice

    Voice(voice_dir, feel="plain").sing(toki.Score.load(tmp_path / "s.txt")).save(tmp_path / "old.wav")
    assert plain == (tmp_path / "old.wav").read_bytes()  # --feel plain: the take as it was before 17.0
    assert cli.main(["--quiet", *args]) == 0 and capsys.readouterr().err == ""


def test_toki_sing_explains_and_sings_the_edited_file(tmp_path, voice_dir, monkeypatch, capsys):
    _cli(monkeypatch)
    _song().save(tmp_path / "s.txt")
    base = ["sing", str(tmp_path / "s.txt"), "--voice", str(voice_dir)]
    assert cli.main([*base, "-o", str(tmp_path / "vocal.wav"), "--feel", "rock:0.6", "--explain"]) == 0
    feel = tmp_path / "vocal.feel.yaml"
    assert feel.exists() and f"--feel {feel}" in capsys.readouterr().err
    assert cli.main([*base, "-o", str(tmp_path / "again.wav"), "--feel", str(feel)]) == 0
    assert (tmp_path / "again.wav").read_bytes() == (tmp_path / "vocal.wav").read_bytes()
    feel.write_text(feel.read_text(encoding="utf-8").replace("  vibrato: 0.36", "  vibrato: 0"), encoding="utf-8")
    assert cli.main([*base, "-o", str(tmp_path / "edited.wav"), "--feel", str(feel)]) == 0
    assert (tmp_path / "edited.wav").read_bytes() != (tmp_path / "vocal.wav").read_bytes()
    capsys.readouterr()
    assert cli.main([*base, "-o", str(tmp_path / "set.wav"), "--set", "vibrato=0", "--set", "rough=0.5", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["feel"]["manner"] == "exact"
    assert cli.main([*base, "-o", str(tmp_path / "bad.wav"), "--feel", "loudly"]) == 3
    assert cli.main([*base, "-o", str(tmp_path / "bad.wav"), "--set", "volume=1"]) == 3
    assert "unknown element" in capsys.readouterr().err


def test_the_help_of_toki_sing_stays_short(capsys):
    with pytest.raises(SystemExit):
        cli.main(["sing", "--help"])
    text = capsys.readouterr().out
    assert "--feel" in text and "--explain" in text and "docs/performance.md" in text
    assert "ELEMENT=VALUE" not in text and "VOCAL.wav" not in text and "--no-cache" not in text  # in the manual


# ---------------------------------------------------------------- what a person wrote is in the file (revision 1 too)
def _small():
    line = [toki.Note("か", 60, 2 / 3), toki.Note("ら", 64, 1), toki.Note("と", 67, 2), toki.Note.rest(1)]
    return toki.Score(line * 4, 120)


def _taken(done):
    return [(dict(n.expr), n.beats) for n in done.score]


@pytest.mark.parametrize("own", [{"cents": 7}, {"br": 6}, {"pres": 2, "drop": 120}, {"dyn": 3, "vib_rate": 6}])
def test_an_expression_on_a_note_line_is_saved_with_the_performance(tmp_path, own):
    done = perform.perform(_small(), {"feel": "lead", "notes": [{"beat": 0, **own}]})
    again = perform.perform(_small(), done.save(tmp_path / "x.feel.yaml"))
    assert _taken(again) == _taken(done) and {k: again.score[0].expr[k] for k in own if k != "dyn"} == {
        k: v for k, v in own.items() if k != "dyn"
    }


def test_an_edge_a_person_wrote_is_saved_to_the_last_digit(tmp_path):
    """At revision 1 a note a hair before a part's edge is the part before's."""
    long = [toki.Note("か", 60, 1.0625), toki.Note("ら", 64, 1), toki.Note("と", 67, 1.9375), toki.Note.rest(1)] * 20
    long += [toki.Note("か", 60, 1.1875), toki.Note("ら", 64, 1), toki.Note("と", 67, 1.8125), toki.Note.rest(1)] * 10
    for s, at in (
        (_small(), sum(n.beats for n in _small()[:8])),
        (toki.Score(long, 120), 101.1875),
    ):
        parts = [{"from": 0, "to": at, "kind": "soft"}, {"from": at, "to": s.seconds * 2, "kind": "out"}]
        done = perform.perform(s, {"feel": "rock", "sections": parts})
        assert _taken(perform.perform(s, done.save(tmp_path / "x.feel.yaml"))) == _taken(done)
    found = perform.perform(_small(), "rock")  # the engine's own are written as they were: in four digits
    assert all(s[k] == round(s[k], 4) for s in found.sections for k in ("from", "to"))


@pytest.mark.parametrize("rev", [1, 2])
def test_the_recording_followed_is_named_in_the_file(rev):
    name = "take: 1 #2.wav"
    done = perform._run(_small(), perform.Feel("lead", follow=name, rev=rev), 1, None)
    assert perform.Feel.from_mapping(_yaml.load(done.explain())).follow == name
    assert "follow" not in perform.perform(_small(), "lead").as_mapping()


def test_two_lines_for_one_note_are_said(caplog):
    lines = [{"beat": 1.6667, "scoop": 0.4}, {"beat": 1.6667, "vib": 0.2}, {"beat": 0, "dyn": 4}]
    with caplog.at_level("WARNING", logger="hinase_toki"):
        perform.perform(_small(), {"feel": "lead", "notes": lines[1:]})
        assert not caplog.records
    lines[0]["beat"] = lines[1]["beat"] = round(2 / 3, 4)
    with caplog.at_level("WARNING", logger="hinase_toki"):
        perform.perform(_small(), {"feel": "lead", "notes": lines})
    assert [r.getMessage() for r in caplog.records] == [
        "feel notes: more than one line for beat 0.6667: only the last is used"
    ]


@pytest.mark.parametrize(
    "text, says",
    [
        ("strength: loud", "strength is 0..1, not 'loud'"),
        ("elements: {dynamics: loud}", "elements: dynamics is a number"),
        ("elements: [1]", "elements: a mapping"),
        ("notes: [{beat: x}]", "notes: beat is a number, not 'x'"),
        ("notes: [{beat: 0, late: x}]", "notes, beat 0: late is a number"),
        ("notes: 3", "notes: a list"),
        ("sections: 3", "sections: a list"),
        ("sections: [{from: x, to: 4}]", "sections: from is a number"),
        ("seed: x", "seed: a whole number"),
    ],
)
def test_a_value_of_the_wrong_kind_is_refused_with_the_file_and_the_key(tmp_path, text, says):
    path = tmp_path / "x.feel.yaml"
    path.write_text(f"feel: lead\n{text}\n", encoding="utf-8")
    with pytest.raises(ScoreError) as e:
        perform.perform(_small(), path)
    assert "x.feel.yaml: " in str(e.value) and says in str(e.value)
