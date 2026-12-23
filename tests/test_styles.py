"""The styles (revision 2 of the performance): the format, what the engine writes, and what it never overrides."""

import copy
import json
import sys
import types
from dataclasses import replace

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _limits, _measure, _score, _style_check, _voice, perform, styles
from hinase_toki._audio import HOP, SR, true_peak
from hinase_toki._curves import let_go
from hinase_toki.cli import main
from hinase_toki.errors import ScoreError
from hinase_toki.plan import phrase_key
from hinase_toki.voice import _controls
from snapshots.test_snapshots import short, song, voice_15, voice_16

N = toki.Note
FLAGS = {"use_key_shift_embed": True, "use_speed_embed": True}
TENSE = _controls({**FLAGS, "use_tension_embed": True})
SLACK = _controls({**FLAGS, "use_tension_embed": False})
V15, V16 = styles.Singer("toki-1.5", 0.46), styles.Singer("toki-1.6", 0.46)


def sung(feel, score=None, seed=1, controls=TENSE, singer=V16):
    return perform.perform(score or song(), feel, seed=seed, controls=controls, singer=singer)


def notes(done):
    return [n for n in done.score if n.midi is not None]


# ---------------------------------------------------------------- the format
def test_the_blocks_name_the_engines_own_elements():
    assert styles._ELEMENTS == perform.ELEMENTS
    assert set(styles.STYLES) - {"exact"} <= set(perform.MANNERS)  # exact has no revision 1: its name alone is it
    assert {s["base"] for s in styles.STYLES.values()} <= set(perform.MANNERS)


def test_a_style_got_is_a_copy():
    styles.get("shout")["tone"]["pres"] = 0
    assert styles.STYLES["shout"]["tone"]["pres"] == 4.0
    with pytest.raises(ScoreError, match="no style 'opera'.*shout"):
        styles.get("opera")


@pytest.mark.parametrize(
    "wrong, says",
    [
        ({"tones": {}}, "unknown block 'tones'.*tone"),
        ({"tone": {"pressed": 1}}, "tone: unknown key 'pressed'.*press"),
        ({"tone": {"pres": 9}}, "tone: pres is a number from -4 to 4"),
        ({"tone": {"pres": True}}, "not True"),
        ({"tone": {"pres": float("nan")}}, "pres is a number"),
        ({"tone": 3}, "tone is a mapping"),
        ({"tone_b": {"body": 1}}, "tone_b.*not made yet"),
        ({"tone": {"body": 1}}, "body is not made yet"),
        ({"rough": {"kind": "sandy"}}, "kind is one of"),
        ({"pitch": {"ovs": {"way": "side"}}}, "way is one of down, up, both"),
        ({"targets": [{"measure": "h1h2"}]}, "a target is"),
        ({"targets": [{"measure": "h1h2", "least": 1, "min": 0}]}, "unknown key 'least'"),
        ({"per_voice": {"toki-1.5": {"mix": {}}}}, "per_voice: toki-1.5: unknown block 'mix'"),
        ({"openutau": {"tone": {"asp": 99}}}, "openutau: tone: asp"),
        ({"base": "lead"}, "unknown block 'base'"),
        ("loud", "a mapping of blocks"),
    ],
)
def test_a_wrong_style_says_what_is_wrong(wrong, says):
    with pytest.raises(ScoreError, match=says):
        styles.validate(wrong, whole=False)


def test_a_whole_style_needs_a_base():
    with pytest.raises(ScoreError, match="base"):
        styles.validate({"tone": {"pres": 1}})


def test_what_is_laid_over_a_style_in_which_order(monkeypatch):
    mine = styles.get("shout")
    mine.update(per_voice={"toki-1.5": {"tone": {"pres": 1}}}, openutau={"tone": {"asp": -1}})
    monkeypatch.setitem(styles.STYLES, "shout", mine)
    assert styles.resolved("shout", None, V16)["tone"]["pres"] == 4.0
    assert styles.resolved("shout", None, V15)["tone"]["pres"] == 1
    baked = styles.resolved("shout", None, styles.Singer("toki-1.6", openutau=True))["tone"]
    assert (baked["pres"], baked["asp"], baked["press"]) == (1, -1, 4.0)
    assert styles.resolved("shout", {"tone": {"pres": 2}}, V15)["tone"]["pres"] == 2


# ---------------------------------------------------------------- naming a feel
@pytest.mark.parametrize(
    "said, want",
    [
        ("shout@2", ("shout", None, 2)),
        ("shout:0.5@2", ("shout", 0.5, 2)),
        ("shout@1", ("shout", None, 1)),
        ("shout:0.5", ("shout", 0.5, 1)),
        ("@2", (None, None, 2)),
        ("auto@2", (None, None, 2)),
        ({"feel": "shout@2", "strength": 0.3}, ("shout", 0.3, 2)),
        ({"feel": "shout", "rev": 2}, ("shout", None, 2)),
        ({"feel": "shout@2", "rev": 1}, ("shout", None, 1)),
    ],
)
def test_the_revision_a_feel_names(said, want):
    f = perform.Feel.parse(said)
    assert (f.manner, f.strength, f.rev) == want


@pytest.mark.parametrize("said", ["shout@3", "shout@", "shout@two", {"feel": "shout", "rev": 3}, {"rev": True}])
def test_a_revision_there_is_not(said):
    with pytest.raises(ScoreError, match="rev|@2"):
        perform.Feel.parse(said)


def test_a_style_laid_over_needs_revision_2():
    for feel in ("shout", "plain@2"):
        with pytest.raises(ScoreError, match="revision 2"):
            perform.Feel.parse({"feel": feel, "style": {"tone": {"pres": 1}}})


def test_set_keeps_the_revision_and_the_style():
    f = perform.Feel.parse({"feel": "shout@2", "style": {"tone": {"pres": 1}}}).with_set(["rough=0"])
    assert (f.rev, f.style, f.elements) == (2, {"tone": {"pres": 1}}, {"rough": 0.0})


# ---------------------------------------------------------------- what the engine writes
@pytest.mark.parametrize("controls, singer", [(TENSE, V16), (SLACK, V15), (None, None)], ids=["1.6", "1.5", "none"])
@pytest.mark.parametrize("seed", [1, 7, 23])
@pytest.mark.parametrize("name", styles.STYLES)
def test_what_a_style_writes_is_inside_the_limits(name, seed, controls, singer):
    most = styles.limits()
    done = sung(f"{name}@2", seed=seed, controls=controls, singer=singer)
    for n in notes(done):
        assert n.expr["rev"] == 2
        for k, (lo, hi) in most.items():
            assert k == "vs" or lo <= n.expr.get(k, 1.0 if k == "vel" else 0.0 if k != "pres_hz" else lo) <= hi, k
        assert 0.0 <= n.expr.get("vs", 0.5) <= 0.8
        assert set(n.expr) <= set(n._auto)
        if not controls:
            assert not {"gen", "vel", "ten"} & set(n.expr)
        elif singer is V15:
            assert "ten" not in n.expr
    toki.Score(list(done.score), 120)  # and every value is one a note takes


@pytest.mark.parametrize("name", styles.STYLES)
def test_a_song_far_from_its_middle_level_is_still_inside(name):
    loud = toki.Score([N("か", 60, 1, dyn=20), N("ら", 62, 1, dyn=-30), N("と", 64, 1), N("あ", 65, 2)], 120)
    for n in notes(sung(f"{name}@2", loud)):
        for k in styles.TONE:
            lo, hi = styles.limits()[k]
            assert lo <= n.expr.get(k, 0.0) <= hi


@pytest.mark.parametrize("name", [*(k for k in styles.STYLES if k != "exact"), "auto", "plain"])
def test_revision_1_is_what_it_was(name):
    """The snapshots hold its values; here: saying @1 is saying nothing, and no key of a style is written."""
    one, two = sung(name), sung(f"{name}@1")
    assert one.explain() == two.explain()
    assert [n.expr for n in one.score] == [n.expr for n in two.score]
    assert "rev" not in one.as_mapping() and "rev" not in one.as_mapping()["engine"]
    assert not any({"rev", "keep", "scoop_ms", "pres", "vel"} & set(n.expr) for n in one.score)
    assert one.options == {} and one.sing_options(None) is None


def test_plain_and_strength_nothing_write_no_style():
    assert [n.expr for n in sung("plain@2").score] == [n.expr for n in song()]
    done = sung("shout:0@2")
    assert done.options == {}
    assert not any({"pres", "br", "vel", "drop", "scoop", "dyn", "fit"} & set(n.expr) for n in done.score)


def test_half_the_strength_is_half_the_sound_and_fewer_gestures_as_deep():
    flat = {"slope": {"pres": 0, "press": 0, "asp": 0}}
    a = notes(sung({"feel": "close@2", "style": flat}))
    b = notes(sung({"feel": "close:0.5@2", "style": flat}))
    for x, y in zip(a, b):
        assert y.expr["pres"] == pytest.approx(x.expr["pres"] / 2, abs=0.02)
    long = toki.Score([N("か", 60 + (i * 5) % 12, 1) for i in range(80)], 120)
    count = {s: [n.expr["scoop"] for n in notes(sung(f"sweet:{s}@2", long)) if "scoop" in n.expr] for s in (1, 0.5)}
    assert 0.25 <= len(count[1]) / 80 <= 0.45  # the style's share is 0.35
    assert len(count[0.5]) == pytest.approx(len(count[1]) / 2, abs=4)
    assert np.mean(count[0.5]) == pytest.approx(np.mean(count[1]), rel=0.1)


def test_a_part_of_the_song_gets_its_share():
    done = sung({"feel": "shout@2", "style": {"slope": {"pres": 0}, "parts": {"mid": 0.5, "out": 1.0, "last": 1.0}}})
    first, last = notes(done)[0], notes(done)[-1]
    assert (first.expr["pres"], last.expr["pres"]) == (2.0, 4.0)


def test_a_louder_note_is_sung_harder_by_the_slope():
    s = toki.Score([N("か", 60, 1, dyn=-6), N("ら", 60, 1, dyn=0), N("と", 60, 1, dyn=2), N("あ", 60, 1, dyn=20)], 120)
    p = [
        n.expr["pres"] for n in notes(sung({"feel": "lead@2", "style": {"tone": {"pres": 0.5}}}, s)) if "pres" in n.expr
    ]
    assert p == sorted(p) and p[-1] - 0.5 == pytest.approx(styles.SLOPE_MOST)  # and 2 dB is all it adds


def test_what_a_short_note_keeps():
    long, quick = N("か", 60, 1), N("ら", 62, 0.25)
    a, b = notes(sung("husky@2", toki.Score([long, quick, long], 120)))[:2]
    assert {"br", "voi", "ten", "pres"} <= set(a.expr)
    assert not {"br", "voi", "gen"} & set(b.expr) and "pres" in b.expr
    assert b.expr["ten"] == a.expr["ten"]  # tension is the line's


def test_tension_a_voice_does_not_take_becomes_press(monkeypatch):
    monkeypatch.setattr(styles, "TEN_TO_PRESS", 0.5)
    soft = {"feel": "sweet@2", "style": {"tone": {"press": 0}, "slope": {"press": 0}, "parts": {"mid": 1.0}}}
    tense, slack = notes(sung(soft))[0], notes(sung(soft, controls=SLACK, singer=V15))[0]
    assert tense.expr["ten"] == -2.0 and "press" not in tense.expr
    assert "ten" not in slack.expr and slack.expr["press"] == -1.0
    bake = notes(sung(soft, singer=styles.Singer("toki-1.6", 0.46, openutau=True)))[0]
    assert "ten" not in bake.expr and bake.expr["press"] == -1.0


def test_what_a_person_wrote_wins():
    keys = dict(pres=1, press=1, asp=1, sib=1, br=1, voi=1, gen=0.01, ten=0.5, vel=1.05, vs=0.4, fit=0.1, keep=0.2)
    rows = [N("か", 60, 1, **keys), N("ら", 67, 1, scoop=0.1), N("と", 60, 1), N("わ", 65, 2, fall=0.2), N.rest(2)]
    rows += [
        N("と", 60, 1),
        N("わ", 65, 2, drop=33, cents=-5),
        N.rest(2),
        N("か", 60, 1, dyn=-4),
        N("あ", 72, 2, vib=0.7),
    ]
    for name in styles.STYLES:
        for seed in range(6):
            done = sung(f"{name}@2", toki.Score(rows, 120), seed)
            for was, now in zip(rows, done.score):
                assert {k: now.expr[k] for k in was.expr} == was.expr
                assert not set(was.expr) & set(now._auto)
            assert "scoop_ms" not in done.score[1].expr
            assert "drop" not in done.score[3].expr
            assert not {"fall", "drop_ms"} & set(done.score[6].expr)
            assert "vib_rate" not in done.score[9].expr


def test_a_line_starts_late_out_of_the_rest_before_it():
    s = toki.Score([N("か", 60, 1), N("ら", 62, 1), N.rest(0.8), N("と", 64, 1), N("あ", 65, 2)], 120)
    done = sung({"feel": "close@2", "style": {"time": {"late": 20, "late_mid": 0}}}, s)
    assert done.score[2].beats == pytest.approx(0.8 + 0.04)
    assert done.score[3].beats == pytest.approx(1 - 0.04)
    assert sum(n.beats for n in done.score) == pytest.approx(sum(n.beats for n in s))
    # a rest that would become one that is breathed in, or that ends the phrase, stays as long as it is
    s = toki.Score([N("か", 60, 1), N.rest(0.98), N("と", 64, 1), N("あ", 65, 2)], 120)
    assert [n.beats for n in sung("close@2", s).score][1] == 0.98


def test_the_options_a_style_asks_for():
    done = sung("shout@2")
    assert done.options == {"attack": 0.05}
    assert done.sing_options(None).attack == 0.05
    assert done.sing_options(toki.SingOptions(attack=0.2)).attack == 0.2
    assert done.sing_options(toki.SingOptions(breaths="none")).breaths == "none"


# ---------------------------------------------------------------- the feel file
@pytest.mark.parametrize(
    "feel",
    [
        "shout@2",
        "close:0.6@2",
        {"feel": "husky@2", "style": {"tone": {"pres": -1.0}}},
        {"feel": "close@2", "style": {"per_voice": {"my voice: x": {"tone": {"pres": -1.0}}}}},
    ],
)
def test_a_saved_file_sings_the_same_again(tmp_path, feel):
    done = sung(feel, seed=7)
    path = done.save(tmp_path / "take.feel.yaml")
    again = sung(path, seed=7)
    assert [n.expr for n in again.score] == [n.expr for n in done.score]
    assert [n.beats for n in again.score] == [n.beats for n in done.score]
    assert again.feel.rev == 2 and again.options == done.options


def test_an_edited_line_of_a_saved_file_is_used(tmp_path):
    path = tmp_path / "take.feel.yaml"
    text = sung("shout@2").explain()
    path.write_text(
        text.replace("scoop: 1.18, vib: 0, dyn: -0.3, scoop_ms: 90", "scoop: 0.5, vib: 0, dyn: -0.3, scoop_ms: 60"),
        encoding="utf-8",
    )
    n = sung(path).score[0]
    assert (n.expr["scoop"], n.expr["scoop_ms"]) == (0.5, 60)
    path.write_text(
        text.replace("strength: 1 ", "strength: 0.5 "), encoding="utf-8"
    )  # what was not edited follows the new strength
    assert [n.expr for n in sung(path).score] == [n.expr for n in sung("shout:0.5@2").score]


def test_a_file_made_for_one_voice_is_read_for_another(tmp_path):
    path = sung("close@2").save(tmp_path / "take.feel.yaml")
    other = sung(path, controls=SLACK, singer=V15)
    assert [n.expr for n in other.score] == [n.expr for n in sung("close@2", controls=SLACK, singer=V15).score]


# ---------------------------------------------------------------- the voice
@pytest.mark.parametrize("make", [voice_15, voice_16], ids=["toki-1.5", "toki-1.6"])
@pytest.mark.parametrize("name", styles.STYLES)
def test_a_style_never_takes_the_model_out_of_its_range(tmp_path, name, make):
    br = -6.0 if name in ("shout", "clear") else 6.0  # further than any recipe goes
    from hinase_toki.plan import _voice_for

    v = make(tmp_path / "voice")
    strong = {"feel": f"{name}@2", "style": {"model": {"br": br, "ten": -6.0}}}
    plain, plan = v.plan(short(), feel="plain", seed=2), v.plan(short(), feel=strong, seed=2)
    assert plan.options.attack == styles.STYLES[name].get("options", {}).get("attack", 0.08)
    for a, b in zip(plain.phrases, plan.phrases):
        fa, _ = _voice_for(v._engine, a, plain).conditions(a._plan, plain.options)
        fb, _ = _voice_for(v._engine, b, plan).conditions(b._plan, plan.options)
        for key, (lo, hi) in _limits.TRAINED.items():
            if key in fb:
                assert fb[key].max() <= max(hi, fa[key].max()) + 1e-4, key
                assert fb[key].min() >= min(lo, fa[key].min()) - 1e-4, key


def test_a_person_may_leave_the_range(tmp_path):
    from hinase_toki.plan import _voice_for

    v = voice_15(tmp_path / "voice")
    s = toki.Score([N("か", 60, 1, br=60), N("ら", 62, 1), N("と", 64, 2)], 120)
    plan = v.plan(s, feel="husky@2", seed=2)
    feeds, _ = _voice_for(v._engine, plan.phrases[0], plan).conditions(plan.phrases[0]._plan, plan.options)
    assert feeds["breathiness"].max() > _limits.TRAINED["breathiness"][1] + 10


def test_a_style_is_sung_and_a_project_keeps_it(tmp_path):
    v = voice_16(tmp_path / "voice")
    song_ = v.sing(short(), feel="shout@2", seed=2)
    assert np.isfinite(song_.audio).all() and np.abs(song_.audio).max() > 0.01
    done = song_.plan.performance
    path = tmp_path / "take.toki.yaml"
    done.score.save(path)
    back = toki.load_score(path) if hasattr(toki, "load_score") else toki.Score.load(path)
    for a, b in zip(done.score, back):
        assert a.expr == b.expr
        kept = {"br", "vel"}
        assert kept & set(a._auto) == kept & set(b._auto)


def test_a_bake_takes_a_style(tmp_path):
    from hinase_toki import openutau

    v = voice_16(tmp_path / "voice")
    openutau.bake(v, short(), tmp_path / "x.ustx", seed=2, feel="shout@2")
    assert (tmp_path / "x.ustx").stat().st_size > 1000


def test_a_style_sung_and_mended(tmp_path):
    from hinase_toki.song import audit

    v = voice_16(tmp_path / "voice")
    audio, mended, report = audit.refine(v, short(), rounds=1, seeds=(), feel="shout@2", seed=2)
    assert np.isfinite(audio).all() and "shout@2" in str(report)
    assert all(n.expr["rev"] == 2 for n in mended if n.midi is not None)


# ---------------------------------------------------------------- toki style check
class Meter(types.ModuleType):
    """Stands in for hinase_toki._measure: numbers by whether the take was asked for something."""

    def measure(self, wav, plan, f0, score, *, asked=None, grid=None, **_):
        self.asked = asked if asked is not None else getattr(self, "asked", None)
        n = 1.0 if asked is not None else 0.0
        take = {"presence": 4.0 * n, "h1h2": n, "attack": None, "hnr": 12.0, "level_range_x": 0.5, "clicks": 0}
        take |= {"level_range": 5.0}
        return {"notes": [], "take": take}

    def asked_of(self, score, plan, plain_plan, seconds):
        return _measure.asked_of(score, plan, plain_plan, seconds)

    def spans(self, score, plan):
        return []

    def crest(self, audio, notes):
        return 12.0

    def paired(self, style, plain):
        a, b = style["take"], plain["take"]
        return {**{k: v - b[k] for k, v in a.items() if v is not None}, "level_range_x": 0.5}


@pytest.fixture
def meter(monkeypatch):
    m = Meter("hinase_toki._measure")
    monkeypatch.setitem(sys.modules, "hinase_toki._measure", m)
    return m


def test_check_holds_the_take_against_the_targets(tmp_path, meter):
    v = voice_16(tmp_path / "voice")
    feel = _style_check.wanted("shout@2")
    got = _style_check.check(v, short(), feel, seed=2, meter=_style_check.meter())
    status = {r["measure"]: r["status"] for r in got["targets"]}
    assert status == {
        "presence": "met",
        "level_range": "met",
        "h1h2": "missed",
        "attack": "not measured",
        "hnr": "missed",
        "noise_rel": "not measured",
    }
    assert any("vib" in w or "rough" in w for w in meter.asked.values())
    text = "\n".join(_style_check.table(got))
    assert "press moves it" in text and "not measured" in text and "not a proof" in text


@pytest.mark.parametrize("feel, says", [("shout", "shout@2"), ("plain@2", "name a style"), ("auto@2", "name a style")])
def test_check_wants_a_style(feel, says):
    with pytest.raises(ScoreError, match=says):
        _style_check.wanted(feel)


def test_check_without_the_meter_says_so(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(_style_check.importlib, "import_module", missing)
    with pytest.raises(ScoreError, match="needs the meter"):
        _style_check.meter()


def test_the_command(tmp_path, meter, monkeypatch, capsys):
    v = voice_16(tmp_path / "voice")
    monkeypatch.setattr(toki.voice, "load", lambda *_a, **_k: v)
    short().save(tmp_path / "s.txt")
    assert main(["style", "check", str(tmp_path / "s.txt"), "--feel", "shout@2", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert (got["style"], got["seed"], got["voice"]) == ("shout", 1, "toki-1.6")
    assert main(["style", "check", str(tmp_path / "s.txt"), "--feel", "shout"]) == 3


def test_the_recipes_are_not_changed_by_singing_them():
    before = copy.deepcopy(styles.STYLES)
    for name in styles.STYLES:
        sung({"feel": f"{name}@2", "style": {"tone": {"pres": 1.0}}})
    assert before == styles.STYLES


# ---------------------------------------------------------------- the rest of what a style promises
def vibrato_of(plan, k, a, e):
    """Half the peak-to-peak of the pitch (cents) over the later part of a note from a to e seconds."""
    p = plan.phrases[k]
    t = p.start - _voice.PAD + np.arange(len(p.pitch)) * 512 / 44100
    w = np.asarray(p.pitch)[(t >= a + 0.5 * (e - a)) & (t < e - 0.15)]
    return 50 * (w.max() - w.min())


def test_a_straight_style_sings_straight(tmp_path):
    """The voice's own late vibrato (its option `vibrato`) stays off the notes a style gives none."""
    v = voice_16(tmp_path / "voice")
    held = toki.Score(
        [N("か", 60, 1), N("ら", 62, 4), N("と", 64, 1.5), N("あ", 65, 6), N.rest(1), N("わ", 64, 1.4)], 120
    )
    assert vibrato_of(v.plan(held, feel="plain", seed=1), 0, 3.25, 6.25) > 8
    clear, shout = v.plan(held, feel="clear@2", seed=1), v.plan(held, feel="shout@2", seed=1)
    assert vibrato_of(clear, 0, 0.5, 2.5) < 2 and vibrato_of(clear, 0, 3.25, 6.25) < 2
    assert [n.expr.get("vib") for n in notes(clear.performance)] == [0.0] * 5
    got = [n.expr.get("vib") for n in notes(shout.performance)]
    assert got[2] == 0.0 and got[1] > 0 and got[3] > 0  # 0.75 s: under the 0.8 s it holds a note from
    assert "vib" not in notes(sung("clear:0@2", held))[1].expr  # at no strength the voice is left alone


def test_a_vibrato_shaped_by_hand_is_not_taken_away():
    s = toki.Score([N("か", 60, 1), N("ら", 62, 4, vib_rate=6.0), N("あ", 65, 6)], 120)
    a, b = notes(sung("clear@2", s))[1:]
    assert "vib" not in a.expr and b.expr["vib"] == 0.0


@pytest.mark.parametrize("name", ["lead@2", "clear@2"])
def test_no_vibrato_asked_for_is_none_on_a_note_with_a_vibratos_shape_too(name):
    s = toki.Score([N("か", 60, 1), N("ら", 62, 4, vib_rate=6.0), N("あ", 65, 6)], 120)
    feel = perform.Feel.parse(name).with_set(["vibrato=0"])
    assert [n.expr.get("vib") for n in notes(sung(feel, s))][1:] == [0.0, 0.0]
    part = {"feel": name, "sections": [{"from": 0, "to": 5, "vibrato": 0}, {"from": 5, "to": 11}]}
    assert notes(sung(part, s))[1].expr["vib"] == 0.0


@pytest.mark.parametrize("own", [{"vib_delay": 0.3}, {"vib_rate": 6.0}, {}])
@pytest.mark.parametrize("name", ["lead@2", "rock@2", "shout@2", "clear@2", "close:0.2@2"])
@pytest.mark.parametrize(
    "more",
    [
        {},
        {"elements": {"vibrato": 0}},
        {"elements": {"vibrato": 0.01}},
        {"elements": {"vibrato": 1}},
        {"sections": [{"from": 0, "to": 3, "vibrato": 0}, {"from": 3, "to": 6, "vibrato": 1}]},
        {"sections": [{"from": 0, "to": 3, "vibrato": 1}, {"from": 3, "to": 6, "scale": 0}]},
    ],
)
def test_a_saved_file_lists_the_vibrato_that_was_sung(tmp_path, name, own, more):
    s = toki.Score([N("か", 69, 1), N("ら", 72, 2, **own), N("と", 71, 1), N("あ", 69, 2, **own)], 120)
    done = sung({"feel": name, **more}, s)
    listed = {n["beat"]: n.get("vib") for n in done.notes}
    assert [listed.get(b) for b in (0, 1, 3, 4)] == [n.expr.get("vib") for n in notes(done)]
    again = sung(done.save(tmp_path / "x.feel.yaml"), s)
    assert [n.expr for n in again.score] == [n.expr for n in done.score]


@pytest.mark.parametrize(
    "line", [{"vib_rate": 6.0}, {"vib_delay": 0.3}, {"br": 2.0}, {"vib": 0}, {"vib": 0, "vib_rate": 6.0}]
)
@pytest.mark.parametrize("name", ["lead@2", "clear@2"])
def test_a_saved_file_keeps_every_key_of_a_persons_line(tmp_path, name, line):
    s = toki.Score([N("か", 69, 1), N("ら", 72, 2), N("と", 71, 1, vib_rate=6.0), N("あ", 69, 2, vib_delay=0.3)], 120)
    done = sung({"feel": name, "notes": [{"beat": b, **line} for b in (1, 3, 4)]}, s)
    again = sung(done.save(tmp_path / "x.feel.yaml"), s)
    assert [n.expr for n in again.score] == [n.expr for n in done.score]
    assert all(notes(done)[i].expr[k] == v for i in (1, 2, 3) for k, v in line.items())


def test_auto_that_sings_plain_takes_a_style_too(tmp_path):
    s = toki.Score([N("か", 60, 1, dyn=-3), N("ら", 62, 1, br=2), N("と", 64, 1), N("あ", 65, 2)], 120)
    feel = {"feel": "auto", "rev": 2, "style": {"tone": {"pres": 2}}}
    done = sung(feel, s)
    assert done.manner == "plain" and [n.expr for n in done.score] == [n.expr for n in s]
    assert [n.expr for n in sung(done.feel, s).score] == [n.expr for n in s]
    assert sung(done.save(tmp_path / "x.feel.yaml"), s).manner == "plain"
    again = sung(feel)  # and on a score the engine performs, the style is laid over what it chose
    assert again.manner == "lead" and again.feel.style == {"tone": {"pres": 2}}


@pytest.mark.parametrize("vs", [0.08, -0.08])
def test_the_vowels_share_keeps_to_its_limit_as_well(vs):
    parts = dict.fromkeys(("soft", "mid", "out", "last"), 1.5)
    with_it = notes(sung({"feel": "lead@2", "style": {"model": {"vs": vs}, "parts": parts}}))
    without = notes(sung({"feel": "lead@2", "style": {"parts": parts}}))
    more = [a.expr["vs"] - b.expr.get("vs", V16.vowel_share) for a, b in zip(with_it, without) if "vs" in a.expr]
    assert more and max(abs(m) for m in more) == pytest.approx(0.08, abs=1e-6)


@pytest.mark.parametrize("name", styles.STYLES)
@pytest.mark.parametrize("element", ["vibrato", "entry", "rough"])
def test_an_element_laid_over_a_style_is_heard(name, element):
    """As `--set` would: against what the named style has of it."""
    plain = sung(f"{name}@2")
    for value in (0.0, 1.0):
        laid = sung({"feel": f"{name}@2", "style": {"elements": {element: value}}})
        asked = sung({"feel": f"{name}@2", "elements": {element: value}})
        assert [n.expr for n in laid.score] == [n.expr for n in asked.score]
    assert [n.expr for n in laid.score] != [n.expr for n in plain.score]


def test_rough_said_twice():
    amount = notes(sung({"feel": "lead@2", "style": {"rough": {"amount": 0.6}}}))
    assert [n.expr for n in amount] == [
        n.expr for n in notes(sung({"feel": "lead@2", "style": {"elements": {"rough": 0.6}}}))
    ]
    with pytest.raises(ScoreError, match="rough.*twice"):
        styles.validate({"elements": {"rough": 0.6}, "rough": {"amount": 0.2}}, whole=False)


def test_a_vibrato_laid_over_a_straight_style():
    done = sung({"feel": "clear@2", "style": {"pitch": {"vib": {"depth": 0.3}}}})
    assert max(n.expr.get("vib", 0) for n in notes(done)) == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize("where", ["score", "file"])
def test_the_vibratos_start_a_person_wrote_wins_over_the_styles(where):
    from hinase_toki._pitch import _vib_late

    first = {"vib_delay": 0.1} if where == "score" else {}
    s = toki.Score([N("か", 60, 2, **first), N("ら", 62, 2), N("と", 64, 2)], 120)
    feel = {"feel": "lead@2", "style": {"pitch": {"vib": {"at": 0.6}}}}
    if where == "file":
        feel["notes"] = [{"beat": 0, "vib_delay": 0.1}]
    a, b = notes(sung(feel, s))[:2]
    assert a.expr["vib_delay"] == 0.1 and "vib_at" not in a.expr and b.expr["vib_at"] == 0.6
    assert _vib_late(a.expr, 86, a.expr["vib_delay"]) == 0.1
    assert a.expr["vib_in"] == pytest.approx(0.4 * 0.9)


def test_the_targets_a_style_must_meet_are_all_there():
    must = {k: [t["measure"] for t in s["targets"] if t.get("must")] for k, s in styles.STYLES.items()}
    assert must == {
        "lead": ["vib_recall", "vib_cents", "vib_rate"],
        "sweet": ["h1h2"],
        "bright": ["presence"],
        "rock": ["presence", "sub", "am_x"],
        "shout": ["presence", "level_range"],
        "close": ["presence", "h1h2"],
        "clear": ["vib_share"],  # and the words, which are a guard (cer)
        "husky": ["hnr"],
        "exact": ["vib_share"],
    }
    assert styles.STYLES["clear"]["guards"]["cer"] == 0.0


def _swing(styled, plain):
    """What `paired` gives as `am_x` for two takes of which only the swing of the level is said."""
    take = _measure.measure(np.zeros(100), None, None, toki.Score([N("あ", 60, 1)], 120))
    full = [
        {"notes": [{**take["notes"][0], "placed": [], **n} for n in side["notes"]], "take": take["take"]}
        for side in (styled, plain)
    ]
    return _measure.paired(*full)["am_x"]


def test_the_swing_of_the_rough_notes_is_read_as_a_ratio():
    one = {"notes": [{"index": 0, "am": 0.3, "placed": ["rough"]}, {"index": 1, "am": 0.05, "placed": []}]}
    two = {"notes": [{"index": 0, "am": 0.06}, {"index": 1, "am": 0.05}]}
    assert _swing(one, two) == pytest.approx(5.0)
    two["notes"][0]["am"] = 0.0  # a still note: no ratio to nothing
    assert _swing(one, two) == pytest.approx(0.3 / _measure.STILL)
    assert np.isnan(_swing({"notes": one["notes"][1:]}, two))


def test_who_wrote_a_value_is_in_the_phrases_name(tmp_path):
    """What a style wrote is held to the trained range and what a person wrote is not: two takes."""
    from hinase_toki.plan import phrase_key

    v = voice_16(tmp_path / "voice")
    feel = {"feel": "rock@2", "style": {"model": {"gen": 0.08}}}
    s = v.perform(toki.Score([N("か", 60, 1), N("ら", 62, 1), N("あ", 65, 2)], 120), feel, seed=1).score
    keys = {}
    for free in (None, "br", "vel", "gen"):
        rows = [n.replace(**{free: n.expr[free]}) if free in n.expr else n for n in s]
        assert [n.expr for n in rows] == [n.expr for n in s]
        plan = v.plan(s._with(rows), feel="plain", seed=1)
        keys[free] = phrase_key(v._engine, plan.phrases[0], plan)
    assert keys[None] != keys["br"] and keys[None] != keys["vel"]
    assert keys[None] == keys["gen"]  # nothing sung reads that one: the same take


def glider(root):
    """A voice whose pitch glides from note to note, so that `attack` is heard."""
    from fakes import StandIn, make_voice_dir

    class Glide(StandIn):
        def run(self, _, f):
            if self.kind != "pitch":
                return super().run(_, f)
            x, k = f["pitch"].astype("float32"), np.ones(21) / 21
            return [np.convolve(np.pad(x[0], (20, 0), mode="edge"), k, "valid")[None].astype("float32")]

    return toki.Voice(make_voice_dir(root), _session=Glide)


def test_a_performed_score_keeps_the_options_of_its_style(tmp_path):
    from hinase_toki.song import audit

    v = glider(tmp_path / "voice")
    first = v.plan(short(), feel="shout@2", seed=1)
    path = tmp_path / "kept.toki.yaml"
    first.performance.score.save(path)
    kept = toki.Score.load(path)
    for s in (first.performance.score, kept):
        for feel in ("plain", None):  # None: a score with its own expression is sung as written
            again = v.plan(s, feel=feel, seed=1)
            assert again.options.attack == 0.05
            assert all(np.array_equal(a.pitch, b.pitch) for a, b in zip(first.phrases, again.phrases))
    assert v.plan(kept, feel="plain", options=toki.SingOptions(attack=0.2)).options.attack == 0.2
    got = audit.refine(v, short(), rounds=1, seeds=(), feel="shout@2", seed=1)
    assert np.array_equal(v.sing(got.score, feel="plain", seed=1).audio, got.audio)
    assert v.plan(got.score[1:], feel="plain").options.attack == 0.05


def test_a_revision_1_score_keeps_no_options(tmp_path):
    for feel in ("shout", "plain", "lead@2"):
        assert sung(feel).score.meta == {}


def test_a_score_without_a_place_for_the_options_says_so(tmp_path, caplog):
    s = sung("shout@2").score
    s.save(tmp_path / "a.toki.yaml")
    assert not caplog.records
    s.save(tmp_path / "a.txt")
    assert "attack" in caplog.text and ".toki.yaml" in caplog.text


def test_a_file_with_an_option_no_style_has(tmp_path):
    path = tmp_path / "a.toki.yaml"
    for wrong in ("{volume: 3}", "{attack: loud}", "3"):
        path.write_text(f"tempo: 120\nstyle_options: {wrong}\nnotes:\n- [か, C4, 1]\n", encoding="utf-8")
        with pytest.raises(ScoreError, match="style_options"):
            toki.Score.load(path)


def test_refine_sings_a_style_with_the_callers_options(tmp_path):
    from hinase_toki.song import audit

    v = voice_16(tmp_path / "voice")
    opts = toki.SingOptions(vowel_share=0.6)
    want = v.plan(song(), feel="shout@2", seed=1, options=opts).performance.score
    got = audit.refine(v, song(), rounds=0, seeds=(), feel="shout@2", seed=1, options=opts).score
    assert [n.expr.get("vs") for n in got] == [n.expr.get("vs") for n in want]


def test_a_followed_scoop_takes_the_styles_with_it(tmp_path, monkeypatch):
    pytest.importorskip("librosa")
    from hinase_toki._audio import SR, write_wav
    from hinase_toki.song import judge, style

    wav = tmp_path / "r.wav"
    write_wav(wav, np.zeros(SR, np.float32), SR)

    def follow(rows, *_):
        for n in rows:
            if n.midi is not None and "scoop" not in n.expr:
                n.expr["scoop"] = 1.0
        return {}, 0

    monkeypatch.setattr(judge, "track", lambda *_: (np.arange(9) * 0.01, np.zeros(9), 0, np.zeros(9)))
    monkeypatch.setattr(style, "align", lambda *_: (0.0, 1.0))
    monkeypatch.setattr(style, "follow", follow)
    rows = [N("か", 60, 1), N("ら", 72, 1), N("と", 64, 1), N("あ", 60, 2, scoop=0.2, scoop_ms=70)]
    s = toki.Score([*rows, N.rest(2), *rows], 120)
    for name in ("shout", "lead"):
        for seed in range(4):
            done = sung({"feel": f"{name}@2", "follow": str(wav)}, s, seed)
            for was, now in zip(s, done.score):
                if now.midi is None:
                    continue
                entry = {k: now.expr[k] for k in ("scoop", "scoop_ms", "ovs") if k in now.expr}
                assert entry == ({"scoop": 0.2, "scoop_ms": 70} if was.expr else {"scoop": 1.0})
            assert not any({"scoop_ms", "ovs"} & set(t) for t in done.touched.values())


def test_two_unknown_keys_of_two_kinds():
    with pytest.raises(ScoreError, match="target x: unknown key"):
        styles.validate({"targets": [{"measure": "x", "min": 0, "foo": 1, 3: 1}]}, whole=False)
    with pytest.raises(ScoreError, match="unknown feel settings"):
        perform.Feel.parse({"feel": "shout", "foo": 1, 3: 1})


@pytest.mark.parametrize("tempo", [120, [(0, 120), (2.97, 90)], [(0, 90), (2.97, 120)]])
def test_a_late_line_never_splits_a_phrase(tmp_path, tempo):
    v = voice_16(tmp_path / "voice")
    for rest in (0.95, 0.96, 0.97, 0.975, 0.98, 0.99):
        for beats in (0.25, 0.3, 0.5, 1.0):
            s = toki.Score([N("か", 60, 1), N("ら", 62, 1), N.rest(rest), N("と", 64, beats), N("あ", 65, 2)], tempo)
            assert len(v.plan(s, feel="close@2", seed=1)) == len(v.plan(s, feel="plain", seed=1)), (rest, beats)
    # two rests side by side are one silence
    s = toki.Score([N("か", 60, 1), N.rest(0.5), N.rest(0.48), N("と", 64, 1), N("あ", 65, 2)], tempo)
    assert len(v.plan(s, feel="close@2", seed=1)) == len(v.plan(s, feel="plain", seed=1))


# ---------------------------------------------------------------- what a person wrote, and what goes with it
SHAPED = [N("か", 60, 2), N("ら", 64, 2), N("と", 67, 2), N("か", 62, 2)]  # と is the line's top: rough is placed there


def with_top(**expr):
    return toki.Score([*SHAPED[:2], SHAPED[2].replace(**expr), SHAPED[3]], 120)


@pytest.mark.parametrize("name", [k for k, s in styles.STYLES.items() if s.get("rough", {}).get("amount")])
def test_the_kind_of_rough_a_person_wrote_wins(name):
    from hinase_toki import _rough

    s = with_top(rough_type="fry")
    now = notes(sung(f"{name}@2", s))[2]
    assert now.expr["rough"] > 0 and now.expr["rough_type"] == _rough.code("fry")
    assert "rough_type" not in now._auto
    # but a line of a feel file, written after the score, says another
    feel = {"feel": f"{name}@2", "notes": [{"beat": 4, "rough_type": "breathy"}]}
    assert notes(sung(feel, s))[2].expr["rough_type"] == _rough.code("breathy")


@pytest.mark.parametrize("where", ["score", "file"])
def test_a_rough_a_person_wrote_is_not_cut_short(where):
    feel = {"feel": "rock@2", "style": {"rough": {"span": 0.2}}}
    assert notes(sung(feel, with_top()))[2].expr["rough_len"] == 0.2
    if where == "file":
        feel["notes"] = [{"beat": 4, "rough": 0.6}]
    now = notes(sung(feel, with_top(rough=0.6, rough_type="growl") if where == "score" else with_top()))[2]
    assert now.expr["rough"] == 0.6 and "rough_len" not in now.expr
    own = with_top(rough=0.6, rough_len=0.3)
    assert notes(sung({"feel": "rock@2", "style": {"rough": {"span": 0.2}}}, own))[2].expr["rough_len"] == 0.3


@pytest.mark.parametrize("where", ["score", "file"])
def test_a_presence_a_person_wrote_stays_where_it_is(where):
    feel = {"feel": "lead@2", "style": {"tone": {"pres_hz": 3800}}}
    if where == "file":
        feel["notes"] = [{"beat": 4, "pres": 2}]
    got = notes(sung(feel, with_top(pres=2) if where == "score" else with_top()))
    assert got[2].expr["pres"] == 2 and "pres_hz" not in got[2].expr
    assert got[1].expr["pres_hz"] == 3800


def test_a_tone_that_is_all_a_persons_keeps_no_loudness_for_the_style():
    own = dict(pres=2, press=1, asp=-1)
    got = notes(sung("shout@2", with_top(**own)))
    assert "keep" not in got[2].expr and got[1].expr["keep"] == 0.5
    feel = {"feel": "shout@2", "notes": [{"beat": 4, **own}]}
    assert "keep" not in notes(sung(feel, with_top()))[2].expr


@pytest.mark.parametrize(
    "gesture, length, value", [("scoop", "scoop_ms", 90), ("drop", "drop_ms", 120), ("rough", "rough_len", 0.2)]
)
def test_a_gesture_edited_in_a_saved_file_keeps_the_length_beside_it(tmp_path, gesture, length, value):
    feel = {"feel": "shout@2", "style": {"rough": {"span": 0.2}}, "elements": {"entry": 1.0}}
    done = sung(feel)
    lines = done.explain().splitlines()
    at = next(i for i, x in enumerate(lines) if x.startswith("  - {beat") and f"{length}: " in x)
    row = next(n for n in done.notes if length in n)
    lines[at] = lines[at].replace(f"{gesture}: {row[gesture]:g}", f"{gesture}: 0.35")
    path = tmp_path / "take.feel.yaml"
    path.write_text("\n".join(lines), encoding="utf-8")
    again = sung(path)
    new = next(n for n in again.notes if n["beat"] == row["beat"])
    assert (new[gesture], new[length]) == (0.35, value)
    place = next(i for i, b in enumerate(np.cumsum([0, *(n.beats for n in song())])) if abs(b - row["beat"]) < 1e-6)
    assert (again.score[place].expr[gesture], again.score[place].expr[length]) == (0.35, value)


def test_a_saved_file_never_overrules_the_score(tmp_path):
    """With an element of one's own the file's lines are read as a person's: they hold nothing the score decided."""
    s = with_top(rough=0.6, rough_type="growl", scoop=0.3, fall=0.2)
    s = toki.Score([*s, N.rest(2), *(SHAPED[i].replace(scoop=0.3, fall=0.2) for i in (0, 2))], 120)
    done = sung({"feel": "rock@2", "elements": {"rough": 0.3, "entry": 0.9}}, s)
    again = sung(done.save(tmp_path / "x.feel.yaml"), s)
    assert [n.expr for n in again.score] == [n.expr for n in done.score]
    assert not {"rough", "scoop", "fall"} & {k for n in done.notes if n["beat"] == 4 for k in n}
    assert not {"scoop", "scoop_ms", "drop", "drop_ms"} & {k for n in done.notes if n["beat"] >= 10 for k in n}


# ---------------------------------------------------------------- how deep, how fast
HELD = toki.Score([N("か", 60, 2), N("ら", 64, 2), N("と", 67, 2), N("あ", 62, 2)] * 3, 120)


@pytest.mark.parametrize(
    "feel, deep",
    [
        ("sweet:0.5@2", 0.16),
        ("sweet:0.3@2", 0.096),
        ({"feel": "close:0.5@2", "style": {"pitch": {"vib": {"depth": 1.0}}}}, 0.5),
        ({"feel": "shout:0.3@2", "style": {"pitch": {"vib": {"depth": 1.0}}}}, 0.3),
    ],
)
def test_every_long_note_gets_the_vibrato_the_style_asks(feel, deep):
    for seed in (1, 2, 3):
        got = [n.expr["vib"] for n in notes(sung(feel, HELD, seed))]
        assert min(got) >= 0.84 * deep - 0.005 and max(got) <= 1.16 * deep + 0.005


def equal(bpm, beats):
    """Four lines of four notes as long as each other, a beat of rest after each line."""
    line = [N("ら", 60 + 5 * k % 9, beats) for k in range(4)]
    return toki.Score([*line, N.rest(1)] * 4, bpm)


@pytest.mark.parametrize(
    "name, bpm, beats",
    [("rock", 100, 1), ("sweet", 100, 1), ("husky", 100, 1), ("shout", 75, 1), ("shout", 150, 2), ("lead", 180, 1.5)],
)
def test_a_note_just_as_long_as_the_style_holds_one_from_gets_the_vibrato(name, bpm, beats):
    assert min(n.expr["vib"] for n in notes(sung(f"{name}@2", equal(bpm, beats)))) > 0


def test_a_style_sung_straight_has_a_vibrato_when_a_person_asks_for_one():
    """close has none of its own (`depth` 0): `--set vibrato` gives the manner's, more of it for more."""
    s = equal(100, 2)
    deep = [
        np.mean([n.expr["vib"] for n in notes(sung({"feel": "close@2", "elements": {"vibrato": v}}, s))])
        for v in (0.0, 0.3, 0.9)
    ]
    assert deep[0] == 0.0 < deep[1] < deep[2]
    assert not any(n.expr["vib"] for n in notes(sung("close@2", s)))
    last = {"from": 12, "to": 24, "kind": "mid", "vibrato": 0.5}
    part = sung({"feel": "close@2", "sections": [{"from": 0, "to": 12, "kind": "mid"}, last]}, equal(100, 1))
    assert {bool(n.expr["vib"]) for n in notes(part)} == {True, False}


@pytest.mark.parametrize("bpm, beats", [(80, 1 / 3), (180, 0.75), (120, 0.5)])
def test_every_note_of_a_quarter_second_is_told_the_same(bpm, beats):
    for n in notes(sung("clear@2", equal(bpm, beats))):
        assert "center" in n.expr and "br" not in n.expr
    for n in notes(sung("husky@2", equal(bpm, beats))):
        assert not {"br", "voi", "gen"} & set(n.expr)


@pytest.mark.parametrize("name", list(styles.STYLES))
@pytest.mark.parametrize("seconds", [0.18, 0.25, 0.3, 0.45, 0.5, 0.6, 0.8])
def test_equal_notes_get_the_same_keys_from_the_lengths_of_a_style(name, seconds):
    """What is not drawn or placed is on all of them or on none, at every tempo."""
    for bpm in (72, 90, 100, 133, 180):
        got = [
            set(n.expr) & {"vib", "center", "voi", "gen", "vs"}
            for n in notes(sung(name + "@2", equal(bpm, seconds * bpm / 60)))
        ]
        assert all(g == got[0] for g in got), (bpm, got)


def test_a_vibrato_too_small_to_sing_is_none_on_every_note():
    assert {n.expr["vib"] for n in notes(sung("close:0.2@2", HELD))} == {0.0}  # 0.024: under the least


def test_a_styles_consonant_speed_reaches_the_first_consonant_and_is_eased(tmp_path):
    from hinase_toki.plan import _voice_for

    v = voice_15(tmp_path / "voice")
    rows = [N("か", 60, 1), N("ら", 64, 1), N("と", 67, 1), N.rest(1), N("か", 67, 1), N("か", 62, 1), N("ら", 62, 2)]
    plan = v.plan(toki.Score(rows, 120), feel="rock@2", seed=2)
    for p in plan.phrases:
        feeds, _ = _voice_for(v._engine, p, plan).conditions(p._plan, plan.options)
        vel, at, pl = feeds["velocity"][0], 0, p._plan
        assert np.abs(np.diff(vel)).max() < 0.03  # 0.15 over nine frames
        for ph, n, k in zip(pl.ph, pl.durs, pl.ph_note):
            if pl.notes[k].midi is not None and n > 10:
                assert vel[at : at + n].max() == pytest.approx(pl.notes[k].expr["vel"], abs=1e-3), (ph, k)
            at += n


def test_a_consonant_speed_a_person_wrote_is_not_held_and_not_added_to(tmp_path):
    from hinase_toki.plan import _voice_for

    v = voice_15(tmp_path / "voice")
    s = toki.Score([N("か", 60, 1), N("ら", 62, 1, vel=2.4), N("と", 64, 1), N("あ", 65, 1)], 120)
    peak = {}
    for feel in ("rock@2", "plain"):
        plan = v.plan(s, feel=feel, seed=2)
        p = plan.phrases[0]
        feeds, _ = _voice_for(v._engine, p, plan).conditions(p._plan, plan.options)
        peak[feel] = float(feeds["velocity"].max())
    assert peak["rock@2"] == pytest.approx(peak["plain"]) == pytest.approx(2.4)


# ---------------------------------------------------------------- the format, once more
def test_a_base_is_a_manner():
    assert styles.BASES == tuple(k for k in perform.MANNERS if k != "plain")
    for wrong in ("opera", "plain", 3, ["lead"]):
        with pytest.raises(ScoreError, match="base is one of close, lead"):
            styles.validate({"base": wrong})
    styles.validate({"base": "lead"})


@pytest.mark.parametrize("name", list(styles.STYLES))
def test_every_target_of_a_style_is_measured_by_the_check(tmp_path, name):
    """With the real meter on the stand-in voice: a target may be missed, none may be "not measured" but where the
    stand-in's take holds nothing to read it on."""
    v = voice_16(tmp_path / "voice")
    got = _style_check.check(v, song(), _style_check.wanted(f"{name}@2"), seed=2, meter=_style_check.meter())
    blank = {r["measure"] for r in got["targets"] if r["status"] == "not measured"}
    assert not blank, blank


@pytest.mark.parametrize(
    "said, want",
    [
        ({"feel": "shout@2", "rev": None}, ("shout", None, 2)),
        ({"feel": "shout:0.5@2", "strength": None}, ("shout", 0.5, 2)),
        ({"feel": "shout:0.5", "rev": 2, "strength": None}, ("shout", 0.5, 2)),
        ({"feel": "shout", "rev": None}, ("shout", None, 1)),
        ({"feel": "shout:0.5", "strength": None}, ("shout", None, 1)),  # revision 1: as it always was
    ],
)
def test_an_empty_setting_says_nothing(said, want):
    f = perform.Feel.parse(said)
    assert (f.manner, f.strength, f.rev) == want


ODD = [
    "a}",
    "a]b",
    "x #1",
    "v:",
    "my voice, v2",
    "1.5",
    "2024",
    "null",
    "~",
    "yes",
    "on",
    "",
    " a",
    'q"\\',
    "a\nb",
    "é\x85",
]


@pytest.mark.parametrize("name", [*ODD, "0x1F", "2024-01-02", "<<", "=", "1:30", "が", "toki-1.6", "[a", "!t", "a: b"])
def test_a_saved_file_is_read_whatever_the_voice_is_called(tmp_path, name):
    who = styles.Singer(name, 0.46)
    for feel in ("shout@2", {"feel": "shout@2", "style": {"per_voice": {name: {"tone": {"pres": 1.0}}}}}):
        done = sung(feel, singer=who)
        again = sung(done.save(tmp_path / "x.feel.yaml"), singer=who)
        assert [n.expr for n in again.score] == [n.expr for n in done.score]
        assert again.feel.style == done.feel.style
        assert again.as_mapping() == done.as_mapping()


def test_a_voice_named_without_quotes_is_not_dropped(tmp_path):
    path = tmp_path / "x.feel.yaml"
    path.write_text("feel: shout@2\nstyle: {per_voice: {1.5: {tone: {pres: 1}}}}\n", encoding="utf-8")
    with pytest.raises(ScoreError, match="per_voice.*1.5.*quotes"):
        sung(path)


# ---------------------------------------------------------------- retake and refine
def pitches(song_, k):
    return np.asarray(song_.plan.phrases[k].pitch)


def test_a_phrase_sung_again_in_a_style_gets_its_options(tmp_path):
    v = glider(tmp_path / "voice")
    lead, shout = (v.sing(short(), feel=f, seed=1) for f in ("lead", "shout@2"))
    into = v.retake(lead, phrase=0, score=short(), feel="shout@2")
    assert np.array_equal(pitches(into, 0), pitches(shout, 0)) and not np.array_equal(
        pitches(lead, 0), pitches(into, 0)
    )
    assert np.array_equal(pitches(into, 1), pitches(lead, 1)) and into.plan.options == lead.plan.options
    # planned again, each phrase keeps the options it was sung with
    for keep in ("durations", None):
        again, one, two = (v.replan(x.plan, keep=keep) for x in (into, shout, lead))
        assert np.array_equal(again.phrases[0].pitch, one.phrases[0].pitch)
        assert np.array_equal(again.phrases[1].pitch, two.phrases[1].pitch)
        assert not np.array_equal(one.phrases[0].pitch, two.phrases[0].pitch)
    a, b = v.retake(into, at=(0.2, 0.6), seed=5), v.retake(shout, at=(0.2, 0.6), seed=5)
    assert np.array_equal(pitches(a, 0), pitches(b, 0))
    # out of the style again, and with the same score once more
    for back in (v.retake(shout, phrase=0, score=short(), feel="lead"), v.retake(into, phrase=0, score=short())):
        assert np.array_equal(pitches(back, 0), pitches(lead, 0))
    same = v.retake(shout, phrase=0, score=short())
    assert np.array_equal(pitches(same, 0), pitches(shout, 0))


def test_a_phrase_sung_again_keeps_the_options_a_person_gave(tmp_path):
    v = glider(tmp_path / "voice")
    for attack in (0.2, 0.08, 0.05, toki.OFF):  # also where it is what the voice or the style has
        mine = toki.SingOptions(attack=attack)
        a, w = (v.sing(short(), feel=f, seed=1, options=mine) for f in ("lead", "shout@2"))
        for first, feel, want in ((a, "shout@2", w), (w, "lead", a)):
            got = v.retake(first, phrase=0, score=short(), feel=feel)
            assert np.array_equal(pitches(got, 0), pitches(want, 0))


def test_what_was_softened_names_only_what_the_engine_gave(monkeypatch, tmp_path):
    """A drop or an ovs in the score is the person's: revision 1 never writes one, and `refine` did not touch it."""
    from hinase_toki.song import audit

    v = voice_15(tmp_path / "voice")
    better = iter(range(0, -10_000, -1))  # every note is read as off pitch, and every change as a help
    monkeypatch.setattr(audit.jd, "pitch_fault", lambda rows: np.ones(len(rows), bool))
    monkeypatch.setattr(audit.jd, "faults", lambda *_: next(better))
    row = N("ら", 67, 2, vib_rate=6, drop=50, ovs=20)
    s = toki.Score([N("か", 60, 1), row, N.rest(1), N("と", 62, 1), row, N.rest(1)] * 3, 120)
    got = audit.refine(v, s, rounds=1, seeds=(), over=-1, feel="shout", seed=2).report["refine"]["softened"]
    assert got and not any({"drop", "ovs"} & set(e) for e in got)
    two = audit.refine(v, s, rounds=1, seeds=(), over=-1, feel="shout@2", seed=2).report["refine"]["softened"]
    assert not any({"drop", "ovs"} & set(e) for e in two)
    free = toki.Score([n.replace(drop=None, ovs=None) for n in s], 120)
    three = audit.refine(v, free, rounds=1, seeds=(), over=-1, feel="shout@2", seed=2).report["refine"]["softened"]
    assert any("drop" in e for e in three)


# ---------------------------------------------------------------- the room over the voice
@pytest.mark.parametrize("style", list(styles.STYLES))
def test_no_note_is_asked_further_over_the_voice_than_there_is_room(style):
    """Asked 4 dB over the voice at the last line's top, a song was turned down by up to 3 dB for that one note."""
    done, plain = sung(f"{style}@2"), sung("plain")
    tops = [max(0.0, float(s["level"])) for s in done.sections]
    levels = [n.expr.get("dyn", 0.0) for n in notes(done)]
    assert max(levels) <= max(tops) + perform.ROOM + 1e-9 and len(levels) == len(notes(plain))


def test_a_level_is_eased_over_the_knee_and_left_under_it():
    assert [perform.eased(x, 0.0) for x in (-9.0, -0.1, 0.0)] == [-9.0, -0.1, 0.0]
    up = [perform.eased(x, 0.0) for x in np.arange(0, 6.1, 0.5)]
    assert np.all(np.diff(up) > 0) and up[-1] < perform.ROOM and up[1] == pytest.approx(0.46, abs=0.03)
    assert perform.eased(5.0, 3.0) == pytest.approx(3.0 + perform.eased(2.0, 0.0))  # over a part's own level


def test_the_ceiling_holds_what_lies_between_the_samples_when_a_style_is_sung():
    t = np.arange(SR)
    mix = (0.97 * np.sin(np.pi / 2 * t + np.pi / 4) / np.sin(np.pi / 4)).astype(np.float32)  # samples 0.97, top 1.37
    mix *= np.interp(t, [0, 2000, SR - 2000, SR], [0, 1, 1, 0]).astype(np.float32)
    assert np.abs(mix).max() < _score.CEILING and true_peak(mix) == pytest.approx(0.97 * np.sqrt(2), rel=2e-3)
    assert _score.ceiling_gain(mix, False) == 1.0  # revision 1: the samples alone, as before
    assert true_peak(mix * _score.ceiling_gain(mix, True)) == pytest.approx(_score.CEILING, rel=1e-4)
    assert true_peak(np.zeros(100)) == 0.0 and true_peak([]) == 0.0 and _score.ceiling_gain(np.zeros(0), True) == 1.0
    noise = np.random.default_rng(3).standard_normal(3 * (1 << 14) + 77)  # read in parts as it is read whole
    noise[[0, -1]] = 0.0
    whole = np.fft.irfft(np.pad(np.fft.rfft(noise), (0, 3 * len(noise) // 2 + 1)), 4 * len(noise)) * 4
    assert true_peak(noise) == pytest.approx(np.abs(whole).max(), rel=2e-2)


def test_a_styled_song_is_sung_under_the_ceiling_between_its_samples_too(performer):
    loud = toki.Score([N("か", 81, 1, dyn=20), N("ら", 83, 1, dyn=20), N("か", 84, 2, dyn=20)], 120)
    song_ = performer.sing(loud, feel="bright@2")
    assert song_.gain < 1.0 and true_peak(song_.audio) <= _score.CEILING * 1.001


CREST = np.where(np.arange(SR) % 4 < 2, 1, -1) * 0.97  # samples 0.97, 1.37 between them: over the ceiling only there


@pytest.mark.parametrize("feel, styled", [("bright", False), ("bright@2", True)])
def test_every_way_to_a_song_reads_between_the_samples_for_a_style_and_only_for_one(
    performer, monkeypatch, feel, styled
):
    """Voice.sing (plan.sing) and the engine's own render (toki song, toki cover): the same phrases, one ceiling."""
    from hinase_toki import _render

    real = _render.place

    def loud(mix, wav, start, next_start, **more):
        t = np.arange(len(wav))
        x = CREST[t % 4] * np.interp(t, [0, 30000, 40000, 50000], [0, 0, 1, 0])  # inside the phrase, faded in and out
        real(mix, x.astype(np.float32), start, next_start, **more)

    monkeypatch.setattr(_render, "place", loud)
    score = toki.Score([N("か", 69, 2), N("ら", 71, 2)], 120)
    want = pytest.approx(_score.CEILING / (0.97 * np.sqrt(2)), rel=0.02) if styled else 1.0
    song_ = performer.sing(score, feel=feel)
    assert song_.gain == want and (not styled or true_peak(song_.audio) <= _score.CEILING * 1.001)
    bpm, rows = performer.perform(score, feel).score._for_engine()
    assert _render.render(performer._engine, rows, bpm).gain == want


# ---------------------------------------------------------------- what a person wrote is asked in full
@pytest.mark.parametrize("name", list(styles.STYLES))
def test_the_level_on_a_persons_line_is_not_held_to_the_room(name):
    """dB over the part's level, as the manual says, also where the part lies at the voice's own level."""
    one = [
        notes(sung({"feel": f"{name}@2", "notes": [{"beat": 0, "dyn": x}]}, equal(100, 1)))[0] for x in range(-3, 11)
    ]
    level = sung(f"{name}@2", equal(100, 1)).sections[0]["level"]
    assert [n.expr.get("dyn", 0.0) for n in one] == pytest.approx([level + x for x in range(-3, 11)], abs=0.051)
    # in a song of parts: the engine's own growth of the part is held, the person's dB are not
    done = {
        x: notes(sung({"feel": f"{name}@2", "notes": [{"beat": 25.5, "dyn": x}]}))[-1].expr["dyn"] for x in (0.5, 5, 9)
    }
    assert done[5] - done[0.5] == pytest.approx(4.5, abs=0.11) and done[9] - done[5] == pytest.approx(4, abs=0.11)


SET = [
    {"elements": {"dynamics": 0.95, "rough": 0.5}, "rough_type": "growl"},
    {"elements": {"vibrato": 0.6}, "sections": [{"from": 0, "to": 17, "kind": "out", "dynamics": 1.0, "level": 0}]},
    {
        "sections": [{"from": 0, "to": 17, "kind": "mid", "rough": 0.4, "rough_type": "fry"}],
        "notes": [{"beat": 1, "dyn": 4}],
    },
]


@pytest.mark.parametrize("said", SET)
@pytest.mark.parametrize("name", ["lead", "sweet", "shout"])
def test_a_file_with_settings_of_ones_own_keeps_the_engines_lines_the_engines(tmp_path, name, said):
    feel = {"feel": f"{name}@2", **said}
    if "sections" in said:
        feel["sections"] = [*said["sections"], {"from": 17, "to": 34, "kind": "mid"}]
    done = sung(feel)
    path = done.save(tmp_path / "take.feel.yaml")
    again = sung(path)
    assert [(n.expr, n.beats) for n in again.score] == [(n.expr, n.beats) for n in done.score]
    assert again.explain() == done.explain()
    assert again.feel.notes == [{"beat": 1, "dyn": 4}] * ("notes" in said)  # only what a person wrote
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("strength: 1 ", "strength: 0.5 "), encoding="utf-8")  # and the rest follows the top
    assert [n.expr for n in sung(path).score] == [n.expr for n in sung({**feel, "strength": 0.5}).score]


def test_an_element_changed_in_a_file_that_set_it_is_followed(tmp_path):
    path = sung({"feel": "lead@2", "elements": {"dynamics": 0.95}}).save(tmp_path / "take.feel.yaml")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("  dynamics: 0.95\n", "  dynamics: 0.4\n"), encoding="utf-8")
    want = sung({"feel": "lead@2", "elements": {"dynamics": 0.4}})
    assert [n.expr for n in sung(path).score] == [n.expr for n in want.score]


# ---------------------------------------------------------------- how far a rough voice spreads
def rough_of(feel):
    return [n.expr.get("rough", 0.0) for n in notes(sung(feel))]


@pytest.mark.parametrize("kind", ["growl", "fry", "scream", "hoarse"])
@pytest.mark.parametrize("name", ["sweet", "close"])
def test_a_rough_voice_a_person_chose_goes_where_singers_put_it(name, kind, tmp_path):
    """The style's own light air lies on every note; a growl asked in its place does not."""
    feel = {"feel": f"{name}@2", "elements": {"rough": 0.5}, "rough_type": kind}
    placed = [x > 0 for x in rough_of(feel)]
    assert placed == [x > 0 for x in rough_of({**feel, "feel": name})] and 0 < sum(placed) < 10  # as at revision 1
    laid = {"feel": f"{name}@2", "style": {"rough": {"kind": kind, "amount": 0.5}}}
    assert [x > 0 for x in rough_of(laid)] == placed
    part = [{"from": 0, "to": 34, "rough_type": kind}]
    assert [x > 0 for x in rough_of({"feel": f"{name}@2", "sections": part})] == placed
    assert all(rough_of(f"{name}@2")) and all(rough_of({"feel": f"{name}@2", "elements": {"rough": 0.5}}))
    laid["style"]["rough"]["spread"] = 1.0  # said: then on every note
    assert all(rough_of(laid))


def test_husky_is_rough_all_through_in_every_kind():
    assert all(rough_of({"feel": "husky@2", "rough_type": "growl"}))


# ---------------------------------------------------------------- equal lines are treated alike
@pytest.mark.parametrize("rest", [0.25, 0.5, 0.75, 1, 1.5, 2])
def test_equal_lines_after_equal_rests_start_equally_late(rest):
    """The times are sums: a written rest of a beat came out a hair under a beat on some lines, not on others."""
    late = {}
    for bpm in (60, 72, 84, 90, 96, 100, 110, 120, 128, 140, 144, 150, 180, 200):
        line = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 1), N.rest(rest)]
        done = sung("close@2", toki.Score(line * 12, bpm))
        late[bpm] = {round((n.beats - rest) * 60 / bpm * 1000) for n in list(done.score)[3:-1:4]}
    assert all(len(ms) == 1 for ms in late.values()), late
    if rest == 1:
        assert set().union(*late.values()) == {20}  # on the edge as written: nothing for the lateness to cross
    half = toki.Score([N("か", 60, 1), N.rest(rest / 2), N.rest(rest / 2)] * 12, 110)  # the same silence in two rests
    assert len({round(n.beats - rest / 2, 5) for n in list(sung("close@2", half).score)[2:-1:3]}) == 1


@pytest.mark.parametrize("bpm, up", [(72, 3), (72, 6), (84, 3)])
def test_a_song_whose_lines_lie_a_quarter_second_apart_has_the_parts_of_one_a_hair_wider(bpm, up):
    """Lines are told apart by a rest of 0.25 s: some of these joined the line before them, others did not."""

    def parts(more):
        low = [[N("か", m, 1), N("ら", m + 2, 3), N.rest(0.25 * bpm / 60 + more)] for m in (60, 65)]
        return sung("lead@2", toki.Score([n for k in range(16) for n in low[k // up % 2]], bpm)).sections

    exact, wider = parts(0.0), parts(1e-4)
    assert [s["kind"] for s in exact] == [s["kind"] for s in wider]
    assert [s["from"] for s in exact] == pytest.approx([s["from"] for s in wider], abs=0.01)


# ---------------------------------------------------------------- the last release
def _release(levels):
    """A phrase of a vowel (20 frames) and a rest (26 frames) of noise at `levels` (dB; (s after the vowel, dB))."""
    n = 46 * HOP
    t = np.arange(n) / SR - 20 * HOP / SR
    x = np.random.default_rng(1).standard_normal(n) * 10 ** (np.interp(t, *zip(*levels)) / 20)
    return (0.3 * x).astype(np.float32), ["a", "SP"], [20, 26]


def _at(y, s):
    a = int((20 * HOP / SR + s) * SR)
    return 20 * np.log10(np.sqrt(np.mean(np.square(y[a : a + 882], dtype=float))) / 0.3)


def test_a_breath_the_voice_lets_out_after_its_last_vowel_is_not_heard_and_a_release_that_falls_is_left():
    """`close` on both voices: the release fell to -23 dB and rose to -14 a tenth of a second into the rest."""
    puff = [(-0.2, 0.0), (0.0, 0.0), (0.03, -23.0), (0.05, -23.0), (0.12, -14.0), (0.18, -14.0), (0.28, -60.0)]
    y, ph, durs = _release(puff)
    out = let_go(y, ph, durs)
    assert _at(y, 0.15) > -16.0 and _at(out, 0.15) < -30.0
    assert np.array_equal(out[: 20 * HOP], y[: 20 * HOP]) and out.dtype == y.dtype  # the vowel is as sung
    falls, ph, durs = _release([(-0.2, 0.0), (0.0, 0.0), (0.2, -40.0), (0.3, -60.0)])
    assert np.array_equal(let_go(falls, ph, durs), falls)
    assert let_go(y, ["a", "a"], durs) is y  # no rest at its end


def test_a_last_note_the_voice_sings_on_into_the_rest_ends_where_it_is_written_to():
    """A long C5 at a line's end, both voices: a quarter second at full level after the note was over."""
    y, ph, durs = _release([(-0.2, 0.0), (0.24, 0.0), (0.3, -60.0)])
    out = let_go(y, ph, durs)
    assert _at(y, 0.15) > -2.0 and _at(out, 0.14) < -34.0 and _at(out, 0.04) > -16.0  # down, and not cut off
    assert np.array_equal(out[: 20 * HOP - 441], y[: 20 * HOP - 441])
    quiet = (y * 1e-5).astype(np.float32)  # nothing that can be heard
    assert np.array_equal(let_go(quiet, ph, durs), quiet)


def test_only_a_styled_phrase_lets_go(performer, monkeypatch):
    called = []
    monkeypatch.setattr(_voice, "let_go", lambda wav, ph, durs: called.append(ph) or wav)
    score = toki.Score([N("か", 69, 1), N("ら", 71, 2)], 120)
    performer.sing(score, feel="close")
    assert not called
    performer.sing(score, feel="close@2")
    assert len(called) == 1


# ---------------------------------------------------------------- a take, saved and read back, is the same take
def take(done):
    return [(n.expr, n.beats) for n in done.score]


@pytest.mark.parametrize("own", [{"scoop": 0.4}, {"fall": 0.3}, {"drop": 150}, {"rough": 0.5}])
@pytest.mark.parametrize("name", styles.STYLES)
def test_a_gesture_of_ones_own_is_as_long_when_it_is_read_back(tmp_path, name, own):
    """A person's scoop takes 160 ms, not the style's 90: the file must not list a length that was not sung."""
    s = equal(120, 1)
    for beat in (0, 3, 5, 8):
        done = sung({"feel": f"{name}@2", "notes": [{"beat": beat, **own}]}, s)
        assert take(sung(done.save(tmp_path / "x.feel.yaml"), s)) == take(done), beat
        lengths = {"scoop_ms", "drop_ms", "rough_len"}  # and what it lists is what was sung
        listed = {n["beat"]: {k: n[k] for k in lengths & set(n)} for n in done.notes}
        for at, n in zip(np.cumsum([0, *(n.beats for n in s)]), done.score):
            assert listed.get(at, {}) == {k: n.expr[k] for k in lengths & set(n.expr)}


def triplets(lines):
    """Lines that start on thirds of a beat."""
    return toki.Score([N("か", 60, 2 / 3), N("ら", 64, 1), N("と", 67, 2), N.rest(1)] * lines, 120)


@pytest.mark.parametrize("name", styles.STYLES)
def test_a_part_that_starts_on_a_third_of_a_beat_starts_there_when_it_is_read_back(tmp_path, name):
    s = triplets(4)
    edge, end = sum(n.beats for n in s[:8]), sum(n.beats for n in s)
    for at in (edge, round(edge, 4), 9.333, 9.3334):  # as Python has it, as a file writes it, as a person might
        feel = {"feel": f"{name}@2", "strength": 1 / 3}
        feel["sections"] = [{"from": 0, "to": at, "kind": "soft"}, {"from": at, "to": end, "kind": "out"}]
        done = sung(feel, s)
        assert take(sung(done.save(tmp_path / "x.feel.yaml"), s)) == take(done)
        exact = {
            **feel,
            "sections": [{"from": 0, "to": edge, "kind": "soft"}, {"from": edge, "to": end, "kind": "out"}],
        }
        assert done.score[8].expr == sung(exact, s).score[8].expr  # the note on the edge is the new part's


def test_a_part_starts_with_its_first_note_whatever_the_sum_of_the_beats_is():
    """0.1 ten times is a hair under 1: the note on beat 1 is the part's that starts there."""
    s = toki.Score([N("か", 60, 0.1)] * 10 + [N("ら", 60, 1)] * 3, 60)
    assert np.cumsum([n.beats for n in s])[9] < 1
    parts = [{"from": 0, "to": 1, "kind": "soft"}, {"from": 1, "to": 4, "kind": "out"}]
    a = notes(sung({"feel": "lead@2", "elements": {"dynamics": 0.8}, "sections": parts}, s))
    assert a[10].expr["dyn"] - a[9].expr["dyn"] > 4


@pytest.mark.parametrize("name", ["rock", "rock@2", "close@2"])
def test_a_long_songs_file_finds_its_notes_again(tmp_path, name):
    """In six digits beat 102.6667 was written 102.667, where no note starts: the file could not be sung."""
    s = triplets(40)
    done = sung(name, s)
    assert take(sung(done.save(tmp_path / "x.feel.yaml"), s)) == take(done)


@pytest.mark.parametrize(
    "said",
    [
        {"elements": {"dynamics": 0.95}},
        {"elements": {"dynamics": 0.95, "entry": 0.2}, "rough_type": "fry"},
        {"sections": [{"from": 0, "to": 28 / 3, "kind": "mid"}, {"from": 28 / 3, "to": 56 / 3, "kind": "out"}]},
        {
            "elements": {"vibrato": 0.7},
            "sections": [
                {"from": 0, "to": 28 / 3, "kind": "mid", "dynamics": 0.6},
                {"from": 28 / 3, "to": 56 / 3, "kind": "out", "level": 1.5, "scale": 0.8},
            ],
        },
    ],
)
def test_a_revision_1_file_with_settings_of_ones_own_is_a_style_when_it_asks_for_one(tmp_path, said):
    """Its `engine:` line does not hold them, and the engine's own lines are not a person's for that."""
    s = triplets(4)
    path = tmp_path / "x.feel.yaml"
    for more in ({}, {"notes": [{"beat": 0, "dyn": 5}]}):
        path.write_text(
            sung({"feel": "rock", **said, **more}, s).explain().replace("feel: rock\n", "feel: rock@2\n"),
            encoding="utf-8",
        )
        read, want = sung(path, s), sung({"feel": "rock@2", **said, **more}, s)
        assert take(read) == take(want)
        assert read.feel.notes == more.get("notes", [])


@pytest.mark.parametrize("parts", [None, [{"from": 0, "to": 10, "kind": "mid"}, {"from": 10, "to": 44, "kind": "out"}]])
def test_an_element_changed_in_a_revision_1_file_that_is_sung_as_a_style(tmp_path, parts):
    line = [N("か", 60, 1), N("ら", 64, 1), N("と", 67, 2), N.rest(1)]
    s = toki.Score(
        [*line * 4, N.rest(4), *(n if n.midi is None else n.replace(pitch=n.midi + 9) for n in line * 4)], 120
    )
    path = tmp_path / "x.feel.yaml"
    assert len(sung("rock", s).sections) > 1
    text = sung({"feel": "rock", "sections": parts}, s).explain().replace("feel: rock\n", "feel: rock@2\n")
    path.write_text(text.replace("  dynamics: 1\n", "  dynamics: 0.5\n"), encoding="utf-8")
    assert take(sung(path, s)) == take(sung({"feel": "rock@2", "elements": {"dynamics": 0.5}, "sections": parts}, s))


@pytest.mark.parametrize("name", ["lead", "sweet", "shout"])
def test_parts_said_by_place_and_kind_alone_are_kept(tmp_path, name):
    parts = [{"from": 0, "to": 17, "kind": "soft"}, {"from": 17, "to": 34, "kind": "out"}]
    done = sung({"feel": f"{name}@2", "sections": parts})
    assert take(done) != take(sung(f"{name}@2"))  # not the engine's own parts
    again = sung(done.save(tmp_path / "x.feel.yaml"))
    assert take(again) == take(done) and again.feel.sections == parts


@pytest.mark.parametrize("name", ["sweet", "rock", "shout"])
def test_a_rough_voice_set_in_a_file_follows_its_strength(tmp_path, name):
    feel = {"feel": f"{name}@2", "rough_type": "fry"}
    path = sung(feel).save(tmp_path / "x.feel.yaml")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("strength: 1 ", "strength: 0.5 "), encoding="utf-8")
    want = sung({**feel, "strength": 0.5})
    assert take(sung(path)) == take(want) and any(n.expr.get("rough") for n in want.score)


@pytest.mark.parametrize("where, singer", [("per_voice", V16), ("openutau", styles.Singer("toki-1.6", 0.46, True))])
def test_a_spread_said_for_one_voice_is_said(where, singer):
    """Under `per_voice` or `openutau` of a feel file too: the growl then goes on every note."""
    rough = {"rough": {"spread": 1.0}}
    feel = {"feel": "sweet@2", "rough_type": "growl", "elements": {"rough": 0.5}}

    def placed(**more):
        return [n.expr.get("rough", 0) > 0 for n in notes(sung({**feel, **more}, singer=singer))]

    assert not all(placed()) and all(placed(style={where: {"toki-1.6": rough} if where == "per_voice" else rough}))


# ---------------------------------------------------------------- the strength, over a person's level too
@pytest.mark.parametrize("name", styles.STYLES)
def test_at_no_strength_a_style_leaves_the_tone_alone_whoever_set_the_level(name):
    own = toki.Score([N("か", 60, 1), N("ら", 62, 1, dyn=-6), N("と", 64, 2, dyn=6)], 120)
    parts = [{"from": 0, "to": 17, "kind": "soft", "level": -9}, {"from": 17, "to": 34, "kind": "out"}]
    for more, s in (
        ({}, own),
        ({"notes": [{"beat": 1, "dyn": 5}]}, None),
        ({"elements": {"dynamics": 0.9}}, None),
        ({"sections": parts}, None),
        ({"sections": [{**parts[0], "dynamics": 1.0}, parts[1]]}, None),
    ):
        done = sung({"feel": f"{name}@2", "strength": 0, **more}, s)
        assert not {k for n in done.score for k in n.expr} & {*styles.TONE, "keep", "pres_hz"}, more
        assert any(n.expr.get("dyn") for n in done.score)


def test_half_the_strength_is_half_the_tone_of_a_level_of_ones_own():
    s = toki.Score([N("か", 60, 1, dyn=x) for x in (-6, -2, 1, 2, 6)], 120)
    feel = {"feel": "lead@2", "style": {"slope": {"pres": 0.3}}}
    one, half = ([n.expr.get("pres", 0.0) for n in notes(sung({**feel, "strength": x}, s))] for x in (1, 0.5))
    assert half == pytest.approx([x / 2 for x in one], abs=0.011) and max(map(abs, one)) > 0.5


# ---------------------------------------------------------------- the length a note is written with
@pytest.mark.parametrize("make", [voice_15, voice_16], ids=["toki-1.5", "toki-1.6"])
def test_a_note_is_whispered_and_held_level_by_its_written_length_whatever_the_seed(tmp_path, make):
    """す of a quarter second before か, a note of a second: a few ms of lateness decided it, from the seed."""
    v = make(tmp_path / "voice")
    s = toki.Score([N("か", 60, 0.5), N("す", 60, 0.5), N("か", 60, 1), N("ら", 60, 2), N("と", 62, 0.8)], 120)
    lengths = set()
    for name in ("lead", "rock", "close"):
        for seed in range(1, 13):
            rows = [n for n in v.plan(s, feel=f"{name}@2", seed=seed).phrases[0]._plan.notes if n.sung]
            assert rows[1].expr["voi"] == -30.0, (name, seed)
            assert rows[3].expr.get("flat") == 1.0, (name, seed)
            lengths |= {rows[1].beats > 0.5, rows[3].beats < 2}
    assert lengths == {True, False}  # sung longer and shorter than written, both


# ---------------------------------------------------------------- a phrase sung again in a style that starts late
@pytest.mark.parametrize("make", [voice_15, voice_16], ids=["toki-1.5", "toki-1.6"])
@pytest.mark.parametrize("tempo", [120, [(0, 120), (6, 90)]])
def test_a_phrase_is_sung_again_in_a_style_whose_lines_start_late(tmp_path, make, tempo):
    v = make(tmp_path / "voice")
    line = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 2)]
    s = toki.Score([*line, N.rest(4), *line, N.rest(4), *line], tempo)
    laid = {"feel": "lead@2", "style": {"time": {"late": 30}}}
    for first, second in (("plain", "close@2"), ("close@2", "lead@2"), ("close@2", "close:0.5@2"), ("lead@2", laid)):
        was, want = (v.sing(s, feel=f, seed=3) for f in (first, second))
        got = v.retake(was, phrase=1, score=s, feel=second)
        starts = [p.start for p in got.plan.phrases]
        assert starts[1] == want.plan.phrases[1].start != was.plan.phrases[1].start
        assert [starts[0], starts[2]] == [was.plan.phrases[k].start for k in (0, 2)]
        assert got.phrases[1].start == starts[1] and np.array_equal(pitches(got, 1), pitches(want, 1))
        a, b = int((starts[1] - 0.4) * SR), int((starts[2] - 0.4) * SR)
        assert np.array_equal(got.audio[:a], was.audio[:a]) and np.array_equal(got.audio[b:], was.audio[b:])
        assert got.plan.phrases[1].durations == want.plan.phrases[1].durations and np.abs(got.audio[a:b]).max() > 0.01
        back = v.retake(got, phrase=1, score=s, feel=first)  # and back again: the song it was
        assert np.allclose(back.audio, was.audio, atol=1e-5)
    other = toki.Score([*line, N.rest(3.9), *line, N.rest(4.1), *line], tempo)
    with pytest.raises(ScoreError, match="not the song's"):
        v.retake(was, phrase=1, score=other, feel="close@2")


# ---------------------------------------------------------------- the score over a file written before it
LATER = {"scoop": 0, "vib": 0.05, "rough": 0, "on": 5, "drop": 10, "cents": -9, "center": 0.1, "scoop_ms": 50}


@pytest.mark.parametrize("name", styles.STYLES)
def test_what_is_written_in_the_score_after_the_file_was_saved_wins(tmp_path, name):
    """The engine's own line of the file, untouched, is not a person's for the score's owning the key now."""
    rows = [N("か", 60, 1), N("ら", 67, 1), N("と", 60, 0.5), N("と", 72, 2), N.rest(1)] * 2
    path = sung(f"{name}@2", toki.Score(rows, 120)).save(tmp_path / "x.feel.yaml")
    for i, key in ((i, k) for i in (0, 1, 3) for k in LATER):
        s = toki.Score([*rows[:i], rows[i].replace(**{key: LATER[key]}), *rows[i + 1 :]], 120)
        got = sung(path, s)
        assert got.score[i].expr[key] == LATER[key]
        assert take(got) == take(sung(f"{name}@2", s)), (i, key)
    text = path.read_text(encoding="utf-8").replace("{beat: 0, lyric: か", "{beat: 0, lyric: か, br: 4", 1)
    path.write_text(text, encoding="utf-8")  # and a line a person did write is still theirs, over the score's
    s = toki.Score([rows[0].replace(br=1), *rows[1:]], 120)
    assert sung(path, s).score[0].expr["br"] == 4


@pytest.mark.parametrize("name", ["rock", "shout"])
@pytest.mark.parametrize("own, line", [({"fall": 0.3}, {}), ({}, {"fall": 0.3})])
def test_a_drop_beside_a_fall_of_ones_own_lists_no_length_that_was_not_sung(tmp_path, name, own, line):
    s = toki.Score([N("か", 60, 1), N("ら", 62, 1), N("と", 64, 2, **own), N.rest(2)], 120)
    done = sung({"feel": f"{name}@2", "notes": [{"beat": 2, "drop": 123, **line}]}, s)
    assert "drop_ms" not in done.score[2].expr
    assert "drop_ms" not in next(n for n in done.notes if n["beat"] == 2)
    assert take(sung(done.save(tmp_path / "x.feel.yaml"), s)) == take(done)


# ---------------------------------------------------------------- a performed score, saved
@pytest.mark.parametrize("make", [voice_15, voice_16], ids=["toki-1.5", "toki-1.6"])
@pytest.mark.parametrize("ending", [".toki.yaml", ".txt"])
@pytest.mark.parametrize("bpm, beats", [(120, 0.5), (120, 2), (100, 2 / 3), (80, 4 / 3)])
def test_a_performed_score_read_back_is_whispered_and_held_the_same(tmp_path, make, ending, bpm, beats):
    """The rules go by the length a note is written with, so a file has to say it."""
    v = make(tmp_path / "voice")
    s = toki.Score([N("か", 60, beats), N("す", 60, beats), N("か", 60, 1), N("ら", 60, 1)], bpm)

    def ruled(score, feel):
        rows = v.plan(score, feel=feel, seed=1).phrases[0]._plan.notes
        return [{k: n.expr.get(k) for k in ("voi", "br", "center", "flat")} for n in rows if n.sung]

    for name in ("lead", "close"):
        for seed in range(1, 9):
            done = v.perform(s, f"{name}@2", seed=seed).score
            done.save(tmp_path / f"x{ending}")
            read = toki.Score.load(tmp_path / f"x{ending}")
            assert ruled(read, "plain") == ruled(done, "plain"), (name, seed)
            assert read._written_starts() == pytest.approx(s._written_starts(), abs=1e-4)


def test_only_a_score_sung_in_a_style_says_how_long_its_notes_are_written(tmp_path):
    s = triplets(2)
    for ending in (".toki.yaml", ".txt"):
        for feel, says in (("lead", False), ("close@2", True)):
            path = tmp_path / f"x{ending}"
            sung(feel, s).score.save(path)
            assert ("written" in path.read_text(encoding="utf-8")) is says
    path.write_text("tempo: 120\nか C4 1 rev=2 written=long\n", encoding="utf-8")
    with pytest.raises(ScoreError, match="long"):
        toki.Score.load(path)
    path = tmp_path / "x.toki.yaml"
    path.write_text("tempo: 120\nnotes:\n  - [か, C4, 1, {rev: 2, written: -1}]\n", encoding="utf-8")
    with pytest.raises(ScoreError, match=r"notes\[0\]: written: -1"):
        toki.Score.load(path)


def test_a_note_that_ends_at_a_tempo_change_is_whispered_whatever_the_seed(tmp_path):
    """Its written length is taken where it is written, not from the tempo it is sung on into."""
    v = voice_16(tmp_path / "voice")
    rows = [N("か", 60, 1), N("か", 60, 1), N("す", 60, 0.5), N("か", 60, 1), N("ら", 60, 2)]
    for tempo in ([(0, 120), (2.5, 60)], [(0, 60), (2, 120)]):
        for seed in range(1, 13):
            plan = v.plan(toki.Score(rows, tempo), feel="lead@2", seed=seed)
            assert [n.expr.get("voi") for n in plan.phrases[0]._plan.notes if n.lyric == "す"] == [-30.0], seed


# ---------------------------------------------------------------- what a feel file says wrongly, or cannot say
@pytest.mark.parametrize(
    "line, says",
    [
        ("elements: 0.5", "elements: a mapping"),
        ("elements: [1]", "elements: a mapping"),
        ("elements: {dynamics: loud}", "elements: dynamics is a number"),
        ("elements: {dynamics: 7}", "dynamics: 0..1"),
        ("sections: 3", "sections: a list"),
        ("sections: [3]", "sections: each is"),
        ("sections: [{from: 0}]", "sections: each is"),
        ("sections: [{from: a, to: 4}]", "sections: from is a number, not 'a'"),
        ("sections: [{from: 0, to: 4, kind: zz}]", "kind is soft, mid or out"),
        ("sections: [{from: 0, to: 4, level: }]", "level is a number"),
        ("seed: null", "seed: a whole number"),
        ("strength: loud", "a strength is 0..1, not 'loud'"),
    ],
)
def test_a_wrong_engine_line_is_refused_by_name(tmp_path, line, says):
    path = tmp_path / "x.feel.yaml"
    path.write_text(f"feel: lead@2\nengine: {{feel: lead, rev: 2, seed: 1, {line}}}\n", encoding="utf-8")
    if line.startswith("seed"):
        path.write_text("feel: lead@2\nengine: {feel: lead, rev: 2, seed: null}\n", encoding="utf-8")
    with pytest.raises(ScoreError) as e:
        sung(path)
    assert "x.feel.yaml: engine: " in str(e.value) and says in str(e.value)


@pytest.mark.parametrize("pres", [1e-5, 1.23456789e-5, -2e-7, 1.23456789])
def test_a_number_however_small_is_read_back(tmp_path, pres):
    s = triplets(2)
    for feel in ({"style": {"tone": {"pres": pres}}}, {"notes": [{"beat": 0, "pres": pres}]}):
        done = sung({"feel": "rock@2", **feel}, s)
        again = sung(done.save(tmp_path / "x.feel.yaml"), s)
        assert take(again) == take(done)
        assert (again.feel.style, again.feel.notes) == (done.feel.style, done.feel.notes)


# ---------------------------------------------------------------- where a part starts
def test_a_part_starts_with_the_note_a_hundredth_of_a_beat_away_and_no_further():
    s = triplets(4)
    end = sum(n.beats for n in s)

    def parted(name, at):
        parts = [{"from": 0, "to": at, "kind": "soft", "level": -9}, {"from": at, "to": end, "kind": "out", "level": 0}]
        return sung({"feel": name, "sections": parts}, s).score[4].expr["dyn"]  # it starts on 4 2/3

    new, before = parted("rock@2", 4.6), parted("rock@2", 4.8)
    assert new - before > 4
    assert parted("rock@2", 4.67) == pytest.approx(new, abs=0.2)  # near enough
    assert parted("rock@2", 4.68) == pytest.approx(before, abs=0.2)  # not
    assert parted("rock", 4.667) == pytest.approx(parted("rock", 4.8), abs=0.2)  # revision 1: to the last digit


@pytest.mark.parametrize("set_by", ["section", "element"])
def test_at_half_the_strength_a_level_made_of_ones_own_dynamics_is_ones_own(set_by):
    """The tone follows a part's level half as far when the person made the level: here by its dynamics alone."""
    s = triplets(4)
    parts = [{"from": 0, "to": 28 / 3, "kind": "soft"}, {"from": 28 / 3, "to": 56 / 3, "kind": "out"}]
    feel = {"feel": "rock@2", "strength": 0.5, "sections": parts}
    if set_by == "section":
        parts[0]["dynamics"] = 1.0
    else:
        feel["elements"] = {"dynamics": 0.9}
    done = sung(feel, s)
    level = {**feel, "sections": [{**parts[0], "level": done.sections[0]["level"]}, parts[1]]}
    assert take(done) == take(sung(level, s))  # as if the level were written out


# ---------------------------------------------------------------- phrases sung again, once more
def test_a_phrase_sung_again_at_revision_1_keeps_the_songs_own_fades(tmp_path):
    """As it always did: only a style of revision 2 brings its own."""
    v = voice_15(tmp_path / "voice")
    s = toki.Score([N("か", 60, 1), N("ら", 67, 1), N("と", 64, 1), N("ら", 62, 2), N.rest(2)] * 3, 120)
    song = v.sing(s, feel="lead", seed=1)
    lanes = []
    whole = toki.plan.retake

    def seen(*args):
        lanes.append(args[-1])
        return whole(*args)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(toki.plan, "retake", seen)
        v.retake(song, phrase=1, score=s, feel="rock", seed=1)
        v.retake(song, phrase=1, score=s, feel="rock@2", seed=1)
    assert lanes[0] is None and lanes[1]


def test_a_phrase_sung_again_fades_and_swells_as_its_style_does(tmp_path):
    line = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 3), N.rest(4)]
    s = toki.Score(line * 3, 120)
    v = voice_16(tmp_path / "voice")
    for first, second in (("plain", "sweet@2"), ("sweet@2", "rock@2"), ("shout@2", "lead")):
        was, want = (v.sing(s, feel=f, seed=3) for f in (first, second))
        got = v.retake(was, phrase=1, score=s, feel=second)
        assert np.array_equal(got.phrases[1].wav, want.phrases[1].wav), (first, second)
        for again in (v.retake(got, phrase=1, seed=3), v.render(v.replan(got.plan))):  # from its plan: as it is
            assert np.array_equal(again.phrases[1].wav, want.phrases[1].wav)
        p = got.plan.phrases[1]  # and a cache does not take it for the phrase under the song's own curves
        assert phrase_key(v._engine, p, got.plan) != phrase_key(v._engine, replace(p, _lanes=None), got.plan)
        back = v.retake(got, phrase=1, score=s, feel=first)
        assert np.array_equal(back.phrases[1].wav, was.phrases[1].wav)
        assert np.allclose(back.audio, was.audio, atol=1e-5)


@pytest.mark.parametrize("inner", [[N.breath(0.5)], [N.rest(0.1)]])
def test_a_phrase_with_a_breath_or_a_rest_in_it_is_found_again(tmp_path, inner):
    s = toki.Score([N("か", 60, 1), *inner, N("ら", 62, 1), N("と", 64, 2), N.rest(4)] * 3, 120)
    v = voice_16(tmp_path / "voice")
    was, want = v.sing(s, feel="plain", seed=3), v.sing(s, feel="close@2", seed=3)
    got = v.retake(was, phrase=2, score=s, feel="close@2")
    assert got.plan.phrases[2].start == want.plan.phrases[2].start
    assert np.array_equal(got.phrases[2].wav, want.phrases[2].wav)


def test_phrases_close_together_are_cut_where_the_next_one_starts_now(tmp_path):
    line = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 2), N.rest(1.1)]
    s = toki.Score(line * 3, 120)
    v = voice_16(tmp_path / "voice")
    want = v.sing(s, feel="close@2", seed=3)
    got = v.sing(s, feel="plain", seed=3)
    for k in (2, 1, 0):
        got = v.retake(got, phrase=k, score=s, feel="close@2")
        after = got.plan.phrases[k + 1].start if k < 2 else None
        assert got.plan.phrases[k].next_start == after
    n = min(len(got.audio), len(want.audio))
    assert np.allclose(got.audio[:n] / got.gain, want.audio[:n] / want.gain, atol=1e-5)


@pytest.mark.parametrize("name", ["lead", "close"])
def test_a_song_whispers_what_the_voice_whispers_whatever_the_seed(tmp_path, capsys, name):
    """`toki song` applies the score rules to the performed score as a .txt has it."""
    from hinase_toki.song import _en, _run_prepare, spec

    voice_16(tmp_path / "voice")
    toki.Score([N("か", 60, 0.5), N("す", 60, 0.5), N("か", 60, 1), N("ら", 60, 1)], 120).save(tmp_path / "s.txt")
    for seed in range(1, 9):
        (tmp_path / "song.yaml").write_text(
            f"score: s.txt\ntempo: 120\nfeel: {{feel: {name}@2, seed: {seed}}}\n"
            f"voice: {{timbre: {json.dumps(str(tmp_path / 'voice'))}}}\ntidy: null\n",
            encoding="utf-8",
        )
        s = spec.load(tmp_path / "song.yaml")
        s.work.mkdir(exist_ok=True)
        score = _run_prepare.prepare_scores(s, 0.5)[1]
        assert [n.expr.get("voi") for n in _en.read_score(score) if n.lyric == "す"] == [-30.0], seed
