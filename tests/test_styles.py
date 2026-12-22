"""The styles (revision 2 of the performance): the format, what the engine writes, and what it never overrides."""

import copy
import json
import sys
import types

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _limits, _style_check, perform, styles
from hinase_toki.cli import main
from hinase_toki.errors import ScoreError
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
    assert set(styles.STYLES) <= set(perform.MANNERS)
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


@pytest.mark.parametrize("name", [*styles.STYLES, "auto", "plain"])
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
@pytest.mark.parametrize("feel", ["shout@2", "close:0.6@2", {"feel": "husky@2", "style": {"tone": {"pres": -1.0}}}])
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
        text.replace("scoop: 1.18, dyn: -0.6, scoop_ms: 90", "scoop: 0.5, dyn: -0.6, scoop_ms: 60"), encoding="utf-8"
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
        return {"notes": [], "take": take}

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
        "level_range_x": "met",
        "h1h2": "missed",
        "attack": "not measured",
        "hnr": "missed",
        "noise_hi": "not measured",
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
