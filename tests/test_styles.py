"""The styles (revision 2 of the performance): the format, what the engine writes, and what it never overrides."""

import copy
import json
import sys
import types

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _limits, _style_check, _voice, perform, styles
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
        text.replace("scoop: 1.18, vib: 0, dyn: -0.6, scoop_ms: 90", "scoop: 0.5, vib: 0, dyn: -0.6, scoop_ms: 60"),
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
        "shout": ["presence", "level_range_x"],
        "close": ["presence", "h1h2"],
        "clear": ["vib_share"],  # and the words, which are a guard (cer)
        "husky": ["hnr"],
    }
    assert styles.STYLES["clear"]["guards"]["cer"] == 0.0


def test_the_swing_of_the_rough_notes_is_read_as_a_ratio():
    one = {"notes": [{"index": 0, "am": 0.3, "placed": ["rough"]}, {"index": 1, "am": 0.05, "placed": []}]}
    two = {"notes": [{"index": 0, "am": 0.06}, {"index": 1, "am": 0.05}]}
    assert _style_check.swing(one, two) == pytest.approx(5.0)
    two["notes"][0]["am"] = 0.0  # a still note: no ratio to nothing
    assert _style_check.swing(one, two) == pytest.approx(0.3 / _style_check.STILL)
    assert np.isnan(_style_check.swing({"notes": one["notes"][1:]}, two))


def test_who_wrote_a_value_is_in_the_phrases_name(tmp_path):
    """What a style wrote is held to the trained range and what a person wrote is not: two takes."""
    from hinase_toki.plan import phrase_key

    v = voice_16(tmp_path / "voice")
    s = v.perform(toki.Score([N("か", 60, 1), N("ら", 62, 1), N("あ", 65, 2)], 120), "bright@2", seed=1).score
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
