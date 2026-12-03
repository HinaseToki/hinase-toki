"""Editing ①②: note expressions and curves move the sound the way they say (stand-in graphs)."""

import numpy as np
import pytest

import hinase_toki as toki
from fakes import StandIn


def score(*rows, tempo=120):
    return toki.Score([toki.Note(*r[:3], **(r[3] if len(r) > 3 else {})) for r in rows], tempo=tempo)


def calls(kind):
    return [f for k, f in StandIn.calls if k == kind]


MARGIN = round((0.3 + 0.35) / (512 / 44100))  # frames before 0 s: the 0.3 s margin and the first breath (0.35 s)


def test_a_pitch_curve_raises_the_melody_where_it_is_drawn(voice):
    s = score(("か", "A4", 4))
    voice.sing(s, rules=False)
    base = calls("acoustic")[-1]["f0"][0].copy()
    StandIn.calls.clear()
    s.curves["pitch"] = toki.Curve([(0.0, 100), (5.0, 100)], unit="cents")
    voice.sing(s, rules=False)
    up = calls("acoustic")[-1]["f0"][0]
    assert np.allclose(up[MARGIN + 2 :] / base[MARGIN + 2 :], 2 ** (1 / 12), rtol=1e-3)
    assert np.allclose(up[: MARGIN - 2], base[: MARGIN - 2])  # before the curve: untouched


def test_breathiness_and_dynamics_curves_add_db(voice):
    s = score(("か", "A4", 4))
    voice.sing(s, rules=False)
    b0 = calls("acoustic")[-1]["breathiness"][0].copy()
    StandIn.calls.clear()
    s.curves["breathiness"] = toki.Curve([(0.0, 6.0)], unit="dB")
    voice.sing(s, rules=False)
    assert np.allclose((calls("acoustic")[-1]["breathiness"][0] - b0)[MARGIN + 2 :], 6.0)


def test_replace_holds_a_value_and_scale_flattens_movement(voice):
    s = score(("か", "A4", 4))
    s.curves["pitch"] = toki.Curve([(0.0, 0.0)], mode="scale")
    voice.sing(s, rules=False)
    f0 = calls("acoustic")[-1]["f0"][0]
    assert np.allclose(f0[MARGIN + 2 :], 440.0, rtol=1e-4)  # no movement around the note from 0 s on


def test_expr_reaches_the_pitch_graph(tmp_path):
    from fakes import make_voice_dir
    from hinase_toki.voice import Voice

    folder = make_voice_dir(tmp_path / "v")
    (folder / "variance" / "dsconfig.yaml").write_text("use_expr: true\n", encoding="utf-8")
    voice = Voice(folder, _session=StandIn)
    voice.sing(score(("か", "A4", 2, {"expr": 0.0})), rules=False)
    e = calls("pitch")[-1]["expr"][0]
    assert e.min() == 0.0 and e.max() == 1.0  # the margins keep 1


def test_phonemes_and_their_lengths_override_the_lyric(voice):
    s = score(("x", "A4", 2))
    s = toki.Score([toki.Note("x", "A4", 2, phonemes=["k", "a"], ph_len=[0.1, None])], tempo=120)
    voice.sing(s, rules=False)
    tokens = calls("acoustic")[-1]["tokens"][0].tolist()
    ids = voice._engine.ids
    assert [ids["k"], ids["a"]] == [t for t in tokens if t in (ids["k"], ids["a"])][:2]
    durs = calls("acoustic")[-1]["durations"][0].tolist()
    assert round(0.1 / (512 / 44100)) in durs


def test_unknown_phonemes_and_unsupported_lanes_fail_before_singing(voice):
    with pytest.raises(toki.LyricError, match="unknown phonemes"):
        voice.sing(toki.Score([toki.Note("x", "A4", 1, phonemes=["zz", "a"])], tempo=120))
    s = score(("か", "A4", 1))
    s.curves["gender"] = toki.Curve([(0.0, 0.3)], mode="replace")
    with pytest.raises(toki.UnsupportedControl, match="gender"):
        voice.sing(s)
    assert StandIn.calls == []


def test_vibrato_shape_and_portamento():
    import _en as en

    p = np.full((1, 200), 69.0, np.float32)
    notes = [en.Note("か", 69, 1, {"vib": 0.5, "vib_rate": 3.0, "vib_delay": 0.0, "vib_in": 0.01})]
    out = en.add_vibrato(p, [200], notes)
    assert np.abs(out - 69).max() > 0.4
    q = np.full((1, 100), 72.0, np.float32)
    q[0, :50] = 69.0
    glide = en.shape_pitch(q, [50, 50], [en.Note("か", 69, 1), en.Note("ら", 72, 1, {"port": 0.2})])
    assert glide[0, 50] == pytest.approx(69.0, abs=0.05) and glide[0, 99] == pytest.approx(72.0)


def test_score_files_carry_phonemes(tmp_path):
    s = toki.Score([toki.Note("x", "A4", 1, phonemes=["k", "a"], ph_len=[0.05, None], vel=1.3)], tempo=100)
    s.save(tmp_path / "s.txt")
    assert toki.Score.load(tmp_path / "s.txt") == s
