"""Regressions found by the first bug hunt after the breath policy, the UST writer and the OpenUtau project."""

import yaml

from hinase_toki import Curve, Note, Score


# ---------------------------------------------------------------- the score itself
def test_a_score_with_a_tempo_map_can_be_hashed():
    a = Score([Note("ら", 60, 1)], [(0, 120), (4, 90)])
    b = Score([Note("ら", 60, 1)], [(0, 120), (4, 90)])
    assert hash(a) == hash(b) and len({a, b}) == 1
    assert hash(Score([Note("ら", 60, 1)], 120)) == hash(Score([Note("ら", 60, 1)], 120))


def test_transpose_moves_a_pitch_curve_that_replaces_the_pitch(tmp_path):
    s = Score([Note("ら", "A4", 2)], tempo=120)
    s.curves["pitch"] = Curve([(0.0, 69.0), (1.0, 69.5)], unit="midi", mode="replace")
    s.curves["dynamics"] = Curve([(0.0, -3.0)], unit="dB")
    up = s.transpose(12)
    assert up[0].midi == 81 and up.curves["pitch"].points == ((0.0, 81.0), (1.0, 81.5))
    assert up.curves["pitch"].mode == "replace" and up.curves["dynamics"] == s.curves["dynamics"]
    assert s.curves["pitch"].points == ((0.0, 69.0), (1.0, 69.5))  # the score it was made from is left alone
    up.save(tmp_path / "up.ustx")  # written as cents from the notes: none, not an octave back down
    pitd = yaml.safe_load((tmp_path / "up.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["curves"][0]
    assert pitd["abbr"] == "pitd" and [round(y) for y in pitd["ys"]][:2] == [0, 50]
    bent = Score([Note("ら", "A4", 2)], tempo=120)
    bent.curves["pitch"] = Curve([(0.0, 0.0), (1.0, 30.0)], unit="cents")
    assert bent.transpose(12).curves["pitch"] == bent.curves["pitch"]  # a bend in cents goes with the notes
