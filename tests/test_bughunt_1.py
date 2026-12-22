"""Regressions found by the first bug hunt after the breath policy, the UST writer and the OpenUtau project."""

from hinase_toki import Note, Score


# ---------------------------------------------------------------- the score itself
def test_a_score_with_a_tempo_map_can_be_hashed():
    a = Score([Note("ら", 60, 1)], [(0, 120), (4, 90)])
    b = Score([Note("ら", 60, 1)], [(0, 120), (4, 90)])
    assert hash(a) == hash(b) and len({a, b}) == 1
    assert hash(Score([Note("ら", 60, 1)], 120)) == hash(Score([Note("ら", 60, 1)], 120))
