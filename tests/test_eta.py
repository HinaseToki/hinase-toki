"""How long is left."""

from hinase_toki import _eta


def test_time_left_follows_the_work_done_weighted_by_its_size():
    assert _eta.left(10.0, 1, 4) == 30.0 and _eta.left(10.0, 0, 4) is None
    assert _eta.left(10.0, 1, 3, [8.0, 1.0, 1.0]) == 2.5  # the long phrase is behind us
    assert _eta.left(10.0, 2, 3, [1.0, 1.0]) == 5.0  # weights that do not fit the count: every piece alike


def test_time_left_is_said_in_round_words():
    assert _eta.words(38.0) == "about 40 s left" and _eta.words(2.0) == "about 5 s left"
    assert _eta.words(200.0) == "about 3 min left" and _eta.words(None) == ""
    clock = _eta.Clock([1.0, 3.0])
    clock.t0 -= 2.0
    assert (
        clock.line("phrase", 1, 2).startswith("phrase 1/2, about 5 s left")
        and clock.line("phrase", 2, 2) == "phrase 2/2"
    )
