"""Faults found reading song making (2026-12-16), each held by a test."""

import numpy as np
import pytest

from hinase_toki import cli
from hinase_toki._audio import SR
from hinase_toki.song import assemble as asm
from hinase_toki.song import judge as jd
from hinase_toki.song import midi_cover as mc
from hinase_toki.song import ust_score


def _cut_note(at: float, total: float) -> np.ndarray:
    """A tone that stops dead at `at` s (a note cut instead of ended)."""
    t = np.arange(int(total * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y[int(at * SR) :] = 0
    return y


@pytest.mark.parametrize("end", [5.0, 70.0, 150.0])
def test_a_cut_note_is_eased_wherever_it_is_in_the_song(end):
    """The level's frames are 220 samples apart, not 5 ms: after 66 s the note's end was outside the window."""
    y = _cut_note(end, end + 2)
    assert asm.ease_ends(y, SR, [jd.Sung("ら", 69, end - 1.0, 1.0)]) == 1


def test_fewer_morae_than_notes_start_on_the_first_note():
    notes = [(69, 0.0, 1.0), (71, 1.0, 1.0), (72, 2.0, 1.0)]
    out, src = mc.fit_indexed(["か"], notes)
    assert [o[0] for o in out] == ["か", "あ", "あ"] and src == [0, None, None]
    out, _ = mc.fit_indexed(["か", "ぜ"], notes + [(74, 3.0, 1.0)])
    assert [o[0] for o in out] == ["か", "あ", "ぜ", "え"]


def test_more_lines_than_twelve_on_a_melody_that_never_rests():
    notes = [(60 + i % 5, i * 0.5, 0.5) for i in range(40)]  # one phrase: no rest of `gap`
    lines = [["か"], ["ぜ"]] * 7  # 14 lines
    sung, info = mc.align_free(notes, lines)
    assert info["sung_notes"] and len([s for s in sung if s[0]]) >= 14


def test_lyrics_on_an_empty_melody_say_so():
    with pytest.raises(ValueError, match="no notes"):
        mc.align_free([], [["か"]])


def test_a_ust_that_shares_no_lyric_with_the_melody_says_so():
    ust = [(0.0, "- か", 1.0, 60), (1.0, "a き", 1.0, 62)]
    notes = [[0.0, "か", 1.0, 60], [1.0, "き", 1.0, 62]]
    with pytest.raises(SystemExit, match="share no lyric"):
        ust_score.align(ust, notes)


def test_a_song_tool_that_stops_says_why(tmp_path, capsys):
    spec = tmp_path / "song.yaml"
    spec.write_text("tempo: 120\n", encoding="utf-8")  # no score
    assert cli.main(["song", str(spec)]) != 0
    assert "toki:" in capsys.readouterr().err
