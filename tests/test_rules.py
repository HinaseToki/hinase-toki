"""Score rules: っ put back, devoiced morae whispered, long notes on pitch and level; nothing moved."""

from hypothesis import given
from hypothesis import strategies as st

import _en as en
from hinase_toki import rules as sr

READ = {
    "く": ["k", "u"],
    "わ": ["w", "a"],
    "て": ["t", "e"],
    "な": ["n", "a"],
    "す": ["s", "u"],
    "あ": ["a"],
    "か": ["k", "a"],
    "ら": ["r", "a"],
    "ぼ": ["b", "o"],
}


def read(text):
    return READ[text.rstrip("っ")]


def test_sokuon_comes_back_from_the_lyrics_on_the_note_before_the_geminate():
    notes = [en.Note(c, 69, 1) for c in "なてさけぶ"] + [en.Note("", None, 1)] + [en.Note(c, 69, 1) for c in "まてた"]
    changed = sr.restore_sokuon(notes, "なってさけぶ\nまってた")
    assert [n.lyric for n in notes if n.midi] == ["なっ", "て", "さ", "け", "ぶ", "まっ", "て", "た"]
    assert changed == ["なっ", "まっ"]
    assert sr.restore_sokuon(notes, "なってさけぶ\nまってた") == []  # already there: nothing twice


def test_a_short_devoiced_mora_is_whispered_and_a_long_or_voiced_one_is_not():
    notes = [
        en.Note("ぼ", 69, 0.5),
        en.Note("く", 69, 0.5),
        en.Note("わ", 69, 0.5),
        en.Note("な", 69, 0.5),
        en.Note("く", 69, 0.5),
        en.Note("て", 69, 0.5),
        en.Note("く", 69, 2),
        en.Note("て", 69, 0.5),
        en.Note("す", 69, 0.5),
        en.Note("な", 69, 0.5),
    ]
    marked = sr.devoice(notes, 0.5, read)
    assert marked == ["くわ", "くて"]
    assert notes[1].expr["voi"] == -30.0 and notes[4].expr["br"] == 6.0
    assert "voi" not in notes[6].expr and "voi" not in notes[8].expr


def test_a_high_note_is_never_whispered_and_the_top_can_be_moved_or_taken_away():
    def line(midi):
        return [en.Note("な", midi, 0.5), en.Note("く", midi, 0.5), en.Note("て", midi, 0.5)]

    assert sr.devoice(line(71), 0.5, read) == ["くて"]  # B4: under the top
    high = line(72)  # C5 and above stay voiced
    assert sr.devoice(high, 0.5, read) == [] and high[1].expr == {}
    assert sr.devoice(line(76), 0.5, read, top=77) == ["くて"]
    assert sr.devoice(line(84), 0.5, read, top=None) == ["くて"]  # as before 16.0: at any pitch
    notes = line(74)
    assert sr.apply(notes, 0.5, read, {"devoice": -30.0}) == {"devoiced": 0}
    assert sr.apply(notes, 0.5, read, {"devoice": -30.0, "devoice_top": None}) == {"devoiced": 1}
    assert sr.apply(line(74), 0.5, read, {"devoice": -30.0, "devoice_top": 80}) == {"devoiced": 1}


def test_long_notes_get_center_and_flat_and_keep_their_own_marks():
    notes = [en.Note("あ", 69, 0.5), en.Note("あ", 69, 1), en.Note("あ", 69, 4, {"center": 0.0}), en.Note("", None, 4)]
    assert sr.long_notes(notes, 0.5) == (1, 1)
    assert "center" not in notes[0].expr and notes[1].expr == {"center": 0.35}
    assert notes[2].expr == {"center": 0.0, "flat": 1.0}


def test_a_note_of_a_style_is_measured_as_it_is_written_and_another_as_it_is_sung():
    def line(rev):
        rows = [
            en.Note("く", 69, 0.53, dict(rev)),
            en.Note("て", 69, 0.77, dict(rev)),
            en.Note("あ", 69, 1.98, dict(rev)),
        ]
        for n, beats in zip(rows, (0.5, 0.8, 2.0)):
            n.written = beats
        return rows

    styled, plain = line({"rev": 2.0}), line({})
    assert sr.devoice(styled, 0.5, read) == ["くて"] and sr.devoice(plain, 0.5, read) == []
    assert sr.long_notes(styled, 0.5) == (2, 1) and sr.long_notes(plain, 0.5) == (1, 0)
    third = [en.Note("く", 69, 1 / 3, {"rev": 2.0}), en.Note("て", 69, 1)]  # 0.25 s, a hair over in floats
    assert sr.devoice(third, 0.75000001, read) == ["くて"]


def test_apply_runs_only_the_rules_turned_on():
    notes = [en.Note("な", 69, 0.5), en.Note("く", 69, 0.5), en.Note("て", 69, 4)]
    info = sr.apply(notes, 0.5, read, {"devoice": None, "center_long": 0.4, "flat_long": None})
    assert info == {"centred": 1, "held_level": 0} and "voi" not in notes[1].expr


@given(
    st.lists(
        st.tuples(
            st.sampled_from(list("なくてすあかぼわ") + [""]), st.integers(40, 90), st.floats(0.05, 4, allow_nan=False)
        ),
        min_size=1,
        max_size=30,
    )
)
def test_rules_never_move_or_retime_a_note(rows):
    notes = [en.Note(l, None if not l else m, b) for l, m, b in rows]
    before = [(n.midi, n.beats) for n in notes]
    sr.apply(notes, 0.5, read, {"sokuon": True, "devoice": -30.0, "center_long": 0.4, "flat_long": 1.0}, "なってかって")
    assert [(n.midi, n.beats) for n in notes] == before


def test_the_golden_scores_keep_the_devoicing_they_were_sung_with():
    """tests/golden/*.sha256 are takes of the workshop's engine, which whispered at any pitch: the golden voice
    says so (devoice_top: null), and score b has such a note at C5 (く before へ)."""
    import json
    from pathlib import Path

    golden = Path(__file__).parent / "golden"
    settings = json.loads((golden / "toki.json").read_text(encoding="utf-8"))["rules"]
    assert "devoice_top" in settings and settings["devoice_top"] is None
    notes = [en.Note("く", 72, 0.5), en.Note("へ", 74, 2)]
    assert sr.apply(notes, 60 / 160, lambda t: {"く": ["k", "u"], "へ": ["h", "e"]}[t], settings)["devoiced"] == 1
