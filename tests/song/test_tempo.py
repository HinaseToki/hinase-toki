"""Tempo changes: every note at its real time, as beats of the first tempo; one-track files split by channel."""

import mido
import pytest

from hinase_toki.song import backing_mix as bm
from hinase_toki.song import midi_cover as mc


def _mid(tmp_path, tracks, type_=1):
    m = mido.MidiFile(type=type_, ticks_per_beat=480)
    for t in tracks:
        tr = mido.MidiTrack()
        tr.extend(t)
        m.tracks.append(tr)
    f = tmp_path / "x.mid"
    m.save(f)
    return f


def test_notes_after_a_tempo_change_keep_their_time(tmp_path):
    M, MM = mido.Message, mido.MetaMessage
    f = _mid(
        tmp_path,
        [
            [MM("set_tempo", tempo=500000), MM("set_tempo", tempo=1000000, time=960)],
            [
                M("note_on", note=60, velocity=90),
                M("note_off", note=60, time=960),
                M("note_on", note=62, velocity=90),
                M("note_off", note=62, time=480),
            ],
        ],
    )
    bpm, notes = mc.melody(f, 1)
    assert bpm == 120 and [tuple(round(x, 3) for x in n) for n in notes] == [(60, 0, 2), (62, 2, 2)]


def test_one_track_file_is_listed_and_read_by_channel(tmp_path):
    M = mido.Message
    f = _mid(
        tmp_path,
        [
            [
                M("note_on", channel=0, note=60, velocity=90),
                M("note_on", channel=1, note=40, velocity=90),
                M("note_off", channel=0, note=60, time=480),
                M("note_off", channel=1, note=40),
            ]
        ],
        0,
    )
    assert [(t["track"], t["channel"], t["notes"]) for t in mc.tracks(f)] == [(0, 0, 1), (1, 1, 1)]
    assert [n[0] for n in mc.melody(f, 1)[1]] == [40]
    L, _ = bm.backing(str(f), 0)
    assert abs(L).max() > 0.001  # the other channel still plays


def test_a_line_pinned_to_a_beat_starts_there():
    # two phrases of four notes; without the pin the second line would be drawn into the first phrase
    notes = [(60, float(b), 0.5) for b in (0, 0.5, 1, 1.5)] + [(62, 8.0 + b, 0.5) for b in (0, 0.5, 1, 1.5)]
    lines = [["あ", "い"], ["@8", "か", "き", "く", "け"]]
    sung, info = mc.align_lines(notes, lines)
    at = {ly: s for ly, _, s, _ in sung if ly in "あいかきくけ"}
    assert at["か"] == 8.0 and at["け"] == 9.5 and at["い"] < 2
    assert info["line_spans"][1][0] == 8.0 and len(info["units"]) == 2


def test_pins_must_go_forward():
    notes = [(60, float(b), 0.5) for b in range(8)]
    with pytest.raises(ValueError, match="@2"):
        mc.align_lines(notes, [["@4", "あ"], ["@2", "い"]])


def test_equal_notes_stay_exactly_equal(tmp_path):
    # ties between equal lengths decide how syllables are laid out: no rounding dust may split them
    M, MM = mido.Message, mido.MetaMessage
    ev = [MM("set_tempo", tempo=600000)]
    for k in range(400):
        ev += [M("note_on", note=60, velocity=90), M("note_off", note=60, time=160)]
    _, notes = mc.melody(_mid(tmp_path, [ev]), 0)
    assert len({d for _, _, d in notes}) == 1
