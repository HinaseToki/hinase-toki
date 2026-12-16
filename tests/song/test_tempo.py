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


def _two_tempos(path, change_at=8, later=60):
    """A band note and a melody note every beat for 16 beats; from beat `change_at` the tempo is `later` (was 120)."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    meta = mido.MidiTrack(
        [
            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0),
            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(later), time=change_at * 480),
        ]
    )
    band = mido.MidiTrack([mido.MetaMessage("track_name", name="piano")])
    for _ in range(16):
        band += [mido.Message("note_on", note=60, velocity=90, time=0), mido.Message("note_off", note=60, time=480)]
    mid.tracks += [meta, band]
    mid.save(str(path))
    return path


def test_band_notes_after_a_tempo_change_stay_at_their_real_time(tmp_path):
    """Ticks alone put the 12th note at beat 11; at half the tempo from beat 8 it sounds at beat 14 of the first."""
    from hinase_toki.song import _band_reading as br
    from hinase_toki.song import piano_band as pb
    from hinase_toki.song import ust_score as us
    from hinase_toki.song._midi import MidiFile

    f = _two_tempos(tmp_path / "t.mid")
    notes, tempo = br.midi_notes(f, set())
    starts = sorted(n[0] for n in notes)
    assert tempo == pytest.approx(120) and starts[:9] == [float(i) for i in range(9)]
    assert starts[11] == pytest.approx(14.0) and notes[11][1] == pytest.approx(
        2.0
    )  # twice as long, in first-tempo beats
    whole = MidiFile(f)
    assert starts[11] == pytest.approx(whole.beats(11 * 480))  # the same clock the melody is read with
    assert [s for s, _, _ in us.midi_melody(f, 1)][11] == pytest.approx(14.0)
    assert pb.midi_tracks(f)[0][1][1][11][0] == pytest.approx(14.0)


def test_a_file_at_one_tempo_is_read_in_its_own_beats(tmp_path):
    from hinase_toki.song import _band_reading as br

    f = _two_tempos(tmp_path / "one.mid", later=120)  # the "change" changes nothing
    notes, _ = br.midi_notes(f, set())
    assert sorted(n[0] for n in notes) == [float(i) for i in range(16)] and {n[1] for n in notes} == {1.0}
