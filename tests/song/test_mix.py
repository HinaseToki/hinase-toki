"""Accompaniment and mix: the MIDI as written (instruments, pedal, volume, bends), loudness, harmonies."""

import mido
import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song._midi import MidiFile
from hinase_toki.song import backing_mix as bm
from hinase_toki.song import harmony as hm
from hinase_toki.song import master as ms
from hinase_toki.song import _en as en

M, MM = mido.Message, mido.MetaMessage


def _mid(tmp_path, *tracks, type_=1):
    m = mido.MidiFile(type=type_, ticks_per_beat=480)
    for t in tracks:
        m.tracks.append(mido.MidiTrack(t))
    f = tmp_path / "x.mid"
    m.save(f)
    return f


# ---------------------------------------------------------------- what the MIDI says
def test_volume_expression_and_pan(tmp_path):
    f = _mid(
        tmp_path,
        [
            M("control_change", control=7, value=50),
            M("control_change", control=10, value=0),
            M("note_on", note=60, velocity=100),
            M("note_off", note=60, time=480),
            M("control_change", control=11, value=0),
            M("note_on", note=62, velocity=100),
            M("note_off", note=62, time=480),
        ],
    )
    a, b = MidiFile(f).played(0)
    assert a.gain == pytest.approx(0.5) and a.pan == -1 and b.gain == 0


def test_sustain_pedal_holds_notes_until_it_is_lifted(tmp_path):
    f = _mid(
        tmp_path,
        [
            M("control_change", control=64, value=127),
            M("note_on", note=60, velocity=90),
            M("note_off", note=60, time=240),
            M("control_change", control=64, value=0, time=720),
            M("note_on", note=64, velocity=90),
            M("note_off", note=64, time=240),
        ],
    )
    a, b = MidiFile(f).played(0)
    assert a.dur == pytest.approx(1.0) and b.dur == pytest.approx(0.25)


def test_program_change_in_the_middle_and_pitch_bend(tmp_path):
    f = _mid(
        tmp_path,
        [
            M("program_change", program=0),
            M("note_on", note=60, velocity=90),
            M("note_off", note=60, time=480),
            M("program_change", program=81),
            M("note_on", note=60, velocity=90),
            M("pitchwheel", pitch=4096, time=240),
            M("note_off", note=60, time=240),
        ],
    )
    a, b = MidiFile(f).played(0)
    assert (a.program, b.program) == (0, 81) and b.bend == [(pytest.approx(0.25), pytest.approx(1.0))]


def test_bend_changes_the_sounding_pitch():
    y = bm.bend(np.sin(2 * np.pi * 440 * np.arange(SR) / SR).astype("float32"), [(0.0, 12.0)])
    spec = np.abs(np.fft.rfft(y[: SR // 2] * np.hanning(SR // 2)))
    assert np.fft.rfftfreq(SR // 2, 1 / SR)[spec.argmax()] == pytest.approx(880, abs=4)


@pytest.mark.parametrize(
    "program,fam",
    [
        (0, "piano"),
        (4, "epiano"),
        (10, "bell"),
        (11, "bell"),
        (19, "organ"),
        (25, "pluck"),
        (30, "guitar"),
        (33, "bass"),
        (45, "pluck"),
        (48, "strings"),
        (52, "choir"),
        (61, "brass"),
        (66, "reed"),
        (73, "flute"),
        (81, "lead"),
        (89, "pad"),
        (118, "perc"),
    ],
)
def test_every_kind_of_instrument_has_its_own_sound(program, fam):
    assert bm.family(program) == fam
    y = bm.tone(60, 0.4, 100, fam)
    assert np.isfinite(y).all() and 0.005 < np.abs(y).max() < 1.5
    assert abs(y[-1]) < 1e-2  # no click at the end


def test_backing_of_a_one_track_file_is_not_lost(tmp_path):
    f = _mid(
        tmp_path,
        [
            M("note_on", channel=0, note=60, velocity=90),
            M("note_on", channel=1, note=40, velocity=90),
            M("note_off", channel=0, note=60, time=480),
            M("note_off", channel=1, note=40),
        ],
        type_=0,
    )
    L, _ = bm.backing(str(f), 0)
    assert np.abs(L).max() > 0.001


# ---------------------------------------------------------------- loudness
def test_loudness_meter_reads_a_reference_tone():
    t = np.arange(5 * SR) / SR
    one = np.stack([np.sin(2 * np.pi * 997 * t), np.zeros_like(t)], 1)
    assert ms.lufs(one) == pytest.approx(-3.01, abs=0.15)
    assert ms.lufs(one * 0.1) == pytest.approx(-23.01, abs=0.15)
    assert ms.lufs(np.zeros((SR, 2))) == float("-inf")


def test_master_reaches_the_target_without_passing_the_ceiling():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.02, (6 * SR, 2))
    x[SR : SR + 40] += 0.9  # a sharp peak
    y = ms.master(x, target=-14.0, ceiling=-1.0)
    assert ms.lufs(y) == pytest.approx(-14, abs=0.7) and ms.true_peak(y) <= 10 ** (-1 / 20) + 0.012


def test_quiet_song_is_not_crushed():
    x = np.zeros((3 * SR, 2))
    assert np.array_equal(ms.master(x), x)


def test_doubler_is_wide_and_leaves_the_middle():
    v = (0.3 * np.sin(2 * np.pi * 330 * np.arange(SR) / SR)).astype("float32")
    L, R = bm.double(v)
    assert len(L) == len(v) and np.corrcoef(L[SR // 4 :], R[SR // 4 :])[0, 1] < 0.98 and np.abs(L).max() < 0.3


def test_delay_repeats_on_the_beat():
    v = np.zeros(2 * SR, "float32")
    v[:100] = 1
    d = bm.delay(v, 0.5, feedback=0.4)
    assert (
        np.abs(d[: SR // 4]).max() == 0
        and np.abs(d[SR // 2 : SR // 2 + 400]).max() > 2 * np.abs(d[SR : SR + 400]).max() > 0
    )


# ---------------------------------------------------------------- harmonies
def _scale(lyr="ドレミファ"):
    return [en.Note("ら", m, 1.0) for m in (60, 62, 64, 65, 67, 69, 71, 72)]


def test_key_is_found_and_the_third_stays_in_it():
    assert hm.key(_scale()) == (0, "major")
    up = hm.harmony(_scale(), 2)
    assert [n.midi for n in up] == [64, 65, 67, 69, 71, 72, 74, 76]
    down = hm.harmony(_scale(), -2)
    assert [n.midi for n in down] == [57, 59, 60, 62, 64, 65, 67, 69]


def test_harmony_keeps_rests_lyrics_and_softens():
    ns = [en.Note("あ", 64, 1), en.Note("", None, 2), en.Note("い", 67, 1, {"vib": 0.3})]
    out = hm.harmony(ns, 2)
    assert (
        [n.lyric for n in out] == ["あ", "", "い"]
        and out[1].beats == 2
        and out[2].expr["vib"] == 0.3
        and out[0].expr["br"] > 0
    )


def test_score_is_written_back(tmp_path):
    f = tmp_path / "s.txt"
    en.write_score(f, [en.Note("あ", 64, 1 / 3, {"dyn": -2}), en.Note("", None, 0.5)])
    back = en.read_score(f)
    assert (
        (back[0].lyric, back[0].midi, back[0].expr) == ("あ", 64, {"dyn": -2})
        and back[0].beats == pytest.approx(1 / 3, abs=1e-4)
        and back[1].midi is None
    )


# ---------------------------------------------------------------- lyric video
