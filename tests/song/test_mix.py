"""Accompaniment and mix: the MIDI as written (instruments, pedal, volume, bends), loudness, harmonies."""

import mido
import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song._midi import MidiFile
from hinase_toki.song import backing_mix as bm
from hinase_toki.song import harmony as hm
from hinase_toki.song import master as ms
from hinase_toki.song import mix as mx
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


def _chords(*chords, seconds=2.0):
    """A backing that holds each chord (MIDI notes) for `seconds`."""
    t = np.arange(int(seconds * SR)) / SR
    return np.concatenate(
        [sum(0.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in ch) for ch in chords]
    ).astype(np.float32)


def test_the_fitted_harmony_takes_the_interval_the_band_plays_under_each_note():
    from hinase_toki.song import band as bd

    beat, C = 0.5, (0, "major")
    lead = [en.Note("ら", m, 2.0) for m in (76, 72, 79, 72)]  # E C G over C major, then C over F major (1 s each)
    back = _chords((60, 64, 67), seconds=3.0)
    back = np.concatenate([back, _chords((65, 69, 72), seconds=1.0)])
    chroma = bd.chroma(back.astype(float))
    steps = hm.choose(lead, beat, chroma, in_key=C)
    assert steps == [-2, -3, -2, -2]  # C under E; G (a fourth) under C, where a third would be A; E under G; A under C
    line = hm.fitted(lead, beat, chroma, in_key=C)
    assert [n.midi for n in line] == [72, 67, 76, 69] and line[0].expr["dyn"] == -2
    assert hm.choose(lead, beat, None, in_key=C) == [-2] * 4  # no band: the third
    assert hm.choose(lead, beat, bd.chroma(np.zeros(4 * SR)), in_key=C) == [-2] * 4  # a silent one: the same
    late = hm.choose(lead, beat, bd.chroma(np.concatenate([np.zeros(SR), back]).astype(float)), 1.0, in_key=C)
    assert late == steps  # the backing's time of the score's start
    rest = [en.Note("ら", 76, 2.0), en.Note("", None, 1.0), en.Note("AP", None, 1.0), en.Note("ら", 72, 2.0)]
    assert hm.choose(rest, beat, None, in_key=C) == [-2, None, None, -2]


def test_a_line_stays_on_its_interval_where_the_band_does_not_say_otherwise():
    from hinase_toki.song import band as bd

    lead = [en.Note("ら", m, 2.0) for m in (72, 74, 72)]  # C D C over C major: G under C, then A or G under D
    chroma = bd.chroma(_chords((60, 64, 67), seconds=3.0).astype(float))
    assert hm.choose(lead, 0.5, chroma, in_key=(0, "major")) == [-3, -3, -3]  # D keeps the fourth (A is not played)


def test_under_gives_a_score_its_second_voice_in_the_sung_out_sections():
    import hinase_toki as toki

    N = toki.Note

    def line(midi, per_beat):
        return [N("ら", midi + (i % 3), 1 / per_beat) for i in range(6 * per_beat)] + [N.rest(2)]

    song = toki.Score(line(60, 1) * 3 + line(69, 2) * 3, 120)  # a verse, then a chorus from beat 24
    second = hm.under(song)
    assert len(second) == len(song) and second.seconds == song.seconds
    assert all(n.is_rest for n in second[:21]) and all(
        n.midi < m.midi for n, m in zip(second[21:], song[21:]) if n.midi
    )
    assert second[21].expr["dyn"] == -2 and second[21].lyric == "ら"
    everywhere = hm.under(toki.Score([N("ら", 64, 1), N.breath(1), N("ら", 67, 1)], 120), in_key=(0, "major"))
    assert [n.midi for n in everywhere] == [60, None, 64] and everywhere[1].is_rest  # no sections: all through
    only = hm.under(song, spans=[(0, 8)])
    assert [n.is_rest for n in only[:8]] == [False] * 6 + [True] * 2 and all(n.is_rest for n in only[8:])
    back = np.concatenate([np.zeros(SR, np.float32), _chords((60, 64, 67), seconds=30.0)])
    fitted = hm.under(toki.Score([N("ら", 72, 2), N("ら", 76, 2)], 120), band=back, offset=1.0, in_key=(0, "major"))
    assert [n.midi for n in fitted] == [67, 72]  # the fourth under C, the third under E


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


def _voice_and_band(seconds=4.0):
    t = np.arange(int(seconds * SR)) / SR
    env = (np.sin(2 * np.pi * 1.0 * t) > -0.5).astype(float)  # sung phrases with gaps
    lead = (0.3 * np.sin(2 * np.pi * 220 * t) * env).astype(np.float32)
    harm = (0.3 * np.sin(2 * np.pi * 277 * t) * env).astype(np.float32)
    rng = np.random.default_rng(0)
    band = (0.05 * rng.standard_normal(len(t))).astype(np.float32)
    return lead, harm, band


def test_a_voice_beside_the_lead_is_louder_on_its_side_and_under_the_lead():
    from hinase_toki.song import spec as sp

    lead, harm, band = _voice_and_band()
    left, right = mx.pan(harm, 0.25)
    ratio = 20 * np.log10(np.sqrt(np.mean(right**2)) / np.sqrt(np.mean(left**2)))
    assert ratio == pytest.approx(3.5, abs=0.1)  # a quarter to the right
    centre = mx.pan(harm, 0.0)
    assert np.allclose(centre[0], harm) and np.allclose(centre[1], harm)
    front = mx.voice_chain(lead)
    part = mx.beside(front, harm, db=-8.0, delay=0.0)
    both = (np.abs(part) > 1e-3) & (np.abs(front) > 1e-3)
    under = 20 * np.log10(np.sqrt(np.mean(part[both] ** 2)) / np.sqrt(np.mean(front[both] ** 2)))
    assert under == pytest.approx(-8.0, abs=0.3)
    s = dict(sp.MIX)
    plain = mx.mix(lead, band, band.copy(), s)
    assert np.array_equal(plain, mx.mix(lead, band, band.copy(), s, sides=[]))  # no sides: the mix as ever
    wide = mx.mix(lead, band, band.copy(), s, sides=[mx.Side(harm, 1.0, -8.0)])  # hard right
    tone = lambda x, hz: abs(np.fft.rfft(x)[int(round(hz * len(x) / SR))])  # noqa: E731
    assert tone(wide[:, 1], 277) > 4 * tone(wide[:, 0], 277)  # the harmony is on the right
    # the lead stays where it was (the hall alone makes its two sides differ, with or without a side voice)
    assert tone(wide[:, 0], 220) / tone(wide[:, 1], 220) == pytest.approx(
        tone(plain[:, 0], 220) / tone(plain[:, 1], 220), rel=0.1
    )
    st, _, _ = mx.mix_clear(lead, band, band.copy(), s, sides=[mx.Side(harm, -1.0)])
    assert tone(st[:, 0], 277) > 4 * tone(st[:, 1], 277)


def test_the_harmony_s_place_is_a_setting_of_the_song(tmp_path):
    import yaml

    from hinase_toki.song import spec as sp

    (tmp_path / "s.txt").write_text("ら C4 1\n", encoding="utf-8")
    f = tmp_path / "song.yaml"
    f.write_text(yaml.safe_dump({"score": "s.txt", "tempo": 120, "harmony": {"pan": 0.25}}), encoding="utf-8")
    assert sp.load(f).harmony["pan"] == 0.25 and sp.HARMONY["pan"] == 0.0
    assert sp.load(f).harmony["fit"] is True
    f.write_text(yaml.safe_dump({"score": "s.txt", "tempo": 120, "harmony": {"steps": 2}}), encoding="utf-8")
    assert sp.load(f).harmony["fit"] is False  # a song that names its interval keeps it
    f.write_text(yaml.safe_dump({"score": "s.txt", "tempo": 120, "harmony": {"pan": 25}}), encoding="utf-8")
    with pytest.raises(ValueError, match="harmony.pan"):
        sp.load(f)


def test_a_part_on_the_stage_has_a_direction_and_a_distance():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.1, 22050)
    level = lambda y: 10 * np.log10((y**2).mean(0))  # noqa: E731
    mid, left, back = mx.stage(x, 0.0), mx.stage(x, -1.0), mx.stage(x, -1.0, far=1.0)
    assert abs(level(mid)[0] - level(mid)[1]) < 0.2  # the centre is the same in both ears
    assert level(left)[0] - level(left)[1] > 6  # the ear turned away hears it softer (and duller)
    lag = int(np.argmax(np.correlate(left[:4000, 1], left[:4000, 0], "full"))) - 3999
    assert 20 <= lag <= 35  # and later: about 0.66 ms
    assert level(back)[0] < level(left)[0]  # further away: less of it direct
    right = mx.stage(x, 1.0)
    assert np.allclose(level(right)[::-1], level(left), atol=0.1)
