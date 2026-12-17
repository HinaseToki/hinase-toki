"""The MIDI band by instrument: tracks sorted into stems, two guitar players, a drummer who is not a grid."""

import mido
import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song import spec as sp
from hinase_toki.song import stems as stm
from hinase_toki.song._midi import MidiFile

M, MM = mido.Message, mido.MetaMessage


def _track(name, channel, program, notes=((60, 0), (62, 480), (64, 960), (65, 1440)), velocity=90):
    tr = mido.MidiTrack([MM("track_name", name=name, time=0)])
    if program is not None:
        tr.append(M("program_change", channel=channel, program=program, time=0))
    last = 0
    for note, tick in notes:
        tr += [
            M("note_on", channel=channel, note=note, velocity=velocity, time=tick - last),
            M("note_off", channel=channel, note=note, velocity=0, time=240),
        ]
        last = tick + 240
    return tr


def _midi(tmp_path, *tracks):
    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    mf.tracks.append(mido.MidiTrack([MM("set_tempo", tempo=500000, time=0)]))
    mf.tracks += tracks
    f = tmp_path / "song.mid"
    mf.save(str(f))
    return f


BAND = (
    _track("melody", 0, 73),
    _track("kit", 9, None, notes=((36, 0), (38, 480), (36, 960), (38, 1440))),
    _track("bass", 1, 33),
    _track("gtr", 2, 30),
    _track("piano", 3, 0),
    _track("strings", 4, 48),
)


def _song(tmp_path, midi, extra=""):
    (tmp_path / "song.yaml").write_text(
        f"name: t\nscore: s.txt\ntempo: 120\nmidi: {midi.name}\nmelody_track: 1\nband: {{source: stems{extra}}}\n",
        encoding="utf-8",
    )
    return sp.load(tmp_path / "song.yaml")


def _play(seen=None):
    """Stands in for the soundfont: every note a short tone at its own time, pitch and velocity."""

    def play(path, soundfont=None):
        if seen is not None:
            seen.append((path.name, soundfont))
        mf = MidiFile(path)
        y = np.zeros(int((mf.length + 0.5) * SR), np.float32)
        t = np.arange(int(0.1 * SR)) / SR
        for _, ev in mf.tracks:
            for tick, m in ev:
                if m.type == "note_on" and m.velocity:
                    a = int(mf.seconds(tick) * SR)
                    y[a : a + len(t)] += (
                        m.velocity / 127 * np.sin(2 * np.pi * 440 * 2 ** ((m.note - 69) / 12) * t) * np.exp(-t * 30)
                    )
        return y, y.copy()

    return play


def test_tracks_are_sorted_into_their_stems(tmp_path):
    kinds = stm.classify(_midi(tmp_path, *BAND), 1)
    assert kinds == {2: "drums", 3: "bass", 4: "guitar", 5: "keys", 6: "other"}


def test_a_track_named_drums_on_another_channel_is_drums(tmp_path):
    kinds = stm.classify(_midi(tmp_path, BAND[0], _track("Drums (room)", 5, 0)), 1)
    assert kinds == {2: "drums"}


def test_a_track_without_notes_is_left_out(tmp_path):
    empty = mido.MidiTrack([MM("track_name", name="pad", time=0), M("program_change", channel=6, program=89, time=0)])
    assert stm.classify(_midi(tmp_path, BAND[0], BAND[2], empty), 1) == {2: "bass"}


def test_humanize_moves_notes_a_little_and_the_same_way_for_the_same_seed(tmp_path):
    midi = _midi(tmp_path, *BAND)
    at = lambda f: [
        (MidiFile(f).seconds(t), m.velocity)
        for _, ev in MidiFile(f).tracks
        for t, m in ev
        if m.type == "note_on" and m.velocity
    ]
    straight = [(0.0, 90), (0.5, 90), (1.0, 90), (1.5, 90)]
    one = at(stm.humanize(midi, 4, tmp_path / "a.mid", seed=1))
    again = at(stm.humanize(midi, 4, tmp_path / "b.mid", seed=1))
    two = at(stm.humanize(midi, 4, tmp_path / "c.mid", seed=2))
    assert one == again and one != two and len(one) == 4
    assert all(
        abs(t - t0) <= 0.008 + 1e-3 and abs(v - v0) <= 8 and 1 <= v <= 127 for (t, v), (t0, v0) in zip(one, straight)
    )
    assert any(t != t0 for (t, _), (t0, _) in zip(one, straight))
    mf = MidiFile(tmp_path / "a.mid")
    ons = [t for _, ev in mf.tracks for t, m in ev if m.type == "note_on" and m.velocity]
    offs = [t for _, ev in mf.tracks for t, m in ev if m.type == "note_off" or (m.type == "note_on" and not m.velocity)]
    assert all(b > a for a, b in zip(ons, offs))  # a note still ends after it starts
    assert [m.program for _, ev in mf.tracks for _, m in ev if m.type == "program_change"] == [30]


def test_one_guitar_is_played_twice_left_and_right(tmp_path):
    s = _song(tmp_path, _midi(tmp_path, *BAND))
    stems, info = stm.render(s, s.work, play=_play())
    assert set(stems) == set(stm.STEMS)
    gl, gr = stems["guitar_l"], stems["guitar_r"]
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))
    assert rms(gl[0]) > 4 * rms(gl[1]) > 0 and rms(gr[1]) > 4 * rms(gr[0]) > 0  # each on its side
    n = min(len(gl[0]), len(gr[1]))
    assert not np.allclose(gl[0][:n], gr[1][:n], atol=1e-3)  # two players, not one copied
    assert info["tracks"]["guitar_l"] == ["gtr"] and info["tracks"]["guitar_r"] == ["gtr"]


def test_two_guitars_go_one_to_each_side(tmp_path):
    midi = _midi(tmp_path, *BAND[:4], _track("gtr 2", 5, 29, notes=((72, 240), (74, 720))))
    s = _song(tmp_path, midi)
    stems, info = stm.render(s, s.work, play=_play())
    assert info["tracks"]["guitar_l"] == ["gtr"] and info["tracks"]["guitar_r"] == ["gtr 2"]
    assert np.abs(stems["guitar_l"][0]).max() > 0 and np.abs(stems["guitar_r"][1]).max() > 0


def test_a_midi_without_drums_or_guitar_has_those_stems_silent(tmp_path):
    s = _song(tmp_path, _midi(tmp_path, BAND[0], BAND[4]))
    stems, info = stm.render(s, s.work, play=_play(), fill=False)
    assert set(stems) == set(stm.STEMS)
    assert np.abs(stems["keys"][0]).max() > 0
    assert all(not np.asarray(stems[k][0]).any() for k in ("drums", "bass", "guitar_l", "guitar_r", "other"))
    assert len({len(x) for pair in stems.values() for x in pair}) == 1


def test_every_stem_is_at_least_as_long_as_asked(tmp_path):
    s = _song(tmp_path, _midi(tmp_path, *BAND))
    stems, _ = stm.render(s, s.work, at_least=10 * SR, play=_play())
    assert all(len(x) == len(stems["drums"][0]) >= 10 * SR for pair in stems.values() for x in pair)


def test_the_drums_can_have_a_kit_of_their_own(tmp_path):
    (tmp_path / "kit.sf2").write_bytes(b"sf")
    seen = []
    s = _song(tmp_path, _midi(tmp_path, *BAND), ", drum_soundfont: kit.sf2")
    stm.render(s, s.work, play=_play(seen))
    by = dict(seen)
    assert by["stem_drums.mid"] == tmp_path / "kit.sf2" and by["stem_bass.mid"] is None


def test_the_drummer_is_not_a_grid(tmp_path):
    s = _song(tmp_path, _midi(tmp_path, *BAND))
    stm.render(s, s.work, play=_play())
    mf = MidiFile(s.work / "stems" / "stem_drums.mid")
    ticks = [t for _, ev in mf.tracks for t, m in ev if m.type == "note_on" and m.velocity]
    assert ticks != [0, 480, 960, 1440] and all(abs(a - b) <= 5 for a, b in zip(ticks, [0, 480, 960, 1440]))


def test_stems_is_a_band_source_and_needs_a_midi(tmp_path):
    (tmp_path / "song.yaml").write_text("name: t\nscore: s.txt\ntempo: 120\nband: {source: stems}\n", encoding="utf-8")
    assert any("band.source stems needs midi" in m for m in sp.load(tmp_path / "song.yaml").missing())
    with pytest.raises(ValueError, match="stems"):
        (tmp_path / "song.yaml").write_text(
            "name: t\nscore: s.txt\ntempo: 120\nband: {source: stem}\n", encoding="utf-8"
        )
        sp.load(tmp_path / "song.yaml")
