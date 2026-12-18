"""The MIDI band by instrument: tracks sorted into stems, two guitar players, a drummer who is not a grid."""

import mido
import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song import mix as mx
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
    # the second about as busy as the first: neither carries the song alone
    midi = _midi(tmp_path, *BAND[:4], _track("gtr 2", 5, 29, notes=((72, 240), (74, 720), (76, 1200))))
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


# ---------------------------------------------------------------- an amp, a bass under the kick, missing players
def _band_power(x, lo, hi):
    from scipy.signal import welch

    f, p = welch(np.asarray(x, float), SR, nperseg=8192)
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() + 1e-30)


def test_the_amp_adds_harmonics_and_keeps_the_level():
    x = 0.3 * np.sin(2 * np.pi * 110 * np.arange(2 * SR) / SR)
    y = stm.amp(x)
    rms = lambda v: np.sqrt(np.mean(v**2))
    assert _band_power(y, 300, 360) > _band_power(x, 300, 360) + 20
    assert 20 * np.log10(rms(y) / rms(x)) == pytest.approx(0, abs=0.5)
    assert np.allclose(stm.amp(np.zeros(1000)), 0) and len(stm.amp(np.zeros(0))) == 0


def test_the_cab_has_nothing_above_ten_khz():
    y = stm.cab(np.random.default_rng(0).standard_normal(4 * SR))
    assert _band_power(y, 10000, 22000) < _band_power(y, 1000, 3000) - 30
    assert _band_power(y, 20, 60) < _band_power(y, 1000, 3000) - 12


def test_a_driven_guitar_is_rendered_clean_then_amped(tmp_path):
    s = _song(tmp_path, _midi(tmp_path, *BAND))  # the guitar is program 30: distortion
    assert stm.driven(s.midi, 4) and not stm.driven(s.midi, 5)
    stems, _ = stm.render(s, s.work, play=_play())
    programs = lambda f: [m.program for _, ev in MidiFile(f).tracks for _, m in ev if m.type == "program_change"]
    assert programs(s.work / "stems" / "stem_guitar_l_4.mid") == [27]  # the soundfont plays it clean
    played = _play()(s.work / "stems" / "stem_guitar_l_4.mid")[0]
    n = min(len(played), len(stems["guitar_l"][0]))
    assert not np.allclose(
        stems["guitar_l"][0][:n], played[:n] * np.cos(0.1 * np.pi / 4) * np.sqrt(2), atol=1e-2
    )  # amped
    clean = stm.clean_guitar(s.midi, 4, tmp_path / "clean.mid")
    assert programs(clean) == [27]


def test_a_clean_guitar_is_left_as_it_is(tmp_path):
    midi = _midi(tmp_path, BAND[0], _track("nylon", 2, 24))
    s = _song(tmp_path, midi)
    stm.render(s, s.work, play=_play(), fill=False)
    f = s.work / "stems" / "stem_guitar_l_2.mid"
    assert [m.program for _, ev in MidiFile(f).tracks for _, m in ev if m.type == "program_change"] == [24]


def test_the_bass_is_mono_and_gives_way_to_the_kick(tmp_path):
    s = _song(tmp_path, _midi(tmp_path, *BAND))
    assert stm.kick_times(s.midi) == pytest.approx([0.0, 1.0])  # the kit plays 36 on beats 1 and 3
    stems, _ = stm.render(s, s.work, play=_play())
    assert np.array_equal(stems["bass"][0], stems["bass"][1]) and np.abs(stems["bass"][0]).max() > 0
    tone = 0.3 * np.sin(2 * np.pi * 55 * np.arange(2 * SR) / SR)
    ducked = stm.duck_bass(tone, [1.0])
    rms = lambda v: np.sqrt(np.mean(v**2))
    at_kick = slice(int(1.02 * SR), int(1.06 * SR))
    assert 20 * np.log10(rms(ducked[at_kick]) / rms(tone[at_kick])) == pytest.approx(-1.5, abs=0.3)
    assert np.allclose(ducked[: int(0.8 * SR)], tone[: int(0.8 * SR)]) and np.allclose(
        ducked[int(1.5 * SR) :], tone[int(1.5 * SR) :]
    )
    assert np.allclose(stm.duck_bass(tone, []), tone) and np.isfinite(stm.duck_bass(tone, [99.0])).all()


def _layers_song(tmp_path):
    """Piano chords and drums over eight bars, no guitar and no bass."""
    chords = [(n, bar * 1920) for bar in range(8) for n in (48, 52, 55)]
    piano = mido.MidiTrack([MM("track_name", name="piano", time=0), M("program_change", channel=3, program=0, time=0)])
    last = 0
    for bar in range(8):
        for n in (48, 52, 55):
            piano.append(M("note_on", channel=3, note=n, velocity=90, time=bar * 1920 - last))
            last = bar * 1920
        for n in (48, 52, 55):
            piano.append(M("note_off", channel=3, note=n, velocity=0, time=1900 if n == 48 else 0))
            last = bar * 1920 + 1900
    del chords
    kit = _track("kit", 9, None, notes=tuple((36 if q % 2 == 0 else 38, q * 480) for q in range(32)))
    return _midi(tmp_path, BAND[0], piano, kit)


def test_layer_parts_sum_to_the_layers_as_before(tmp_path):
    from hinase_toki.song import _band_layers as bl

    midi = _layers_song(tmp_path)
    total = 16 * SR
    rng = np.random.default_rng(4)
    L, R = (0.2 * rng.standard_normal(total).astype(np.float32) for _ in range(2))
    whole = bl.band_layers(midi, 1, total, L, R)
    parts = bl.band_layer_parts(midi, 1, total, L, R)
    assert set(parts) == {"guitar_l", "guitar_r", "bass", "drums", "other"}
    assert np.allclose(sum(parts.values()), whole, atol=1e-5) and np.abs(whole).max() > 0
    assert not parts["guitar_l"][1].any() and not parts["guitar_r"][0].any()


def test_a_midi_without_guitar_or_bass_gets_the_layer_players(tmp_path):
    s = _song(tmp_path, _layers_song(tmp_path))
    stems, info = stm.render(s, s.work, at_least=16 * SR, play=_play())
    assert info["filled"] == ["guitar_l", "guitar_r", "bass"]
    assert all(np.abs(stems[k][0]).max() + np.abs(stems[k][1]).max() > 0 for k in info["filled"])
    full = _song(tmp_path, _midi(tmp_path, *BAND))
    assert stm.render(full, full.work, play=_play())[1]["filled"] == []  # nothing missing: nothing filled in


# ---------------------------------------------------------------- band.source stems in a run
def test_stems_are_kept_next_to_the_cover(tmp_path, monkeypatch):
    from hinase_toki.song import band as bd
    from hinase_toki.song import master as ms

    s = _song(tmp_path, _midi(tmp_path, *BAND))
    monkeypatch.setattr(stm, "_soundfont_play", lambda s, work: _play())
    L, R, info = bd.band(s, s.work, at_least=4 * SR)
    assert info["source"] == "stems" and set(info["stems"]) == set(stm.STEMS) and len(L) == len(R) >= 4 * SR
    for name, path in info["stems"].items():
        assert (s.work / "stems" / f"{name}.wav").is_file() and str(s.work / "stems" / f"{name}.wav") == path
    stems = info["_stems"]
    whole = sum(np.asarray(a, float) for a, _ in stems.values())
    assert np.allclose(L, whole, atol=1e-5)  # the band is its stems
    kept = ms.read(s.work / "stems" / "keys.wav")
    assert np.allclose(kept[:, 0], np.clip(stems["keys"][0], -1, 1), atol=1e-3)


def test_stems_without_fluidsynth_say_what_is_needed(tmp_path, monkeypatch):
    from hinase_toki.song import band as bd

    s = _song(tmp_path, _midi(tmp_path, *BAND))
    monkeypatch.setattr(bd, "fluidsynth", lambda: None)
    with pytest.raises(SystemExit, match="band.source stems: needs fluidsynth"):
        bd.band(s, s.work)


def test_auto_never_picks_stems(tmp_path, monkeypatch):
    from hinase_toki.song import band as bd

    midi = _midi(tmp_path, *BAND)
    (tmp_path / "song.yaml").write_text(
        f"name: t\nscore: s.txt\ntempo: 120\nmidi: {midi.name}\nmelody_track: 1\n", encoding="utf-8"
    )
    s = sp.load(tmp_path / "song.yaml")
    monkeypatch.setattr(bd, "fluidsynth", lambda: None)
    monkeypatch.setattr(mx, "band", lambda *a, **k: (np.zeros(SR), np.zeros(SR)))
    assert bd.band(s, s.work)[2]["source"] == "synth"


def test_the_stems_reach_the_profile_mix_and_the_report_has_no_arrays(tmp_path, monkeypatch):
    import json

    from hinase_toki.song import _run_finish as rf
    from hinase_toki.song import band as bd

    s = _song(tmp_path, _midi(tmp_path, *BAND))
    monkeypatch.setattr(stm, "_soundfont_play", lambda s, work: _play())
    L, R, info = bd.band(s, s.work, at_least=4 * SR)
    m, stems = rf.mix_settings({**sp.MIX, "profile": "band"}, info, 0.5)
    assert set(stems) == set(stm.STEMS) and m["_stems"] is stems and m["_beat"] == 0.5 and "_stems" not in info
    json.dumps(info)
    L, R, info = bd.band(s, s.work, at_least=4 * SR)
    plain, _ = rf.mix_settings(dict(sp.MIX), info, 0.5)
    assert "_stems" not in plain and "_stems" not in info  # the plain mix takes the band whole
    json.dumps(info)


def test_the_busiest_of_several_guitars_is_played_on_both_sides(tmp_path):
    # a rhythm guitar that plays all the time and two that come in now and then: the rhythm guitar must not sit
    # on one side alone
    busy = _track("rhythm", 2, 30, notes=tuple((52, q * 240) for q in range(16)))
    midi = _midi(
        tmp_path, BAND[0], busy, _track("lead", 5, 30, notes=((72, 0),)), _track("fill", 6, 27, notes=((76, 480),))
    )
    s = _song(tmp_path, midi)
    stems, info = stm.render(s, s.work, play=_play(), fill=False)
    assert info["tracks"]["guitar_l"] == ["rhythm", "lead"] and info["tracks"]["guitar_r"] == ["rhythm", "fill"]
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))
    assert 0.5 < rms(stems["guitar_l"][0]) / rms(stems["guitar_r"][1]) < 2.0


def test_a_repeated_note_is_not_cut_by_the_one_before_it(tmp_path):
    # sixteen eighth-notes on one pitch, each ending on the tick the next starts (a palm-muted guitar): moved
    # apart, an earlier note's end must never land after the next note's start, or it releases the new note
    chug = mido.MidiTrack([MM("track_name", name="chug", time=0), M("program_change", channel=2, program=30, time=0)])
    for _ in range(16):
        chug += [
            M("note_on", channel=2, note=40, velocity=90, time=0),
            M("note_off", channel=2, note=40, velocity=0, time=240),
        ]
    midi = _midi(tmp_path, BAND[0], chug)
    for seed in range(1, 6):
        mf = MidiFile(stm.humanize(midi, 2, tmp_path / f"h{seed}.mid", seed=seed))
        ev = [(t, m) for _, e in mf.tracks for t, m in e if m.type in ("note_on", "note_off")]
        sounding, starts = False, 0
        for _, m in ev:  # in file order: every start is followed by its own end before the next start
            if m.type == "note_on" and m.velocity:
                assert not sounding
                sounding, starts = True, starts + 1
            else:
                assert sounding
                sounding = False
        assert starts == 16 and not sounding
        ons = [t for t, m in ev if m.type == "note_on" and m.velocity]
        offs = [t for t, m in ev if not (m.type == "note_on" and m.velocity)]
        assert all(b - a >= 120 for a, b in zip(ons, offs))  # and no note shrinks to nothing
