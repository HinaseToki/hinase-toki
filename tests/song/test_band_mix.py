import ast

import numpy as np

from hinase_toki.song import _paths as paths


def test_chords_leave_the_third_out_when_unsure():
    from hinase_toki.song import band_mix as bx

    c_major = [(0, 1, 60, 100), (0, 1, 64, 100), (0, 1, 67, 100)]
    a_minor = [(0, 1, 57, 100), (0, 1, 60, 100), (0, 1, 64, 100)]
    bare = [(0, 1, 60, 100), (0, 1, 67, 100)]  # root and fifth only: major or minor is unknown
    assert bx.chords(c_major, 1) == [(0, "maj")]
    assert bx.chords(a_minor, 1) == [(9, "min")]
    assert bx.chords(bare, 1) == [(0, "pow")]
    assert bx.chords([], 2) == [None, None]
    assert bx.segments([(0, "maj"), (0, "maj"), None, (7, "pow")]) == [(0, 2, (0, "maj")), (3, 1, (7, "pow"))]


def test_toy_tracks_are_silenced_and_the_rest_kept(tmp_path):
    import mido
    from hinase_toki.song import band_mix as bx

    mf = mido.MidiFile(ticks_per_beat=480)
    for name in ("Bass Guitar", "8-Bit Square", "Music Box"):
        tr = mido.MidiTrack(
            [
                mido.MetaMessage("track_name", name=name),
                mido.Message("note_on", note=60, velocity=90, time=0),
                mido.Message("note_off", note=60, velocity=0, time=480),
            ]
        )
        mf.tracks.append(tr)
    mf.save(str(tmp_path / "in.mid"))
    out, dropped = bx.without_toys(tmp_path / "in.mid", tmp_path / "out.mid")
    assert dropped == ["8-Bit Square", "Music Box"]
    notes = [sum(1 for m in t if m.type == "note_on") for t in mido.MidiFile(str(out)).tracks]
    assert notes == [1, 0, 0]


def test_ust_score_takes_the_references_rhythm_and_keeps_the_lyrics(tmp_path):
    from hinase_toki.song import ust_score as us

    ust = tmp_path / "ref.ust"
    events = [
        ("R", 960, 60),
        ("か", 480, 69),
        ("ぜ", 240, 71),
        ("え", 240, 69),
        ("R", 480, 60),
        ("ら", 480, 60),
        ("な", 960, 67),
    ]
    ust.write_bytes(
        (
            "[#VERSION]\nUST Version1.2\n"
            + "".join(f"[#{i:04d}]\nLength={n}\nLyric={ly}\nNoteNum={m}\n" for i, (ly, n, m) in enumerate(events))
        ).encode("shift_jis")
    )
    score = tmp_path / "score.txt"  # two semitones lower, one beat later, "ぜっ" in the lyrics
    score.write_text("- 0 3\nか G4 1\nぜっ A4 1\n- 0 1\nな F4 2\n- 0 1\n", encoding="utf-8")
    notes, total = us.read_score(score)
    rows, info = us.retime(us.read_ust(ust), notes, total)
    assert info["offset"] == 1.0 and info["shift"] == -2
    sung = [r for r in rows if r[0] != "-"]
    assert sung == [("か", "G4", "1"), ("ぜ", "A4", "0.5"), ("え", "G4", "0.5"), ("な", "F4", "2")]
    assert abs(sum(float(r[2]) for r in rows) - total) < 1e-9  # the song's length stays; the scat "ら" is left out


def test_layers_follow_the_bass_and_keep_clear_of_the_melody():
    from hinase_toki.song import band_mix as bx

    assert bx.follow_bass([(5, "maj"), (5, "maj"), None], [5, 7, None]) == [(5, "maj", 5), (5, "maj", 7), None]
    melody = [(0.0, 1.0, 64), (2.0, 0.25, 61)]  # a held E; a short C# does not count
    assert bx.clear_of([60, 65, 69], melody, 0, 4) == [60, 69]  # F is a semitone from E: left out
    assert bx.clear_of([65], melody, 0, 4) == [65]  # never empty


def test_layers_stay_under_the_band():
    from hinase_toki.song import band_mix as bx
    from hinase_toki._audio import SR

    n = SR * 2
    band = np.full(n, 0.1, np.float32)
    lay = np.full((2, n), 0.2, np.float32)
    g = bx.under_band(lay, band, band, 1.0, 3.0)
    assert np.allclose(g[SR // 2 : SR], 0.1 * 10 ** (-3 / 20) / 0.2, atol=1e-3)


def test_layers_stop_where_the_band_stops():
    from hinase_toki.song import band_mix as bx
    from hinase_toki._audio import SR

    band = (np.random.default_rng(2).standard_normal(SR * 6) * 0.1).astype(np.float32)
    band[3 * SR : int(3.3 * SR)] *= 0.001  # a 0.3 s stop, 60 dB down
    g = bx.follow_stops(band, band, SR * 6)
    assert g.shape == (SR * 6,)
    assert np.allclose(g[SR : int(2.5 * SR)], 1, atol=1e-3)  # elsewhere left alone
    assert g[int(3.15 * SR)] < 0.01  # through the stop, as far down
    assert g[int(2.97 * SR)] < 0.5  # closing just before it
    assert np.allclose(g[int(3.6 * SR) : 5 * SR], 1, atol=1e-3)
    assert np.allclose(
        bx.follow_stops(band[:SR], band[:SR], SR * 2)[int(1.5 * SR) :], 1
    )  # past the band: nothing to follow


def test_solo_keeps_one_tracks_notes_and_every_tracks_setup(tmp_path):
    import mido
    from hinase_toki.song import band_mix as bx

    mf = mido.MidiFile(ticks_per_beat=480)
    for name, prog in (("Piano", 0), ("Bass", 33)):
        mf.tracks.append(
            mido.MidiTrack(
                [
                    mido.MetaMessage("track_name", name=name),
                    mido.Message("program_change", program=prog),
                    mido.Message("note_on", note=60, velocity=60, time=0),
                    mido.Message("note_off", note=60, velocity=0, time=480),
                    mido.Message("control_change", control=7, value=90, time=480),
                ]
            )
        )
    mf.save(str(tmp_path / "in.mid"))
    out = bx.solo(tmp_path / "in.mid", 1, tmp_path / "solo.mid")
    tracks = mido.MidiFile(str(out)).tracks
    assert [sum(m.type == "note_on" for m in t) for t in tracks] == [0, 1]
    assert [sum(m.type == "program_change" for m in t) for t in tracks] == [1, 1]
    cc = next(m for m in tracks[0] if m.type == "control_change")
    assert cc.time == 960  # the removed notes' time is kept
    before = out.stat().st_mtime_ns
    bx.solo(tmp_path / "in.mid", 1, tmp_path / "solo.mid")
    assert out.stat().st_mtime_ns == before  # unchanged: not written again


def test_intro_hook_comes_back_from_the_toy_tracks_and_echoes_alternate(tmp_path):
    import mido
    from hinase_toki.song import band_mix as bx

    mf = mido.MidiFile(ticks_per_beat=480)
    for name, notes in (
        ("Vibraphone", [(0, 76), (1, 74)]),
        ("8-Bit Sawtooth", [(0, 52), (1, 50), (9, 48)]),
        ("Guitar", [(0, 40)]),
    ):
        tr, t = mido.MidiTrack([mido.MetaMessage("track_name", name=name)]), 0
        for b, n in notes:
            tr += [
                mido.Message("note_on", note=n, velocity=80, time=b * 480 - t),
                mido.Message("note_off", note=n, velocity=0, time=240),
            ]
            t = b * 480 + 240
        mf.tracks.append(tr)
    mf.save(str(tmp_path / "s.mid"))
    assert bx.intro_hook(tmp_path / "s.mid", 8) == [(0.0, 0.5, 76), (1.0, 0.5, 74)]  # highest copy, before beat 8
    x = np.zeros(1000, np.float32)
    x[0] = 1
    from hinase_toki._audio import SR

    e = bx.ping_pong(x, 100 / SR, 0.5, 3)
    assert e[1, 100] == 0.5 and e[0, 200] == 0.25 and e[1, 300] == 0.125 and e[0, 100] == 0


def test_instrumental_stretches_include_the_end_after_the_voice():
    from hinase_toki.song import band_mix as bx
    from hinase_toki._audio import SR

    beat = 0.5
    v = np.zeros(int(20 * SR), np.float32)
    v[int(2 * SR) : int(6 * SR)] = 0.5  # sings 2-6 s, then rests to the end (30 s)
    assert bx.instrumental(v, beat, int(30 * SR)) == [(12, 60)]  # beats 0-4 too short; 6 s on


def _song(tmp_path, tracks, beats=32):
    import mido

    mf = mido.MidiFile(ticks_per_beat=480)
    for name, ch, prog, notes in tracks:
        tr, t = (
            mido.MidiTrack(
                [mido.MetaMessage("track_name", name=name), mido.Message("program_change", channel=ch, program=prog)]
            ),
            0,
        )
        for b, n, d in notes:
            tr += [
                mido.Message("note_on", channel=ch, note=n, velocity=90, time=int(b * 480) - t),
                mido.Message("note_off", channel=ch, note=n, velocity=0, time=int(d * 480)),
            ]
            t = int(b * 480) + int(d * 480)
        mf.tracks.append(tr)
    path = tmp_path / "song.mid"
    mf.save(str(path))
    return path


def test_a_low_track_is_the_bass_when_none_is_named_so(tmp_path):
    from hinase_toki.song import band_mix as bx

    path = _song(
        tmp_path,
        [
            ("Lead", 0, 80, [(b, 72, 1) for b in range(8)]),
            ("Muted E-Guitar", 1, 28, [(b, 40 + (b % 2) * 3, 1) for b in range(8)]),  # E2 / G2
            ("Keys", 2, 0, [(b, 60, 1) for b in range(8)]),
        ],
    )
    _, bass, _ = bx.midi_parts(path, 0, 8)
    assert bass == [4, 7, 4, 7, 4, 7, 4, 7]


def test_flourish_with_drums_from_the_first_beat(tmp_path):
    from hinase_toki.song import band_mix as bx
    from hinase_toki._audio import SR

    beat = 0.5
    path = _song(
        tmp_path,
        [
            ("Lead", 0, 80, [(b, 72, 1) for b in range(16, 32)]),
            ("Keys", 2, 0, [(b, 60, 1) for b in range(32)]),
            ("Drums", 9, 0, [(b, 36, 0.25) for b in range(32)]),
        ],
    )
    n = int(32 * beat * SR)
    vocal = np.zeros(n, np.float32)
    vocal[int(16 * beat * SR) :] = 0.3  # the voice from beat 16
    L = (np.random.default_rng(1).standard_normal(n) * 0.1).astype(np.float32)
    L2, R2 = bx.flourish_band(path, 0, vocal, L, L.copy(), None, tmp_path)
    assert L2.shape == L.shape and np.isfinite(L2).all()
