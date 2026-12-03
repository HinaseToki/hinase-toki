"""ai/cover/post, piano_band, measure and ust_score --midi on synthetic sound and MIDI."""

import numpy as np
import pytest

from hinase_toki.song import judge as jd
from hinase_toki.song import measure as ms
from hinase_toki.song import piano_band as pb
from hinase_toki.song import post as po
from hinase_toki.song import ust_score as us

SR = 44100


def line(notes, total, rough=(), breath=None, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int(total * SR))
    for i, n in enumerate(notes):
        a, b = int(n.start * SR), int((n.start + n.dur) * SR)
        t = np.arange(b - a) / SR
        hz = 440 * 2 ** ((n.midi - 69) / 12)
        x = sum(0.3 / h * np.sin(2 * np.pi * hz * h * t) for h in range(1, 6))
        if i in rough:
            x = 0.25 * x + 0.25 * rng.standard_normal(len(x))
        y[a:b] += x * np.clip(t / 0.01, 0, 1) * np.clip((t[-1] - t) / 0.01, 0, 1)
    if breath is not None:
        for p, q in zip(notes, notes[1:]):
            if q.start - p.start - p.dur >= 0.2:
                a, b = int((p.start + p.dur + 0.05) * SR), int((q.start - 0.02) * SR)
                y[a:b] += breath * rng.standard_normal(b - a)
    return y


NOTES = [
    jd.Sung("a", 64, 0.2, 0.5),
    jd.Sung("i", 67, 0.75, 0.5),
    jd.Sung("u", 69, 1.3, 0.6),
    jd.Sung("e", 67, 2.6, 0.5),
]


def test_splice_takes_a_rough_note_from_the_clean_take_only():
    v = line(NOTES, 3.4, rough=(1,))
    clean = line(NOTES, 3.4)
    before = jd.analyse(v, SR, NOTES)[1, 4]
    done = po.splice(v, {"b": clean, "c": line(NOTES, 3.4, rough=(1, 2), seed=1)}, SR, NOTES)
    assert done == [(1, "b")]
    assert jd.analyse(v, SR, NOTES)[1, 4] > before + 6
    assert po.splice(clean.copy(), {"c": line(NOTES, 3.4, rough=(1,))}, SR, NOTES) == []


def test_attacks_eases_a_spike_and_leaves_a_steady_voice():
    rng = np.random.default_rng(0)
    t = np.arange(SR) / SR
    v = 0.3 * np.sin(2 * np.pi * 220 * t)
    steady, deepest = po.ease_attacks(v.copy(), SR)
    assert deepest > -0.5 and np.abs(steady - v)[2000:-2000].max() < 0.01
    spike = v.copy()
    k = SR // 2
    spike[k : k + 400] += 0.6 * rng.standard_normal(400)
    out, deepest = po.ease_attacks(spike, SR)
    assert -6.01 <= deepest < -2
    assert np.abs(out[k : k + 400]).max() < np.abs(spike[k : k + 400]).max()


def test_breaths_go_into_rests_under_the_next_note():
    v = line(NOTES, 3.4)
    src = line(NOTES, 3.4, breath=0.05, seed=2)
    added = po.add_breaths(v, {"full": src}, SR, NOTES)
    assert added == [2.6]  # the only rest of .2 s or more
    b = jd.breaths(v, SR, NOTES)
    assert b["rests"] == 1 and -26 < b["median_db"] < -16


def test_booth_keeps_length_adds_a_low_floor_and_no_clicks():
    v = line(NOTES, 6.0)
    y = po.booth(v, SR)
    assert len(y) == len(v) and np.isfinite(y).all()
    quiet = y[int(4 * SR) : int(5 * SR)]
    floor_db = 20 * np.log10(np.sqrt(np.mean(quiet**2)) / np.abs(y).max())
    assert -75 < floor_db < -62
    ir = po.booth_ir(SR)
    assert ir[0] == 1 and (np.abs(ir[1 : int(0.004 * SR)]) == 0).all() and np.abs(ir[int(0.023 * SR) :]).max() > 0
    assert jd.clicks(y, SR) == 0


def test_process_runs_every_step_and_reports():
    v = line(NOTES, 3.4, rough=(1,))
    y, dry, rep = po.process(v, SR, NOTES, {"b": line(NOTES, 3.4)}, {"full": line(NOTES, 3.4, breath=0.05, seed=2)})
    assert rep["spliced"] == [(1, "b")] and rep["breaths"] == [2.6]
    assert rep["after"]["rough"] < rep["before"]["rough"] and len(y) == len(dry) == len(v)


def test_cover_post_cli(tmp_path):
    from hinase_toki._audio import read_wav, write_wav

    score = tmp_path / "s.txt"
    score.write_text("- 0 0.4\na E4 1\ni G4 1\nu A4 1.2\n- 0 0.8\ne G4 1\n", encoding="utf-8")
    notes = jd.sung_notes(__import__("hinase_toki.song._en", fromlist=["x"]).read_score(score), 0.5)
    write_wav(tmp_path / "v.wav", line(notes, 3.4, rough=(1,)).astype(np.float32), SR)
    (tmp_path / "t").mkdir()
    write_wav(tmp_path / "t" / "a1.wav", line(notes, 3.4, breath=0.05).astype(np.float32), SR)
    po.main(
        [
            str(tmp_path / "v.wav"),
            str(score),
            str(tmp_path / "o.wav"),
            "--tempo",
            "120",
            "--takes",
            str(tmp_path / "t" / "*.wav"),
            "--dry",
            str(tmp_path / "d.wav"),
            "--report",
            str(tmp_path / "r.json"),
        ]
    )
    import json

    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["spliced"] == [[1, "i", "t/a1"]]
    y, sr = read_wav(tmp_path / "o.wav")
    assert sr == SR and len(y) == int(3.4 * SR) and (tmp_path / "d.wav").exists()


# ---------------------------------------------------------------- piano and band
MEL = [(0.0, 1.0, 64), (1.0, 1.0, 65), (2.0, 2.0, 67), (8.0, 2.0, 64)]


def test_piano_is_placed_piecewise_and_the_sung_tune_is_quieter():
    notes = [(0.0, 1.0, 52, 80), (0.0, 1.0, 64 - 12, 80), (10.0, 1.0, 48, 80)]
    ev = pb.place_piano(notes, [(0.0, 1.0, 64)], [(0.0, 0.0), (5.0, 2.0)], shift=12, tempo=120, jitter_ms=0)
    on = sorted((round(b, 3), n, v) for b, k, n, v in ev if k == 1)
    assert [x[:2] for x in on] == [(0.0, 64), (0.0, 64), (12.0, 60)]
    assert {b for b, k, n, v in ev if k == 2 and v == 100} >= {0.06, 2.06}


def test_band_follows_the_accompaniment_and_never_a_semitone_from_the_voice():
    piano = [(s, 0.5, n, 70) for b in range(0, 32, 1) for s, n in ((float(b), 48), (b + 0.5, 55), (b + 0.5, 60))]
    piano += [(s, d, n, 70) for s, d, n in MEL]  # the tune doubled
    piano += [(float(16 + k * 0.2), 0.2, 76, 70) for k in range(80)]  # dense bars 4..7
    ev, runs = pb.follow(piano, MEL, tempo=120)
    assert runs == [(4, 8)]
    assert {n % 12 for s, d, n, v in ev["strings"]} <= {0, 7, 4}
    assert min(s for s, d, n, v in ev["strings"]) == 0.0
    for k in ("strings", "bass", "glock"):
        for s, d, n, v in ev[k]:
            assert not any((n - m) % 12 in (1, 11) for a, b, m in MEL if a < s + d and a + b > s), (k, s, n)
    assert all(14 <= s < 32 for s, *_ in ev["drums"])
    assert {n for s, d, n, v in ev["bass"]} <= {36, 31}


def test_strings_start_early_for_their_slow_attack():
    piano = [(float(b), 2.0, n, 70) for b in range(0, 8, 2) for n in (48, 52, 55)]
    ev, _ = pb.follow(piano, [], tempo=150)
    first = sorted(ev["strings"])[0]
    assert first[0] == 0.0
    later = [s for s, d, n, v in ev["strings"] if s > 0]
    assert not later  # held while they stay
    assert first[1] == pytest.approx(8.0 - 0.05)  # to the end, not cut after one half bar


def test_band_midi_round_trip(tmp_path):
    piano = [(float(b), 1.0, 48 + b % 3, 70) for b in range(16)]
    ev, _ = pb.follow(piano, MEL, 120)
    path = pb.write_midi(tmp_path / "b.mid", pb.band_tracks(piano, ev), 120)
    tracks, _ = pb.midi_tracks(path)
    assert len(tracks[0][1]) == len(piano) and tracks[1][0] in (1, 2)


# ---------------------------------------------------------------- measuring
def test_clash_counts_semitones_and_notes_outside_the_piano():
    piano = [(0.0, 4.0, 48, 70), (0.0, 4.0, 55, 70)]
    tracks = [(0, piano), (1, [(0.0, 2.0, 53, 70), (2.0, 2.0, 48, 70)]), (9, [(0.0, 1.0, 36, 90)])]
    rows = ms.clash(tracks, [(0.0, 2.0, 64)], piano=0)
    assert [r["track"] for r in rows] == [0, 1]
    assert rows[1]["semitone"] == pytest.approx(0.5) and rows[1]["outside_piano"] == pytest.approx(0.5)


def test_sync_finds_the_band_late():
    notes = [jd.Sung("a", 60 + (i * 5) % 12, i * 0.5, 0.45) for i in range(80)]
    v = line(notes, 41.0)
    band = np.zeros_like(v)
    k = int(0.2 * SR)
    band[k:] = v[:-k]
    rows = ms.sync(jd.track(v, SR), band, SR, window=20)
    assert rows and all(abs(r["lag_ms"] - 200) <= 20 for r in rows)


# ---------------------------------------------------------------- a score for a MIDI's form
def write_mid(path, notes, tpb=480):
    import mido

    mf = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    ev = sorted([(s, 1, n) for s, d, n in notes] + [(s + d, 0, n) for s, d, n in notes], key=lambda e: (e[0], e[1]))
    last = 0
    for b, k, n in ev:
        t = int(round(b * tpb))
        tr.append(mido.Message("note_on", note=n, velocity=80 if k else 0, time=t - last))
        last = t
    mf.save(str(path))


def test_score_from_midi_takes_its_form_and_the_usts_syllables(tmp_path):
    ust = [
        (0.0, "R", 1.0, 60),
        (1.0, "か", 1.0, 60),
        (2.0, "な", 1.0, 62),
        (3.0, "R", 1.0, 60),
        (4.0, "そ", 1.0, 64),
        (5.0, "ら", 0.5, 60),
        (5.5, "R", 2.5, 60),
        (8.0, "う", 1.0, 65),
        (9.0, "み", 1.0, 67),
    ]
    # the MIDI: 10 semitones up, a beat later, the UST's beats 4-8 not in it, a held note after "な"
    mid = [(2.0, 1.0, 70), (2.0, 1.0, 58), (3.0, 0.5, 72), (3.5, 0.5, 74), (5.0, 1.0, 75), (6.0, 1.0, 77)]
    write_mid(tmp_path / "m.mid", mid)
    mm = us.midi_melody(tmp_path / "m.mid")
    assert [n for s, d, n in mm] == [70, 72, 74, 75, 77]
    rows, info = us.from_midi(mm, ust, us.parse_map("0:1,4:skip,8:-3"))
    assert info["shifts"] == {0: 10, 2: 10} and info["octave"] == -12
    assert [r[0] for r in rows] == ["-", "か", "な", "ー", "-", "う", "み"]
    assert [r[1] for r in rows if r[0] != "-"] == ["A#3", "C4", "D4", "D#4", "F4"]
    assert sum(float(r[2]) for r in rows) == pytest.approx(7.0)


def test_score_from_midi_splits_a_note_for_a_syllable_and_keeps_eighths():
    ust = [(0.0, "あ", 1.0, 60), (1.0, "い", 0.5, 62), (1.5, "う", 0.5, 64), (2.0, "え", 1.0, 65)]
    mid = [(0.0, 1.0, 60), (1.0, 1.0, 62), (2.0, 1.0, 65)]
    rows, info = us.from_midi(mid, ust)
    assert [r[0] for r in rows] == ["あ", "い", "う", "え"] and info["added"] == 1 and not info["lost"]
    assert all(float(r[2]) >= 0.125 for r in rows)
    assert us._min_eighth([["a", 60, 0.5], ["ー", 60, 0.05]]) == [["a", 60, 0.55]]


def test_a_new_string_chord_starts_80_ms_before_its_half_bar():
    piano = [(0.0, 4.0, n, 70) for n in (48, 52, 55)] + [(4.0, 4.0, n, 70) for n in (53, 57, 60)]
    ev, _ = pb.follow(piano, [], tempo=150)
    starts = sorted({round(s, 6) for s, d, n, v in ev["strings"]})
    assert starts == [0.0, round(4.0 - 0.08 * 150 / 60, 6)]
