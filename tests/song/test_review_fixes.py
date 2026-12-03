"""Regression tests for the bugs found in the 2026-11-30 code review."""

import json

import numpy as np
import pytest
import yaml

from hinase_toki.song import compare as cp
from hinase_toki.song import reference as rf
from hinase_toki.song import run as rn
from hinase_toki.song import runner as rr
from hinase_toki.song import search as se
from hinase_toki.song import spec as sp
from hinase_toki._audio import SR
from hinase_toki.song import _en as en
from hinase_toki.song import master as ms
from hinase_toki.song import midi_cover as mc
from hinase_toki.song import ust_score as us

BEAT = 0.5


def _ref(starts):
    t = np.arange(0, 12, 0.005)
    m = np.full(len(t), np.nan)
    for i, a in enumerate(starts):
        m[(t >= a * BEAT) & (t < (a + 1) * BEAT)] = 60 + 3 * i
    return t, m


@pytest.mark.parametrize(
    "notes,starts",
    [
        ([en.Note("", None, 4.0)] + [en.Note("ら", 60 + 3 * i, 1.0) for i in range(4)], [3, 4, 5, 6]),  # no rest after
        ([en.Note("ら", 60 + 3 * i, 1.0) for i in range(4)] + [en.Note("", None, 4.0)], [1, 2, 3, 4]),  # no rest before
    ],
)
def test_a_phrase_at_the_song_edge_is_not_moved_and_does_not_crash(notes, starts):
    out, shifts = rf.shift_phrases(notes, BEAT, *_ref(starts), 0.0)
    assert shifts == [0] and sum(n.beats for n in out) == sum(n.beats for n in notes)


def test_neighbouring_quiet_phrases_keep_their_dip_between_them():
    dips = rr._quiet_spans([(5, 10), (10.3, 15)], [0.7, 0.82])
    q = rr._quiet_curve([], dips)
    at = np.interp([6, 8, 9.5, 10.15, 12, 14], [p[0] for p in q], [p[1] for p in q])
    assert at == pytest.approx([-2, -2, -2, -2, -1.2, -1.2])
    assert len(dips) == 2
    base = rr._quiet_curve([[0, 0.0], [20, -3.0]], dips)  # the song's own curve is added, not interleaved
    assert np.interp(20, [p[0] for p in base], [p[1] for p in base]) == pytest.approx(-3.0)


def test_a_phrase_release_ends_where_the_next_phrase_begins():
    into = np.zeros(4 * SR, np.float32)
    rr.place(into, np.ones(int(2 * SR), np.float32), 1.0, until_s=1.5)
    assert into[int(1.4 * SR)] > 0 and not into[int(1.5 * SR) :].any()


class _Worker:
    def plan(self, ns, beat, o):
        return en.Plan(
            ns,
            [10] * len(ns),
            ["a"] * len(ns),
            [10] * len(ns),
            list(range(len(ns))),
            [["a"]] * len(ns),
            np.full((1, 10 * len(ns)), 60.0),
            {},
        )

    def voice(self, p, o):
        return np.zeros(100, np.float32)


def test_a_round_that_makes_the_phrase_pass_is_kept_even_under_accept(tmp_path):
    class Store:
        def cand_path(self, k, c):
            return tmp_path / f"c{k}_{c}.npy"

    bads = iter([0.55, 0.56, 0.48] + [0.49] * 10)

    def measure(wav, plan):
        b = next(bads)
        return {
            "bad": b,
            "note_bad": [b],
            "raw": [[0.6, 0, 0, 1, 10, 0, 0]],
            "mos": None,
            "off": [0.4],
            "passed": b <= 0.5,
        }

    r = se.search_phrase(
        _Worker(),
        0,
        [en.Note("ら", 60, 1.0)],
        BEAT,
        en.Options(),
        None,
        None,
        Store(),
        {"k": 2, "m": 2, "rounds": 4, "accept": 0.1},
        1e9,
        measure=measure,
    )
    assert r["passed"] and r["best"] == 2 and r["rounds"] == 2


def test_ab_phrases_are_spread_over_the_song():
    a = {"spans": [[i * 10, i * 10 + 5] for i in range(40)], "listen_here": []}
    got = cp.phrases_to_hear(a, a, 8)
    assert len(got) == 8 and got[0] == 0 and got[-1] == 39


def _song(tmp_path, **extra):
    (tmp_path / "s.txt").write_text("ら C4 1\n", encoding="utf-8")
    (tmp_path / "song.yaml").write_text(yaml.safe_dump({"score": "s.txt", "tempo": 120, **extra}), encoding="utf-8")
    return tmp_path / "song.yaml"


def test_tidy_true_is_the_defaults_and_search_needs_a_candidate(tmp_path):
    assert sp.load(_song(tmp_path, tidy=True)).tidy == sp.TIDY
    with pytest.raises(ValueError, match="search.k and search.m"):
        sp.load(_song(tmp_path, search={"m": 0}))


def test_the_spec_can_turn_the_phrase_mos_off(tmp_path):
    assert rr._auto_mos(sp.load(_song(tmp_path, judge={"naturalness": False}))) is None
    assert rr._auto_mos(sp.load(_song(tmp_path, search={"mos": "off"}))) is None


def test_a_version_not_numbered_does_not_break_the_report(tmp_path):
    s = sp.load(_song(tmp_path))
    s.work.mkdir()
    (s.work / "report_v3.json").write_text(json.dumps({"notes": {"faults": 1}}), encoding="utf-8")
    (s.work / "report_vfinal.json").write_text("{}", encoding="utf-8")
    (s.work / "report_v12.json").write_text("{}", encoding="utf-8")
    assert [p.name for p in rn.previous_reports(s.work, "v12")] == ["report_vfinal.json", "report_v3.json"]


def test_a_mix_already_at_its_loudness_still_gets_its_ceiling():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((SR * 5, 2)) * 0.05
    x[::SR] = 0.99  # a few peaks over the ceiling
    x = x * 10 ** ((-15 - ms.lufs(x)) / 20)
    y = ms.master(x, -15, -1.0)
    assert 20 * np.log10(ms.true_peak(y)) <= -0.99 and abs(ms.lufs(y) + 15) < 0.2


def test_midi_score_holds_a_vowel_instead_of_resting(tmp_path, monkeypatch):
    monkeypatch.setattr(
        mc, "melody", lambda path, track: (120.0, [(60, 0.0, 1.0), (62, 1.0, 1.0), (64, 2.0, 1.0), (65, 3.0, 1.0)])
    )
    text, _ = mc.score(tmp_path / "x.mid", ["か", "-", "ら"], 0)
    (tmp_path / "s.txt").write_text(text, encoding="utf-8")
    notes = en.read_score(tmp_path / "s.txt")
    assert [n.lyric for n in notes] == ["か", "ー", "ら", "ー"] and all(n.midi is not None for n in notes)


def test_ust_score_reads_a_score_with_a_tempo_line(tmp_path):
    (tmp_path / "s.txt").write_text("tempo: 120\n# note\nら C4 1\n- 0 1\nR 0 .5\nか D4 1\n", encoding="utf-8")
    notes, total = us.read_score(tmp_path / "s.txt")
    assert [n[1] for n in notes] == ["ら", "か"] and notes[1][0] == 2.5 and total == 3.5


# ---------------------------------------------------------------- the logic problems found by reading
from test_runner import StandIn, make_song  # noqa: E402
from test_runner import stubs  # noqa: E402,F401,F811  (a fixture)


def test_a_phrase_the_aligner_could_not_align_is_not_measured_rather_than_half_bad():
    raw = np.full((3, 7), np.nan)
    assert rr.not_aligned(raw, ears=object()) and rr.not_aligned(raw, ears=None)
    raw[1, 1:3] = [0.05, -1.0]  # one note aligned: the others are unknown, not left out
    assert not rr.not_aligned(raw, ears=object())


def test_a_vowel_share_move_works_where_the_voice_had_it_off():
    assert se._with_share(en.Options(vowel_share=None), 0.08).vowel_share == pytest.approx(se.SHARE_START + 0.08)


def test_a_candidates_naturalness_is_shared_out_over_its_notes():
    assert rr.note_costs({"bad": 2.0, "note_bad": [0.5, 0.5]}) == [1.0, 1.0]
    assert rr.note_costs({"bad": 0.5, "note_bad": [0.25, 0.25]}) == [0.25, 0.25]


def test_a_continued_run_still_learns_from_the_phrases_it_had_finished(tmp_path, stubs):
    from hinase_toki.song import corrector as co

    s = make_song(tmp_path)
    rr.build(s, "v1", **stubs)
    f = co.data_file(rr.voice_fp(s))
    n = len(np.load(f)["X"])
    f.unlink()  # as if the first run had stopped before writing its data
    voiced = StandIn.voiced
    rr.build(s, "v2", **stubs)
    assert StandIn.voiced == voiced and len(np.load(f)["X"]) == n > 0


def test_cover_run_says_when_there_is_no_band(tmp_path, stubs):
    s = make_song(tmp_path)
    s.midi = None
    with pytest.raises(SystemExit, match="no 'midi'"):
        rr.build(s, "v1", **stubs)


def test_ingest_learns_the_voice_not_the_corrections_it_was_given(tmp_path, monkeypatch):
    from hinase_toki.song import corrector as co
    from hinase_toki.song import judge as jd
    from test_corrector import read
    from test_cover import tone

    rows = [("か", "A4", 1, "cents=-30"), ("ら", "B4", 1, "br=-6"), ("さ", "A4", 1, ""), ("な", "A4", 1, "")]
    score = "".join(f"{a} {b} {c} {d}\n" for a, b, c, d in rows)
    (tmp_path / "s.txt").write_text(score, encoding="utf-8")
    wav = tmp_path / "a1.wav"
    from hinase_toki._audio import write_wav

    write_wav(
        wav, tone(jd.sung_notes(en.read_score(tmp_path / "s.txt"), 0.5), 3), SR
    )  # sung on the notes, cents ignored
    X, Y = co.take_rows(wav, {"score": score, "tempo": 120}, read)
    assert len(X) == 3 and Y[0, 0] == pytest.approx(0.3, abs=0.05)  # asked 30 cents flat, sang it in tune: .3 sharp


def test_band_mix_numbers_tracks_as_the_song_yaml_does(tmp_path):
    import mido
    from hinase_toki.song import band_mix as bm
    from hinase_toki.song._midi import MidiFile

    one = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=400000, time=0)])
    for ch, note in ((0, 60), (3, 72)):
        tr += [
            mido.Message("note_on", channel=ch, note=note, velocity=90, time=0),
            mido.Message("note_off", channel=ch, note=note, velocity=0, time=480),
        ]
    one.tracks.append(tr)
    one.save(str(tmp_path / "one.mid"))
    out = bm.by_track(tmp_path / "one.mid", tmp_path / "split.mid")
    notes = [[m.note for m in t if m.type == "note_on"] for t in mido.MidiFile(str(out)).tracks]
    assert notes == [[60], [72]] and len(MidiFile(out).tracks) == 2 and MidiFile(out).bpm == pytest.approx(150)
    two = tmp_path / "two.mid"
    mido.MidiFile(str(out)).save(str(two))
    assert bm.by_track(two, tmp_path / "x.mid") == two  # already one instrument per track
