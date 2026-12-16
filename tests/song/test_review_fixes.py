"""Regression tests for the bugs found in the 2026-11-30 code review."""

import json

import numpy as np
import pytest
import yaml

from hinase_toki.song import compare as cp
from hinase_toki.song import reference as rf
from hinase_toki.song import run as rn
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


def test_ab_phrases_are_spread_over_the_song():
    a = {"spans": [[i * 10, i * 10 + 5] for i in range(40)], "listen_here": []}
    got = cp.phrases_to_hear(a, a, 8)
    assert len(got) == 8 and got[0] == 0 and got[-1] == 39


def _song(tmp_path, **extra):
    (tmp_path / "s.txt").write_text("ら C4 1\n", encoding="utf-8")
    (tmp_path / "song.yaml").write_text(yaml.safe_dump({"score": "s.txt", "tempo": 120, **extra}), encoding="utf-8")
    return tmp_path / "song.yaml"


def test_tidy_true_is_the_defaults(tmp_path):
    assert sp.load(_song(tmp_path, tidy=True)).tidy == sp.TIDY


def test_a_song_written_for_the_removed_phrase_search_still_loads(tmp_path, caplog):
    """search:, workers: and budget_minutes: were `toki song run`'s; a song.yaml that has them sings with toki song."""
    with caplog.at_level("WARNING", logger="hinase_toki"):
        s = sp.load(_song(tmp_path, search={"k": 8}, workers=2, budget_minutes=10))
    assert not hasattr(s, "search") and "search" in caplog.text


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
