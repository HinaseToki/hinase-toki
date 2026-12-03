"""Settings for parts of a song: which phrases a part names, per-phrase options and seeds, the phrase cache, the report."""

import json

import numpy as np
import pytest

from hinase_toki.song import _en as en
from hinase_toki.song import parts as pt
from song_fakes import FakeSession, _fake_voice_dir, _notes

BEAT = 0.5  # 120 BPM
SONG = _notes(
    ("か", 69, 2),
    ("ら", 69, 2),
    ("", None, 2),  # phrase 1: 0-2 s
    ("と", 72, 2),
    ("ぜ", 72, 2),
    ("", None, 2),  # phrase 2: 3-5 s (its breath from 2.65)
    ("か", 74, 2),
    ("ら", 74, 2),
)  # phrase 3: 6-8 s


def test_a_part_names_phrases_by_number_time_bar_or_lyric():
    o = en.Options()
    assert pt.which({"phrases": [2, 9]}, SONG, BEAT, o)[0] == {2}
    assert pt.which({"at": "0:03-0:05"}, SONG, BEAT, o)[0] == {2}
    assert pt.which({"at": [6.5, 7]}, SONG, BEAT, o)[0] == {3}
    assert pt.which({"bars": "2-3"}, SONG, BEAT, o)[0] == {2, 3}  # bar 2 = beats 4-8 = 2-4 s
    assert pt.which({"lyric": "から"}, SONG, BEAT, o)[0] == {1, 3}
    assert pt.which({"lyric": "から", "nth": 2}, SONG, BEAT, o)[0] == {3}
    ks, warn = pt.which({"at": "0:01.9-0:02.4"}, SONG, BEAT, o)
    assert ks == {1} and any("only part" in w for w in warn)
    assert pt.which({"lyric": "ない"}, SONG, BEAT, o)[1]  # not found: a warning
    with pytest.raises(ValueError):
        pt.which({"phrases": [1], "at": "0:01-0:02"}, SONG, BEAT, o)  # one way only
    with pytest.raises(ValueError):
        pt.which({"phrase": [1]}, SONG, BEAT, o)


def test_later_parts_win_and_unknown_settings_are_refused():
    per, _ = pt.resolve(
        [
            {"phrases": [1, 2], "set": {"vibrato": False, "steps": 30}},
            {"lyric": "とぜ", "set": {"steps": 60, "seed": 9}},
        ],
        SONG,
        BEAT,
        en.Options(),
    )
    assert per == {1: {"vibrato": False, "steps": 30}, 2: {"vibrato": False, "steps": 60, "seed": 9}}
    with pytest.raises(ValueError, match="unknown phrase settings"):
        pt.resolve([{"phrases": [1], "set": {"split": 2}}], SONG, BEAT, en.Options())  # split makes the phrases


def test_each_phrase_is_sung_with_its_own_options_and_seed(tmp_path, monkeypatch):
    seeds = []
    monkeypatch.setattr("hinase_toki._voice._set_seed", seeds.append)
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession, seed=1)
    FakeSession.calls = []
    song = en.render(v, SONG, 120, en.Options(steps=20, vibrato=False), per_phrase={2: {"steps": 55, "seed": 7}})
    steps = [int(f["steps"]) for k, f in FakeSession.calls if k == "acoustic"]
    assert steps == [20, 55, 20]
    assert 7 in seeds and v.with_seed(7) is v.with_seed(7) and v.with_seed(7).seed == 7 and v.with_seed(None) is v
    assert song.phrases[1].settings == {"steps": 55, "seed": 7} and song.phrases[0].settings == {}


def test_without_parts_a_song_is_sung_as_before(tmp_path):
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession)
    a = en.render(v, SONG, 120, en.Options(vibrato=False))
    b = en.render(v, SONG, 120, en.Options(vibrato=False), per_phrase={})
    assert np.array_equal(a.audio, b.audio)


def test_only_the_phrases_that_changed_are_sung_again(tmp_path):
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession)
    cache = pt.PhraseCache(tmp_path / "cache")
    first = en.render(v, SONG, 120, en.Options(vibrato=False), cache=cache)
    assert (cache.sung, cache.hits) == (3, 0)
    cache = pt.PhraseCache(tmp_path / "cache")
    again = en.render(v, SONG, 120, en.Options(vibrato=False), per_phrase={2: {"steps": 7}}, cache=cache)
    assert (cache.sung, cache.hits) == (1, 2)
    a, b = int(0 * en.SR), int(2 * en.SR)
    assert np.allclose(first.audio[a:b], again.audio[a:b])


def test_a_note_can_keep_its_pitch_and_its_vowel_share():
    pitch = np.full((1, 60), 69.6, np.float32)  # 60 cents sharp everywhere
    out = en.center_notes(pitch, [30, 30], [69, 69], limit=0.35, limits=[None, 0])
    assert abs(out[0, 15] - 69) < 0.05 and abs(out[0, 45] - 69.6) < 1e-6  # the second note: center=0, left alone
    ph, durs, words = ["SP", "a", "k", "a"], [5, 10, 10, 10], [["SP"], ["a", "k"], ["a"]]
    plain = en.clamp_durations(ph, durs, words, None)
    shared = en.clamp_durations(ph, durs, words, None, [None, 0.8, None])
    assert shared[1] > plain[1] and sum(shared) == sum(plain)


def test_the_report_holds_each_phrases_settings_and_what_changed(tmp_path):
    v = en.Voice(_fake_voice_dir(tmp_path / "v"), session=FakeSession)
    o = en.Options(vibrato=False)
    song = en.render(v, SONG, 120, o, per_phrase={3: {"steps": 9}})
    r1 = pt.report(song, SONG, BEAT, o, {3: {"steps": 9}}, [])
    assert [p["settings"] for p in r1["phrases"]] == [{}, {}, {"steps": 9}] and r1["phrases"][1]["lyrics"] == "とぜ"
    r2 = pt.report(song, SONG, BEAT, o, {3: {"steps": 12}}, ["w"], previous=json.loads(json.dumps(r1)))
    assert r2["phrases"][2]["before"]["settings"] == {"steps": 9} and "before" not in r2["phrases"][0]
    assert r2["warnings"] == ["w"]


def test_song_yaml_parts_reach_the_takes(tmp_path):
    from hinase_toki.song import spec as sp
    from hinase_toki.song import takes as tk

    (tmp_path / "s.txt").write_text("か A4 1\n", encoding="utf-8")
    (tmp_path / "song.yaml").write_text(
        "score: s.txt\ntempo: 120\nbeats_per_bar: 3\nparts:\n  - {at: '0:00-0:01', set: {vibrato: false}}\n",
        encoding="utf-8",
    )
    s = sp.load(tmp_path / "song.yaml")
    assert s.parts == [{"at": "0:00-0:01", "set": {"vibrato": False}}] and s.beats_per_bar == 3
    args = tk.command(dict(s.voice), s.score, 120, tmp_path / "o.wav", 1, parts_file=tmp_path / "parts.json")
    assert args[args.index("--parts") + 1].endswith("parts.json")
    r1 = tk.recipe(dict(s.voice), s.score, 120, 1, parts={"parts": s.parts})
    assert r1 != tk.recipe(dict(s.voice), s.score, 120, 1, parts={"parts": []})  # a changed part sings the take again
    (tmp_path / "bad.yaml").write_text(
        "score: s.txt\ntempo: 120\nparts:\n  - {phrases: [1], set: {loud: 3}}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        sp.load(tmp_path / "bad.yaml")
