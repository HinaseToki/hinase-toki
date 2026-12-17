"""toki check: a take measured against its score, frame by frame."""

import numpy as np

import hinase_toki as toki
from hinase_toki._audio import SR
from hinase_toki.song import audit as au


def _tone(midi, seconds, level=0.3):
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    return (level * (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t))).astype(np.float32)


def _put(y, at, tone):
    a = int(at * SR)
    y[a : a + len(tone)] = tone


def _score():
    N = toki.Note
    return toki.Score(
        [N("あ", 69, 2), N.rest(2), N.breath(1), N("い", 72, 2), N("う", 67, 2)], 120
    )  # 0-1 s, rest, breath 2-2.5, 2.5-3.5, 3.5-4.5


def test_a_clean_take_has_no_faults():
    y = np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])
    rep = au.audit(y, _score())
    assert (
        rep["squeaks"] == [] and rep["leaks"] == [] and rep["sung_breaths"] == [] and rep["notes"]["over_semitone"] == 0
    )


def test_squeak_leak_and_sung_breath_are_found_where_they_are():
    y = np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])
    _put(y, 2.8, _tone(79, 0.2))  # a fifth up inside い
    _put(y, 1.4, _tone(60, 0.3))  # sound in the rest
    _put(y, 2.0, _tone(71, 0.5))  # the breath sung
    rep = au.audit(y, _score())
    assert [round(s["at"], 1) for s in rep["squeaks"]] == [2.8] and rep["squeaks"][0]["note"] == "い 72"
    assert len(rep["leaks"]) == 1 and 1.3 < rep["leaks"][0]["at"] < 1.6
    assert [s["at"] for s in rep["sung_breaths"]] == [2.0]
    assert au.troubles(rep, 2.0, 4.5) == [2.8, 2.0] and au.troubles(rep, 0.0, 1.0) == []
    quiet = au.quiet_rests(y, _score())
    assert np.abs(quiet[int(1.45 * SR) : int(1.65 * SR)]).max() < 1e-3 and np.abs(quiet[: int(0.9 * SR)]).max() > 0.2


def test_mend_keeps_the_take_with_the_least_trouble_and_patch_replaces_only_its_stretch():
    score = _score()
    clean = np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])
    bad = clean.copy()
    _put(bad, 2.8, _tone(79, 0.2))

    class Phrase:
        start, seconds = 2.6, 1.9

    class Song:
        def __init__(self, audio, seed):
            self.audio, self.seed, self.sample_rate = audio, seed, SR
            self.plan = type("Plan", (), {"phrases": [Phrase()]})()

    class Voice:
        asked = []

        def retake(self, song, *, phrase, seed):
            self.asked.append((phrase, seed))
            return Song(clean if seed == 2001 else bad, seed)

        def sing(self, part, seed=1):
            self.part = part
            return Song(clean * 0.5, seed)

    v = Voice()
    said = []
    out = au.mend(v, Song(bad, 1), score, log=said.append)
    assert out.seed == 2001 and v.asked == [(0, 1001), (0, 2001)] and len(said) == 2
    assert au.mend(v, Song(clean, 1), score).seed == 1  # nothing wrong: nothing sung
    patched = au.patch(v, bad, score, 2.4, 3.5, seed=7)
    assert [n.lyric for n in v.part] == ["", "", "", "い", ""]  # only the notes that start in the stretch
    assert np.allclose(patched[: int(2.3 * SR)], bad[: int(2.3 * SR)]) and np.allclose(
        patched[int(3.6 * SR) :], bad[int(3.6 * SR) :]
    )
    assert np.allclose(patched[int(2.7 * SR) : int(3.3 * SR)], clean[int(2.7 * SR) : int(3.3 * SR)] * 0.5)
