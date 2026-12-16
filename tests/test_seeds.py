"""Exports with noise inputs: a phrase's noise comes from (seed, phrase, graph), not from what ran before it."""

import json

import numpy as np

import _en as en
from fakes import StandIn, make_voice_dir


class Inp:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class NoisySession(StandIn):
    """A stand-in whose graphs take `noise` and add it to what they return."""

    def get_inputs(self):
        dims = {"pitch": [1, 1, 64, "n"], "variance": [1, 3, 24, "n"], "acoustic": [1, 1, 128, "n"]}
        return [Inp("noise", dims[self.kind])] if self.kind in dims else []

    def run(self, out, f):
        res = super().run(out, f)
        if "noise" in f and self.kind == "pitch":
            return [res[0] + 0.01 * f["noise"][0, 0, 0][None]]
        return res


def _voice(tmp_path):
    folder = make_voice_dir(tmp_path / "v")
    meta = json.loads((folder / "toki.json").read_text(encoding="utf-8"))
    (folder / "toki.json").write_text(json.dumps({**meta, "noise_inputs": True}), encoding="utf-8")
    return en.Voice(folder, session=NoisySession, seed=3)


def _notes(*rows):
    return [en.Note(lyric, midi, beats) for lyric, midi, beats in rows]


def test_a_phrase_sings_the_same_whatever_ran_before(tmp_path):
    v = _voice(tmp_path)
    song = _notes(("か", 69, 2), ("", None, 2), ("ら", 72, 2), ("", None, 2), ("と", 74, 2))
    whole = en.render(v, song, 120, en.Options(vibrato=False))
    v2 = _voice(tmp_path / "again")
    only3 = en.render(v2, song, 120, en.Options(vibrato=False), only={3})
    assert np.array_equal(whole.phrases[2].pitch, only3.phrases[0].pitch)


def test_noise_keys_differ_by_seed_phrase_and_graph(tmp_path):
    v = _voice(tmp_path)
    a = v.noise("pitch", (1, 1, 4, 8))
    v.phrase = 2
    assert not np.array_equal(a, v.noise("pitch", (1, 1, 4, 8)))
    assert not np.array_equal(v.noise("pitch", (1, 1, 4, 8)), v.noise("acoustic", (1, 1, 4, 8)))
    assert not np.array_equal(v.noise("pitch", (1, 1, 4, 8)), v.with_seed(9).noise("pitch", (1, 1, 4, 8)))


def test_seeds_share_the_loaded_graphs(tmp_path):
    v = _voice(tmp_path)
    assert v.with_seed(9)._sessions is v._sessions


def test_phrases_sung_side_by_side_are_the_same_song(tmp_path):
    import hinase_toki as toki
    from hinase_toki.voice import Voice

    folder = make_voice_dir(tmp_path / "w")
    meta = json.loads((folder / "toki.json").read_text(encoding="utf-8"))
    (folder / "toki.json").write_text(json.dumps({**meta, "noise_inputs": True}), encoding="utf-8")
    voice = Voice(folder, _session=NoisySession)
    rows = [("か", "A4", 2), ("ら", "C5", 2), ("と", "D5", 2), ("か", "E5", 2), ("ら", "G4", 2)]
    notes = [n for lyric, pitch, beats in rows for n in (toki.Note(lyric, pitch, beats), toki.Note.rest(2))]
    score = toki.Score(notes, tempo=120)
    score.phrase_seeds = {1: 9, 3: 4}
    seen = []
    one = voice.sing(score, rules=False)
    many = voice.sing(score, rules=False, workers=4, progress=lambda done, total: seen.append((done, total)))
    assert len(one.phrases) == 5 and np.array_equal(one.audio, many.audio)
    assert all(np.array_equal(a.pitch, b.pitch) for a, b in zip(one.phrases, many.phrases))
    assert seen == [(i, 5) for i in range(1, 6)]


def test_an_export_that_draws_its_own_noise_is_sung_in_order(tmp_path):
    from hinase_toki import plan as _plan

    v = en.Voice(make_voice_dir(tmp_path / "old"), session=StandIn, seed=3)
    assert not v.noise_inputs
    notes = _notes(("か", 69, 2), ("", None, 2), ("ら", 72, 2))
    p = _plan.make(v, notes, 120, en.Options(), 1, {}, {})
    StandIn.calls = []
    _plan.sing(v, p, workers=4)
    assert [k for k, _ in StandIn.calls] == ["acoustic", "vocoder", "acoustic", "vocoder"]
