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
