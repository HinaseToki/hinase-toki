"""mix.profile: the mix shaped and mastered toward a profile; without it, the mix as ever."""

import json
from pathlib import Path

import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song import judge as jd
from hinase_toki.song import master as ms
from hinase_toki.song import mix as mx
from hinase_toki.song import mix_profile as mp
from hinase_toki.song import profile as pf
from hinase_toki.song import spec as sp

from mix_signal import fingerprint, signal

GOLDEN = Path(__file__).parent / "golden"
ON = {**sp.MIX, "profile": "band"}


@pytest.fixture(scope="module")
def mixes():
    v, L, R = signal()
    return v, L, R, mx.mix(v, L, R, dict(sp.MIX)), mx.mix(v, L, R, dict(ON))


def test_without_a_profile_the_mix_is_the_golden_one(mixes):
    want = json.loads((GOLDEN / "mix_default.json").read_text())
    got = fingerprint(mixes[3])
    assert got["lufs"] == pytest.approx(want["lufs"], abs=0.02) and got["mid"] == pytest.approx(want["mid"], abs=0.05)
    assert sp.MIX["profile"] is None


def test_the_profile_mix_is_closer_to_the_profile(mixes):
    want = pf.load("band")
    upper = tuple(f"side {c:g} Hz" for c in pf.CENTRES if c >= 250)  # under that the band is brought to the middle
    far = lambda st: sum(abs(r["diff"]) for r in pf.compare(pf.measure(st), want) if r["what"] in upper)
    assert far(mixes[4]) < far(mixes[3])
    low = lambda st: pf.measure(st).side[pf.CENTRES.index(63)]
    assert low(mixes[4]) < low(mixes[3]) - 10  # the bottom is in the middle now


def test_the_profile_mix_keeps_the_ceiling_and_its_loudness(mixes):
    assert ms.lufs(mixes[4]) == pytest.approx(-12.0, abs=0.5)
    assert ms.true_peak(mixes[4]) <= 10 ** (-1 / 20) + 1e-3
    assert np.isfinite(mixes[4]).all() and mixes[4].shape == mixes[3].shape


def test_the_voice_stays_in_the_centre():
    v, L, _ = signal(4.0)
    st = mx.mix(v, np.zeros_like(L), np.zeros_like(L), {**ON, "plate": 0.0, "echo": None})
    assert np.allclose(st[:, 0], st[:, 1], atol=1e-3) and np.abs(st).max() > 0.05


def test_the_voice_is_as_clear_as_in_the_plain_mix(mixes):
    v, L = mixes[0], mixes[1]
    clean = mx.voice_chain(np.pad(v, (0, len(L) - len(v))))
    assert jd.clarity(clean, mixes[4].mean(1), SR) >= jd.clarity(clean, mixes[3].mean(1), SR) - 0.03


def test_the_echo_follows_the_beat():
    v, L, R = signal(4.0)
    quiet = np.zeros_like(L)
    dry = mp.mix(v, quiet, quiet, {**ON, "plate": 0.0, "echo": None}, beat=0.5)
    wet = mp.mix(v, quiet, quiet, {**ON, "plate": 0.0, "echo": -12.0}, beat=0.5)
    none = mp.mix(v, quiet, quiet, {**ON, "plate": 0.0, "echo": -12.0})  # no beat known: no echo
    assert not np.allclose(dry, wet, atol=1e-3) and np.allclose(dry, none, atol=1e-6)


def test_stems_are_mixed_when_given():
    v, L, R = signal(4.0)
    rng = np.random.default_rng(5)
    drums = (0.2 * rng.standard_normal(len(L)).astype(np.float32),) * 2
    bass = (0.2 * np.sin(2 * np.pi * 55 * np.arange(len(L)) / SR).astype(np.float32), np.zeros(len(L), np.float32))
    plain = mp.mix(v, L, R, dict(ON))
    st = mp.mix(v, L, R, dict(ON), stems={"drums": drums, "bass": bass, "keys": (L, R)})
    assert np.isfinite(st).all() and not np.allclose(st, plain, atol=1e-3)
    assert pf.measure(st).side[pf.CENTRES.index(63)] < -30  # a bass on one side only ends in the middle
    short = mp.mix(
        v, L, R, dict(ON), stems={"drums": (drums[0][:1000], drums[1][:1000])}
    )  # a stem shorter than the song
    assert short.shape == plain.shape


def test_mix_clear_lowers_the_band_on_the_profile_path_too():
    v, L, R = signal(4.0)
    st, down, clear = mx.mix_clear(v, 4 * L, 4 * R, {**ON, "clarity": 0.99, "band_floor": -2.0})
    assert down == -2.0 and np.isfinite(st).all()


def _song(tmp_path, mix):
    (tmp_path / "song.yaml").write_text(
        f"name: t\nscore: s.txt\ntempo: 120\nmix: {mix}\nband: {{source: audio, audio: b.wav}}\n"
    )
    return tmp_path / "song.yaml"


def test_a_loudness_over_minus_ten_is_refused(tmp_path):
    with pytest.raises(ValueError, match="profile_loudness"):
        sp.load(_song(tmp_path, "{profile: band, profile_loudness: -8}"))
    assert sp.load(_song(tmp_path, "{profile: band, profile_loudness: -10}")).mix["profile_loudness"] == -10


def test_a_profile_that_is_not_there_is_said_before_singing(tmp_path):
    missing = sp.load(_song(tmp_path, "{profile: mine.json}")).missing()
    assert any(m.startswith("mix.profile: no file") and "mine.json" in m for m in missing)
    assert any("mix.profile" in m and "nope" in m for m in sp.load(_song(tmp_path, "{profile: nope}")).missing())
    assert not any("mix.profile" in m for m in sp.load(_song(tmp_path, "{profile: band}")).missing())


def test_a_broken_profile_json_names_its_file(tmp_path):
    (tmp_path / "mine.json").write_text("{", encoding="utf-8")
    missing = sp.load(_song(tmp_path, "{profile: mine.json}")).missing()
    assert any("mix.profile" in m and "mine.json" in m and "not a profile" in m for m in missing)


def test_a_profile_next_to_the_song_is_found(tmp_path):
    pf.save(pf.load("band"), tmp_path / "mine.json")
    s = sp.load(_song(tmp_path, "{profile: mine.json}"))
    assert not any("mix.profile" in m for m in s.missing()) and pf.load(s.mix["profile"]).lufs == -12.0
