"""The pieces of the profile mix: width by band, bus compression, saturation, a plate, tone toward a profile."""

import numpy as np
import pytest
from scipy.signal import welch

from hinase_toki._audio import SR
from hinase_toki.song import bus
from hinase_toki.song import profile as pf


def _noise(seconds=4.0, amp=0.1, seed=0, width=0.5):
    rng = np.random.default_rng(seed)
    mid, side = rng.standard_normal(int(seconds * SR)), rng.standard_normal(int(seconds * SR)) * width
    return amp * (mid + side), amp * (mid - side)


def _power(x, lo, hi):
    f, p = welch(x, SR, nperseg=8192)
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() + 1e-30)


def test_nothing_is_on_the_sides_below_120_hz():
    t = np.arange(4 * SR) / SR
    low = 0.3 * np.sin(2 * np.pi * 60 * t)
    L, R = _noise()
    outL, outR = bus.width_by_band(L + low, R - low, pf.load("band"))  # the 60 Hz out of phase: all of it on the sides
    side, mid = (outL - outR) / 2, (outL + outR) / 2
    assert np.allclose(mid, (L + R) / 2, atol=1e-6)
    assert _power(side, 20, 80) < _power((L + low - R + low) / 2, 20, 80) - 40  # the split is at 120 Hz


def test_a_band_moves_toward_the_wanted_width_by_at_most_six_db():
    L, R = _noise(width=0.05)  # sides 26 dB under the middle everywhere: far narrower than wanted
    want = pf.load("band")
    outL, outR = bus.width_by_band(L, R, want)
    before = _power((L - R) / 2, 700, 1500) - _power((L + R) / 2, 700, 1500)
    after = _power((outL - outR) / 2, 700, 1500) - _power((outL + outR) / 2, 700, 1500)
    assert after - before == pytest.approx(6.0, abs=0.5)
    wide = _noise(width=2.0)  # sides 6 dB over the middle: brought down toward the profile, by 6 dB at most
    outL, outR = bus.width_by_band(*wide, want)
    after = _power((outL - outR) / 2, 700, 1500) - _power((outL + outR) / 2, 700, 1500)
    assert after == pytest.approx(0.0, abs=0.7)
    assert np.allclose((outL + outR) / 2, (wide[0] + wide[1]) / 2, atol=1e-6)  # the middle is never touched


def test_the_width_is_measured_against_the_whole_mix_when_given():
    L, R = _noise(width=1.0)  # the band alone: sides as loud as its middle
    want = pf.load("band")
    voice = 4 * np.random.default_rng(9).standard_normal(len(L)) * 0.1  # a loud voice in the middle
    alone = bus.width_by_band(L, R, want)
    in_mix = bus.width_by_band(L, R, want, middle=(L + R) / 2 + voice)
    side = lambda p: _power((p[0] - p[1]) / 2, 700, 1500)
    assert side(in_mix) > side(alone) + 3  # with the voice counted the band may stay wider


def test_the_bands_sum_back_when_no_width_changes():
    L, R = _noise()
    outL, outR = bus.width_by_band(L, R, pf.load("band"), mono_below=0.0, most=0.0)
    assert np.allclose(outL, L, atol=1e-4) and np.allclose(outR, R, atol=1e-4)


def test_a_mono_band_stays_mono():
    L, _ = _noise()
    outL, outR = bus.width_by_band(L, L.copy(), pf.load("band"))
    assert np.isfinite(outL).all() and np.allclose(outL, outR) and np.allclose(outL, L, atol=1e-6)


def test_compress_lowers_the_crest_and_leaves_quiet_alone():
    rng = np.random.default_rng(1)
    x = 0.02 * rng.standard_normal((4 * SR, 2))
    for k in range(8):  # eight loud hits over a quiet bed
        a = int((0.25 + 0.5 * k) * SR)
        x[a : a + 4000] += 0.6 * rng.standard_normal((4000, 2)) * np.exp(-np.arange(4000) / 1500)[:, None]
    y = bus.compress(x, threshold=-20.0, ratio=4.0, attack=0.002, release=0.1)
    assert 20 * np.log10(np.abs(y).max() / np.abs(x).max()) < -8  # the hits come down
    assert np.allclose(y[: SR // 5], x[: SR // 5], atol=1e-6)  # the bed before them does not
    quiet = 0.01 * rng.standard_normal((SR, 2))  # under the threshold: as it was
    assert np.allclose(bus.compress(quiet, threshold=-20.0, ratio=4.0), quiet, atol=1e-6)
    mono = bus.compress(x[:, 0], threshold=-20.0, ratio=4.0)
    assert mono.shape == x[:, 0].shape and np.isfinite(mono).all()
    assert bus.compress(np.zeros((0, 2)), -20.0, 4.0).shape == (0, 2)
    tail = np.concatenate([x, np.zeros((SR, 2))])  # silence after sound: the running level must not go under zero
    assert np.isfinite(bus.compress(tail, threshold=-20.0, ratio=4.0)).all()


def test_parallel_brings_up_what_lies_between_the_hits():
    rng = np.random.default_rng(2)
    x = 0.01 * rng.standard_normal((2 * SR, 2))
    x[SR : SR + 2000] += 0.7 * rng.standard_normal((2000, 2))
    y = bus.parallel(x)
    bed = lambda v: np.sqrt(np.mean(v[: SR // 2] ** 2)) / np.abs(v).max()  # before the hit, against the hit
    assert bed(y) > 2 * bed(x) and np.isfinite(y).all()


def test_saturate_keeps_the_level():
    x = 0.5 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
    y = bus.saturate(x, 6.0)
    rms = lambda v: np.sqrt(np.mean(v**2))
    assert 20 * np.log10(rms(y) / rms(x)) == pytest.approx(0, abs=0.1)
    assert _power(y, 600, 720) > _power(x, 600, 720) + 20  # the third harmonic is there now
    assert np.allclose(bus.saturate(np.zeros(100), 6.0), 0)


def test_plate_is_about_a_second_and_has_no_lows():
    left, right = bus.plate_ir()
    e = np.cumsum(left[::-1] ** 2)[::-1]
    at = lambda s: 10 * np.log10(e[min(len(e) - 1, int(s * SR))] / e[0] + 1e-30)
    assert at(0.5) > -45 and (len(left) <= int(1.3 * SR) or at(1.3) < -60)
    assert _power(left, 20, 150) < _power(left, 20, 20000) - 30
    assert not np.allclose(left, right)


def test_tone_never_lifts_one_to_four_khz():
    L, R = _noise()
    want = pf.load("band")
    outL, outR, gains = bus.tone_toward(L, R, [m - 6 for m in want.mid], want)  # the mix 6 dB short everywhere
    by = dict(zip(pf.CENTRES, gains))
    assert by[1000] == by[2000] == by[4000] == 0
    assert all(by[c] == 4 for c in pf.CENTRES if c not in (1000, 2000, 4000))
    over = bus.tone_toward(L, R, [m + 9 for m in want.mid], want)[2]  # 9 dB too much everywhere: down, 4 dB at most
    assert all(g == -4 for g in over)
    same = bus.tone_toward(L, R, list(want.mid), want)
    assert np.allclose(same[0], L) and all(g == 0 for g in same[2])
