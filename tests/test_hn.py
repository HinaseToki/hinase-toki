"""The harmonic split the rough voices and the tone keys share (hinase_toki._hn)."""

import numpy as np
import pytest

from hinase_toki import _hn, _rough
from hinase_toki._audio import HOP, SR

MOVED = (
    "_stft",
    "_istft",
    "harmonic_mask",
    "_smooth",
    "_warp",
    "_shelf",
    "_gain",
    "_per_sample",
    "_frame_power",
    "NFFT",
    "_WIN",
    "_NORM",
)


def _formants(f):
    """A made-up voice's envelope: two formants and a falling tilt (linear magnitude at f Hz)."""
    f = np.asarray(f, float)
    peaks = np.exp(-0.5 * ((f - 800.0) / 250.0) ** 2) + 0.5 * np.exp(-0.5 * ((f - 2900.0) / 400.0) ** 2)
    return (0.02 + peaks) / (1.0 + f / 4000.0)


def _vowel(f0, seconds=0.6):
    t = np.arange(int(seconds * SR)) / SR
    count = int(15000 / f0)
    y = sum(_formants(k * f0) * np.sin(2 * np.pi * k * f0 * t + k * k) for k in range(1, count + 1))
    return 0.05 * y


def test_what_the_rough_voices_used_is_the_same_object_in_both_modules():
    for name in MOVED:
        assert getattr(_rough, name) is getattr(_hn, name), name


def test_the_spectrum_comes_back_as_the_samples_that_went_in():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(40 * HOP)
    back = _hn._istft(_hn._stft(y, 40), len(y))
    assert np.abs(back - y)[_hn.NFFT : -_hn.NFFT].max() < 1e-9


@pytest.mark.parametrize("f0", [180.0, 330.0, 520.0, 700.0])
def test_the_envelope_is_the_formants_at_the_harmonics_and_between_them(f0):
    y = _vowel(f0)
    frames = len(y) // HOP
    mag = np.abs(_hn._stft(y, frames))
    env = _hn.harmonic_envelope(mag, np.full(frames, f0))
    assert env.shape == mag.shape
    step = SR / _hn.NFFT
    mid = 20 * np.log10(env[frames // 2])
    number = np.arange(1, int(8000 / f0))
    at = np.rint(number * f0 / step).astype(int)
    got = mid[at] - mid[at[0]]
    want = 20 * np.log10(_formants(number * f0)) - 20 * np.log10(_formants(f0))
    assert np.abs(got - want).max() < 0.5  # at the harmonics: the envelope itself, wherever they fall between bins
    # between two harmonics it does not fall into the gap, as the 15-bin mean does once f0 passes about 350 Hz
    lo, hi = at[2], at[3]
    between = mid[lo : hi + 1]
    assert between.min() >= min(between[0], between[-1]) - 1e-6
    assert between.max() <= max(between[0], between[-1]) + 1e-6
    if f0 >= 500:
        smooth = 20 * np.log10(_hn._smooth(mag, 15)[frames // 2] + 1e-12)
        assert smooth[lo : hi + 1].max() - smooth[lo : hi + 1].min() > 6.0  # the ripple the new envelope has not


def test_the_envelope_is_flat_under_the_first_harmonic_and_over_the_last_and_smoothed_where_unvoiced():
    f0 = 440.0
    y = _vowel(f0)
    frames = len(y) // HOP
    mag = np.abs(_hn._stft(y, frames))
    hz = np.full(frames, f0)
    hz[:5] = 0.0
    env = _hn.harmonic_envelope(mag, hz)
    step = SR / _hn.NFFT
    first = int(round(f0 / step))
    last = int(round(int(_hn.ENVELOPE_TOP / f0 - 1e-9) * f0 / step))
    row = env[frames // 2]
    assert np.allclose(row[:first], row[first]) and np.allclose(row[last:], row[last])
    assert last * step < _hn.ENVELOPE_TOP
    assert np.allclose(env[:5], _hn._smooth(mag, 15)[:5])
    assert np.isfinite(env).all() and (env >= 0).all()
    silent = _hn.harmonic_envelope(np.zeros((6, _hn.NFFT // 2 + 1)), np.full(6, 300.0))
    assert np.isfinite(silent).all()


def test_stability_is_one_on_a_held_pitch_and_falls_to_nothing_on_a_glide():
    semis = lambda per_frame, n=20: 300.0 * 2 ** (np.arange(n) * per_frame / 12)  # noqa: E731
    assert np.array_equal(_hn.stability(np.full(20, 300.0)), np.ones(20))
    assert np.allclose(_hn.stability(semis(0.3)), 1.0)
    assert np.allclose(_hn.stability(semis(1.0)), 0.0) and np.allclose(_hn.stability(semis(-2.0)), 0.0)
    assert np.allclose(_hn.stability(semis(0.65)), 0.5, atol=1e-6)  # half way between the two
    assert len(_hn.stability(np.zeros(0))) == 0


def test_stability_is_nothing_where_unvoiced_and_a_step_to_an_unvoiced_frame_does_not_count():
    hz = np.r_[np.zeros(3), np.full(6, 300.0), np.zeros(3), np.full(4, 300.0), np.full(4, 400.0)]
    got = _hn.stability(hz)
    assert not got[:3].any() and not got[9:12].any()
    assert np.array_equal(got[3:9], np.ones(6))  # its edges beside unvoiced frames are as steady as its middle
    assert got[15] == 0.0 and got[16] == 0.0 and got[14] == 1.0 and got[17] == 1.0  # the two frames at the jump


def test_the_noise_mask_is_the_bins_clear_of_every_harmonics_lobe():
    step = SR / _hn.NFFT
    f = np.arange(_hn.NFFT // 2 + 1) * step
    hz = np.r_[np.zeros(2), np.full(6, 600.0)]
    got = _hn.noise_mask(hz)
    assert got.shape == (8, _hn.NFFT // 2 + 1) and got.min() >= 0.0 and got.max() <= 1.0
    assert np.array_equal(got[:2], np.ones_like(got[:2]))  # unvoiced: all of it is noise
    off = np.abs(f - 600.0 * np.maximum(1, np.round(f / 600.0)))
    row = got[5]
    assert not row[off <= 2 * step].any() and np.array_equal(row[off >= 3 * step], np.ones((off >= 3 * step).sum()))
    wide = 1.0 - _hn.harmonic_mask(hz)[5]
    assert wide[(f > 6000) & (f < 12000)].max() < 1.0  # what the harmonic mask leaves there is never noise alone
    assert row[(f > 6000) & (f < 12000)].max() == 1.0


def test_the_noise_mask_gives_a_moving_harmonic_the_room_it_moves_in():
    step = SR / _hn.NFFT
    f = np.arange(_hn.NFFT // 2 + 1) * step
    hz = 300.0 + 6.0 * np.arange(10)  # 6 Hz a frame
    row = _hn.noise_mask(hz)[5]
    for number in (2, 10, 20):
        at = number * hz[5]
        near = np.abs(f - at) <= 2 * step + number * 6.0
        assert not row[near].any()
    assert row[np.abs(f - hz[5]) > 3 * step + 6.0][: int(1.4 * hz[5] / step)].max() == 1.0  # around the first: clear
    assert not row[f > 30 * hz[5]].any()  # where the lobes meet (from the 23rd harmonic here) nothing is noise
    assert np.array_equal(_hn.noise_mask(np.full(4, 300.0))[0], _hn.noise_mask(np.full(4, 300.0))[2])
    assert _hn.noise_mask(np.zeros(0)).shape == (0, _hn.NFFT // 2 + 1)
