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


def test_the_noise_mask_is_that_of_the_frames_own_pitch_however_the_pitch_moves():
    """What a moving pitch does to the split is the caller's to weigh (`stability`): the mask of a frame on the
    flank of a vibrato is the mask of a held note at that pitch, so the breath between the harmonics is all
    there."""
    step = SR / _hn.NFFT
    f = np.arange(_hn.NFFT // 2 + 1) * step
    hz = 300.0 + 6.0 * np.arange(10)  # 6 Hz a frame
    row = _hn.noise_mask(hz)[5]
    assert np.array_equal(row, _hn.noise_mask(np.full(10, hz[5]))[5])
    off = np.abs(f - hz[5] * np.maximum(1, np.round(f / hz[5])))
    assert not row[off <= 2 * step].any() and row[off >= 3 * step].all()
    assert row[(f > 2000) & (f < 8000)].mean() > 0.6  # most of what lies from 2 to 8 kHz at this pitch
    assert _hn.noise_mask(np.zeros(0)).shape == (0, _hn.NFFT // 2 + 1)


@pytest.mark.parametrize("f0", [110.0, 150.0, 165.0, 175.0, 196.0, 220.0, 300.0, 600.0])
def test_the_noise_mask_takes_a_narrower_lobe_where_the_harmonics_stand_close(f0):
    step = SR / _hn.NFFT
    f = np.arange(_hn.NFFT // 2 + 1) * step
    row = _hn.noise_mask(np.full(3, f0))[1]
    off = np.abs(f - f0 * np.maximum(1, np.round(f / f0)))
    lobe = min(2.0, max(1.0, 0.35 * f0 / step - 1.57))  # bins either side that are the harmonic
    assert not row[off <= lobe * step].any() and row[off >= (lobe + 1.0) * step].all()
    assert not row[off <= step].any()  # the bin a harmonic is in and the one beside it: never noise
    if f0 >= 150.0:  # what a measure of the noise between the harmonics takes is noise in full
        assert row[off > 0.35 * f0].all() and row[off > 0.35 * f0].size > 100
    if f0 >= 220.0:
        assert lobe == 2.0
    assert _hn.noise_mask(np.full(3, 110.0))[1].max() == 1.0 and _hn.LOBE == (1.0, 2.0)


def _vowel_with_vibrato(f0, cents, rate=5.5, seconds=0.7):
    """As `_vowel`, its pitch moving `cents` either way: (wav, f0 per frame, read at each frame's middle)."""
    n = int(seconds * SR)
    hz = f0 * 2 ** (cents / 1200 * np.sin(2 * np.pi * rate * np.arange(n) / SR))
    phase = 2 * np.pi * np.cumsum(hz) / SR
    y = sum(_formants(k * hz) * np.sin(k * phase + k * k) for k in range(1, int(15000 / (1.07 * f0)) + 1))
    return 0.05 * y, hz[HOP // 2 :: HOP][: n // HOP]


@pytest.mark.parametrize("f0", [180.0, 233.1, 330.0, 520.0, 700.0])
@pytest.mark.parametrize(("cents", "within"), [(0.0, 0.5), (50.0, 1.0), (100.0, 1.5)])
def test_the_envelope_of_a_note_with_vibrato_is_not_read_low(f0, cents, within):
    """A harmonic that moves inside the window has a lower top and the same energy. Every harmonic under 5 kHz
    is read at its own level in every frame, on the flanks as on the crests."""
    y, hz = _vowel_with_vibrato(f0, cents)
    frames = len(hz)
    env = _hn.harmonic_envelope(np.abs(_hn._stft(y, frames)), hz)
    step = SR / _hn.NFFT
    top = 0.05 * _hn.NFFT / 4  # the top of a steady sine of level 1 under the window
    worst = 0.0
    for t in range(8, frames - 8):
        at = np.arange(1, int(5000 / hz[t]) + 1) * hz[t]
        got = 20 * np.log10(np.interp(at / step, np.arange(env.shape[1]), env[t]) / top)
        worst = max(worst, float(np.abs(got - 20 * np.log10(_formants(at))).max()))
    assert worst < within


def test_the_envelope_reads_a_pitch_that_is_no_pitch_without_harm():
    rng = np.random.default_rng(3)
    mag = np.abs(_hn._stft(rng.standard_normal(8 * HOP), 8))
    odd = np.array([1e-7, 1e-3, 0.5, np.nan, np.inf, -5.0, 220.0, 220.0])
    env = _hn.harmonic_envelope(mag, odd)
    assert env.shape == mag.shape and np.isfinite(env).all() and (env > 0).all()
    assert np.array_equal(env[3:6], _hn._smooth(mag, 15)[3:6])  # not a pitch: as unvoiced
    assert np.array_equal(env[0], _hn.harmonic_envelope(mag, np.where(odd == 1e-7, 1.0, odd))[0])  # under 1 Hz: 1 Hz


def test_the_envelope_reads_the_harmonics_up_to_16_khz():
    """A voice with a peak at 12 kHz: the envelope has it, and is held flat from the last harmonic under 16 kHz."""
    f0 = 500.0
    t = np.arange(int(0.5 * SR)) / SR
    level = lambda k: 1.0 + 9.0 * np.exp(-0.5 * ((k * f0 - 12000.0) / 800.0) ** 2)  # noqa: E731
    y = 0.01 * sum(level(k) * np.sin(2 * np.pi * k * f0 * t + k * k) for k in range(1, 40))
    frames = len(y) // HOP
    env = 20 * np.log10(_hn.harmonic_envelope(np.abs(_hn._stft(y, frames)), np.full(frames, f0))[frames // 2])
    at = lambda hz: int(round(hz / (SR / _hn.NFFT)))  # noqa: E731
    assert _hn.ENVELOPE_TOP == 16000.0
    assert env[at(12000.0)] - env[at(6000.0)] == pytest.approx(20.0, abs=0.5)
    assert env[at(15000.0)] - env[at(6000.0)] == pytest.approx(0.0, abs=0.5)
    assert np.allclose(env[at(15500.0) :], env[at(15500.0)])  # 31 x 500 Hz is the last one read


# ---------------------------------------------------------------- frames that follow a pitch that moves
def _sung(f0, cents, rate=5.5, frames=100, top=16000.0):
    """A voice without breath, its pitch moving `cents` either way: (wav, f0 per frame, read at its middle)."""
    n = frames * HOP
    hz = f0 * 2 ** (cents / 1200 * np.sin(2 * np.pi * rate * np.arange(n) / SR))
    phase = 2 * np.pi * np.cumsum(hz) / SR
    y = 0.05 * sum(np.sin(k * phase) / k**1.2 for k in range(1, int(top / (1.1 * f0))))
    return y, hz[HOP // 2 :: HOP][:frames]


def test_a_phrase_whose_pitch_stands_still_has_the_plain_spectrum_and_comes_back_the_plain_way():
    y, f0 = _sung(220.0, 0.0, frames=40)
    f0[:6] = 0.0
    spec, follow = _hn._stft_following(y, f0, 40)
    assert len(follow.frames) == 0 and np.array_equal(spec, _hn._stft(y, 40))
    assert np.array_equal(_hn._istft_following(spec * 0.5, len(y), follow), _hn._istft(spec * 0.5, len(y)))
    for none in (np.zeros(40), np.full(40, np.nan), np.full(40, np.inf), -np.ones(40)):  # no pitch: nothing to follow
        spec, follow = _hn._stft_following(y, none, 40)
        assert len(follow.frames) == 0 and np.array_equal(spec, _hn._stft(y, 40))
    assert len(_hn.Follow(np.zeros(0), 0, 0).frames) == 0 and len(_hn.Follow(np.full(1, 220.0), 1, HOP).frames) == 0


def test_which_frames_follow_their_pitch():
    """Those whose window (two frames either side) sees voiced frames only and a step of 0.02 to 1 semitone."""
    semis = np.r_[np.zeros(10), 0.1 * np.arange(1, 11), np.full(10, 1.0), 1.0 + 1.5 * np.arange(1, 6), np.full(15, 8.5)]
    semis[36:] += 0.1 * np.arange(1, 15)
    f0 = 220.0 * 2 ** (semis / 12)
    f0[45:] = 0.0
    got = set(_hn.Follow(f0, len(f0), len(f0) * HOP).frames.tolist())
    assert got == set(range(8, 21)) | set(range(36, 43))
    #   0-7 and 21-27: held; 28-35: within two frames of a step of 1.5 semitones; 43, 44: beside unvoiced frames
    assert _hn.FOLLOW == (0.02, 1.0)


@pytest.mark.parametrize(("f0", "cents", "left"), [(220.0, 50.0, 0.002), (146.8, 50.0, 0.02), (330.0, 100.0, 0.005)])
def test_a_frame_that_follows_its_pitch_has_harmonics_as_narrow_as_a_held_notes(f0, cents, left):
    """How much of a breathless voice's 4 to 16 kHz lies in the bins the noise mask calls noise: on a vibrato a
    twentieth and more in the plain spectrum, next to nothing where the frames follow the pitch, as on a held
    note. And the harmonics stand where the frame's own pitch puts them."""
    y, hz = _sung(f0, cents)
    frames = len(hz)
    mask = _hn.noise_mask(hz)[10:-10] ** 2
    f = np.arange(_hn.NFFT // 2 + 1) * SR / _hn.NFFT
    band = (f > 4000) & (f < 16000)
    share = (
        lambda spec: float(  # noqa: E731
            (np.abs(spec[10:-10]) ** 2 * mask)[:, band].sum() / (np.abs(spec[10:-10]) ** 2)[:, band].sum()
        )
    )
    spec, follow = _hn._stft_following(y, hz, frames)
    assert len(follow.frames) >= frames - 8
    assert share(_hn._stft(y, frames)) > 0.05 and share(spec) < left
    t = int(np.argmax(np.abs(np.gradient(hz))[10:-10])) + 10  # where the pitch moves most
    row = np.abs(spec[t])
    for k in (1, 5, 20):
        at = int(round(k * hz[t] / (SR / _hn.NFFT)))
        assert abs(int(np.argmax(row[at - 4 : at + 5])) - 4) <= 1


@pytest.mark.parametrize(("f0", "cents", "rate"), [(220.0, 50.0, 5.5), (146.8, 100.0, 6.0), (440.0, 150.0, 6.5)])
def test_a_spectrum_that_follows_the_pitch_comes_back_as_the_samples_that_went_in(f0, cents, rate):
    y, hz = _sung(f0, cents, rate)
    frames = len(hz)
    rng = np.random.default_rng(2)
    hiss = np.convolve(rng.standard_normal(len(y)), np.hanning(5) / 2, "same") * 0.01  # breath, little over 16 kHz
    inner = slice(2 * _hn.NFFT, -2 * _hn.NFFT)
    for x in (y, y + hiss):
        spec, follow = _hn._stft_following(x, hz, frames)
        back = _hn._istft_following(spec, len(x), follow)
        assert back.shape == x.shape
        assert np.mean((back - x)[inner] ** 2) < 1e-3**2 * np.mean(x[inner] ** 2)  # 60 dB under it
        half = _hn._istft_following(spec * 0.5, len(x), follow)  # what is made of it is put back as a whole
        assert np.mean((half - 0.5 * x)[inner] ** 2) < 1e-3**2 * np.mean(x[inner] ** 2)


def test_reading_between_samples():
    t = np.arange(400)
    rows = np.stack([np.sin(2 * np.pi * 0.05 * t), np.cos(2 * np.pi * 0.31 * t)])  # 2.2 and 13.7 kHz
    at = np.stack([np.linspace(20.0, 380.0, 777), np.linspace(380.0, 20.0, 777)])
    got = _hn._read(rows, at)
    assert np.abs(got[0] - np.sin(2 * np.pi * 0.05 * at[0])).max() < 2e-3
    assert np.abs(got[1] - np.cos(2 * np.pi * 0.31 * at[1])).max() < 5e-3
    assert np.abs(_hn._read(rows, t[None, :] * np.ones((2, 1))) - rows).max() < 1e-12  # at the samples: the samples
    out = _hn._read(rows, np.array([[-50.0, -8.0, 407.0, 1e9], [-1e9, -9.0, 408.0, 500.0]]))
    assert np.array_equal(out, np.zeros((2, 4)))  # outside a row: nothing


def test_a_frame_that_is_not_followed_says_how_far_its_harmonics_are_smeared():
    """`Follow.spread`: the larger of a frame's two steps (semitones) where its window sees a step that asks to be
    followed and the frame is not; nothing on a held pitch, on a followed frame and on an unvoiced one."""
    semis = np.r_[np.zeros(10), 0.1 * np.arange(1, 11), np.full(10, 1.0), 1.0 + 1.5 * np.arange(1, 6), np.full(15, 8.5)]
    semis[36:] += 0.1 * np.arange(1, 15)
    f0 = 220.0 * 2 ** (semis / 12)
    f0[45:] = 0.0
    follow = _hn.Follow(f0, len(f0), len(f0) * HOP)
    assert not follow.spread[follow.frames].any() and not follow.spread[:8].any() and not follow.spread[45:].any()
    assert follow.spread[28] == 0.0  # sees the glide two frames on, and its own pitch is held
    assert follow.spread[29] == pytest.approx(1.5) and follow.spread[31] == pytest.approx(1.5)
    assert follow.spread[34] == pytest.approx(1.5) and follow.spread[35] == pytest.approx(0.1)
    assert follow.spread[43] == pytest.approx(0.1) and follow.spread[44] == pytest.approx(0.1)  # beside unvoiced
    assert len(_hn.Follow(np.zeros(0), 0, 0).spread) == 0 and not _hn.Follow(np.zeros(9), 9, 9 * HOP).spread.any()


def test_the_noise_mask_gives_a_smeared_harmonic_a_lobe_as_wide_as_it_lies():
    f0 = np.full(3, 220.0)
    plain = _hn.noise_mask(f0)
    wide = _hn.noise_mask(f0, np.array([0.0, 0.5, 1.5]))
    assert np.array_equal(wide[0], plain[0]) and (wide <= plain).all()
    step = SR / 2048
    for t, semis in ((1, 0.5), (2, 1.5)):
        for number in (1, 2, 5):  # wider either side by the harmonic's number times what the pitch moves by
            more = number * 220.0 * (2 ** (semis / 12) - 1) / step
            off = np.abs(np.arange(1025) - number * 220.0 / step)
            near = off < 4.0
            assert np.allclose(wide[t, near], np.clip(off[near] - 2.0 - more, 0.0, 1.0), atol=1e-3), (t, number)
        meet = 0.5 * 220.0 / (220.0 * (2 ** (semis / 12) - 1))  # the harmonic whose lobe reaches half way to the next
        assert not wide[t, int(np.ceil(meet + 1) * 220.0 / step) :].any()  # from there no bin is noise
    assert np.array_equal(_hn.noise_mask(np.r_[0.0, 220.0], np.r_[3.0, 0.0])[0], np.ones(1025))  # unvoiced: all


def test_a_pitch_over_all_that_can_sound_is_not_followed():
    frames = 40
    for top in (SR / 2, 1e30, 1e304, 1.7e308):
        f0 = top * np.where(np.arange(frames) % 2 == 0, 1.0, 0.99)
        with np.errstate(all="raise"):
            follow = _hn.Follow(f0, frames, frames * HOP)
        assert len(follow.frames) == 0 and not follow.spread.any()
    f0 = 220.0 * 2 ** (0.3 * np.arange(frames) / 12)  # a pitch that can: followed as before
    assert len(_hn.Follow(f0, frames, frames * HOP).frames) == frames - 4
