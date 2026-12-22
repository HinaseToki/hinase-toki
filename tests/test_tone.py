"""The tone keys (hinase_toki._tone): each moves its own measure by what is asked, on a made-up voice and on a
short clip of Toki; a phrase that asks nothing, and every consonant, is the samples that came in."""

import re
from pathlib import Path

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _tone, _ust
from hinase_toki._audio import HOP, SR
from hinase_toki._score import Note
from hinase_toki.song import judge

N = toki.Note
FR = 40  # frames per vowel: 464 ms
F0 = 200.0  # its 16th harmonic is the presence bell's top
STEP = SR / 2048
CLIP = Path(__file__).parent / "data" / "voice_clip.npz"


def _phrase(ph, exprs, f0=F0, per=FR, noise=0.002, seed=0, hiss=12):
    """A phrase of phonemes: a vowel is `per` frames of a tone with falling harmonics and a little noise, `s` is
    `hiss` frames of hiss, `SP` 6 of silence. One note per vowel, its consonants before it; an `SP` is a note of its
    own (a rest). `f0`: one pitch, or one per vowel. Returns (wav, f0 per frame, ph, durs, ph_note, notes)."""
    rng = np.random.default_rng(seed)
    pitches = iter(np.broadcast_to(np.asarray(f0, float), (sum(p in "aiueo" for p in ph),)))
    wav, hz, durs, ph_note, k, phase = [], [], [], [], 0, 0.0
    for i, p in enumerate(ph):
        if p in "aiueo":
            pitch = float(next(pitches))
            t = phase + 2 * np.pi * pitch * np.arange(per * HOP) / SR
            phase = float(t[-1] + 2 * np.pi * pitch / SR)
            tone = sum(np.sin(j * t) / j**1.2 for j in range(1, int(17000 / pitch)))
            wav.append(0.05 * tone + noise * rng.standard_normal(per * HOP))
            hz.append(np.full(per, pitch))
            durs.append(per)
        else:
            n = hiss if p == "s" else 6
            wav.append((0.02 if p == "s" else 0.0) * rng.standard_normal(n * HOP))
            hz.append(np.zeros(n))
            durs.append(n)
        ph_note.append(k)
        if (p in "aiueo" or p == "SP") and i + 1 < len(ph):
            k += 1
    notes = [Note("" if ph[ph_note.index(j)] == "SP" else "ら", 57, 1.0, dict(e)) for j, e in enumerate(exprs)]
    assert len(notes) == k + 1
    return np.concatenate(wav).astype(np.float32), np.concatenate(hz), list(ph), durs, ph_note, notes


def _span(durs, j, lo=0.3, hi=0.9):
    """The samples of phoneme j from lo to hi of its length."""
    a, n = sum(durs[:j]) * HOP, durs[j] * HOP
    return slice(int(a + lo * n), int(a + hi * n))


def _db(x):
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20)


def _harmonic(x, hz):
    """The level (dB) of the sine at hz in x, by projection."""
    t = np.arange(len(x)) / SR
    w = np.hanning(len(x))
    return 20 * np.log10(np.abs(np.sum(x * w * np.exp(-2j * np.pi * hz * t))) / np.sum(w) * 2 + 1e-20)


def _between(x, f0, lo, hi):
    """The level (dB) of what lies between the harmonics of f0 from lo to hi Hz."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    off = np.abs(f - f0 * np.round(f / f0))
    return 10 * np.log10(spec[(f >= lo) & (f < hi) & (off > 0.35 * f0)].mean() + 1e-20)


def _band(x, lo, hi):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return 10 * np.log10(spec[(f >= lo) & (f < hi)].mean() + 1e-20)


def _bell(hz, centre=3200.0):
    """The presence bell, written out again: 0 at 1.8 kHz, 1 at 3.2 kHz, 0 at 5.5 kHz (log frequency)."""
    lo, hi = 1800.0 * centre / 3200.0, 5500.0 * centre / 3200.0
    x = (np.log(hz / lo) / np.log(centre / lo)) if hz <= centre else (np.log(hi / hz) / np.log(hi / centre))
    return 0.5 - 0.5 * np.cos(np.pi * float(np.clip(x, 0.0, 1.0)))


def _vibrato(pitch, cents, rate=5.5, frames=120):
    """A held vowel with vibrato, its harmonics and its breath apart: (tone, noise, f0 per frame, read at each
    frame's middle). `cents` either way, `rate` times a second."""
    n = frames * HOP
    hz = pitch * 2 ** (cents / 1200 * np.sin(2 * np.pi * rate * np.arange(n) / SR))
    phase = 2 * np.pi * np.cumsum(hz) / SR
    tone = 0.05 * sum(np.sin(k * phase) / k**1.2 for k in range(1, int(16000 / (1.1 * pitch))))
    return tone, 0.004 * np.random.default_rng(1).standard_normal(n), hz[HOP // 2 :: HOP][:frames]


def _done_to_each(tone, noise, f0, expr):
    """(what was done to the noise, what was done to the tone): at `keep` 1 the keys are a gain per bin, so the
    sum of two sounds comes out as the sum of what each comes out as."""
    args = (f0, ["a"], [len(f0)], [0], [Note("ら", 57, 1.0, dict(expr))])
    alone = _tone.apply(tone, *args, keep=1.0)
    return _tone.apply(tone + noise, *args, keep=1.0) - alone, alone


# ---------------------------------------------------------------- nothing asked, nothing touched
def test_a_phrase_that_asks_nothing_is_not_touched():
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", [{"dyn": 2.0, "tilt": 3.0}, {"pres_hz": 3000.0}])
    assert not _tone.wanted(notes)
    assert _tone.apply(wav, f0, ph, durs, ph_note, notes) is wav
    zero = [Note("ら", 57, 1.0, {"pres": 0.0, "press": 0.0, "asp": 0.0, "sib": 0.0})] * 2
    assert not _tone.wanted(zero) and _tone.apply(wav, f0, ph, durs, ph_note, zero) is wav
    for key in _tone.KEYS_A:
        assert _tone.wanted([*notes, Note("ら", 57, 1.0, {key: -1.0})])
    for key in _tone.KEYS_B:  # the second stage's keys are not made yet
        assert not _tone.wanted([Note("ら", 57, 1.0, {key: 1.0})])


def test_the_type_and_length_that_came_in_come_out_and_a_phrase_too_short_is_left():
    wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"pres": 4.0, "sib": -3.0}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    assert out.dtype == wav.dtype and out.shape == wav.shape and np.isfinite(out).all()
    assert not np.array_equal(out, wav)
    longer = np.r_[wav, np.zeros(700, np.float32)]  # audio a little past the plan's frames
    more = _tone.apply(longer, f0, ph, durs, ph_note, notes)
    assert len(more) == len(longer) and np.array_equal(more[-700:], longer[-700:])
    assert _tone.apply(wav[: 3 * HOP], f0[:3], ["a"], [3], [0], notes) is not None
    assert np.array_equal(_tone.apply(wav[: 3 * HOP], f0[:3], ["a"], [3], [0], notes), wav[: 3 * HOP])


def test_a_vowel_whose_pitch_is_unknown_is_left():
    wav, f0, ph, durs, ph_note, notes = _phrase("aa", [{"pres": 4.0, "press": 4.0, "asp": -6.0}] * 2)
    f0[: durs[0]] = 0.0  # the first vowel: no pitch, so no harmonic split
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    assert np.array_equal(out[: durs[0] * HOP], wav[: durs[0] * HOP])
    assert not np.array_equal(out[_span(durs, 1)], wav[_span(durs, 1)])
    f0[:] = np.nan
    assert np.array_equal(_tone.apply(wav, f0, ph, durs, ph_note, notes), wav)


def test_a_note_whispered_on_purpose_keeps_its_vowel_and_still_takes_sib():
    exprs = [{"pres": 4.0, "asp": -6.0, "sib": -4.0, "voi": -30.0}, {"pres": 4.0, "asp": -6.0, "voi": -3.0}]
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", exprs)
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    first, second = _span(durs, 1, 0.0, 1.0), _span(durs, 3)
    assert np.array_equal(out[first], wav[first]) and not np.array_equal(out[second], wav[second])
    s = _span(durs, 0, 0.15, 0.85)
    assert _band(out[s], 5000, 10000) - _band(wav[s], 5000, 10000) == pytest.approx(-4.0, abs=0.5)


# ---------------------------------------------------------------- each key moves its own measure
@pytest.mark.parametrize("pres", [4.0, 2.0, -3.0])
def test_pres_moves_the_harmonics_around_3_khz_by_what_is_asked(pres):
    wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"pres": pres}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    mid = _span(durs, 1)
    change = lambda k: _harmonic(out[mid], k * F0) - _harmonic(wav[mid], k * F0)  # noqa: E731
    assert change(16) == pytest.approx(pres, abs=0.5)  # 3.2 kHz: all of it
    for k in (12, 14, 20, 24):  # on the bell's flanks: its share
        assert change(k) == pytest.approx(pres * _bell(k * F0), abs=0.5)
    for k in (1, 2, 5, 9, 28, 40):  # under 1.8 kHz and over 5.5 kHz: nothing
        assert change(k) == pytest.approx(0.0, abs=0.1)


def test_pres_hz_moves_the_bell_within_its_range():
    for asked, centre in ((3800.0, 3800.0), (2600.0, 2600.0), (9000.0, 3800.0), (100.0, 2600.0)):
        wav, f0, ph, durs, ph_note, notes = _phrase("a", [{"pres": 4.0, "pres_hz": asked}])
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
        mid = _span(durs, 0)
        for k in (13, 16, 19):
            got = _harmonic(out[mid], k * F0) - _harmonic(wav[mid], k * F0)
            assert got == pytest.approx(4.0 * _bell(k * F0, centre), abs=0.5), (asked, k)


@pytest.mark.parametrize("press", [4.0, -4.0, 2.0])
def test_press_moves_the_first_harmonic_against_the_second_by_what_is_asked(press):
    wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"press": press}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    mid = _span(durs, 1)
    change = lambda k: _harmonic(out[mid], k * F0) - _harmonic(wav[mid], k * F0)  # noqa: E731
    assert change(1) - change(2) == pytest.approx(-press, abs=0.5)  # H1-H2
    assert change(1) == pytest.approx(-0.6 * press, abs=0.3) and change(2) == pytest.approx(0.4 * press, abs=0.3)
    assert change(10) == pytest.approx(0.4 * press, abs=0.3)  # 2 kHz: the upper harmonics with the second
    assert change(27) == pytest.approx(0.4 * press * (7000 - 5400) / 3000, abs=0.3)  # fading from 4 kHz
    assert change(36) == pytest.approx(0.0, abs=0.1)  # 7.2 kHz: none


def test_press_fades_out_on_high_notes_where_it_would_be_a_change_of_volume():
    for pitch, share in ((600.0, 1.0), (750.0, 0.5), (900.0, 0.0), (1000.0, 0.0)):
        wav, f0, ph, durs, ph_note, notes = _phrase("a", [{"press": 4.0}], f0=pitch)
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
        mid = _span(durs, 0)
        got = [_harmonic(out[mid], k * pitch) - _harmonic(wav[mid], k * pitch) for k in (1, 2)]
        assert got[0] - got[1] == pytest.approx(-4.0 * share, abs=0.5), pitch


def test_the_harmonics_move_by_6_db_at_most_whatever_is_asked():
    wav, f0, ph, durs, ph_note, notes = _phrase("a", [{"pres": 9.0, "press": 9.0}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    mid = _span(durs, 0)
    got = [_harmonic(out[mid], k * F0) - _harmonic(wav[mid], k * F0) for k in range(1, 30)]
    assert max(got) == pytest.approx(6.0, abs=0.2) and min(got) >= -6.2
    assert got[15] == pytest.approx(6.0, abs=0.2)  # 9 + 3.6 asked at 3.2 kHz


@pytest.mark.parametrize("asp", [-6.0, -3.0])
def test_asp_under_zero_takes_the_noise_between_the_harmonics_down_and_leaves_them(asp):
    wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"asp": asp}], noise=0.004)
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    mid = _span(durs, 1)
    for lo, hi in ((300, 2000), (2000, 8000), (8000, 14000)):
        assert _between(out[mid], F0, lo, hi) - _between(wav[mid], F0, lo, hi) == pytest.approx(asp, abs=0.5)
    for k in (1, 3, 8, 16):
        assert _harmonic(out[mid], k * F0) == pytest.approx(_harmonic(wav[mid], k * F0), abs=0.1)


@pytest.mark.parametrize("asp", [4.0, 6.0, 15.0])
def test_asp_over_zero_raises_the_voices_own_noise_from_2_to_8_khz_by_6_db_at_most(asp):
    wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"asp": asp}], noise=0.004)
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    mid = _span(durs, 1)
    want = min(asp, 6.0)
    assert _between(out[mid], F0, 2000, 8000) - _between(wav[mid], F0, 2000, 8000) == pytest.approx(want, abs=0.5)
    assert _between(out[mid], F0, 200, 1400) == pytest.approx(_between(wav[mid], F0, 200, 1400), abs=0.3)
    assert _between(out[mid], F0, 10500, 16000) == pytest.approx(_between(wav[mid], F0, 10500, 16000), abs=0.3)
    for k in (1, 8, 16, 30):
        assert _harmonic(out[mid], k * F0) == pytest.approx(_harmonic(wav[mid], k * F0), abs=0.1)


@pytest.mark.parametrize("asp", [-12.0, 6.0])
def test_asp_does_not_move_the_harmonics_of_a_gliding_note(asp):
    """A glide of over a semitone a frame smears the harmonics off their bins; moving 'noise' there would move
    them. The steadiness of the pitch scales what is done down to nothing."""
    frames = 60
    semis = np.r_[np.zeros(20), np.arange(20) * 1.2, np.full(20, 24.0)]
    hz = 220.0 * 2 ** (semis / 12)
    per = np.repeat(hz, HOP)
    phase = 2 * np.pi * np.cumsum(per) / SR
    wav = (0.05 * sum(np.sin(k * phase) / k**1.2 for k in range(1, 20))).astype(np.float32)
    notes = [Note("ら", 57, 1.0, {"asp": asp})]
    out = _tone.apply(wav, hz, ["a"], [frames], [0], notes, keep=1.0)
    glide = slice(24 * HOP, 36 * HOP)
    assert _db(out[glide]) == pytest.approx(_db(wav[glide]), abs=0.1)
    assert _band(out[glide], 2000, 8000) == pytest.approx(_band(wav[glide], 2000, 8000), abs=0.2)
    held = slice(4 * HOP, 16 * HOP)  # before the glide the pitch is steady: there the key is made
    assert not np.array_equal(out[held], wav[held])


def test_asp_is_scaled_by_the_steadiness_of_the_pitch_and_by_nothing_else():
    """What the noise is asked to do, per frame: `asp` times `stability`, on a glide of 0.65 semitones a frame
    (half steady) and on a vibrato of 50 cents either way (steady: all of it, flank or crest)."""
    band = (_tone._F >= 2000) & (_tone._F <= 8000)
    for asp in (-6.0, 6.0):
        glide = 300.0 * 2 ** (np.arange(30) * 0.65 / 12)
        rows = {"pres": np.zeros(30), "press": np.zeros(30), "asp": np.full(30, asp), "pres_hz": np.full(30, 3200.0)}
        assert 20 * np.log10(_tone._vowel_gains(rows, glide)[1][5:25][:, band]) == pytest.approx(0.5 * asp)
        _, _, f0 = _vibrato(220.0, 50.0, frames=30)
        assert _tone.stability(f0).min() == 1.0 and np.abs(np.diff(f0)).max() > 2.0
        assert 20 * np.log10(_tone._vowel_gains(rows, f0)[1][:, band]) == pytest.approx(asp)
    f0 = _vibrato(220.0, 50.0, frames=30)[2]
    assert np.array_equal(_tone.noise_mask(f0)[7], _tone.noise_mask(np.full(30, f0[7]))[7])  # the flank's own pitch


@pytest.mark.parametrize(
    ("pitch", "cents", "rate", "within"),
    [
        (220.0, 30.0, 5.5, 1.0),
        (262.0, 30.0, 5.5, 0.5),
        (262.0, 50.0, 5.5, 1.0),
        (330.0, 50.0, 5.5, 0.5),
        (440.0, 50.0, 5.5, 0.5),
        (196.0, 35.0, 5.2, 1.0),  # the vibrato of a husky style at G3
    ],
)
def test_asp_moves_the_noise_of_a_note_with_vibrato_as_it_does_a_held_one(pitch, cents, rate, within):
    """A vibrato this wide is steady pitch (`stability` 1), so all of `asp` is asked. What comes out between the
    harmonics is within 0.5 dB of it where a harmonic moves less than about two bins a frame, and within 1 dB at
    the lowest pitches and widest vibratos here (the 46 ms window sees the harmonics of four frames at once)."""
    tone, noise, f0 = _vibrato(pitch, cents, rate)
    assert _tone.stability(f0).min() == 1.0
    durs = [len(f0)]
    for asp in (6.0, -6.0):
        hiss, sung = _done_to_each(tone, noise, f0, {"asp": asp})
        got = _noise(hiss, f0, durs, 0, 2000, 8000) - _noise(noise, f0, durs, 0, 2000, 8000)
        assert got == pytest.approx(asp, abs=within), (pitch, cents, asp)
        mid = _span(durs, 0)
        assert _band(sung[mid], 2000, 8000) == pytest.approx(_band(tone[mid], 2000, 8000), abs=0.5)  # the harmonics
        assert _band(sung[mid], 100, 2000) == pytest.approx(_band(tone[mid], 100, 2000), abs=0.05)


def test_asp_on_a_very_wide_vibrato_still_moves_most_of_the_noise():
    """A semitone either way at 6 Hz: the upper harmonics cross each other's places inside one window, and the
    pitch is no longer quite steady. More than half of what is asked is still done."""
    tone, noise, f0 = _vibrato(220.0, 100.0, 6.0)
    assert 0.75 < _tone.stability(f0).min() < 0.9
    for asp in (6.0, -6.0):
        hiss, sung = _done_to_each(tone, noise, f0, {"asp": asp})
        got = _noise(hiss, f0, [len(f0)], 0, 2000, 8000) - _noise(noise, f0, [len(f0)], 0, 2000, 8000)
        assert 0.5 * abs(asp) < abs(got) <= abs(asp) and np.sign(got) == np.sign(asp)
        mid = _span([len(f0)], 0)
        assert _band(sung[mid], 2000, 8000) == pytest.approx(_band(tone[mid], 2000, 8000), abs=1.5)


@pytest.mark.parametrize("pitch", [146.8, 164.8, 174.6, 196.0])
def test_asp_moves_the_noise_of_a_low_note_by_what_is_asked(pitch):
    """D3 to G3, where the harmonics stand seven to nine bins apart."""
    for asp in (6.0, -6.0):
        wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"asp": asp}], f0=pitch, noise=0.004)
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
        mid = _span(durs, 1)
        got = _between(out[mid], pitch, 2000, 8000) - _between(wav[mid], pitch, 2000, 8000)
        assert got == pytest.approx(asp, abs=0.5), (pitch, asp)
        for k in (1, 3, 8, 16):
            assert _harmonic(out[mid], k * pitch) == pytest.approx(_harmonic(wav[mid], k * pitch), abs=0.2)


@pytest.mark.parametrize("sib", [-4.0, 2.0, -9.0])
def test_sib_moves_the_hiss_of_the_sibilants_and_nothing_else(sib):
    wav, f0, ph, durs, ph_note, notes = _phrase(["SP", "s", "a", "s", "a"], [{}, {"sib": sib}, {"sib": sib}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    want = float(np.clip(sib, -6.0, 6.0))
    for j in (1, 3):
        s = _span(durs, j, 0.15, 0.85)
        assert _band(out[s], 5000, 10000) - _band(wav[s], 5000, 10000) == pytest.approx(want, abs=0.5)
        assert _band(out[s], 300, 3500) == pytest.approx(_band(wav[s], 300, 3500), abs=0.2)
        assert _band(out[s], 13000, 20000) == pytest.approx(_band(wav[s], 13000, 20000), abs=0.2)
    for j in (0, 2, 4):  # the rest and the vowels: the samples that came in
        whole = _span(durs, j, 0.0, 1.0)
        assert np.array_equal(out[whole], wav[whole])


def test_sib_takes_every_hissing_consonant_and_no_other():
    assert sorted(_tone.SIBILANTS) == sorted(("s", "sh", "ts", "ch", "z", "j", "f", "h"))
    for p in ("s", "sh", "ts", "ch", "z", "j", "f", "h"):
        assert _tone.curves([p, "a"], [10, 20], [0, 0], [Note("ら", 57, 1.0, {"sib": -3.0})])["sib"][:10].all()
    for p in ("k", "t", "n", "m", "r", "b", "d", "g", "p", "cl", "AP", "SP", "a", "N", "w", "y", "ky", "ry", "hy"):
        assert not _tone.curves([p, "a"], [10, 20], [0, 0], [Note("ら", 57, 1.0, {"sib": -3.0})])["sib"].any()


@pytest.mark.parametrize("hiss", [4, 6, 12])
@pytest.mark.parametrize("sib", [-6.0, 4.0])
def test_a_sibilant_has_all_of_its_sib_whatever_the_note_before_it_asks(hiss, sib):
    """A consonant is the first phoneme of its note. After a rest, a plain note, a note asking the same or one
    asking the opposite, a short s (4 frames, 46 ms) gets what a long one gets, from its first sample on."""
    heard = []
    for exprs, j in (
        ([{}, {"sib": sib}, {}], 1),  # the first s of a phrase, after a rest
        ([{}, {}, {"sib": sib}], 3),  # after a plain note
        ([{}, {"sib": sib}, {"sib": sib}], 3),  # after a note that asks the same
        ([{}, {"sib": -sib}, {"sib": sib}], 3),  # after a note that asks the opposite
    ):
        wav, f0, ph, durs, ph_note, notes = _phrase(["SP", "s", "a", "s", "a"], exprs, hiss=hiss)
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
        s = _span(durs, j, 0.0, 1.0)
        assert _band(out[s], 5000, 10000) - _band(wav[s], 5000, 10000) == pytest.approx(sib, abs=0.5), (exprs, hiss)
        frames = slice(sum(durs[:j]), sum(durs[: j + 1]))
        assert _tone.curves(ph, durs, ph_note, notes)["sib"][frames] == pytest.approx(sib)  # from its first frame
        if j == 3:
            heard.append(out[s].astype(np.float64))
    assert np.abs(heard[0] - heard[1]).max() < 1e-6 and np.abs(heard[0] - heard[2]).max() < 1e-6  # the same samples


def test_sib_comes_in_over_5_ms_inside_the_consonant():
    wav, f0, ph, durs, ph_note, notes = _phrase(["a", "s", "a"], [{}, {"sib": -6.0}])
    moved = (_tone.apply(wav, f0, ph, durs, ph_note, notes) - wav).astype(np.float64)
    a, b = durs[0] * HOP, (durs[0] + durs[1]) * HOP
    assert not moved[:a].any() and not moved[b:].any()
    rms = lambda x: float(np.sqrt(np.mean(x**2)))  # noqa: E731
    full = rms(moved[a + 4 * HOP : b - 4 * HOP])
    ease = int(0.005 * SR)
    assert full > 1e-3
    assert rms(moved[a : a + 20]) < 0.1 * full and rms(moved[b - 20 : b]) < 0.1 * full  # no step at either edge
    assert rms(moved[a : a + ease // 2]) < 0.4 * full < rms(moved[a + ease // 2 : a + ease])  # rising
    assert rms(moved[a + ease : a + 2 * ease]) > 0.8 * full and rms(moved[b - 2 * ease : b - ease]) > 0.8 * full


# ---------------------------------------------------------------- consonants, loudness, seams
def test_vowel_keys_leave_every_consonant_breath_and_rest_as_sung():
    exprs = [{}, {"pres": 4.0, "press": 4.0, "asp": -6.0}, {"pres": -4.0, "press": -3.0, "asp": 5.0}, {}]
    wav, f0, ph, durs, ph_note, notes = _phrase(["SP", "s", "a", "s", "a", "SP"], exprs)
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    for j in (0, 1, 3, 5):
        whole = _span(durs, j, 0.0, 1.0)
        assert np.array_equal(out[whole], wav[whole]), ph[j]
    for j in (1, 3):  # sibilance: within 0.5 dB asked; here not one sample moved
        s = _span(durs, j, 0.0, 1.0)
        assert _band(out[s], 5000, 10000) == pytest.approx(_band(wav[s], 5000, 10000), abs=1e-9)
    assert not np.array_equal(out[_span(durs, 2)], wav[_span(durs, 2)])
    edge = sum(durs[:2]) * HOP  # the change comes in over 8 ms inside the vowel: no step at its first sample
    assert abs(float(out[edge]) - float(wav[edge])) < 1e-4
    assert np.abs(out - wav)[edge : edge + 40].max() < 0.1 * np.abs(out - wav)[edge + 400 : edge + 800].max()


@pytest.mark.parametrize(
    "expr", [{"pres": 4.0}, {"press": 4.0}, {"pres": 4.0, "press": 4.0}, {"pres": -4.0, "press": -4.0, "asp": 6.0}]
)
def test_a_note_is_as_loud_as_it_was_sung_unless_some_of_the_change_is_kept(expr):
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", [expr, {}])
    mid = _span(durs, 1)
    change = {}
    for keep in (0.0, 0.5, 1.0):
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=keep)
        change[keep] = _db(out[mid]) - _db(wav[mid])
    assert abs(change[0.0]) < 0.5 and abs(change[0.0]) < 0.1  # within 0.5 dB asked
    if "press" in expr:
        assert abs(change[1.0]) > 0.25  # what the keys alone do to the level
    assert change[0.5] == pytest.approx(0.5 * change[1.0], abs=0.1)
    assert np.array_equal(
        _tone.apply(wav, f0, ph, durs, ph_note, notes), _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=-3.0)
    )  # keep is a share: under 0 is 0


def test_the_level_is_brought_back_by_6_db_at_most():
    """A vowel that is nearly all breath, high (so that most of its bins are noise), with all of it taken down:
    without the key it falls by more than 7 dB, and 6 dB of that come back."""
    wav, f0, ph, durs, ph_note, notes = _phrase("a", [{"asp": -12.0}], f0=1000.0, noise=0.3)
    mid = _span(durs, 0)
    change = {k: _db(_tone.apply(wav, f0, ph, durs, ph_note, notes, keep=k)[mid]) - _db(wav[mid]) for k in (0.0, 1.0)}
    assert change[1.0] < -7.0
    assert change[0.0] == pytest.approx(change[1.0] + 6.0, abs=0.05)


def test_the_keys_measures_hold_under_the_level_brought_back():
    wav, f0, ph, durs, ph_note, notes = _phrase("a", [{"pres": 4.0, "press": 4.0}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=0.0)
    mid = _span(durs, 0)
    change = lambda k: _harmonic(out[mid], k * F0) - _harmonic(wav[mid], k * F0)  # noqa: E731
    assert change(1) - change(2) == pytest.approx(-4.0, abs=0.5)  # a gain on the whole note moves neither measure
    assert change(16) - change(2) == pytest.approx(4.0, abs=0.5)


def test_a_key_that_changes_between_two_notes_makes_no_click():
    exprs = [
        {"pres": 4.0, "press": 4.0, "asp": -6.0},
        {"pres": -4.0, "press": -4.0, "asp": 6.0},
        {},
        {"pres": 4.0, "pres_hz": 3800.0, "sib": -4.0},
        {"press": -4.0, "sib": 2.0},
    ]
    wav, f0, ph, durs, ph_note, notes = _phrase(["a", "i", "u", "e", "s", "o"], exprs, f0=[220, 220, 262, 262, 330])
    for keep in (0.0, 1.0):
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=keep)
        assert judge.clicks(out.astype(np.float64), SR) == 0 and judge.clicks(wav.astype(np.float64), SR) == 0
        jump = lambda y: np.abs(np.diff(y.astype(np.float64), 2))  # noqa: E731
        for j in range(1, len(ph)):  # around every seam: no sample jumps more than the sung audio's own
            a = sum(durs[:j]) * HOP
            assert jump(out)[a - 2 * HOP : a + 2 * HOP].max() < 1.6 * jump(wav)[a - 2 * HOP : a + 2 * HOP].max() + 2e-3
        moved = np.abs(out.astype(np.float64) - wav)
        for j, side in ((0, 0), (3, 1), (5, 0), (5, 1)):  # a vowel beside a consonant, the phrase's start or its end
            a, b = sum(durs[:j]) * HOP, sum(durs[: j + 1]) * HOP
            edge = moved[b - 20 : b] if side else moved[a : a + 20]
            inside = moved[b - 800 : b - 400] if side else moved[a + 400 : a + 800]
            assert edge.max() < 0.1 * inside.max(), (ph[j], side)  # the change is not switched on, it comes in
    untouched = _span(durs, 2, 0.3, 0.7)  # the note between that asks nothing: as sung away from its edges
    assert np.array_equal(out[untouched], wav[untouched])


def test_a_value_takes_four_frames_to_change_between_two_notes_in_the_audio():
    """`pres` of +4 on one note and -4 on the next, sung through: the harmonic at 3.2 kHz goes from one to the
    other over about 46 ms, half of it done at the seam, and never back."""
    wav, f0, ph, durs, ph_note, notes = _phrase("aa", [{"pres": 4.0}, {"pres": -4.0}], f0=800.0, noise=0.0)
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)  # no breath: `pres` is not meant to move it
    seam = durs[0] * HOP
    at = np.arange(seam - 8 * HOP, seam + 8 * HOP, 64)
    gain = np.array([_harmonic(out[a - 256 : a + 256], 3200.0) - _harmonic(wav[a - 256 : a + 256], 3200.0) for a in at])
    assert gain[:8] == pytest.approx(4.0, abs=0.1) and gain[-8:] == pytest.approx(-4.0, abs=0.1)
    assert np.all(np.diff(gain) < 0.05)
    begun, done = at[np.argmax(gain < 3.2)], at[np.argmax(gain < -3.2)]  # a tenth and nine tenths of the way
    assert 3.0 * HOP <= done - begun <= 5.0 * HOP
    assert abs((begun + done) / 2 - seam) <= HOP and gain[len(at) // 2] == pytest.approx(0.0, abs=0.6)


def test_the_same_phrase_comes_out_the_same_whatever_the_seed():
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", [{"pres": 3.0, "asp": 4.0}, {"sib": -2.0, "press": 2.0}])
    one = _tone.apply(wav, f0, ph, durs, ph_note, notes, seed=1)
    assert np.array_equal(one, _tone.apply(wav, f0, ph, durs, ph_note, notes, seed=2))


@pytest.mark.parametrize("key", ["pres", "press", "asp", "sib"])
def test_a_key_that_is_not_a_number_makes_no_sample_that_is_not_one(key):
    """inf is the most that is made of the key; nan asks nothing, on its own note and on the one beside it."""
    for bad, same in ((np.inf, 1e9), (-np.inf, -1e9), (np.nan, 0.0)):
        for ph in ("sasa", "aa"):
            wav, f0, ph, durs, ph_note, notes = _phrase(ph, [{key: bad}, {key: 3.0}])
            out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
            assert np.isfinite(out).all(), (key, bad)
            told = [Note("ら", 57, 1.0, {key: same}), notes[1]]
            assert np.array_equal(out, _tone.apply(wav, f0, ph, durs, ph_note, told)), (key, bad)
            assert not np.array_equal(out[_span(durs, len(ph) - 1)], wav[_span(durs, len(ph) - 1)]) or key == "sib"
            assert np.isfinite(np.concatenate(list(_tone.curves(ph, durs, ph_note, notes).values()))).all()
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", [{key: np.nan}, {}])
    assert np.array_equal(_tone.apply(wav, f0, ph, durs, ph_note, notes), wav)  # nothing but nan: nothing asked


def test_what_is_not_a_number_beside_a_key_is_read_as_not_written():
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", [{"pres": 3.0, "press": 2.0}, {"asp": 4.0}])
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    assert np.array_equal(out, _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=float("nan")))
    odd = [Note("ら", 57, 1.0, {**n.expr, "pres_hz": float("nan")}) for n in notes]
    assert np.array_equal(out, _tone.apply(wav, f0, ph, durs, ph_note, odd))
    far = [Note("ら", 57, 1.0, {**n.expr, "pres_hz": float("inf")}) for n in notes]
    top = [Note("ら", 57, 1.0, {**n.expr, "pres_hz": 3800.0}) for n in notes]
    assert np.array_equal(_tone.apply(wav, f0, ph, durs, ph_note, far), _tone.apply(wav, f0, ph, durs, ph_note, top))
    assert np.isfinite(_tone.apply(wav, np.where(f0 > 0, np.inf, 0.0), ph, durs, ph_note, notes)).all()


# ---------------------------------------------------------------- what is asked of each frame
def test_curves_follow_the_notes_on_their_vowels_and_ease_between_them():
    exprs = [{"pres": 4.0, "sib": -3.0}, {"pres": -2.0, "press": 3.0, "asp": -5.0, "pres_hz": 3600.0}]
    wav, f0, ph, durs, ph_note, notes = _phrase(["s", "a", "s", "a"], exprs)
    got = _tone.curves(ph, durs, ph_note, notes)
    assert set(got) == {"pres", "press", "asp", "sib", "pres_hz"}
    assert all(len(v) == sum(durs) for v in got.values())
    s1, a1, s2, a2 = (slice(sum(durs[:j]), sum(durs[: j + 1])) for j in range(4))
    for key in ("pres", "press", "asp"):
        assert not got[key][s1].any() and not got[key][s2].any()
    assert got["pres"][a1][5:-5] == pytest.approx(4.0) and got["pres"][a2][5:] == pytest.approx(-2.0)
    assert got["press"][a2][5:] == pytest.approx(3.0) and got["asp"][a2][5:] == pytest.approx(-5.0)
    assert got["sib"][s1][:8] == pytest.approx(-3.0) and not got["sib"][a1].any() and not got["sib"][a2].any()
    assert got["pres_hz"][a1][5:-5] == pytest.approx(3200.0) and got["pres_hz"][a2][5:] == pytest.approx(3600.0)
    seam = sum(durs[:2])  # the second note begins with its consonant: the value is under way 2 frames either side
    eased = _tone._asked(durs, ph_note, notes)["pres"][seam - 3 : seam + 3]
    assert eased[0] == pytest.approx(4.0) and eased[-1] == pytest.approx(-2.0)
    assert np.all(np.diff(eased) <= 1e-9) and np.abs(np.diff(eased)).max() <= 6.0 / 4 + 1e-9


def test_curves_keep_asp_and_sib_within_what_is_made():
    notes = [Note("ら", 57, 1.0, {"asp": 20.0, "sib": -30.0}), Note("ら", 57, 1.0, {"asp": -40.0, "sib": 30.0})]
    got = _tone.curves(["s", "a", "s", "a"], [10, 20, 10, 20], [0, 0, 1, 1], notes)
    assert got["asp"].max() == pytest.approx(6.0) and got["asp"].min() == pytest.approx(-12.0)
    assert got["sib"].max() == pytest.approx(6.0) and got["sib"].min() == pytest.approx(-6.0)
    assert _tone.curves([], [], [], [])["pres"].shape == (0,)


# ---------------------------------------------------------------- a real voice
def _clip():
    z = np.load(CLIP)
    assert int(z["sr"]) == SR and int(z["hop"]) == HOP and z["wav"].dtype == np.int16 and z["wav"].ndim == 1
    wav = (z["wav"] / 32768.0).astype(np.float32)
    ph, durs, ph_note = [str(p) for p in z["ph"]], [int(d) for d in z["durs"]], [int(k) for k in z["ph_note"]]
    return wav, z["f0"].astype(float), ph, durs, ph_note, [str(x) for x in z["lyric"]], [int(m) for m in z["midi"]]


def _clip_notes(expr):
    wav, f0, ph, durs, ph_note, lyric, midi = _clip()
    notes = [Note(ly, m if ly else None, 0.5, dict(expr) if ly else {}) for ly, m in zip(lyric, midi)]
    return wav, f0, ph, durs, ph_note, notes


def _peaks(y, f0, durs, j, number):
    """dB per frame: the level of harmonic `number(f0)` in the middle frames of phoneme j (a 2048 window)."""
    a, n = sum(durs[:j]), durs[j]
    pad = np.pad(y.astype(np.float64), (768, 1280))
    out = []
    for t in range(a + int(0.3 * n), a + int(0.9 * n)):
        mag = np.abs(np.fft.rfft(pad[t * HOP : t * HOP + 2048] * np.hanning(2048)))
        at = int(round(number(f0[t]) * f0[t] / STEP))
        out.append(20 * np.log10(mag[at - 2 : at + 3].max() + 1e-12))
    return np.array(out)


def _noise(y, f0, durs, j, lo, hi):
    """dB: what lies between the harmonics from lo to hi Hz in the middle frames of phoneme j."""
    a, n = sum(durs[:j]), durs[j]
    pad = np.pad(y.astype(np.float64), (768, 1280))
    f = np.arange(1025) * STEP
    total = []
    for t in range(a + int(0.3 * n), a + int(0.9 * n)):
        power = np.abs(np.fft.rfft(pad[t * HOP : t * HOP + 2048] * np.hanning(2048))) ** 2
        off = np.abs(f - f0[t] * np.round(f / f0[t]))
        total.append(power[(f >= lo) & (f < hi) & (off > 0.38 * f0[t])].mean())
    return 10 * np.log10(np.mean(total) + 1e-20)


VOWELS_OF_THE_CLIP = (2, 5, 6, 8, 9, 10, 12)  # e e i i i e a, B4 to F#5


def test_the_clip_is_what_its_note_says():
    wav, f0, ph, durs, ph_note, lyric, midi = _clip()
    assert 2.0 <= len(wav) / SR <= 3.0 and CLIP.stat().st_size < 300_000
    assert sum(durs) * HOP == len(wav) == len(f0) * HOP and len(ph) == len(durs) == len(ph_note)
    assert max(ph_note) == len(lyric) - 1 == len(midi) - 1
    voiced = np.concatenate([np.full(d, p not in ("SP", "s")) for p, d in zip(ph, durs)])
    assert (f0[voiced] > 400).all() and not f0[~voiced].any()
    for j in VOWELS_OF_THE_CLIP:  # the pitch stored is the note sung, within a semitone
        a = sum(durs[:j])
        sung = 69 + 12 * np.log2(np.median(f0[a + durs[j] // 3 : a + durs[j]]) / 440.0)
        assert abs(sung - midi[ph_note[j]]) < 1.0, j
    assert (CLIP.parent / "voice_clip.README.md").read_text(encoding="utf-8").count("\n") == 1


def test_on_a_real_voice_nothing_asked_is_nothing_touched_and_the_consonants_are_as_sung():
    wav, f0, ph, durs, ph_note, notes = _clip_notes({})
    assert _tone.apply(wav, f0, ph, durs, ph_note, notes) is wav
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"pres": 4.0, "press": 4.0, "asp": -6.0})
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    for j in (0, 1, 4):  # the rest and the two s
        whole = _span(durs, j, 0.0, 1.0)
        assert np.array_equal(out[whole], wav[whole])
        assert _band(out[whole], 5000, 10000) == pytest.approx(_band(wav[whole], 5000, 10000), abs=1e-9)
    assert judge.clicks(out.astype(np.float64), SR) <= judge.clicks(wav.astype(np.float64), SR)
    assert np.abs(out).max() <= 1.0


@pytest.mark.parametrize("pres", [4.0, -3.0])
def test_on_a_real_voice_pres_moves_the_harmonic_nearest_3_khz(pres):
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"pres": pres})
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    near = lambda hz: max(1, round(3200.0 / hz))  # noqa: E731
    for j in VOWELS_OF_THE_CLIP:
        a, n = sum(durs[:j]), durs[j]
        hz = f0[a + int(0.3 * n) : a + int(0.9 * n)]
        want = pres * np.array([_bell(near(h) * h) for h in hz])
        got = _peaks(out, f0, durs, j, near) - _peaks(wav, f0, durs, j, near)
        assert np.median(got - want) == pytest.approx(0.0, abs=0.5), ph[j]
        low = _peaks(out, f0, durs, j, lambda hz: 2) - _peaks(wav, f0, durs, j, lambda hz: 2)
        assert np.median(low) == pytest.approx(0.0, abs=0.2)  # the second harmonic (about 1.2 kHz): not moved


@pytest.mark.parametrize("press", [4.0, -4.0])
def test_on_a_real_voice_press_moves_the_first_harmonic_against_the_second(press):
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"press": press})
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    for j in VOWELS_OF_THE_CLIP:
        a, n = sum(durs[:j]), durs[j]
        hz = f0[a + int(0.3 * n) : a + int(0.9 * n)]
        share = np.clip((900.0 - hz) / 300.0, 0.0, 1.0)  # these notes are over 600 Hz, where press fades
        h1 = _peaks(out, f0, durs, j, lambda hz: 1) - _peaks(wav, f0, durs, j, lambda hz: 1)
        h2 = _peaks(out, f0, durs, j, lambda hz: 2) - _peaks(wav, f0, durs, j, lambda hz: 2)
        assert np.median(h1 - h2 + press * share) == pytest.approx(0.0, abs=0.5), ph[j]


@pytest.mark.parametrize("asp", [-6.0, 4.0])
def test_on_a_real_voice_asp_moves_the_noise_between_the_harmonics(asp):
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"asp": asp})
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    for j in VOWELS_OF_THE_CLIP:
        got = _noise(out, f0, durs, j, 2000, 8000) - _noise(wav, f0, durs, j, 2000, 8000)
        a, n = sum(durs[:j]), durs[j]
        steady = _tone.stability(f0)[a + int(0.3 * n) : a + int(0.9 * n)].mean() if asp < 0 else 1.0
        assert got == pytest.approx(asp * steady, abs=0.5), ph[j]
        h2 = _peaks(out, f0, durs, j, lambda hz: 2) - _peaks(wav, f0, durs, j, lambda hz: 2)
        assert np.median(h2) == pytest.approx(0.0, abs=0.2)  # the harmonics stay


@pytest.mark.parametrize("sib", [-4.0, 2.0])
def test_on_a_real_voice_sib_moves_the_two_s_and_no_vowel(sib):
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"sib": sib})
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
    for j in (1, 4):
        s = _span(durs, j, 0.15, 0.85)
        assert _band(out[s], 5000, 10000) - _band(wav[s], 5000, 10000) == pytest.approx(sib, abs=0.5)
    for j in VOWELS_OF_THE_CLIP:
        whole = _span(durs, j, 0.0, 1.0)
        assert np.array_equal(out[whole], wav[whole])


def test_on_a_real_voice_every_note_is_as_loud_as_it_was_sung():
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"pres": 4.0, "press": 4.0, "asp": -3.0})
    kept = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0)
    out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=0.0)
    moved = []
    for j in VOWELS_OF_THE_CLIP:
        mid = _span(durs, j)
        assert _db(out[mid]) == pytest.approx(_db(wav[mid]), abs=0.5), ph[j]
        moved.append(abs(_db(kept[mid]) - _db(wav[mid])))
    assert max(moved) > 0.5  # without it the keys do change how loud a note is


# ---------------------------------------------------------------- in the engine, in scores, in files
def test_a_voice_sings_the_keys_and_plain_notes_are_the_samples_they_were(voice):
    line = [N("す", 60, 1), N("な", 62, 1), N("ぜ", 64, 1), N("あ", 64, 1), N("あ", 65, 2)]
    plain = voice.sing(toki.Score(line, 120)).audio
    assert np.array_equal(plain, voice.sing(toki.Score([n.replace(pres_hz=3000.0) for n in line], 120)).audio)
    assert {"pres", "pres_hz", "press", "asp", "sib"} <= voice.info.controls
    for expr in ({"pres": 4.0}, {"press": -3.0}, {"asp": 4.0}, {"sib": -4.0}, {"pres": 2.0, "tilt": 2.0, "art": 1.0}):
        told = voice.sing(toki.Score([n.replace(**expr) for n in line], 120)).audio
        assert told.shape == plain.shape and told.dtype == plain.dtype and np.isfinite(told).all()
        assert not np.array_equal(told, plain), expr
    with pytest.raises(toki.ScoreError, match="unknown expression"):
        N("か", 60, 1, drive=0.3)  # the second stage's keys are not note expressions yet


def test_the_voice_hands_the_tone_the_pitch_it_sang_and_the_plan_it_sang_from(voice, monkeypatch):
    from fakes import StandIn

    seen = []
    real = _tone.apply

    def spy(wav, f0, ph, durs, ph_note, notes, **more):
        seen.append((np.array(wav), np.array(f0), list(ph), list(durs), list(ph_note), list(notes), more))
        return real(wav, f0, ph, durs, ph_note, notes, **more)

    monkeypatch.setattr(_tone, "apply", spy)
    line = [N("す", 60, 1), N("な", 62, 1, press=3.0), N("ぜ", 64, 2)]
    voice.sing(toki.Score(line, 120))
    assert len(seen) == 1
    wav, f0, ph, durs, ph_note, notes, more = seen[0]
    sung = [f for kind, f in StandIn.calls if kind == "vocoder"][-1]["f0"][0]
    assert np.array_equal(f0, sung) and (f0 > 100).all()  # the pitch the vocoder was given, Hz per frame
    assert len(wav) == len(f0) * HOP == sum(durs) * HOP and len(ph) == len(durs) == len(ph_note)
    turns = np.repeat(f0, HOP)  # the stand-in's waveform is a sine at that pitch: its phase says which
    assert np.allclose(wav, 0.3 * np.sin(2 * np.pi * np.cumsum(turns) / SR), atol=1e-4)
    words = [n.lyric for n in notes]
    assert [w for w in words if w in ("す", "な", "ぜ")] == ["す", "な", "ぜ"] and max(ph_note) == len(notes) - 1
    assert [k for k, n in enumerate(notes) if n.expr.get("press")] == [words.index("な")]
    assert [ph[j] for j, k in enumerate(ph_note) if k == words.index("な")] == ["n", "a"]  # the note that asks
    seen.clear()
    voice.sing(toki.Score([n.replace(press=0.0) for n in line], 120))
    assert not seen  # no key: the tone is not called


def test_a_key_written_as_inf_or_nan_in_a_score_file_sings_numbers(voice, tmp_path):
    plain = None
    for value in ("0", "inf", "-inf", "1e999", "nan"):
        for key in ("pres", "press", "asp", "sib"):
            text = f"tempo: 120\nす C4 1\nな D4 1 {key}={value}\nぜ E4 1 {key}=2\n"
            (tmp_path / "in.txt").write_text(text, encoding="utf-8")
            audio = voice.sing(toki.Score.load(tmp_path / "in.txt")).audio
            assert np.isfinite(audio).all(), (key, value)
            plain = audio if plain is None else plain
            assert audio.shape == plain.shape


def test_the_keys_are_written_and_read_in_a_score_and_named_by_a_ust_as_not_carried(tmp_path):
    text = "tempo: 120\nさ C4 1 pres=3 pres_hz=3400 press=-2\nら D4 1 asp=-4 sib=-3\n"
    (tmp_path / "in.txt").write_text(text, encoding="utf-8")
    score = toki.Score.load(tmp_path / "in.txt")
    assert score[0].expr == {"pres": 3.0, "pres_hz": 3400.0, "press": -2.0}
    assert score[1].expr == {"asp": -4.0, "sib": -3.0}
    for name in ("song.txt", "song.toki.yaml"):
        score.save(tmp_path / name)
        assert [n.expr for n in toki.Score.load(tmp_path / name)] == [n.expr for n in score]
    told = "; ".join(_ust.save(score, tmp_path / "song.ust"))
    for key in ("pres", "pres_hz", "press", "asp", "sib"):
        assert re.search(rf"\b{key}\b", told), told
    assert not any(n.expr for n in toki.Score.load(tmp_path / "song.ust"))


# ---------------------------------------------------------------- the keys beside each other, and what a review found
@pytest.mark.parametrize("pitch", [196.0, 220.0, 262.0, 330.0, 440.0])
def test_asp_moves_the_noise_by_what_it_says_beside_pres_and_press(pitch):
    """`pres` and `press` are a gain on the harmonics alone. Between the harmonics the noise moves by `asp` and by
    nothing else, in the presence bell as well (as a recipe writes the three: pres 4, press 4, asp -3)."""
    tone, noise, f0 = _vibrato(pitch, 0.0)
    durs = [len(f0)]
    cases = [
        ({"pres": 4.0, "press": 4.0, "asp": -3.0}, -3.0),
        ({"pres": 4.0, "press": 4.0, "asp": -6.0}, -6.0),
        ({"pres": -4.0, "press": -4.0, "asp": 6.0}, 6.0),
        ({"pres": 4.0, "press": 4.0}, 0.0),  # the two alone: the noise between the harmonics stays
        ({"pres": -6.0}, 0.0),
    ]
    for expr, want in cases:
        hiss, _ = _done_to_each(tone, noise, f0, expr)
        for lo, hi in ((2000, 8000), (2500, 4500)):
            got = _noise(hiss, f0, durs, 0, lo, hi) - _noise(noise, f0, durs, 0, lo, hi)
            assert got == pytest.approx(want, abs=0.5 if want else 0.3), (pitch, expr, lo)


@pytest.mark.parametrize(
    ("pitch", "cents", "rate", "within"),
    [
        (146.8, 50.0, 5.5, 0.3),
        (196.0, 50.0, 5.5, 0.1),
        (220.0, 50.0, 5.5, 0.1),
        (330.0, 50.0, 5.5, 0.1),
        (440.0, 50.0, 5.5, 0.1),
        (220.0, 100.0, 6.0, 0.1),  # a semitone either way: steady no longer in full, followed still
    ],
)
def test_asp_leaves_the_harmonics_of_a_note_with_vibrato(pitch, cents, rate, within):
    """A voice with no breath at all, so that all there is are harmonics: `asp` either way moves no band of it,
    on the flank of the vibrato or at its crest. (In a plain spectrum the flank's harmonics lie in the bins
    between them from a few kHz up; +6 dB of `asp` then raised 4-8 kHz by 0.6 to 1.9 dB, coming and going with
    the vibrato.)"""
    tone, _, f0 = _vibrato(pitch, cents, rate)
    args = (f0, ["a"], [len(f0)], [0])
    mid = _span([len(f0)], 0)
    for asp in (6.0, -6.0, -12.0):
        out = _tone.apply(tone, *args, [Note("ら", 57, 1.0, {"asp": asp})], keep=1.0)
        assert not np.array_equal(out, tone)
        for lo, hi in ((100, 2000), (2000, 4000), (4000, 8000), (8000, 16000)):
            assert _band(out[mid], lo, hi) == pytest.approx(_band(tone[mid], lo, hi), abs=within), (asp, lo)
        for a in range(mid.start, mid.stop - 4 * HOP, 4 * HOP):  # and at no time: a window of 46 ms at a time
            part = slice(a, a + 4 * HOP)
            assert _band(out[part], 4000, 8000) == pytest.approx(_band(tone[part], 4000, 8000), abs=3 * within)


@pytest.mark.parametrize(("pitch", "cents"), [(220.0, 50.0), (330.0, 100.0)])
def test_pres_and_press_move_the_harmonics_of_a_note_with_vibrato_as_they_do_a_held_ones(pitch, cents):
    held, _, f0_held = _vibrato(pitch, 0.0)
    moving, noise, f0 = _vibrato(pitch, cents, 5.5)
    mid = _span([len(f0)], 0)
    for expr in ({"pres": 4.0}, {"pres": -4.0, "press": -4.0}, {"press": 4.0}):
        hiss, sung = _done_to_each(moving, noise, f0, expr)
        _, still = _done_to_each(held, noise, f0_held, expr)
        for lo, hi in ((100, 400), (400, 1800), (2500, 4500), (4500, 8000)):
            got = _band(sung[mid], lo, hi) - _band(moving[mid], lo, hi)
            assert got == pytest.approx(_band(still[mid], lo, hi) - _band(held[mid], lo, hi), abs=0.25), (expr, lo)
        got = _noise(hiss, f0, [len(f0)], 0, 2500, 4500) - _noise(noise, f0, [len(f0)], 0, 2500, 4500)
        assert got == pytest.approx(0.0, abs=0.5)  # the breath between them stays


def test_a_voiced_phrase_of_under_four_frames_is_left():
    rng = np.random.default_rng(0)
    for frames in (0, 1, 2, 3):
        wav = (0.05 * rng.standard_normal(frames * HOP)).astype(np.float32)
        notes = [Note("ら", 57, 1.0, {"pres": 4.0, "asp": -6.0})]
        assert _tone.apply(wav, np.full(frames, 220.0), ["a"], [frames], [0], notes) is wav
    wav = (0.05 * rng.standard_normal(4 * HOP)).astype(np.float32)
    assert not np.array_equal(_tone.apply(wav, np.full(4, 220.0), ["a"], [4], [0], notes), wav)


def test_the_vowel_keys_come_in_over_8_ms_inside_the_vowel():
    """At the vowel's first sample nothing, 4 ms in about half, 8 ms in nearly all (read a period of 800 Hz at a
    time); the same from its last sample inwards."""
    wav, f0, ph, durs, ph_note, notes = _phrase(["s", "a"], [{"pres": 6.0}], noise=0.0, f0=800.0)
    moved = (_tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0) - wav).astype(np.float64)
    a, b = durs[0] * HOP, (durs[0] + durs[1]) * HOP
    assert not moved[:a].any()
    rms = lambda x: float(np.sqrt(np.mean(x**2)))  # noqa: E731
    full = rms(moved[a + 8 * HOP : b - 8 * HOP])
    assert full > 1e-3
    for edge in (moved[a : a + 800], moved[b - 800 : b][::-1]):  # from either edge inwards
        assert rms(edge[:20]) < 0.01 * full
        assert rms(edge[55:110]) < 0.1 * full and rms(edge[110:165]) < 0.25 * full  # 2 ms in: hardly begun
        assert 0.3 * full < rms(edge[220:275]) < 0.75 * full
        assert rms(edge[330:385]) > 0.8 * full and rms(edge[440:495]) > 0.95 * full  # 8 ms in: there


def test_a_notes_level_is_that_of_its_vowels_middle_not_of_its_edges():
    """A vowel whose first 30 % is sung bright (all its level around 3 kHz) and whose rest is not: `pres` of +6
    raises the bright part by nearly 6 dB and the rest hardly. The level brought back is the middle's (30 to
    90 % of the vowel), so the middle comes out as loud as it was, and the bright onset keeps its rise."""
    frames, pitch = 60, 200.0
    t = 2 * np.pi * pitch * np.arange(frames * HOP) / SR
    bright = 0.05 * sum(np.sin(k * t) for k in range(14, 19))
    dark = 0.05 * sum(np.sin(k * t) / k for k in range(1, 6))
    share = np.clip((0.3 * frames * HOP - np.arange(frames * HOP)) / (2 * HOP) + 0.5, 0.0, 1.0)
    wav = (share * bright + (1 - share) * dark).astype(np.float32)
    args = (np.full(frames, pitch), ["a"], [frames], [0], [Note("ら", 57, 1.0, {"pres": 6.0})])
    out = _tone.apply(wav, *args, keep=0.0)
    middle, onset = _span([frames], 0, 0.3, 0.9), _span([frames], 0, 0.05, 0.25)
    kept = _tone.apply(wav, *args, keep=1.0)
    assert _db(kept[onset]) - _db(wav[onset]) > 4.0 and _db(kept[middle]) - _db(wav[middle]) < 1.5
    assert _db(out[middle]) == pytest.approx(_db(wav[middle]), abs=0.05)
    assert _db(out[onset]) - _db(wav[onset]) > 3.5
    assert _tone.MIDDLE == (0.3, 0.9)


def test_the_gain_that_brings_a_notes_level_back_is_one_for_the_note_and_eased_between_two_notes():
    """Two notes, the first come out 3 dB louder than sung and the second 3 dB softer: each gets the one gain that
    undoes it, and between them the gain moves over the four frames the keys themselves take, not within one."""
    per = 30
    durs, ph_note = [per, per], [0, 1]
    n = 2 * per * HOP
    before = 0.1 * np.random.default_rng(3).standard_normal(n)
    after = before * np.where(np.arange(n) < per * HOP, 10 ** (3 / 20), 10 ** (-3 / 20))
    db = 20 * np.log10(_tone._level_back(before, after, np.ones(2 * per), durs, ph_note, 0.0, n))
    assert db[: (per - 4) * HOP] == pytest.approx(-3.0, abs=1e-6)
    assert db[(per + 4) * HOP :] == pytest.approx(3.0, abs=1e-6)
    assert np.all(np.diff(db) >= -1e-12)
    begun, done = int(np.argmax(db > -2.4)), int(np.argmax(db > 2.4))  # a tenth and nine tenths of the way
    assert 3.0 * HOP <= done - begun <= 5.0 * HOP and abs((begun + done) / 2 - per * HOP) <= HOP
    assert np.abs(np.diff(db)).max() < 6.0 / (3.5 * HOP)  # no faster than 6 dB in three and a half frames
    half = 20 * np.log10(_tone._level_back(before, after, np.ones(2 * per), durs, ph_note, 0.5, n))
    assert half[: (per - 4) * HOP] == pytest.approx(-1.5, abs=1e-6)


@pytest.mark.parametrize("sib", [-6.0, 4.0])
def test_sib_moves_all_of_a_voiced_sibilant_its_harmonics_too(sib):
    """z and j are sung with pitch. Their 5 to 10 kHz move as a whole, what is harmonic in it as what is hiss."""
    frames, pitch = 20, 300.0
    n = frames * HOP
    t = 2 * np.pi * pitch * np.arange(n) / SR
    buzz = 0.02 * sum(np.sin(k * t) for k in range(1, 40))
    hiss = 0.01 * np.random.default_rng(5).standard_normal(n)
    vowel = 0.05 * sum(np.sin(k * t) / k for k in range(1, 30))
    for name in ("z", "j"):
        f0 = np.full(2 * frames, pitch)
        notes = [Note("ざ", 57, 1.0, {"sib": sib})]
        args = (f0, [name, "a"], [frames, frames], [0, 0], notes)
        tone_out = _tone.apply(np.r_[buzz, vowel], *args, keep=1.0)
        both_out = _tone.apply(np.r_[buzz + hiss, vowel], *args, keep=1.0)
        mid = _span([frames, frames], 0, 0.25, 0.75)
        for k in (20, 25, 30):  # harmonics at 6, 7.5 and 9 kHz
            assert _harmonic(tone_out[mid], k * pitch) - _harmonic(buzz[mid], k * pitch) == pytest.approx(sib, abs=0.3)
        assert _harmonic(tone_out[mid], 5 * pitch) == pytest.approx(_harmonic(buzz[mid], 5 * pitch), abs=0.1)
        done = (both_out - tone_out)[:n]  # what was done to the hiss (the key is a gain per bin)
        assert _between(done[mid], pitch, 5000, 10000) - _between(hiss[mid], pitch, 5000, 10000) == pytest.approx(
            sib, abs=0.5
        )
        assert np.array_equal(tone_out[n:], np.r_[buzz, vowel][n:])  # the vowel after it: as sung


def test_a_note_is_whispered_from_voi_of_minus_10_down_and_sung_just_over_it():
    from hinase_toki._finish import WHISPER

    assert WHISPER == -10.0
    for voi, left in ((WHISPER, True), (WHISPER - 0.01, True), (WHISPER + 0.01, False)):
        wav, f0, ph, durs, ph_note, notes = _phrase("sa", [{"pres": 4.0, "asp": -6.0, "voi": voi}])
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes)
        assert np.array_equal(out, wav) == left, voi


def test_a_plain_note_is_as_sung_from_two_and_a_half_frames_past_a_note_that_asks():
    """A value is eased over the two frames either side of a seam; where it has come to nothing the samples are
    the ones that came in, though the windows of the frames before still reach there."""
    wav, f0, ph, durs, ph_note, notes = _phrase("aa", [{"pres": 4.0, "asp": -6.0}, {}])
    seam = durs[0] * HOP
    for keep in (0.0, 1.0):
        out = _tone.apply(wav, f0, ph, durs, ph_note, notes, keep=keep)
        changed = np.flatnonzero(out != wav)
        assert seam + 2 * HOP < changed.max() <= seam + 2.5 * HOP


# ---------------------------------------------------------------- a pitch that moves faster than it is followed
def _per_frame(out, wav, frames, lo, hi):
    """dB per frame: what was done to the band from lo to hi Hz (the plain spectrum of each frame's window)."""
    f = np.arange(1025) * STEP
    band = (f >= lo) & (f < hi)
    after, before = (np.abs(_tone._stft(np.asarray(x, np.float64), frames))[:, band] ** 2 for x in (out, wav))
    return 10 * np.log10(after.sum(axis=1) / before.sum(axis=1))


def _leap(semis, over, frames=160, at=80, pitch=220.0):
    """A held vowel that moves to a note `semis` higher in `over` frames (a raised cosine): (tone, f0 per frame)."""
    x = np.clip((np.arange(frames) - at) / over, 0.0, 1.0)
    f0 = pitch * 2 ** (semis * (0.5 - 0.5 * np.cos(np.pi * x)) / 12)
    hz = np.interp(np.arange(frames * HOP), np.arange(frames) * HOP + HOP / 2, f0)
    phase = 2 * np.pi * np.cumsum(hz) / SR
    tone = 0.05 * sum(np.where(k * hz < 17000, 1.0, 0.0) * np.sin(k * phase) / k**1.2 for k in range(1, 78))
    return tone, f0


@pytest.mark.parametrize(("semis", "over"), [(3.9, 6), (4.0, 6), (7.0, 8), (12.0, 8), (5.0, 4)])
def test_pres_and_press_are_all_there_through_a_note_change_however_fast_the_pitch_moves(semis, over):
    """From a semitone a frame a frame's pitch is not followed, and its harmonics lie smeared in the spectrum:
    the harmonic part of such a frame is as wide as they lie, so what is asked of them does not dip there."""
    tone, f0 = _leap(semis, over)
    assert (np.abs(np.diff(12 * np.log2(f0))).max() >= 1.0) == (semis >= 4.0)
    args = (f0, ["a"], [len(f0)], [0])
    around = slice(70, 100)
    for expr, lo, hi, most in (({"pres": 4.0}, 2500, 4500, 0.3), ({"pres": -4.0}, 2500, 4500, 0.3)):
        out = _tone.apply(tone, *args, [Note("ら", 57, 1.0, expr)], keep=1.0)
        got = _per_frame(out, tone, len(f0), lo, hi)
        assert got[around] == pytest.approx(got[40], abs=most), (expr, np.round(got[around], 2))
    out = _tone.apply(tone, *args, [Note("ら", 57, 1.0, {"press": 4.0})], keep=1.0)
    got = _per_frame(out, tone, len(f0), 1200, 3500)  # the harmonics over the first: +0.4 x press
    assert got[around] == pytest.approx(1.6, abs=0.3), np.round(got[around], 2)


def test_on_a_real_voice_pres_does_not_dip_where_the_pitch_steps_to_the_next_note():
    wav, f0, ph, durs, ph_note, notes = _clip_notes({"pres": 4.0})
    step = np.r_[0.0, np.abs(np.diff(12 * np.log2(np.maximum(f0, 1.0))))] * (f0 > 0) * np.r_[False, f0[:-1] > 0]
    vowel = _tone._flags(ph, durs, _tone.SUNG)[: len(f0)] * (f0 > 0)
    fast = [t for t in np.flatnonzero(step >= 1.0) if vowel[t - 3 : t + 4].all()]
    assert len(fast) >= 2  # the clip's own note changes: vowel to vowel at a semitone a frame and more
    got = _per_frame(_tone.apply(wav, f0, ph, durs, ph_note, notes, keep=1.0), wav, len(f0), 2500, 4500)
    for t in fast:
        held = np.median(got[t - 12 : t - 4])
        assert got[t - 2 : t + 3].min() >= held - 0.6, (t, np.round(got[t - 3 : t + 4], 2), held)


def test_a_pitch_too_high_to_count_raises_nothing():
    """A pitch whose periods cannot be summed (1e304 Hz) is over all that can sound: it is not followed."""
    frames = 80
    wav = (0.05 * np.random.default_rng(0).standard_normal(frames * HOP)).astype(np.float32)
    for top in (30000.0, 1e30, 1e300, 1e304, 1.7e308):
        f0 = top * np.where(np.arange(frames) % 2 == 0, 1.0, 0.99)
        with np.errstate(all="raise"):
            out = _tone.apply(wav, f0, ["a"], [frames], [0], [Note("ら", 57, 1.0, {"pres": 4.0, "asp": 3.0})])
        assert out.dtype == wav.dtype and len(out) == len(wav) and np.isfinite(out).all(), top
