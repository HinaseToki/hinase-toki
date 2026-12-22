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


def _phrase(ph, exprs, f0=F0, per=FR, noise=0.002, seed=0):
    """A phrase of phonemes: a vowel is `per` frames of a tone with falling harmonics and a little noise, `s` is
    12 frames of hiss, `SP` 6 of silence. One note per vowel, its consonants before it; an `SP` is a note of its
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
            n = 12 if p == "s" else 6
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


def test_asp_under_zero_does_not_cut_the_harmonics_of_a_gliding_note():
    """A glide of over a semitone a frame smears the harmonics off the mask; cutting 'noise' there would cut
    them. The steadiness of the pitch scales the cut down to nothing."""
    frames = 60
    semis = np.r_[np.zeros(20), np.arange(20) * 1.2, np.full(20, 24.0)]
    hz = 220.0 * 2 ** (semis / 12)
    per = np.repeat(hz, HOP)
    phase = 2 * np.pi * np.cumsum(per) / SR
    wav = (0.05 * sum(np.sin(k * phase) / k**1.2 for k in range(1, 12))).astype(np.float32)
    notes = [Note("ら", 57, 1.0, {"asp": -12.0})]
    out = _tone.apply(wav, hz, ["a"], [frames], [0], notes, keep=1.0)
    glide = slice(24 * HOP, 36 * HOP)
    assert _db(out[glide]) == pytest.approx(_db(wav[glide]), abs=0.5)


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
    for p in _tone.SIBILANTS:
        assert _tone.curves([p, "a"], [10, 20], [0, 0], [Note("ら", 57, 1.0, {"sib": -3.0})])["sib"][:10].all()
    for p in ("k", "t", "n", "m", "r", "b", "d", "g", "p", "cl", "AP", "SP", "a", "N"):
        assert not _tone.curves([p, "a"], [10, 20], [0, 0], [Note("ら", 57, 1.0, {"sib": -3.0})])["sib"].any()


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


def test_the_level_is_brought_back_by_6_db_at_most_and_the_keys_measures_hold_under_it():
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
    untouched = _span(durs, 2, 0.3, 0.7)  # the note between that asks nothing: as sung away from its edges
    assert np.array_equal(out[untouched], wav[untouched])


def test_the_same_phrase_comes_out_the_same_whatever_the_seed():
    wav, f0, ph, durs, ph_note, notes = _phrase("sasa", [{"pres": 3.0, "asp": 4.0}, {"sib": -2.0, "press": 2.0}])
    one = _tone.apply(wav, f0, ph, durs, ph_note, notes, seed=1)
    assert np.array_equal(one, _tone.apply(wav, f0, ph, durs, ph_note, notes, seed=2))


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
