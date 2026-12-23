"""The sung phrase finished (hinase_toki._finish): a note's level fitted, its tone tilted, its consonant articulated."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _finish
from hinase_toki._audio import HOP, SR
from hinase_toki._score import Note

N = toki.Note
FR = 10  # frames per phoneme: 116 ms


def _phrase(ph, levels, exprs, per=FR):
    """A phrase of phonemes, each `per` frames of a 220 Hz tone with harmonics at its level (dB), one note per vowel
    (its consonants before it): (wav, ph, durs, ph_note, notes)."""
    t = np.arange(per * HOP) / SR
    tone = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 40))
    tone = tone / np.sqrt(np.mean(tone**2))
    wav = np.concatenate([tone * 10 ** (lv / 20) * 0.05 for lv in levels]).astype(np.float32)
    ph_note, k = [], 0
    for i, p in enumerate(ph):
        ph_note.append(k)
        if p in "aiueo" and i + 1 < len(ph):
            k += 1
    notes = [Note("ら", 57, 1.0, dict(e)) for e in exprs]
    return wav, list(ph), [per] * len(ph), ph_note, notes


def _db(x):
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12)


def _seg(wav, j, per=FR, trim=2):
    return wav[(j * per + trim) * HOP : ((j + 1) * per - trim) * HOP]


def test_a_phrase_that_asks_nothing_is_not_touched():
    wav, ph, durs, ph_note, notes = _phrase("aiueo", [0, -3, 2, -1, 1], [{}, {"dyn": 3.0}, {}, {"br": -2.0}, {}])
    assert not _finish.wanted(notes)
    assert _finish.wanted([*notes, Note("ら", 57, 1.0, {"art": 0.5})])
    assert np.array_equal(_finish.apply(wav, ph, durs, ph_note, notes), wav)


def test_fit_brings_each_note_to_the_phrases_usual_level_by_its_share():
    levels = [0.0, -4.0, 3.0, -2.0, 1.0]
    for share in (1.0, 0.5):
        wav, ph, durs, ph_note, notes = _phrase("aiueo", levels, [{"fit": share}] * 5)
        out = _finish.apply(wav, ph, durs, ph_note, notes)
        got = np.array([_db(_seg(out, j, trim=4)) - _db(_seg(wav, j, trim=4)) for j in range(5)])
        want = share * (np.median(levels) - np.array(levels))
        assert got == pytest.approx(want, abs=0.35)
    spread = lambda y: np.std([_db(_seg(y, j, trim=4)) for j in range(5)])  # noqa: E731
    assert spread(out) < 0.6 * spread(wav)  # at 0.5: half of the wandering is gone


def test_fit_leaves_a_whispered_note_a_note_that_does_not_ask_and_a_phrase_too_short_to_have_a_level():
    exprs = [{"fit": 1.0}, {"fit": 1.0, "voi": -30.0}, {"fit": 1.0}, {}, {"fit": 1.0}]
    wav, ph, durs, ph_note, notes = _phrase("aiueo", [0.0, -12.0, 3.0, -5.0, 1.0], exprs)
    curve = _finish.fit_curve(wav, ph, durs, ph_note, notes)
    middle = lambda j: float(curve[j * FR + FR // 2])  # noqa: E731
    assert middle(1) == 0.0 and middle(3) == 0.0 and middle(2) < -1.0
    wav, ph, durs, ph_note, notes = _phrase("ai", [0.0, -6.0], [{"fit": 1.0}] * 2)
    assert not _finish.fit_curve(wav, ph, durs, ph_note, notes).any()
    far = _phrase("aiueo", [0.0, -30.0, 0.0, 0.0, 12.0], [{"fit": 1.0}] * 5)
    curve = _finish.fit_curve(*far)
    assert curve[FR + FR // 2] == 0.0  # 30 dB under the phrase: silence, not a soft note
    assert curve.min() >= -_finish.FIT_MOST - 1e-6  # never moved by more than FIT_MOST


def test_tilt_turns_the_voice_above_the_shelf_up_or_down_and_leaves_the_rest():
    def band(y, lo, hi):
        spec = np.abs(np.fft.rfft(y.astype(np.float64))) ** 2
        f = np.fft.rfftfreq(len(y), 1 / SR)
        return 10 * np.log10(spec[(f >= lo) & (f < hi)].sum())

    for tilt in (3.0, -3.0):
        wav, ph, durs, ph_note, notes = _phrase("aiu", [0, 0, 0], [{"tilt": tilt}] * 3)
        out = _finish.apply(wav, ph, durs, ph_note, notes)
        a, b = _seg(wav, 1), _seg(out, 1)
        assert band(b, 3000, 6000) - band(a, 3000, 6000) == pytest.approx(tilt, abs=0.2)
        assert band(b, 100, 600) - band(a, 100, 600) == pytest.approx(0.0, abs=0.1)
    wav, ph, durs, ph_note, notes = _phrase("aiu", [0, 0, 0], [{}, {"tilt": 20.0}, {}])
    out = _finish.apply(wav, ph, durs, ph_note, notes)
    assert band(_seg(out, 1), 3000, 6000) - band(_seg(wav, 1), 3000, 6000) <= _finish.TILT_MOST + 0.2
    assert band(_seg(out, 0, trim=0)[: 3 * HOP], 3000, 6000) == pytest.approx(
        band(_seg(wav, 0, trim=0)[: 3 * HOP], 3000, 6000), abs=0.3
    )  # the note before it keeps its tone


def test_art_gives_a_nasal_a_flap_and_a_voiced_stop_the_dip_they_lack_and_no_more():
    for cons in ("n", "m", "r", "d"):
        for art in (1.0, 0.5):
            wav, ph, durs, ph_note, notes = _phrase(["a", cons, "a"], [0, 0, 0], [{}, {"art": art}], per=4)
            out = _finish.apply(wav, ph, durs, ph_note, notes)
            middle = slice(5 * HOP + HOP // 2, 7 * HOP - HOP // 2)
            dip = _db(wav[middle]) - _db(out[middle])
            assert dip == pytest.approx(art * min(_finish.WANT[cons], _finish.MOST), abs=0.3), (cons, art)
            assert np.array_equal(out[: 3 * HOP], wav[: 3 * HOP])  # the vowels around it are the samples sung
            assert np.array_equal(out[9 * HOP :], wav[9 * HOP :])
    # a consonant that already dips as far as a clear one is left alone; so are an unvoiced stop and a sibilant
    wav, ph, durs, ph_note, notes = _phrase(["a", "n", "a"], [0, -8, 0], [{}, {"art": 1.0}], per=4)
    assert np.array_equal(_finish.apply(wav, ph, durs, ph_note, notes), wav)
    for cons in ("k", "t", "s", "sh"):
        wav, ph, durs, ph_note, notes = _phrase(["a", cons, "a"], [0, 0, 0], [{}, {"art": 1.0}], per=4)
        assert np.array_equal(_finish.apply(wav, ph, durs, ph_note, notes), wav)


def test_art_starts_a_vowel_sung_again_and_only_between_two_notes():
    wav, ph, durs, ph_note, notes = _phrase("aa", [0, 0], [{}, {"art": 1.0}])
    out = _finish.apply(wav, ph, durs, ph_note, notes)
    at = FR * HOP
    near = slice(at - int(0.008 * SR), at + int(0.008 * SR))
    assert _db(wav[near]) - _db(out[near]) == pytest.approx(_finish.WANT[""], abs=0.5)
    assert np.array_equal(out[: at - int(0.03 * SR)], wav[: at - int(0.03 * SR)])
    wav, ph, durs, ph_note, notes = _phrase("ai", [0, 0], [{}, {"art": 1.0}])
    assert np.array_equal(_finish.apply(wav, ph, durs, ph_note, notes), wav)  # another vowel: nothing to start again
    one = Note("あ", 57, 1.0, {"art": 1.0})
    assert not _finish.articulation(wav, ["a", "a"], [FR, FR], [0, 0], [one]).any()  # one note held: no dip


def test_a_dip_is_never_a_gate_and_never_a_click():
    wav, ph, durs, ph_note, notes = _phrase(
        ["a", "n", "a", "r", "a", "a", "d", "a"], [0] * 8, [{}, {"art": 1.0}, {"art": 1.0}, {"art": 1.0}, {"art": 1.0}]
    )
    gain = _finish.articulation(wav, ph, durs, ph_note, notes)
    assert gain.max() <= 0.0 and gain.min() >= -_finish.MOST - 1e-9  # only down, and never to silence
    assert np.abs(np.diff(gain)).max() < 0.05  # dB per sample: eased, not switched
    out = _finish.apply(wav, ph, durs, ph_note, notes)
    assert np.abs(out).max() <= np.abs(wav).max() + 1e-6


def test_a_voice_sings_the_three_and_plain_notes_are_the_samples_they_were(voice):
    line = [N("か", 60, 1), N("な", 62, 1), N("ら", 64, 1), N("あ", 64, 1), N("あ", 65, 2)]
    plain = voice.sing(toki.Score(line, 120)).audio
    again = voice.sing(toki.Score([n.replace(dyn=0.0) for n in line], 120)).audio
    assert np.array_equal(plain, again)
    assert {"fit", "tilt", "art"} <= voice.info.controls
    told = voice.sing(toki.Score([n.replace(tilt=4.0, art=1.0, fit=0.5) for n in line], 120)).audio
    assert told.shape == plain.shape and not np.array_equal(told, plain) and np.isfinite(told).all()
    with pytest.raises(toki.ScoreError, match="unknown expression"):
        N("か", 60, 1, tone=3.0)


def test_at_revision_2_the_level_is_fitted_after_the_consonants_and_measured_again():
    """Short notes (93 ms) beside loud ones: the eased gain of one note runs into the next, so one look falls short."""
    levels, per = [0.0, -5.0, 4.0, -3.0, 1.0, -5.0, 3.0], 8
    exprs = [{"fit": 1.0, "rev": 2}] * 7
    wav, ph, durs, ph_note, notes = _phrase("aiueoai", levels, exprs, per)
    middle = lambda y: np.array(  # noqa: E731
        [v for _, v in sorted(_finish._levels(y, ph, durs, ph_note, notes).items())]
    )
    once, closed = (f(wav, ph, durs, ph_note, notes) for f in (_finish.apply, _finish.apply_styled))
    asked = np.median(middle(wav))
    off = [np.abs(middle(y) - asked).max() for y in (once, closed)]
    assert off[1] < 0.7 * off[0]
    assert len(closed) == len(wav) and closed.dtype == np.float32


def test_at_revision_2_a_note_that_does_not_ask_and_a_phrase_without_a_level_stay():
    wav, ph, durs, ph_note, notes = _phrase("ai", [0.0, -6.0], [{"fit": 1.0}] * 2)
    assert np.array_equal(_finish.apply_styled(wav, ph, durs, ph_note, notes), wav)
    wav, ph, durs, ph_note, notes = _phrase("aiueo", [0, -4, 3, -30, 1], [{}, {}, {}, {"fit": 1.0}, {}])
    assert np.array_equal(_finish.apply_styled(wav, ph, durs, ph_note, notes), wav)  # too quiet to be a sung vowel


def test_a_note_far_off_is_moved_six_db_at_most():
    wav, ph, durs, ph_note, notes = _phrase("aiueo", [0, 0, 0, -15, 0], [{"fit": 1.0}] * 5, per=30)
    assert _finish.fit_closed(wav, ph, durs, ph_note, notes).max() == pytest.approx(_finish.FIT_MOST, abs=0.01)
