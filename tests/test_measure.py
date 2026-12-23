"""The meter (hinase_toki._measure) on signals made with the value planted: every measure has to read back what
was put in, within 0.5 dB, 5 cents, 0.2 Hz, 0.7 % or 3 ms, before it may gate anything."""

from dataclasses import replace

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _measure as ms
from hinase_toki._audio import HOP, SR

FORMANTS = ((700.0, 90.0, 1.0), (1200.0, 110.0, 0.6), (2900.0, 160.0, 0.35), (3900.0, 200.0, 0.2))


def hz_of(midi):
    return 440.0 * 2.0 ** ((np.asarray(midi, float) - 69.0) / 12.0)


# five vowels' tracts: (Hz, width, gain) of each resonance
TRACTS = {
    "a": ((800.0, 90.0, 1.0), (1300.0, 110.0, 0.6), (2900.0, 160.0, 0.35), (3900.0, 200.0, 0.2)),
    "i": ((320.0, 70.0, 1.0), (2500.0, 140.0, 0.5), (3200.0, 160.0, 0.35), (3900.0, 200.0, 0.2)),
    "u": ((350.0, 70.0, 1.0), (1300.0, 120.0, 0.45), (2600.0, 160.0, 0.25), (3700.0, 200.0, 0.15)),
    "e": ((520.0, 80.0, 1.0), (2000.0, 130.0, 0.55), (2800.0, 160.0, 0.35), (3900.0, 200.0, 0.2)),
    "o": ((500.0, 80.0, 1.0), (900.0, 100.0, 0.6), (2800.0, 160.0, 0.3), (3800.0, 200.0, 0.15)),
}


def envelope(f, shift=1.0, tract=FORMANTS):
    """A vocal tract: four resonances over a floor; shift moves them all up the frequency axis."""
    f = np.asarray(f, float) / shift
    return sum(g / np.sqrt(1 + ((f - c) / w) ** 2) for c, w, g in tract) + 0.02


def voice(midi, amps=None, shift=1.0, top=6000.0, tract=FORMANTS):
    """A source-filter tone on the pitch curve `midi` (a value a sample). amps: the harmonics' amplitudes in
    place of the tract's (then the level does not move with the pitch)."""
    hz = hz_of(midi)
    phase = 2 * np.pi * np.cumsum(hz) / SR
    y = np.zeros(len(hz))
    count = len(amps) if amps is not None else int(top / hz.min())
    for k in range(1, count + 1):
        a = amps[k - 1] if amps is not None else envelope(k * hz, shift, tract) / k
        y += a * np.sin(k * phase)
    return y


def hiss(n, lowest=3000.0, seed=3):
    """n samples of noise from `lowest` Hz up, at a level (rms) of 1."""
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[np.fft.rfftfreq(n, 1 / SR) < lowest] = 0
    out = np.fft.irfft(spec, n)
    return out / np.sqrt(np.mean(out**2))


class Take:
    """Notes put one after another with a rest between: the audio, the pitch asked and the notes' spans."""

    def __init__(self, gap=0.15):
        self.gap, self.audio, self.curve, self.notes = gap, [np.zeros(int(gap * SR))], [np.zeros(int(gap * SR))], []

    def add(
        self, midi, dur, *, amps=None, shift=1.0, vib=None, scoop=None, rise=10.0, fall=30.0, lvib=0.0, db=0.0,
        asked=0.0, sung=None, late=0.0, first=True, last=True, sound="a", tract=FORMANTS, cons=None, onset=None,
        grid=None,
    ):  # fmt: skip
        """vib: (Hz, cents each way, s it starts at). scoop: (cents, ms; or a curve in cents). rise, fall: ms of
        the level's straight ramps. lvib: dB each way with the vibrato. sung: the pitch really sung when it is
        not the one asked. late: s the sound starts after the note. cons: (s, dB) the next note's consonant as a
        plan lays it, inside the end of this note: a hiss that long, that far under (or over) the vowel, the
        voice over where it starts and the pitch asked running on through it. onset: (ms, level against the
        vowel's, voiced) this note's own consonant, in the rest before the note up to where the vowel starts.
        grid: s the note was written at before a performance moved it to where it is."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        curve = np.full(n, float(midi))
        if scoop is not None:
            cents, ms_ = scoop
            curve -= cents / 100 * 0.5 * (1 + np.cos(np.pi * np.clip(t / (ms_ / 1000), 0, 1)))
        swing = np.zeros(n)
        if vib is not None:
            rate, cents, delay = vib
            swing = np.sin(2 * np.pi * rate * (t - delay)) * (t >= delay)
            curve += cents / 100 * swing
        level = np.clip((t - late) / (rise / 1000), 0, 1) * np.clip((dur - t) / (fall / 1000), 0, 1)
        level = level * 10 ** ((db + lvib * swing) / 20)
        y = 0.1 * voice(curve if sung is None else np.full(n, float(sung)), amps, shift, tract=tract) * level
        at = sum(len(x) for x in self.audio) / SR
        until = None
        if cons is not None:
            k = int(cons[0] * SR)
            rms = np.sqrt(np.mean(y[int(0.1 * n) : int(0.5 * n)] ** 2))
            y = y * (1 - np.clip((np.arange(n) - (n - k)) / (0.005 * SR), 0, 1))  # the voice is over in 5 ms
            y[n - k :] += hiss(k) * rms * 10 ** (cons[1] / 20)
            until = at + dur - cons[0]
        self.notes.append(
            ms.Span(len(self.notes), at, at + dur, int(midi), sound, at + late, first, last, asked, sound, until, grid)
        )
        if onset is not None:
            k = int(onset[0] / 1000 * SR)
            rms = np.sqrt(np.mean(y[int(0.3 * n) : int(0.7 * n)] ** 2))
            before = (
                np.sqrt(2) * np.sin(2 * np.pi * float(hz_of(midi)) * np.arange(k) / SR) if onset[2] else hiss(k, 0.0)
            )
            self.audio[-1][len(self.audio[-1]) - k :] += before * rms * onset[1]
        self.audio += [y, np.zeros(int(self.gap * SR))]
        self.curve += [curve, np.zeros(int(self.gap * SR))]
        return self

    def measure(self, noise=0.0, seed=1, **more):
        y = np.concatenate(self.audio)
        if noise:
            y = y + noise * np.random.default_rng(seed).standard_normal(len(y))
        curve = np.concatenate(self.curve)
        f0 = np.where(curve > 0, hz_of(curve), 0.0)[HOP // 2 :: HOP]
        return ms.measure(y.astype(np.float32), None, f0, None, notes=self.notes, **more)


def one(midi=62, dur=1.0, **kw):
    return Take().add(midi, dur, **kw)


# ---------------------------------------------------------------- the spectrum
@pytest.mark.parametrize("midi", [57, 64, 76])
def test_presence_h1h2_h1a3_and_level_read_what_was_planted(midi):
    hz = float(hz_of(midi))
    k = np.arange(1, int(5500 / hz) + 1) * hz
    amps = np.full(len(k), 0.05)
    amps[0], amps[1] = 1.0, 10 ** (-6 / 20)  # the second harmonic 6 dB under the first
    amps[(k >= 2500) & (k <= 3500)] = 0.05 * np.linspace(1.0, 2.0, int(((k >= 2500) & (k <= 3500)).sum()))
    got = one(midi, amps=amps).measure()["notes"][0]
    low, high = (amps[k < 1000] ** 2).sum(), (amps[(k >= 2000) & (k < 5000)] ** 2).sum()
    assert got["h1h2"] == pytest.approx(6.0, abs=0.5)
    assert got["presence"] == pytest.approx(10 * np.log10(high / low), abs=0.5)
    assert got["h1a3"] == pytest.approx(-20 * np.log10(amps[(k >= 2500) & (k <= 3500)].max()), abs=0.5)
    assert got["level"] == pytest.approx(10 * np.log10(0.01 * (amps**2).sum() / 2), abs=0.5)
    assert abs(got["off"]) <= 5.0


def test_low_and_air_read_what_was_planted():
    low = np.array([0.5, 1.0, 0.5, 0.25, 0.25])  # G3: one harmonic under 250 Hz, four from there to 1 kHz
    got = one(55, amps=low).measure()["notes"][0]
    assert got["low"] == pytest.approx(10 * np.log10(low[0] ** 2 / (low[1:] ** 2).sum()), abs=0.5)
    air = np.zeros(13)  # A5: the first harmonic under 1 kHz, the 7th to the 13th at 6-12 kHz
    air[0], air[6:] = 1.0, 0.1
    got = one(81, amps=air).measure()["notes"][0]
    assert got["air"] == pytest.approx(10 * np.log10((air[6:] ** 2).sum()), abs=0.5)


def test_the_bands_hold_the_harmonics_and_the_noise_apart():
    amps = np.zeros(40)  # A3: harmonics up to 8.8 kHz
    amps[:4], amps[4:9], amps[9:18], amps[18:36] = 1.0, 0.5, 0.25, 0.125
    k = np.arange(1, 41) * 220.0
    quiet, loud = one(57, amps=amps).measure(noise=0.002), one(57, amps=amps).measure(noise=0.004)
    for band, (lo, hi) in enumerate(ms.BANDS[:4]):
        want = 10 * np.log10(0.01 * (amps[(k >= lo) & (k < hi)] ** 2).sum() / 2)
        assert quiet["notes"][0]["harm"][band] == pytest.approx(want, abs=0.5)
    for band, (lo, hi) in enumerate(ms.BANDS):  # white noise: each band holds its share of the whole
        want = 10 * np.log10(0.002**2 * (hi - lo) / (SR / 2))
        assert quiet["notes"][0]["noise"][band] == pytest.approx(want, abs=0.5)
    change = ms.paired(loud, quiet)  # twice the noise is 6 dB more of it, in every band, and no more harmonics
    assert change["noise"] == pytest.approx([6.0] * 5, abs=0.5)
    assert change["noise_hi"] == pytest.approx(6.0, abs=0.5)
    assert change["harm"][:3] == pytest.approx([0.0, 0.0, 0.0], abs=0.5)
    assert change["presence"] == pytest.approx(0.0, abs=0.5)


def test_sibilance_is_the_level_at_5_to_10_khz_on_the_sibilants():
    take = one(62)
    rng = np.random.default_rng(4)
    hiss = rng.standard_normal(int(0.1 * SR))
    spec = np.fft.rfft(hiss)
    f = np.fft.rfftfreq(len(hiss), 1 / SR)
    spec[(f < 5500) | (f > 9500)] = 0
    hiss = np.fft.irfft(spec, len(hiss))
    hiss *= 0.02 / np.sqrt(np.mean(hiss**2))
    take.audio[0] = np.concatenate([hiss[: len(take.audio[0])], np.zeros(max(0, len(take.audio[0]) - len(hiss)))])
    got = take.measure(sibilant=[(0.02, 0.08)])["take"]
    assert got["sibilance"] == pytest.approx(20 * np.log10(0.02), abs=0.5)
    assert np.isnan(take.measure()["take"]["sibilance"])  # no sibilant: nothing to read


# ---------------------------------------------------------------- noise in the voice
@pytest.mark.parametrize("want", [5.0, 10.0, 20.0, 30.0, 40.0])
def test_hnr_reads_the_ratio_that_was_planted(want):
    take = one(57, 1.2, rise=1.0, fall=1.0)
    power = float(np.mean(take.audio[1] ** 2))
    got = take.measure(noise=np.sqrt(power / 10 ** (want / 10)))["notes"][0]
    assert got["hnr"] == pytest.approx(want, abs=0.5)


def test_cpp_and_the_rough_measures_follow_the_noise_and_the_modulation():
    clean = one(57, 1.0).measure()["notes"][0]
    noisy = one(57, 1.0).measure(noise=0.02)["notes"][0]
    assert noisy["cpp"] < clean["cpp"] - 3
    assert noisy["jitter"] > clean["jitter"] and noisy["shimmer"] > clean["shimmer"]
    assert clean["jitter"] < 0.2 and clean["shimmer"] < 1.0
    growl = one(57, 1.0)
    t = np.arange(len(growl.audio[1])) / SR
    growl.audio[1] = growl.audio[1] * (1 + 0.6 * np.sin(2 * np.pi * 70 * t))
    assert growl.measure()["notes"][0]["am"] > 3 * max(clean["am"], 0.02)
    half = one(57, 1.0)  # a tone an octave under, as a growl's second vibrator gives
    half.audio[1] = half.audio[1] + 0.3 * 0.1 * voice(np.full(len(t), 45.0))[: len(t)]
    assert half.measure()["notes"][0]["sub"] > clean["sub"] + 10


def test_a_moving_pitch_has_no_steady_part_to_read_hnr_on():
    got = one(62, 1.2, vib=(5.5, 50, 0.0)).measure()["notes"][0]
    assert np.isnan(got["hnr"]) and np.isnan(got["cpp"])


# ---------------------------------------------------------------- vibrato
VIBRATOS = [(5.5, 50, 0.3), (4.8, 20, 0.4), (6.0, 100, 0.2), (5.2, 35, 0.5)]


@pytest.mark.parametrize("vib", VIBRATOS)
@pytest.mark.parametrize("ask", [True, False])
def test_vibrato_rate_extent_and_delay_read_what_was_planted(vib, ask):
    asked = {0: {"vib": {"rate": vib[0]}}} if ask else None
    got = one(62, 1.4, vib=vib).measure(asked=asked)["notes"][0]
    assert got["vib"] is True and got["vib_asked"] is ask
    assert got["vib_rate"] == pytest.approx(vib[0], abs=0.2)
    assert got["vib_cents"] == pytest.approx(vib[1], abs=5.0)
    assert got["vib_delay"] == pytest.approx(vib[2], abs=0.05)


def test_vibrato_recall_is_whole_on_planted_vibratos_and_none_on_straight_notes():
    take = Take()
    for rate, cents, delay in [(5.0, 20, 0.3), (5.5, 25, 0.2), (5.8, 40, 0.3), (4.9, 70, 0.4), (5.2, 150, 0.3)]:
        take.add(62, 1.2, vib=(rate, cents, delay))
    asked = {i: {"vib": {"rate": 5.3}} for i in range(5)}
    got = take.measure(asked=asked)["take"]
    assert got["vib_recall"] == 1.0 and got["vib_share"] == 1.0
    straight = Take().add(62, 1.2).add(64, 0.9, scoop=(120, 110)).add(60, 1.0, vib=(5.5, 6, 0.2))
    got = straight.measure(asked={i: {"vib": {"rate": 5.5}} for i in range(3)})
    assert got["take"]["vib_recall"] == 0.0 and got["take"]["vib_share"] == 0.0
    assert [n["vib"] for n in got["notes"]] == [False, False, False]
    assert np.isnan(Take().add(62, 0.3).measure()["take"]["vib_recall"])  # none asked: no share to give


def test_the_levels_vibrato_reads_what_was_planted():
    flat = np.array([1.0, 0.5, 0.3, 0.2])  # no tract: the level does not move with the pitch by itself
    got = one(62, 1.4, amps=flat, vib=(5.5, 40, 0.2), lvib=3.0).measure()["notes"][0]
    assert got["lvib"] == pytest.approx(3.0, abs=0.5)
    assert one(62, 1.4, amps=flat, vib=(5.5, 40, 0.2)).measure()["notes"][0]["lvib"] == pytest.approx(0.0, abs=0.5)


# ---------------------------------------------------------------- the pitch
def test_the_sung_pitch_is_read_within_5_cents_beside_the_pitch_asked():
    n = int(1.0 * SR)
    sung = 62 + 2.0 * np.linspace(-1, 1, n) ** 2 - 1.0  # a bend of two semitones
    y = 0.1 * voice(sung)
    guide = np.full(n // HOP + 1, float(hz_of(62)))  # asked: the note, flat
    hz, share, level = ms.track(y, guide)
    at = np.clip(((np.arange(len(hz)) + 0.5) * ms.THOP).astype(int), 0, n - 1)
    inner = slice(8, len(hz) - 8)
    assert np.abs(1200 * np.log2(hz[inner] / hz_of(sung[at][inner]))).max() <= 5.0
    assert share[inner].min() > 0.8
    silent = ms.track(np.zeros(n), guide)[0]
    assert np.isnan(silent).all()
    assert np.isnan(ms.track(y, np.zeros(len(guide)))[0]).all()  # nothing asked: nothing read


@pytest.mark.parametrize("scoop", [(100, 110), (220, 200), (60, 90), (40, 80)])
def test_a_scoop_reads_the_cents_that_were_planted(scoop):
    got = one(62, 0.8, scoop=scoop).measure()["notes"][0]
    assert got["scoop"] == pytest.approx(scoop[0], abs=5.0)
    assert abs(got["off"]) <= 5.0


def test_scoop_share_counts_the_notes_that_come_in_40_cents_or_more_under():
    take = Take().add(60, 0.6).add(62, 0.6, scoop=(120, 100)).add(64, 0.6, scoop=(20, 80)).add(65, 0.6, scoop=(80, 90))
    assert take.measure()["take"]["scoop_share"] == 0.5


def test_a_gesture_reads_how_much_of_what_was_asked_was_sung():
    t = np.arange(int(0.7 * SR) // ms.THOP + 1) * ms.THOP / SR
    curve = -150 * 0.5 * (1 + np.cos(np.pi * np.clip(t / 0.12, 0, 1)))  # the scoop asked: 150 cents over 120 ms
    asked = {0: {"gesture": {"kind": "scoop", "cents": curve}}, 1: {"gesture": {"kind": "scoop", "cents": curve}}}
    plain = Take().add(62, 0.7).add(65, 0.7).measure()
    whole = Take().add(62, 0.7, scoop=(150, 120)).add(65, 0.7, scoop=(150, 120)).measure(asked=asked)
    part = Take().add(62, 0.7, scoop=(105, 120)).add(65, 0.7, scoop=(105, 120)).measure(asked=asked)
    got = ms.paired(whole, plain)
    assert got["gesture_gain"] == pytest.approx(1.0, abs=0.05) and got["gesture_r"] > 0.97
    assert got["gesture"]["scoop"]["notes"] == 2
    assert ms.paired(part, plain)["gesture_gain"] == pytest.approx(0.7, abs=0.05)
    none = ms.paired(Take().add(62, 0.7).add(65, 0.7).measure(asked=asked), plain)
    assert none["gesture_gain"] == pytest.approx(0.0, abs=0.05)
    assert np.isnan(ms.paired(plain, plain)["gesture_gain"])  # none asked
    gain, r = ms.gesture(0.5 * curve + 3.0, curve)
    assert gain == pytest.approx(0.5, abs=0.05) and r == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(ms.gesture(np.zeros(5), np.zeros(5))[0])


def test_a_drop_at_a_notes_end_is_matched_from_the_end():
    n = int(0.7 * SR) // ms.THOP + 1
    t = (np.arange(n) * ms.THOP / SR)[::-1]  # time before the note's end
    curve = -200 * np.clip(1 - t / 0.12, 0, 1)
    asked = {0: {"gesture": {"kind": "drop", "cents": curve, "anchor": "end"}}}
    styled, plain = Take(), Take()
    plain.add(62, 0.7)
    styled.add(62, 0.7)
    m = int(0.7 * SR)
    fall = 62 - 2.0 * np.clip(1 - (0.7 - np.arange(m) / SR) / 0.12, 0, 1)
    styled.audio[1] = (
        0.1 * voice(fall) * np.clip((0.7 - np.arange(m) / SR) / 0.03, 0, 1) * np.clip(np.arange(m) / SR / 0.01, 0, 1)
    )
    styled.curve[1] = fall
    got = ms.paired(styled.measure(asked=asked), plain.measure())
    assert got["gesture"]["drop"]["gain"] == pytest.approx(1.0, abs=0.1)


def test_a_high_note_is_checked_by_its_harmonics_at_the_pitch_asked():
    right = one(84, 0.6).measure()
    wrong = one(84, 0.6, sung=79).measure()  # a fourth under: what a voice past its range gives
    assert right["notes"][0]["high_ok"] is True and right["take"]["high_ok"] == 1.0
    assert wrong["notes"][0]["high_ok"] is False and wrong["take"]["high_ok"] == 0.0
    low = one(62, 0.6).measure()
    assert low["notes"][0]["high_ok"] is None and np.isnan(low["take"]["high_ok"])


# ---------------------------------------------------------------- formants
@pytest.mark.parametrize("shift", [1.03, 1.05, 0.96])
def test_a_formant_shift_reads_the_percent_that_was_planted(shift):
    pitches = (57, 60, 62, 64, 67, 69, 72, 74)
    styled, plain = Take(0.05), Take(0.05)
    for m in pitches:
        styled.add(m, 0.4, shift=shift)
        plain.add(m, 0.4)
    got = ms.paired(styled.measure(), plain.measure())
    assert got["formant"] == pytest.approx(100 * (shift - 1), abs=0.7)
    assert got["formant_pitches"] == 8


def test_formant_lag_fits_each_vowel_by_itself_and_reads_nothing_from_nothing():
    def partials(midi, shift, peak):
        f = np.arange(1, int(5000 / hz_of(midi)) + 1) * float(hz_of(midi))
        return [(x, 20 * np.log10(1 / np.sqrt(1 + ((x / shift - peak) / 150) ** 2) + 0.05)) for x in f]

    pitches = (57, 59, 60, 62, 64, 65, 67, 69)
    styled = [partials(m, 1.05, 800) for m in pitches] + [partials(m, 1.05, 2200) for m in pitches]
    plain = [partials(m, 1.0, 800) for m in pitches] + [partials(m, 1.0, 2200) for m in pitches]
    sounds = ["a"] * 8 + ["i"] * 8
    assert ms.formant_lag(styled, plain, sounds) == pytest.approx(5.0, abs=0.7)
    assert np.isnan(ms.formant_lag([], []))
    assert np.isnan(ms.formant_lag([[(200.0, 0.0)]], [[(200.0, 0.0)]]))


# ---------------------------------------------------------------- the level in time
@pytest.mark.parametrize("ramp", [(10.0, 30.0), (40.0, 100.0), (80.0, 300.0)])
def test_attack_and_release_read_the_ramps_that_were_planted(ramp):
    got = one(62, 1.0, rise=ramp[0], fall=ramp[1]).measure()["notes"][0]
    assert got["attack"] == pytest.approx(0.8 * ramp[0], abs=3.0)  # 10 to 90 % of a straight ramp
    assert got["release"] == pytest.approx(0.8 * ramp[1], abs=3.0)


def test_attack_is_read_at_line_starts_and_release_at_line_ends_only():
    take = Take(0.0).add(62, 0.5, last=False).add(64, 0.5, first=False)
    first, second = take.measure()["notes"]
    assert np.isfinite(first["attack"]) and np.isnan(first["release"])
    assert np.isnan(second["attack"]) and np.isfinite(second["release"])
    assert np.isnan(ms.rise(np.zeros(SR), SR, 220.0, 0.1, 0.5))  # silence: no rise
    assert np.isnan(ms.rise(np.ones(SR), SR, 220.0, 0.1, 0.5))  # inside the sound: no rise either


def test_onsets_read_how_late_the_vowel_is():
    take = Take().add(60, 0.5, late=0.03).add(62, 0.5, late=0.05, first=False).add(64, 0.5, late=0.01, first=False)
    got = take.measure()
    assert [n["late"] for n in got["notes"]] == pytest.approx([30.0, 50.0, 10.0], abs=0.2)
    assert got["take"]["late"] == pytest.approx(30.0, abs=0.2)  # line starts only
    assert got["take"]["onset_sd"] == pytest.approx(np.std([30.0, 50.0, 10.0]), abs=0.2)
    assert got["notes"][1]["attack"] != got["notes"][1]["attack"]  # nan: not a line start


def test_the_notes_levels_spread_and_how_they_follow_what_was_asked():
    levels = [0.0, -3.0, -6.0, -9.0, -12.0, -4.0]
    asked = [0.0, -2.0, -6.0, -10.0, -12.0, -4.0]  # the sung level is 1 dB off what was asked on two notes
    take = Take()
    for db, want in zip(levels, asked):
        take.add(62, 0.5, db=db, asked=want)
    got = take.measure()["take"]
    assert got["level_sd"] == pytest.approx(np.std(levels), abs=0.5)
    assert got["level_range"] == pytest.approx(np.percentile(levels, 90) - np.percentile(levels, 10), abs=0.5)
    rest = np.array(levels) - np.median(levels) - (np.array(asked) - np.median(asked))
    assert got["follows_res"] == pytest.approx(np.median(np.abs(rest)), abs=0.5)
    even = Take().add(62, 0.5).add(62, 0.5)
    assert np.isnan(even.measure()["take"]["follows_res"])  # the score asks nothing
    assert ms.paired(take.measure(), even.measure())["level_sd"] == pytest.approx(np.std(levels), abs=0.5)


def test_loudness_and_crest_read_a_sine_as_the_standard_says():
    t = np.arange(2 * SR) / SR
    sine = np.sin(2 * np.pi * 997 * t)
    assert ms.lufs(sine) == pytest.approx(-3.01, abs=0.1)  # ITU-R BS.1770: a full-scale 997 Hz sine
    assert ms.lufs(0.1 * sine) == pytest.approx(-23.01, abs=0.1)
    assert ms.lufs(np.sin(2 * np.pi * 100 * t)) < ms.lufs(sine) - 1  # the weighting: less of the lows
    assert ms.lufs(np.sin(2 * np.pi * 4000 * t)) > ms.lufs(sine) + 1  # more of the highs
    half = np.r_[np.ones(SR, bool), np.zeros(SR, bool)]
    assert ms.lufs(np.r_[sine[:SR], np.zeros(SR)], SR, half) == pytest.approx(-3.01, abs=0.1)
    assert np.isnan(ms.lufs(np.zeros(0)))
    flat = np.zeros(8)
    flat[0] = 1.0
    got = one(69, 1.0, amps=flat, rise=1.0, fall=1.0).measure()["take"]  # one sine at 0.1
    assert got["crest"] == pytest.approx(3.01, abs=0.5)
    assert got["loudness"] == pytest.approx(-0.691 + 10 * np.log10(0.005) - 0.7, abs=1.0)


# ---------------------------------------------------------------- faults
def test_leaks_clicks_and_rest_noise_are_counted():
    clean = Take(0.6).add(62, 0.6).add(64, 0.6)
    got = clean.measure()["take"]
    assert got["leaks"] == 0 and got["clicks"] == 0 and got["rest_noise"] < -60
    leak = Take(0.6).add(62, 0.6).add(64, 0.6)
    n = len(leak.audio[2])
    leak.audio[2] = leak.audio[2] + 0.01 * np.sin(2 * np.pi * 300 * np.arange(n) / SR) * (
        (np.arange(n) > 0.25 * SR) & (np.arange(n) < 0.35 * SR)
    )
    assert leak.measure()["take"]["leaks"] == 1
    click = Take(0.6).add(62, 0.6)
    click.audio[2][5000] = 0.5
    assert click.measure()["take"]["clicks"] >= 1
    quiet = Take(0.6).add(62, 0.6, rise=1, fall=1)
    sung = np.sqrt(np.mean(quiet.audio[1] ** 2))
    floor = quiet.measure(noise=sung * 10 ** (-50 / 20))["take"]  # noise 50 dB under the voice
    assert floor["rest_noise"] == pytest.approx(-50.0, abs=1.5) and floor["leaks"] == 0


# ---------------------------------------------------------------- the pieces around the measures
def test_the_moved_measures_are_the_ones_the_song_tools_use():
    from hinase_toki.song import human, judge

    assert human.cycles is ms.cycles and human.hnr is ms.hnr and judge.clicks is ms.clicks
    y = (0.1 * voice(np.full(SR, 64.0))).astype(np.float32)
    assert human.roughness(y, 0.1, 0.9, f0=329.6) == ms.roughness(y, 0.1, 0.9, SR, 329.6)
    assert human.roughness(y, 0.1, 0.9)["f0"] == pytest.approx(329.6, abs=1.0)  # its pitch found when not given
    assert np.isnan(ms.roughness(y, 0.1, 0.9, SR, float("nan"))["jitter"])


def test_the_meter_reads_only_the_engines_rate():
    with pytest.raises(ValueError, match="44100"):
        ms.measure(np.zeros(100), None, None, None, notes=[], sr=48000)


def test_an_empty_take_measures_to_nothing_without_failing():
    got = ms.measure(np.zeros(SR, np.float32), None, None, None, notes=[])
    assert got["notes"] == [] and got["take"]["notes"] == 0 and np.isnan(got["take"]["presence"])
    silent = ms.measure(
        np.zeros(SR, np.float32), None, None, None, notes=[ms.Span(0, 0.1, 0.6, 62, "a", 0.1, True, True, 0.0)]
    )
    assert np.isnan(silent["notes"][0]["off"]) and silent["notes"][0]["vib"] is False
    assert ms.paired(silent, silent)["notes"] == 1


def test_a_song_of_the_stand_in_voice_is_measured_with_its_plan(voice):
    N = toki.Note
    score = toki.Score([N("か", "A4", 1), N("ぜ", "C5", 1), N.rest(1), N("ら", "B4", 2, dyn=-3.0)], tempo=120)
    song = voice.sing(score)
    notes = ms.spans(score, song.plan)
    assert [(n.lyric, n.midi, n.first, n.last, n.sound) for n in notes] == [
        ("か", 69, True, False, "a"),
        ("ぜ", 72, False, True, "e"),
        ("ら", 71, True, True, "a"),
    ]
    assert notes[2].asked == -3.0 and notes[0].start == 0.0 and notes[2].start == pytest.approx(1.5)
    said = ms.phones(song.plan)
    assert [p[0] for p in said if p[3] == 1] == ["z", "e"]
    vowel = next(p for p in said if p[0] == "e")
    assert notes[1].vowel == pytest.approx(vowel[1])  # the vowel's start is the plan's
    f0 = ms.plan_f0(song.plan, song.seconds)
    assert f0[int(0.25 * SR / HOP)] == pytest.approx(440.0 * 2 ** (0.2 / 12), rel=1e-3)  # the stand-in sings 0.2 over
    assert f0[int(1.25 * SR / HOP)] == 0.0  # the rest
    got = ms.measure(song.audio, song.plan, None, score)
    assert [n["index"] for n in got["notes"]] == [0, 1, 3] and got["take"]["notes"] == 3
    assert all(abs(n["off"] - 20.0) <= 5.0 for n in got["notes"])  # a sine at the pitch asked
    assert got["take"]["leaks"] >= 1  # the stand-in vocoder hums through the rest: a leak, and counted
    bare = ms.spans(score)  # without a plan: the vowel at the note's start, the lyric as the sound
    assert [n.vowel for n in bare] == [n.start for n in bare] and bare[0].sound == "か"
    other = toki.Score([N("あ", "A4", 1)], tempo=120)
    assert ms.spans(other, song.plan)[0].vowel == 0.0  # a plan of another score is not used
    flat = ms.measure(song.audio, None, None, score)  # and without a plan the notes' own pitch is the guide
    assert all(abs(n["off"] - 20.0) <= 5.0 for n in flat["notes"])


# ---------------------------------------------------------------- what a sung line does to the measures
def _hnr_noise(take, hnr):
    """White noise that far under the take's first note."""
    return float(np.sqrt(np.mean(take.audio[1][: len(take.audio[1]) // 2] ** 2) / 10 ** (hnr / 10)))


@pytest.mark.parametrize("dur, cons", [(0.2, 0.06), (0.4, 0.1), (0.5, 0.16), (1.0, 0.16)])
def test_a_vowel_is_read_up_to_where_the_next_notes_consonant_starts(dur, cons):
    alone = Take().add(64, dur, rise=5.0, fall=5.0, cons=(cons, -200.0))  # the same vowel, nothing after it
    sigma = _hnr_noise(alone, 30.0)
    followed = Take().add(64, dur, rise=5.0, fall=5.0, cons=(cons, -15.0))  # an s 15 dB under the vowel
    assert followed.notes[0].vowel_end == pytest.approx(followed.notes[0].end - cons)
    a, b = alone.measure(noise=sigma)["notes"][0], followed.measure(noise=sigma)["notes"][0]
    for key in ("noise_hi", "air", "level", "presence", "h1h2", "off"):
        assert b[key] == pytest.approx(a[key], abs=0.5), key
    assert b["noise"][2:4] == pytest.approx(a["noise"][2:4], abs=0.5)
    if dur >= 0.4:  # long enough to hold a steady stretch: the noise planted in the vowel is what is read
        assert b["hnr"] == pytest.approx(30.0, abs=0.5)
        # a vowel this short holds two or three windows of the noise: one draw of it scatters by 0.3 dB
        read = [followed.measure(noise=sigma, seed=seed)["notes"][0]["noise_hi"] for seed in (1, 2, 3, 4)]
        assert np.mean(read) == pytest.approx(10 * np.log10(sigma**2 * 6000 / (SR / 2)), abs=0.5)
    unknown = Take().add(64, dur, rise=5.0, fall=5.0, cons=(cons, -15.0))
    unknown.notes[0] = ms.Span(*[getattr(unknown.notes[0], k) for k in ("index", "start", "end", "midi", "lyric")],
                               unknown.notes[0].vowel, True, True, 0.0)  # fmt: skip
    blind = unknown.measure(noise=sigma)["notes"][0]  # without the vowel's end the consonant is read with it
    assert blind["noise_hi"] > a["noise_hi"] + 3.0


def test_the_vowels_end_is_the_plans_and_without_a_plan_the_notes(voice):
    N = toki.Note
    score = toki.Score([N("か", "A4", 1), N("ぜ", "C5", 3), N("す", "D5", 2), N.rest(1)], tempo=120)
    song = voice.sing(score)
    notes = ms.spans(score, song.plan)
    said = ms.phones(song.plan)
    z, s = (next(p for p in said if p[0] == ph) for ph in ("z", "s"))
    assert z[1] < notes[0].end and s[1] < notes[1].end  # the next note's consonant lies inside the note before
    assert notes[0].vowel_end == pytest.approx(z[1]) and notes[1].vowel_end == pytest.approx(s[1])
    assert notes[2].vowel_end == pytest.approx(notes[2].end, abs=0.02)  # a line's last vowel runs to its end
    a, b = ms._vowel_part(notes[1])
    assert notes[1].vowel + ms.EDGE <= a and b <= s[1] - ms.EDGE + 1e-9
    assert all(n.vowel_end is None for n in ms.spans(score))


@pytest.mark.parametrize(
    "midi, dur, vib", [(60, 0.7, (5.2, 40)), (60, 1.0, (4.9, 32)), (67, 0.7, (5.0, 110)), (72, 1.0, (5.2, 40))]
)
def test_a_vibrato_is_read_on_the_vowel_and_not_on_the_consonant_after_it(midi, dur, vib):
    take = Take().add(midi, dur, vib=(vib[0], vib[1], 0.0), fall=5.0, cons=(0.08, -20.0))
    got = take.measure(asked={0: {"vib": {"rate": vib[0]}}})["notes"][0]
    assert got["vib"] is True
    assert got["vib_rate"] == pytest.approx(vib[0], abs=0.2)
    assert got["vib_cents"] == pytest.approx(vib[1], abs=5.0)
    assert got["vib_delay"] == pytest.approx(0.0, abs=0.05)
    assert np.isnan(got["trace"][-8:]).all()  # no pitch is read in the consonant


@pytest.mark.parametrize("midi", [55, 56, 57, 58, 60])
@pytest.mark.parametrize("vib", [(4.6, 20), (5.2, 20), (6.5, 20)])
def test_a_short_low_notes_vibrato_is_found_and_its_fade_is_not_read_as_pitch(midi, vib):
    got = one(midi, 0.6, vib=(vib[0], vib[1], 0.0)).measure(asked={0: {"vib": {"rate": vib[0]}}})["notes"][0]
    assert got["vib"] is True
    assert got["vib_rate"] == pytest.approx(vib[0], abs=0.2)
    assert got["vib_cents"] == pytest.approx(vib[1], abs=5.0)
    assert np.nanmax(np.abs(one(midi, 0.6).measure()["notes"][0]["trace"])) < 30.0  # a straight note, to its end


@pytest.mark.parametrize("midi, hnr, cents", [(57, 40.0, 40), (57, 40.0, 110), (57, 30.0, 55), (69, 40.0, 110)])
def test_a_vibrato_does_not_read_as_noise(midi, hnr, cents):
    take = one(midi, 1.2, rise=5.0, fall=5.0, vib=(5.2, cents, 0.0))
    sigma = _hnr_noise(take, hnr)
    got = take.measure(noise=sigma)["notes"][0]
    assert got["noise_hi"] == pytest.approx(10 * np.log10(sigma**2 * (8000 - 2000) / (SR / 2)), abs=0.5)
    for band in (2, 3):
        lo, hi = ms.BANDS[band]
        assert got["noise"][band] == pytest.approx(10 * np.log10(sigma**2 * (hi - lo) / (SR / 2)), abs=0.5)


@pytest.mark.parametrize("want", [10.0, 20.0, 30.0])
def test_hnr_and_cpp_are_read_on_a_pitch_that_drifts_as_a_sung_notes_does(want):
    n = int(1.0 * SR)
    drift = 62 + 3.0 * np.arange(n) / SR  # 3 semitones a second: more than most of a real plan's notes move
    amps = 1 / np.arange(1, 13)  # the same at every pitch: the level, and so the ratio planted, does not drift
    take = one(62, 1.0, rise=1.0, fall=1.0)
    take.audio[1], take.curve[1] = 0.1 * voice(drift, amps), drift
    got = take.measure(noise=_hnr_noise(take, want))["notes"][0]
    assert got["hnr"] == pytest.approx(want, abs=0.5) and np.isfinite(got["cpp"])
    fast = one(62, 1.0, rise=1.0, fall=1.0)
    fast.audio[1], fast.curve[1] = 0.1 * voice(62 + 6.0 * np.arange(n) / SR), 62 + 6.0 * np.arange(n) / SR
    assert np.isnan(fast.measure()["notes"][0]["hnr"])  # past `STEADY`: not read


ONSETS = [None, (40, 0.3, True), (80, 0.3, True), (30, 0.2, True), (40, 0.3, False), (100, 0.12, False)]


@pytest.mark.parametrize("onset", ONSETS)
def test_attack_is_the_vowels_own_rise_whatever_consonant_stands_before_it(onset):
    got = Take(0.3).add(64, 0.8, rise=20.0, onset=onset).measure()["notes"][0]
    assert got["attack"] == pytest.approx(16.0, abs=3.0)  # 10 to 90 % of a straight 20 ms ramp


@pytest.mark.parametrize("bump", [0.86, 0.94])
def test_attack_does_not_turn_on_whether_a_first_swell_touches_nine_tenths(bump):
    """A sung vowel often comes up at once to about where it settles, dips and comes up again. Whether the first
    swell reaches 90 % of the level moved the reading from 8 to 60 ms."""
    n, begins = SR, int(0.3 * SR)
    t = np.arange(n - begins) / SR
    level = np.interp(t, [0, 0.01, 0.02, 0.06, 0.08], [0, bump, bump, 0.88, 1.0])
    y = np.zeros(n)
    y[begins:] = 0.1 * level * np.sin(2 * np.pi * 330.0 * t)
    assert ms.onset(y, SR, 330.0, 0.3, 1.0) == pytest.approx(10.0, abs=4.0)


@pytest.mark.parametrize("length", [30.0, 60.0])
def test_attack_reads_a_vowel_that_comes_in_under_itself(length):
    """The soft onset of a style: from 6 dB under the level up to it over `length` ms, a raised cosine in dB."""

    def take(on):
        """(what is read, the time of the straight ramp that leaves as much open)."""
        t = np.arange(int(0.7 * SR)) / SR
        under = -6.0 * (0.5 + 0.5 * np.cos(np.pi * np.clip(t / (on / 1000), 0, 1))) if on else 0.0
        level = np.clip(t / 0.008, 0, 1) * 10 ** (under / 20)
        y = np.concatenate([np.zeros(int(0.3 * SR)), 0.1 * level * np.sin(2 * np.pi * 330.0 * t)])
        ramp = np.linspace(0, 1, 100001)  # one a unit long
        left = [np.maximum(0, 1 - x[x > 0.1] / 0.89).sum() for x in (level, ramp)]
        return ms.onset(y, SR, 330.0, 0.3, 1.0), 0.8 * 1000 * (left[0] / SR) / (left[1] / 100000)

    (hard, _), (soft, want) = take(0), take(length)
    assert soft == pytest.approx(want, abs=3.0) and soft > hard + 0.3 * length


def test_attack_is_none_where_the_level_stands_there_already_or_nothing_sounds():
    t = np.arange(SR) / SR
    assert np.isnan(ms.onset(np.sin(2 * np.pi * 220 * t), SR, 220.0, 0.3, 1.0))
    assert np.isnan(ms.onset(np.zeros(SR), SR, 220.0, 0.3, 1.0))
    assert np.isnan(ms.onset(np.zeros(SR), SR, 220.0, 0.3, 0.31))


@pytest.mark.parametrize("fade", [0.0, 6.0, 12.0])
def test_the_release_fade_reads_what_a_line_end_was_faded_by(fade):
    """A straight line in dB over the last 0.2 s, down by `fade` at the end: the last 60 ms lie 0.85 of it down."""
    take = Take()
    for cut in (0.0, fade):
        take.add(62, 1.0, rise=5.0, fall=1.0)
        y = take.audio[-2]
        t = np.arange(len(y)) / SR
        y *= 10 ** (-cut * np.clip((t - 0.8) / 0.2, 0, 1) / 20)
    plain, faded = (n["release_fade"] for n in take.measure()["notes"])
    assert plain == pytest.approx(0.0, abs=0.3) and faded == pytest.approx(0.85 * fade, abs=0.6)
    inside = Take().add(62, 1.0, last=False).measure()["notes"][0]
    assert np.isnan(inside["release_fade"])  # only a line's end lets go


def test_a_take_sung_quieter_is_no_less_noisy():
    """`noise_hi` falls with the level, `noise_rel` does not; more noise under the same voice moves both."""
    rng = np.random.default_rng(1)
    loud, soft, airy = (one(62, 1.0) for _ in range(3))
    hush = [0.002 * rng.standard_normal(len(x)) for x in loud.audio]
    loud.audio = [x + h for x, h in zip(loud.audio, hush)]
    soft.audio = [0.5 * x for x in loud.audio]
    airy.audio = [x + 10 ** (6 / 20) * h for x, h in zip(airy.audio, hush)]
    base = loud.measure()
    quieter, noisier = ms.paired(soft.measure(), base), ms.paired(airy.measure(), base)
    assert quieter["noise_hi"] == pytest.approx(-6.0, abs=0.2) and quieter["noise_rel"] == pytest.approx(0.0, abs=0.2)
    assert noisier["noise_rel"] == pytest.approx(6.0, abs=0.3) == pytest.approx(noisier["noise_hi"], abs=0.3)


def test_a_whispered_note_is_no_part_of_the_levels_spread_and_has_no_pitch():
    line = Take(0.0)
    for k, midi in enumerate((62, 64, 62, 65)):
        line.add(midi, 0.4, first=k == 0, last=k == 3)
    at = line.notes[2]
    y = np.concatenate(line.audio)
    a, b = int(at.start * SR), int(at.end * SR)
    y[a:b] = 10 ** (-35 / 20) * np.random.default_rng(2).standard_normal(b - a)
    f0 = np.where((c := np.concatenate(line.curve)) > 0, hz_of(c), 0.0)[HOP // 2 :: HOP]
    unsaid = ms.measure(y, None, f0, None, notes=line.notes)
    line.notes[2] = replace(at, whispered=True)
    said = ms.measure(y, None, f0, None, notes=line.notes)
    assert unsaid["take"]["level_sd"] > 3.5 and said["take"]["level_sd"] < 1.0
    note = said["notes"][2]
    assert note["whispered"] and note["high_ok"] is None and note["vib"] is False
    for key in ms.VOICED:
        assert np.isnan(note[key]), key
    assert np.isfinite(note["level"]) and np.isfinite(note["noise_hi"]) and not np.isfinite(note["trace"]).any()


def test_the_notes_the_devoice_rule_whispers_are_known_from_the_plan(voice):
    N = toki.Note
    score = toki.Score([N("か", "A4", 0.4), N("す", "A4", 0.4), N("と", "A4", 1), N("ら", "A4", 1, voi=-12)], tempo=120)
    song = voice.sing(score, seed=1, feel="plain")
    assert [n.whispered for n in ms.spans(score, song.plan)] == [False, True, False, True]
    assert [n.whispered for n in ms.spans(score)] == [False, False, False, True]  # the score holds the person's only


def test_late_is_read_against_the_written_grid_when_a_performance_moved_the_notes():
    take = Take()
    for late, moved in [(0.004, 0.012), (0.0, 0.009), (0.006, 0.015)]:
        at = sum(len(x) for x in take.audio) / SR
        take.add(62, 0.5, late=late, grid=at - moved)  # the note stands `moved` after where it was written
    got = take.measure()
    assert [n["late"] for n in got["notes"]] == pytest.approx([16.0, 9.0, 21.0], abs=0.2)
    assert got["take"]["late"] == pytest.approx(16.0, abs=0.2)
    assert got["take"]["onset_sd"] == pytest.approx(np.std([16.0, 9.0, 21.0]), abs=0.2)


def test_spans_take_the_written_starts_from_the_written_score():
    N = toki.Note
    written = toki.Score([N("あ", "A4", 1), N.rest(1), N("あ", "C5", 2)], tempo=120)
    moved = toki.Score([N.rest(0.02), N("あ", "A4", 1), N.rest(0.98), N("あ", "C5", 2)], tempo=120)
    notes = ms.spans(moved, None, written)
    assert [n.grid for n in notes] == pytest.approx([0.0, 1.0]) and notes[0].start == pytest.approx(0.01)
    y = np.zeros(int(2.2 * SR), np.float32)
    assert [n["late"] for n in ms.measure(y, None, None, moved, grid=written)["notes"]] == pytest.approx([10.0, 0.0])
    other = toki.Score([N("あ", "A4", 1)], tempo=120)
    assert [n.grid for n in ms.spans(moved, None, other)] == [None, None]  # other notes: nothing to read against


def test_the_paired_extent_of_a_vibrato_is_read_on_the_notes_that_hold_one():
    def take(cents, asked):
        t = Take()
        for i in range(10):
            held = i % 4 == 1 or i == 9
            t.add(62 + i % 5, 0.9 if held else 0.25, vib=(5.2, cents, 0.0) if cents and held else None)
        return t.measure(asked={i: {"vib": {"rate": 5.2}} for i in (1, 5, 9)} if asked else None)

    plain, styled = take(0, False), take(40, True)
    assert [n["placed"] for n in styled["notes"][:2]] == [[], ["vib"]]
    assert np.isnan(plain["notes"][0]["vib_cents"])  # a short note: no vibrato is looked for, so none is read
    assert ms.paired(styled, plain)["vib_cents"] == pytest.approx(40.0, abs=5.0)
    unasked = ms.paired(take(60, False), take(20, False))  # nothing asked: on the notes a vibrato was looked for
    assert unasked["vib_cents"] == pytest.approx(40.0, abs=5.0)
    assert unasked["vib_share"] == 0.0 and unasked["vib_rate"] == pytest.approx(0.0, abs=0.2)  # changes, both


def test_a_vibrato_asked_of_a_short_note_is_held_against_a_plain_note_that_has_none():
    plain = Take().add(62, 0.45).add(64, 0.3).measure()
    styled = Take().add(62, 0.45, vib=(6.5, 40, 0.0)).add(64, 0.3).measure(asked={0: {"vib": {"rate": 6.5}}})
    assert np.isnan(plain["notes"][0]["vib_cents"])  # under 0.5 s and not asked: not looked at
    assert ms.paired(styled, plain)["vib_cents"] == pytest.approx(40.0, abs=5.0)


def test_paired_late_is_read_on_the_line_starts():
    def take(late):
        t = Take(0.0)
        for _line in range(3):
            for i in range(6):
                t.add(62 + i, 0.4, late=late if i == 0 else 0.0, first=i == 0, last=i == 5)
            t.audio.append(np.zeros(SR // 2))
            t.curve.append(np.zeros(SR // 2))
        return t.measure()

    got = ms.paired(take(0.05), take(0.0))
    assert got["late"] == pytest.approx(50.0, abs=0.2)


def test_a_placed_measure_is_read_on_the_notes_it_was_asked_of():
    t = np.arange(int(0.5 * SR) // ms.THOP + 1) * ms.THOP / SR
    curve = -150 * 0.5 * (1 + np.cos(np.pi * np.clip(t / 0.12, 0, 1)))
    plain, styled = Take(), Take()
    for i in range(8):
        plain.add(62, 0.5)
        styled.add(62, 0.5, scoop=(150, 120) if i in (2, 5) else None)
    asked = {i: {"gesture": {"kind": "scoop", "cents": curve}} for i in (2, 5)}
    got = ms.paired(styled.measure(asked=asked), plain.measure())
    assert got["scoop"] == pytest.approx(150.0, abs=5.0)  # not the six notes that were left alone
    assert got["scoop_share"] == pytest.approx(0.25)  # a change: plain scoops nowhere
    assert ms.paired(styled.measure(), plain.measure())["scoop"] == pytest.approx(0.0, abs=5.0)  # none named: all
    rough = ms.paired(styled.measure(asked={3: {"rough": True}}), plain.measure())
    assert rough["notes"] == 8 and np.isfinite(rough["sub"])


def test_the_way_up_from_the_note_before_is_not_a_scoop():
    line = Take(0.0)
    for i, midi in enumerate((57, 60, 64, 69, 72)):  # legato, rising: each note comes in from the one under it
        way = (100.0 * (midi - (57, 57, 60, 64, 69)[i]), 80) if i else None
        line.add(midi, 0.5, scoop=way, first=i == 0, last=i == 4, rise=1.0 if i else 10.0, fall=1.0 if i < 4 else 30.0)
    got = line.measure()
    assert [n["glide"] for n in got["notes"]] == [False, True, True, True, True]
    assert all(n["scoop"] > 100 for n in got["notes"][1:])  # the way in is still read on the note
    assert got["take"]["scoop_share"] == 0.0  # and not counted: no note of the line scoops
    apart = Take().add(60, 0.6).add(64, 0.6, scoop=(120, 100))  # after a rest it is a scoop
    assert apart.measure()["take"]["scoop_share"] == 0.5


def test_a_plain_rising_line_of_the_stand_in_voice_scoops_nowhere(voice):
    N = toki.Note
    up = [N("あ", "A3", 1), N("あ", "C4", 1), N("な", "E4", 1), N("わ", "A4", 1), N("あ", "C5", 1), N("あ", "E5", 2)]
    down = [N("あ", "E5", 1), N("あ", "C5", 1), N("な", "A4", 1), N("わ", "E4", 1), N("あ", "C4", 1), N("あ", "A3", 2)]
    score = toki.Score([*up, N.rest(1), *down, N.rest(1)], tempo=120)
    song = voice.sing(score, seed=1, feel="plain")
    got = ms.measure(song.audio, song.plan, None, score)
    assert sum(n["scoop"] >= ms.SCOOP for n in got["notes"]) >= 3  # the ways up read as coming in from under
    assert got["take"]["scoop_share"] == 0.0


@pytest.mark.parametrize("asked, sung", [(69, 57), (69, 81), (62, 74), (81, 93), (84, 96), (86, 98), (84, 72)])
def test_a_note_sung_an_octave_off_is_read_an_octave_off(asked, sung):
    k = np.arange(1, 13)
    for amps in (None, 1 / k):
        got = one(asked, 0.8, sung=sung, amps=amps).measure()["notes"][0]
        assert got["off"] == pytest.approx(1200.0 * np.sign(sung - asked), abs=5.0)
        assert got["high_ok"] is (False if asked >= ms.HIGH else None)
        right = one(asked, 0.8, amps=amps).measure()["notes"][0]
        assert abs(right["off"]) <= 5.0 and right["high_ok"] is (True if asked >= ms.HIGH else None)
    guide = np.full(SR // HOP + 1, float(hz_of(asked)))
    leap = ms.octaves(0.1 * voice(np.full(SR, float(sung))), guide)
    assert np.median(leap[10:-10]) == np.sign(sung - asked)


def test_a_high_note_that_is_not_sung_is_not_ok():
    silent = Take().add(84, 0.6)
    silent.audio[1] = np.zeros_like(silent.audio[1])
    got = silent.measure()
    assert got["notes"][0]["high_ok"] is False and got["take"]["high_ok"] == 0.0


def test_a_breath_the_score_writes_is_not_a_leak():
    N = toki.Note
    score = toki.Score([N("あ", "A4", 2), N.rest(1), N("AP", None, 1), N("あ", "C5", 2), N.rest(3)], tempo=120)
    assert ms.breaths(score) == [(1.5, 2.0)]
    y = np.zeros(int(score.seconds * SR) + 2000)
    t = np.arange(SR) / SR
    for a, midi in ((0.0, 69), (2.0, 72)):
        y[int(a * SR) : int(a * SR) + SR] = (
            0.1 * voice(np.full(SR, float(midi))) * np.clip(t / 0.02, 0, 1) * np.clip((1.0 - t) / 0.05, 0, 1)
        )
    breath = hiss(SR // 2, 800.0) * 0.1 * 10 ** (-22 / 20) * np.hanning(SR // 2) * 1.6  # 22 dB under the voice
    blown = y.copy()
    blown[int(1.5 * SR) : int(1.5 * SR) + SR // 2] += breath
    assert ms.measure(blown.astype(np.float32), None, None, score)["take"]["leaks"] == 0
    leak = y.copy()  # the same sound where the score has a rest and no breath is a leak
    leak[int(3.4 * SR) : int(3.4 * SR) + SR // 2] += breath
    assert ms.measure(leak.astype(np.float32), None, None, score)["take"]["leaks"] == 1
    from hinase_toki.song import audit

    assert audit.audit(blown.astype(np.float32), score)["leaks"] == []  # as the audit counts them
    assert len(audit.audit(leak.astype(np.float32), score)["leaks"]) == 1


# ---------------------------------------------------------------- what a caller can hand in
def _tone(seconds, hz=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.1 * sum(np.sin(2 * np.pi * k * hz * t) / k for k in range(1, 8))).astype(np.float32)


NOTE = [ms.Span(0, 0.1, 1.1, 57, "a", 0.1, True, True, 0.0, "a")]


@pytest.mark.parametrize("seconds", [0.0, 1 / SR, 0.01, 0.05])
def test_a_take_shorter_than_a_window_measures_to_nothing_without_failing(seconds):
    got = ms.measure(_tone(seconds), None, None, None, notes=NOTE)
    assert len(got["notes"]) == 1 and np.isnan(got["notes"][0]["presence"]) and got["take"]["clicks"] == 0
    assert ms.clicks(_tone(seconds), SR) == 0


@pytest.mark.parametrize(
    "rate", [1.0, 1.4, 2.0, -2.0, 0.0, 30.0, 344.0, 345.0, 400.0, 1e3, 1e9, float("nan"), "5.5", "fast", None]
)
def test_any_vibrato_rate_asked_is_searched_without_failing(rate):
    got = ms.measure(_tone(1.3), None, None, None, notes=NOTE, asked={0: {"vib": {"rate": rate}}})["notes"][0]
    assert got["vib"] is False and got["vib_asked"] is True  # a straight tone
    assert ms.measure(_tone(1.3), None, None, None, notes=NOTE, asked={0: {"vib": None}})["notes"][0]["vib"] is False


def test_a_slow_vibrato_is_found_at_the_rate_asked():
    got = one(62, 3.0, vib=(1.4, 40, 0.0)).measure(asked={0: {"vib": {"rate": 1.4}}})["notes"][0]
    assert got["vib"] is True and got["vib_rate"] == pytest.approx(1.4, abs=0.2)
    assert got["vib_cents"] == pytest.approx(40.0, abs=5.0)


@pytest.mark.parametrize("name", ["A6", "C7", "D7", "E7", "C8"])
def test_a_very_high_note_is_measured_without_failing(name):
    score = toki.Score([toki.Note("あ", name, 2)], tempo=120)
    hz = 440 * 2 ** ((score[0].midi - 69) / 12)
    t = np.arange(SR) / SR
    y = 0.2 * sum(np.sin(2 * np.pi * k * hz * t) / k for k in range(1, 10) if k * hz < 21000)
    got = ms.measure(y.astype(np.float32), None, None, score)["notes"][0]
    assert abs(got["off"]) <= 5.0 and got["high_ok"] is True


def test_what_the_meter_cannot_read_is_refused_by_name():
    two = np.stack([_tone(1.3)] * 2, 1)
    with pytest.raises(ValueError, match="one channel"):
        ms.measure(two, None, None, None, notes=NOTE)
    with pytest.raises(ValueError, match="one channel"):
        ms.measure(two.T, None, None, None, notes=NOTE)
    column = ms.measure(_tone(1.3)[:, None], None, None, None, notes=NOTE)["notes"][0]  # one channel, as a column
    assert column["off"] == ms.measure(_tone(1.3), None, None, None, notes=NOTE)["notes"][0]["off"]
    broken = _tone(1.3)
    broken[5000] = np.inf
    with pytest.raises(ValueError, match="not numbers"):
        ms.measure(broken, None, None, None, notes=NOTE)
    with pytest.raises(ValueError, match="mapping"):
        ms.measure(_tone(1.3), None, None, None, notes=NOTE, asked={0: "vib"})


@pytest.mark.parametrize("f0", [np.zeros(0), np.full(20, 220.0), np.full(120, np.nan), np.full(120, -220.0)])
def test_a_pitch_that_is_none_reads_as_none(f0):
    got = ms.measure(_tone(1.3), None, f0, None, notes=NOTE)
    assert len(got["notes"]) == 1
    huge = ms.measure(_tone(1.3), None, np.full(120, 30000.0), None, notes=NOTE)["notes"][0]
    assert np.isnan(huge["presence"])  # past what the spectrum holds: nothing is read


def test_the_pieces_take_what_they_are_handed():
    assert np.isnan(ms.hnr(_tone(1.0), SR, 0.0)) and np.isnan(ms.roughness(_tone(1.0), 0, 1, SR, 0.0)["jitter"])
    assert ms.lufs(_tone(1.0), SR, np.ones(100, bool)) < 0  # a mask shorter than the take: the rest is not counted
    assert np.isnan(ms.formant_lag([[(0.0, -10.0)] * 5], [[(0.0, -10.0)] * 5]))
    a = ms.measure(_tone(1.3), None, None, None, notes=NOTE)
    b = ms.measure(_tone(1.3), None, None, None, notes=NOTE, asked={0: {"gesture": {"kind": "scoop"}}})
    assert ms.paired(b, a)["gesture"] == {}  # a gesture without its curve: nothing to hold the pitch against


# ---------------------------------------------------------------- formants on few pitches
BENCH_B = (
    ("a", 55), ("i", 57), ("u", 59), ("e", 60), ("o", 62), ("a", 64), ("i", 67), ("u", 69), ("e", 71), ("o", 72),
    ("a", 74), ("i", 76), ("u", 77), ("e", 79), ("o", 81),
)  # fmt: skip


@pytest.mark.parametrize("percent", [3.0, 5.0, 7.0, -4.0])
@pytest.mark.parametrize("tracts", [False, True])
def test_a_formant_shift_is_read_on_three_pitches_a_vowel(percent, tracts):
    """Bench B: each vowel on three pitches, an octave and more apart."""

    def take(shift):
        out = Take(0.05)
        for sound, midi in BENCH_B:
            out.add(midi, 0.6, shift=shift, sound=sound, tract=TRACTS[sound] if tracts else FORMANTS)
        return out.measure()

    got = ms.paired(take(1 + percent / 100), take(1.0))
    assert got["formant"] == pytest.approx(percent, abs=0.7) and got["formant_pitches"] == 3


# ---------------------------------------------------------------- a vibrato beside what else a style puts on the note
RECIPES = [  # (s, vibrato, scoop): lead, sweet, enka and a narrow one, on held notes of three lengths
    (1.0, (5.2, 40, 0.35), (100, 110)),
    (0.7, (5.2, 40, 0.35), (150, 110)),
    (1.5, (5.2, 40, 0.35), (220, 200)),
    (1.0, (4.9, 32, 0.42), (80, 160)),
    (1.0, (5.2, 20, 0.35), (100, 110)),
    (1.0, (5.0, 110, 0.6), (220, 200)),
]


@pytest.mark.parametrize("dur, vib, scoop", RECIPES)
def test_a_vibrato_is_read_on_a_note_that_scoops_in(dur, vib, scoop):
    got = one(62, dur, vib=vib, scoop=scoop).measure(asked={0: {"vib": {"rate": vib[0]}}})["notes"][0]
    assert got["vib"] is True
    assert got["vib_rate"] == pytest.approx(vib[0], abs=0.2)
    assert got["vib_cents"] == pytest.approx(vib[1], abs=5.0)  # the vibrato's swing, not the scoop's way in
    assert got["vib_delay"] == pytest.approx(vib[2], abs=0.05)
    assert got["scoop"] == pytest.approx(scoop[0], abs=8.0)


@pytest.mark.parametrize("step", [2, 5, 9])
@pytest.mark.parametrize("cents", [20, 40])
def test_a_vibrato_is_read_on_a_note_that_comes_up_from_the_note_before(step, cents):
    line = Take(0.0)
    line.add(62 - step, 0.5, last=False, fall=1.0)
    line.add(62, 1.0, first=False, rise=1.0, vib=(5.2, cents, 0.35), scoop=(step * 100, 60))
    got = line.measure(asked={1: {"vib": {"rate": 5.2}}})["notes"][1]
    assert got["vib"] is True and got["vib_cents"] == pytest.approx(cents, abs=5.0)
    assert got["vib_delay"] == pytest.approx(0.35, abs=0.05)


@pytest.mark.parametrize("scoop", [(100, 110), (150, 110), (220, 200)])
@pytest.mark.parametrize("dur", [0.7, 1.0])
def test_a_scoop_alone_is_no_vibrato_and_has_no_extent(dur, scoop):
    plain = one(62, dur).measure()
    for asked in (None, {0: {"vib": {"rate": 5.2}}}):
        styled = one(62, dur, scoop=scoop).measure(asked=asked)
        assert styled["notes"][0]["vib"] is False and styled["notes"][0]["vib_cents"] < 5.0
        assert ms.paired(styled, plain)["vib_cents"] == pytest.approx(0.0, abs=5.0)


def _dropping(dur, vib, drop):
    """A note with a drop at its end (cents, s), sung as asked, and a vibrato before it."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    curve = np.full(n, 62.0)
    if vib:
        curve += vib[1] / 100 * np.sin(2 * np.pi * vib[0] * (t - vib[2])) * (t >= vib[2])
    if drop:
        curve -= drop[0] / 100 * 0.5 * (1 - np.cos(np.pi * np.clip((t - (dur - drop[1])) / drop[1], 0, 1)))
    out = Take()
    out.audio += [0.1 * voice(curve) * np.clip(t / 0.01, 0, 1) * np.clip((dur - t) / 0.03, 0, 1), np.zeros(SR // 8)]
    out.curve += [curve, np.zeros(SR // 8)]
    out.notes.append(ms.Span(0, 0.15, 0.15 + dur, 62, "a", 0.15, True, True, 0.0, "a", 0.15 + dur, None))
    return out.measure(asked={0: {"vib": {"rate": vib[0]}}} if vib else None)["notes"][0]


@pytest.mark.parametrize("drop", [(300, 0.2), (200, 0.12)])
@pytest.mark.parametrize("dur, vib", [(1.0, (5.2, 40, 0.35)), (1.5, (5.2, 40, 0.35)), (1.5, (5.2, 50, 0.45))])
def test_a_vibrato_is_read_on_a_note_that_drops_at_its_end(dur, vib, drop):
    """rock, growl and shout drop the line's last note, which is a held one with a vibrato."""
    got = _dropping(dur, vib, drop)
    assert got["vib"] is True and got["vib_rate"] == pytest.approx(vib[0], abs=0.2)
    assert got["vib_cents"] == pytest.approx(vib[1], abs=5.0)  # not the drop's way out
    assert got["vib_delay"] == pytest.approx(vib[2], abs=0.05)
    alone = _dropping(dur, None, drop)
    assert alone["vib"] is False and alone["vib_cents"] < 5.0


@pytest.mark.parametrize("vib", [(5.0, 110, 0.6), (5.2, 40, 0.0), (6.5, 110, 0.1)])
def test_a_vibrato_that_runs_to_the_notes_end_or_from_its_start_is_no_way_in_or_out(vib):
    got = one(62, 1.0, vib=vib).measure(asked={0: {"vib": {"rate": vib[0]}}})["notes"][0]
    assert got["vib"] is True and got["vib_cents"] == pytest.approx(vib[1], abs=5.0)
    assert got["vib_delay"] == pytest.approx(vib[2], abs=0.05)


@pytest.mark.parametrize("midi", [57, 62, 67])
@pytest.mark.parametrize("vib", [(5.2, 50, 0.45), (5.2, 40, 0.35), (5.2, 110, 0.6), (5.0, 110, 0.0)])
def test_a_vibrato_is_no_subharmonic(midi, vib):
    """`sub` gates the rough styles, and they put a vibrato on the same held notes."""
    plain = one(midi, 1.0).measure(noise=3e-4)
    styled = one(midi, 1.0, vib=vib).measure(noise=3e-4, asked={0: {"vib": {"rate": vib[0]}, "rough": True}})
    assert styled["notes"][0]["sub"] < -50.0
    assert ms.paired(styled, plain)["sub"] == pytest.approx(0.0, abs=3.0)


@pytest.mark.parametrize("vib", [None, (5.2, 50, 0.45), (5.0, 110, 0.0)])
@pytest.mark.parametrize("under", [-30, -20, -10])
def test_a_subharmonic_is_read_with_and_without_a_vibrato(vib, under):
    def take(db):
        n = SR
        t = np.arange(n) / SR
        curve = np.full(n, 57.0)
        if vib:
            curve += vib[1] / 100 * np.sin(2 * np.pi * vib[0] * (t - vib[2])) * (t >= vib[2])
        y = voice(curve) + (10 ** (db / 20) * voice(curve - 12) if db is not None else 0.0)  # an octave under
        y = 0.1 * y * np.clip(t / 0.01, 0, 1) * np.clip((1.0 - t) / 0.03, 0, 1)
        out = Take()
        out.audio += [y, np.zeros(int(0.15 * SR))]
        out.curve += [curve, np.zeros(int(0.15 * SR))]
        out.notes.append(ms.Span(0, 0.15, 1.15, 57, "a", 0.15, True, True, 0.0, "a", 1.15, None))
        return out.measure(noise=3e-4)

    straight = one(57, 1.0).measure(noise=3e-4)
    got = take(under)["notes"][0]["sub"]
    assert got == pytest.approx(under - 4.5, abs=1.5)  # its odd harmonics lie halfway, under the voice's own
    assert ms.paired(take(under), straight)["sub"] > 20.0
    assert take(None)["notes"][0]["sub"] < -50.0


# ---------------------------------------------------------------- the vibrato on the pitch itself (no audio)
EVERY = ms.THOP / SR  # s between two values of a note's pitch


def _pitch(dur, vib=None, grow=0.0, scoop=None, drop=None, drift=0.0, turns=0):
    """A note's pitch (cents, a value every `EVERY` s). vib: (Hz, cents each way, s it sets in at), growing over
    `grow` s. scoop: (cents, s; then its shape: 2 a square, 1 a line). drop: (cents, s) at the end. drift: cents
    over the note. turns: so many kobushi as the plan lays them (raised cosines of 90 ms, +200 cents, 30 ms
    apart, the first at 35 % of the note)."""
    t = np.arange(int(dur / EVERY)) * EVERY
    x = drift * (t / dur - 0.5)
    if vib:
        rate, cents, at = vib
        x += cents * (np.clip((t - at) / grow, 0, 1) if grow else t >= at) * np.sin(2 * np.pi * rate * (t - at))
    if scoop:
        x -= scoop[0] * np.clip(1 - t / scoop[1], 0, 1) ** (scoop[2] if len(scoop) > 2 else 2)
    if drop:
        x -= drop[0] * np.clip((t - (dur - drop[1])) / drop[1], 0, 1) ** 2
    for k in range(turns):
        x += 100 * (1 - np.cos(2 * np.pi * np.clip((t - 0.35 * dur - 0.12 * k) / 0.09, 0, 1)))
    return x


def _read(got, vib, cents=5.0, rate=0.2):
    assert got["vib"] is True, got
    assert got["vib_rate"] == pytest.approx(vib[0], abs=rate), got
    assert got["vib_cents"] == pytest.approx(vib[1], abs=cents), got


LATE = [  # (s, vibrato, s it grows over): belt, rock, enka and sweet on the held notes of bench A and shorter
    (1.0, (5.7, 55, 0.6), 0.0),
    (0.9, (5.7, 55, 0.6), 0.0),
    (0.9, (5.5, 50, 0.45), 0.15),
    (1.0, (5.5, 50, 0.45), 0.15),
    (0.9, (5.0, 110, 0.5), 0.0),
    (0.9, (5.0, 110, 0.5), 0.15),
    (0.8, (5.0, 110, 0.48), 0.1),
    (1.0, (5.0, 110, 0.6), 0.1),
    (0.9, (4.9, 32, 0.42), 0.15),
    (1.0, (5.31, 50, 0.45), 0.15),
]


@pytest.mark.parametrize("dur, vib, grow", LATE)
@pytest.mark.parametrize("asked", [True, False])
def test_a_vibrato_that_sets_in_late_on_a_note_of_a_second_or_less_is_read_at_its_own_rate(dur, vib, grow, asked):
    """The part of the note it is read on starts where it sets in, not before: under two cycles of it are
    enough for the rate (0.2 Hz) and the extent (5 cents)."""
    got = ms.vibrato(_pitch(dur, vib, grow), EVERY, vib[0] if asked else None)
    _read(got, vib)
    assert got["vib_delay"] == pytest.approx(vib[2] + grow / 2, abs=0.06)


@pytest.mark.parametrize("dur", [0.5, 0.55, 0.6])
@pytest.mark.parametrize("rate", [4.5, 4.7, 4.9, 5.0, 5.2])
@pytest.mark.parametrize("at", [0.0, 0.1])
def test_a_slow_vibrato_on_a_note_of_half_a_second_is_found(dur, rate, at):
    """`HELD` is 0.5 s, and soft and sweet sing 4.9 Hz on such notes: two cycles of it are a vibrato."""
    _read(ms.vibrato(_pitch(dur, (rate, 22, at)), EVERY, rate), (rate, 22))


@pytest.mark.parametrize("rate", [86.0, 172.0, 344.0, 345.0, 400.0, 1000.0, 1e12])
def test_a_rate_no_pitch_read_every_6_ms_can_show_is_no_vibrato_and_no_failure(rate):
    t = np.arange(170) * EVERY
    got = ms.vibrato(40 * np.sin(2 * np.pi * 5 * t), EVERY, rate)
    assert got["vib"] is False


@pytest.mark.parametrize("dur", [0.6, 0.7, 0.8, 1.0, 1.5])
@pytest.mark.parametrize("turns", [1, 2])
@pytest.mark.parametrize("rate", [None, 5.0])
def test_a_kobushi_alone_is_no_vibrato_and_has_no_extent(dur, turns, rate):
    got = ms.vibrato(_pitch(dur, turns=turns), EVERY, rate)
    assert got["vib"] is False and got["vib_cents"] < 5.0, got


@pytest.mark.parametrize("dur", [0.8, 1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("turns", [1, 2])
def test_a_vibrato_is_read_behind_a_kobushi_on_the_same_note(dur, turns):
    """enka: the turns from 35 % of the note, then 110 cents at 5.0 Hz from 60 % of it."""
    vib = (5.0, 110, 0.6 * dur)
    got = ms.vibrato(_pitch(dur, vib, 0.1, turns=turns), EVERY, 5.0)
    _read(got, vib)
    assert got["vib_delay"] == pytest.approx(0.6 * dur + 0.05, abs=0.06)


FROM_THE_START = [  # (vibrato, scoop): bright, cute, a soft one, enka's width and a wide one
    ((5.7, 28, 0.0), (80, 0.09)),
    ((5.5, 22, 0.0), (100, 0.09)),
    ((4.9, 20, 0.0), (80, 0.16)),
    ((5.0, 110, 0.0), (220, 0.2)),
    ((4.5, 80, 0.0), (100, 0.11)),
    ((4.5, 55, 0.0), (100, 0.11)),
]


@pytest.mark.parametrize("vib, scoop", FROM_THE_START)
@pytest.mark.parametrize("dur", [0.6, 0.8, 1.0, 1.5])
@pytest.mark.parametrize("shape", [2, 1])
def test_a_vibrato_that_runs_from_the_notes_start_is_read_whole_beside_a_scoop(vib, scoop, dur, shape):
    got = ms.vibrato(_pitch(dur, vib, scoop=(*scoop, shape)), EVERY, vib[0])
    # the extent on every length (within 10 cents where the scoop takes a third of the note); the rate from 0.8 s
    _read(got, vib, cents=10.0 if scoop[1] >= dur / 3 else 5.0, rate=0.45 if dur < 0.8 else 0.2)
    assert got["vib_delay"] <= scoop[1] + 0.06  # where under the scoop it sets in cannot be read


@pytest.mark.parametrize("drift", [30, 50, -50, 80, -80])
@pytest.mark.parametrize("dur", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("vib", [(5.2, 20, 0.0), (5.2, 30, 0.1), (5.2, 40, 0.2)])
def test_a_pitch_that_drifts_over_the_note_does_not_move_where_the_vibrato_starts(drift, dur, vib):
    """belt and ballad are held to `vib_delay`: a drift is no way in."""
    got = ms.vibrato(_pitch(dur, vib, drift=drift), EVERY, 5.2)
    _read(got, vib)
    assert got["vib_delay"] == pytest.approx(vib[2], abs=0.05)


SLOW_BEFORE_A_DROP = [  # (Hz, cents, s it sets in at): the manners' own rates reach down to 4.5 Hz
    (4.6, 20, 0.0),
    (4.8, 40, 0.0),
    (5.0, 20, 0.0),
    (5.0, 40, 0.2),
    (4.95, 40, 0.35),
    (5.3, 50, 0.45),
]


@pytest.mark.parametrize("vib", SLOW_BEFORE_A_DROP)
@pytest.mark.parametrize("drop", [(300, 0.2), (200, 0.12)])
def test_a_slow_or_narrow_vibrato_is_found_on_a_note_of_a_second_that_drops_at_its_end(vib, drop):
    got = _dropping(1.0, vib, drop)
    _read(got, vib)
    assert got["vib_delay"] == pytest.approx(vib[2], abs=0.05)


def test_a_vibrato_between_a_scoop_and_a_drop_is_read_and_neither_alone_is_one():
    """rock on a line's last note: 150 cents in over 110 ms, 50 cents at 5.3 Hz from 0.45 s, 300 cents out."""
    both = {"scoop": (150, 0.11), "drop": (300, 0.2)}
    got = ms.vibrato(_pitch(1.0, (5.3, 50, 0.45), **both), EVERY, 5.3)
    _read(got, (5.3, 50))
    for dur in (0.7, 0.8, 1.0):
        alone = ms.vibrato(_pitch(dur, **both), EVERY, 5.3)
        assert alone["vib"] is False and alone["vib_cents"] < 5.0, alone


def test_the_paired_extent_is_none_where_a_kobushi_and_no_vibrato_was_sung():
    """`paired` takes a note's `vib_cents` whether a vibrato was found or not: a turn must leave none there."""
    turn = 2 * (1 - np.cos(2 * np.pi * np.clip((np.arange(int(0.8 * SR)) / SR - 0.28) / 0.09, 0, 1))) / 2

    def take(turned):
        out = Take()
        n = int(0.8 * SR)
        t = np.arange(n) / SR
        curve = np.full(n, 62.0) + (turn if turned else 0.0)
        out.audio += [0.1 * voice(curve) * np.clip(t / 0.01, 0, 1) * np.clip((0.8 - t) / 0.03, 0, 1), np.zeros(SR // 8)]
        out.curve += [curve, np.zeros(SR // 8)]
        out.notes.append(ms.Span(0, 0.15, 0.95, 62, "a", 0.15, True, True, 0.0, "a", 0.95, None))
        return out.measure(asked={0: {"vib": {"rate": 5.0}}} if turned else None)

    styled, plain = take(True), take(False)
    assert styled["notes"][0]["vib"] is False and styled["notes"][0]["vib_cents"] < 5.0
    assert ms.paired(styled, plain)["vib_cents"] == pytest.approx(0.0, abs=5.0)


def test_no_pitch_is_read_of_a_note_whispered_on_purpose(voice):
    """A devoiced す is breath: the comb found a pitch in it, 1300 cents off on one take and 40 on the next, and
    the pitch guard read the difference (every style on Toki 1.5's bench A)."""
    N = toki.Note
    score = toki.Score([N("か", "A4", 1), N("ら", "B4", 1, voi=-30.0), N("か", "C6", 1, voi=-30.0)], tempo=120)
    song = voice.sing(score)
    assert [n.whispered for n in ms.spans(score, song.plan)] == [False, True, True]
    assert [n.whispered for n in ms.spans(score)] == [False, True, True]  # a note's own voi needs no plan
    sung, breath, high = ms.measure(song.audio, song.plan, None, score)["notes"]
    assert np.isfinite(sung["off"]) and np.isfinite(sung["trace"]).any()
    for n in (breath, high):
        assert np.isnan(n["off"]) and np.isnan(n["scoop"]) and not np.isfinite(n["trace"]).any() and not n["vib"]
    assert high["high_ok"] is None  # not a high note that failed: one that was not to be sung
