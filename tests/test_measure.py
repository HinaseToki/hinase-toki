"""The meter (hinase_toki._measure) on signals made with the value planted: every measure has to read back what
was put in, within 0.5 dB, 5 cents, 0.2 Hz, 0.7 % or 3 ms, before it may gate anything."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _measure as ms
from hinase_toki._audio import HOP, SR

FORMANTS = ((700.0, 90.0, 1.0), (1200.0, 110.0, 0.6), (2900.0, 160.0, 0.35), (3900.0, 200.0, 0.2))


def hz_of(midi):
    return 440.0 * 2.0 ** ((np.asarray(midi, float) - 69.0) / 12.0)


def envelope(f, shift=1.0):
    """A vocal tract: four resonances over a floor; shift moves them all up the frequency axis."""
    f = np.asarray(f, float) / shift
    return sum(g / np.sqrt(1 + ((f - c) / w) ** 2) for c, w, g in FORMANTS) + 0.02


def voice(midi, amps=None, shift=1.0, top=6000.0):
    """A source-filter tone on the pitch curve `midi` (a value a sample). amps: the harmonics' amplitudes in
    place of the tract's (then the level does not move with the pitch)."""
    hz = hz_of(midi)
    phase = 2 * np.pi * np.cumsum(hz) / SR
    y = np.zeros(len(hz))
    count = len(amps) if amps is not None else int(top / hz.min())
    for k in range(1, count + 1):
        a = amps[k - 1] if amps is not None else envelope(k * hz, shift) / k
        y += a * np.sin(k * phase)
    return y


class Take:
    """Notes put one after another with a rest between: the audio, the pitch asked and the notes' spans."""

    def __init__(self, gap=0.15):
        self.gap, self.audio, self.curve, self.notes = gap, [np.zeros(int(gap * SR))], [np.zeros(int(gap * SR))], []

    def add(
        self, midi, dur, *, amps=None, shift=1.0, vib=None, scoop=None, rise=10.0, fall=30.0, lvib=0.0, db=0.0,
        asked=0.0, sung=None, late=0.0, first=True, last=True, sound="a",
    ):  # fmt: skip
        """vib: (Hz, cents each way, s it starts at). scoop: (cents, ms; or a curve in cents). rise, fall: ms of
        the level's straight ramps. lvib: dB each way with the vibrato. sung: the pitch really sung when it is
        not the one asked. late: s the sound starts after the note."""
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
        y = 0.1 * voice(curve if sung is None else np.full(n, float(sung)), amps, shift) * level
        at = sum(len(x) for x in self.audio) / SR
        self.notes.append(
            ms.Span(len(self.notes), at, at + dur, int(midi), sound, at + late, first, last, asked, sound)
        )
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
