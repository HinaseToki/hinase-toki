"""The measures of hinase_toki.song.human on signals whose traits are known."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import perform
from hinase_toki._audio import SR
from hinase_toki.song import human

N = toki.Note


def _tone(midi_curve, level=None):
    f = 440 * 2 ** ((np.asarray(midi_curve) - 69) / 12)
    phase = 2 * np.pi * np.cumsum(f) / SR
    y = sum(np.sin(k * phase) / k**1.5 for k in range(1, 9)) * 0.1
    return (y * (1.0 if level is None else level)).astype(np.float32)


def test_jitter_shimmer_and_hnr_read_what_was_put_in():
    rng = np.random.default_rng(1)
    n = int(1.0 * SR)
    steady = _tone(np.full(n, 64.0))
    clean = human.roughness(steady, 0.1, 0.9)
    assert clean["jitter"] < 0.3 and clean["shimmer"] < 1.0 and clean["hnr"] > 30
    assert clean["f0"] == pytest.approx(329.6, abs=1.0)
    periods = np.repeat(1 + 0.02 * rng.standard_normal(400), int(SR / 329.6))[:n]  # each cycle 2 % off, on average
    jittered = human.roughness(_tone(64.0 + 12 * np.log2(periods)), 0.1, 0.9, f0=329.6)
    assert 1.0 < jittered["jitter"] < 5.0
    wobble = np.repeat(1 + 0.1 * rng.standard_normal(400), int(SR / 329.6))[:n]
    assert human.roughness(steady * wobble, 0.1, 0.9, f0=329.6)["shimmer"] > 5.0
    noisy = steady + 0.03 * rng.standard_normal(n).astype(np.float32)
    assert human.roughness(noisy, 0.1, 0.9, f0=329.6)["hnr"] < clean["hnr"] - 10
    beat = 1 + 0.5 * np.sin(2 * np.pi * 60 * np.arange(n) / SR)
    assert human.roughness(steady * beat, 0.1, 0.9, f0=329.6)["modulation"] > 0.3
    silent = human.roughness(np.zeros(n, np.float32), 0.1, 0.9)
    assert np.isnan(silent["jitter"]) and np.isnan(silent["hnr"])


def test_manner_reads_scoops_vibrato_levels_and_where_notes_start():
    score = toki.Score([N("あ", 64, 2), N("い", 67, 2), N("う", 62, 2)], 120)  # one second each
    t = np.arange(SR) / SR
    scoop = 64.0 - 1.0 * np.clip(1 - t / 0.1, 0, 1)  # from a semitone under, over 0.1 s
    vib = 67.0 + 0.5 * np.clip((t - 0.3) / 0.2, 0, 1) * np.sin(2 * np.pi * 5.5 * (t - 0.3))
    late = np.concatenate([np.full(int(0.04 * SR), 67.0), np.full(SR - int(0.04 * SR), 62.0)])  # う comes 40 ms late
    level = np.concatenate([np.full(SR, 0.4), np.full(SR, 1.0), np.full(SR, 0.7)])
    y = _tone(np.concatenate([scoop, vib, late]), level)
    got = human.manner(y, score)
    assert got["entries"]["scoop_share"] == pytest.approx(1 / 3, abs=0.01) and 0.3 < got["entries"]["scoop"] < 1.1
    v = got["vibrato"]
    assert v["held"] == 3 and v["share"] == pytest.approx(1 / 3, abs=0.01)
    assert v["hz"] == pytest.approx(5.5, abs=0.4) and 30 < v["cents"] < 60 and 0.25 < v["delay"] < 0.6
    assert 5.0 < got["dynamics"]["range_db"] < 9.0
    assert got["onsets"]["notes"] == 2 and 10 < got["onsets"]["p95_ms"] < 70
    far = human.distance(got)
    assert far["vibrato_hz"] == 0.0 and far["vibrato_cents"] == 0.0 and far["vibrato_delay"] == 0.0
    flat = human.manner(_tone(np.concatenate([np.full(SR, 64.0), np.full(SR, 67.0), np.full(SR, 62.0)])), score)
    assert flat["entries"]["scoop_share"] == 0.0 and flat["vibrato"]["share"] == 0.0
    assert human.distance(flat)["range_db"] > 0  # dead level: outside a person's range


def test_timing_measures_what_the_performance_moved():
    line = [N("ら", 60 + i % 5, 1) for i in range(16)]
    score = toki.Score([*line, N.rest(2), *line], 120)
    assert human.timing(score, score)["std_ms"] == 0.0
    done = perform.perform(score, perform.Feel("lead", elements={"timing": 1.0}))
    got = human.timing(score, done.score)
    assert got["notes"] == 32 and 3.0 < got["std_ms"] <= 35.0 and got["late"] > got["early"]  # behind the beat
    assert got["p95_ms"] <= 35.0 and got["p5_ms"] >= -35.0
    with pytest.raises(ValueError, match="sung notes"):
        human.timing(score, toki.Score(line, 120))


def test_following_a_recording_copies_its_scoops_and_refuses_one_that_does_not_line_up(tmp_path):
    from hinase_toki._audio import write_wav

    score = toki.Score([N("あ", 64, 2), N("い", 67, 2), N("う", 62, 2), N("え", 65, 2)], 120)  # one second each
    t = np.arange(SR) / SR
    scooped = 67.0 - 1.5 * np.clip(1 - t / 0.12, 0, 1)  # the person comes into い from a tone and a half under
    sung = np.concatenate([np.full(SR, 64.0), scooped, np.full(SR, 62.0), np.full(SR, 65.0)])
    level = np.concatenate([np.full(SR, 0.5), np.full(SR, 1.0), np.full(SR, 0.5), np.full(SR, 0.5)])
    write_wav(tmp_path / "person.wav", _tone(sung, level), SR)
    alone = perform.perform(score, perform.Feel("lead", elements={"entry": 0.0}))
    done = perform.perform(score, perform.Feel("lead", elements={"entry": 0.0}, follow=str(tmp_path / "person.wav")))
    assert "scoop" not in alone.score[1].expr and done.score[1].expr["scoop"] > 0.5  # hers, where the engine had none
    assert all("scoop" not in n.expr for i, n in enumerate(done.score) if i != 1)
    assert done.score[1].expr["dyn"] > alone.score[1].expr.get("dyn", 0.0)  # and she sang it louder
    assert "following person.wav" in done.line and not done.plain
    mine = toki.Score([n.replace(scoop=0.1) if i == 1 else n for i, n in enumerate(score)], 120)
    kept = perform.perform(mine, perform.Feel("lead", follow=str(tmp_path / "person.wav")))
    assert kept.score[1].expr["scoop"] == 0.1  # what is written in the score stays
    write_wav(tmp_path / "other.wav", _tone(np.full(4 * SR, 71.0)), SR)  # another song
    with pytest.raises(toki.ScoreError, match="does not line up"):
        perform.perform(score, perform.Feel("lead", follow=str(tmp_path / "other.wav")))
