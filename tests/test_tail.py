"""Options.tail: a phrase falls silent 30 ms after its last sung frame (hinase_toki._render.place)."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki import _render
from hinase_toki._audio import HOP, SR

N = toki.Note
FADE = int(_render.TAIL * SR)


def _score():
    return toki.Score([N("か", 69, 2), N("ら", 71, 2), N.rest(3), N("と", 67, 1), N("あ", 69, 3), N.rest(2)], 120)


def test_the_last_sung_frame_is_where_the_last_sound_that_is_no_rest_ends():
    assert _render.sung_end(["SP", "k", "a", "SP"], [26, 4, 40, 26]) == 70 * HOP
    assert _render.sung_end(["SP", "k", "a", "SP", "a", "SP"], [26, 4, 40, 9, 12, 26]) == 91 * HOP  # an inner rest
    assert _render.sung_end(["SP", "a", "AP", "SP"], [26, 40, 20, 26]) == 86 * HOP  # a breath it ends on is sound
    assert _render.sung_end(["SP", "SP"], [26, 26]) == 52 * HOP  # nothing sung: its whole length


def test_place_fades_from_the_last_sung_frame_and_is_silent_after():
    wav = np.full(3 * SR, 0.5, np.float32)
    at = 2 * SR
    plain, tailed = np.zeros(4 * SR, np.float32), np.zeros(4 * SR, np.float32)
    _render.place(plain, wav, 0.5, None)
    _render.place(tailed, wav, 0.5, None, tail=at)
    lead = int((0.5 - _render.PAD) * SR)  # where the phrase's first sample lands in the song
    assert (tailed[: lead + at] == plain[: lead + at]).all()  # up to the last sung frame: the same samples
    fade = tailed[lead + at : lead + at + FADE]
    assert fade[0] == 0.5 and (np.diff(fade) < 0).all() and fade[-1] < 0.5 / FADE * 2  # a straight fall to nothing
    assert not tailed[lead + at + FADE :].any() and plain[lead + at + FADE :].any()  # the hum after it is gone
    _render.place(tailed, wav, 0.5, None, sign=-1.0, tail=at)
    assert not tailed.any()  # taken out again as it was put in (a retake)


def test_the_tail_never_reaches_past_where_the_next_phrase_begins():
    wav = np.full(3 * SR, 0.5, np.float32)
    mix = np.zeros(4 * SR, np.float32)
    _render.place(mix, wav, 0.5, 2.0, tail=int(2.5 * SR))  # the next phrase starts before this one's last frame
    assert not mix[2 * SR :].any() and mix[2 * SR - 2 * FADE].item() == 0.5


def test_by_default_nothing_changes_and_with_tail_only_the_rests_after_phrases(voice):
    plain = voice.sing(_score())
    again = voice.sing(_score(), options=toki.SingOptions(tail=False))
    tailed = voice.sing(_score(), options=toki.SingOptions(tail=True))
    assert (plain.audio == again.audio).all() and voice.defaults.tail is False
    assert tailed.plan.options.tail is True and len(tailed.audio) == len(plain.audio)
    changed = np.zeros(len(plain.audio), bool)
    for ph in tailed.phrases:
        a = int((ph.start - _render.PAD) * SR) + _render.sung_end(ph.ph, ph.durs)
        assert not tailed.audio[a + FADE : a + int(0.25 * SR)].any()  # silent 30 ms after the last sung frame
        assert np.abs(plain.audio[a + FADE : a + int(0.15 * SR)]).max() > 0.1  # where the stand-in voice hums on
        changed[a : a + int(_render.PAD * SR)] = True
    assert (tailed.audio[~changed] == plain.audio[~changed]).all()


def test_the_voice_s_toki_json_may_turn_the_tail_on(voice_dir):
    import json

    from fakes import TOKI_JSON, StandIn
    from hinase_toki.voice import Voice

    (voice_dir / "toki.json").write_text(
        json.dumps({**TOKI_JSON, "defaults": {**TOKI_JSON["defaults"], "tail": True}}), encoding="utf-8"
    )
    v = Voice(voice_dir, feel="plain", _session=StandIn)
    assert v.defaults.tail is True and v.sing(_score()).plan.options.tail is True


def test_a_retake_with_tail_leaves_every_other_sample(voice):
    song = voice.sing(_score(), options=toki.SingOptions(tail=True))
    again = voice.retake(song, phrase=1, seed=song.plan.phrases[1].seed)  # the same seed: the same phrase
    assert np.abs(again.audio - song.audio).max() < 1e-6
    ph = again.phrases[0]
    a = int((ph.start - _render.PAD) * SR) + _render.sung_end(ph.ph, ph.durs)
    assert not again.audio[a + FADE : a + int(0.25 * SR)].any()


def _noise_voice(root):
    """A voice whose graphs take their noise as an input: the only kind sung side by side and kept in a cache."""
    from fakes import TOKI_JSON, make_voice_dir
    from hinase_toki.voice import Voice
    from test_seeds import NoisySession

    return Voice(make_voice_dir(root, {**TOKI_JSON, "noise_inputs": True}), feel="plain", _session=NoisySession)


def test_phrases_sung_side_by_side_and_from_the_cache_fade_the_same(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from hinase_toki import plan as _plan

    pools, tails = [], []

    class Pool(ThreadPoolExecutor):
        def __init__(self, workers):
            pools.append(workers)
            super().__init__(workers)

    real = _render.place

    def place(mix, wav, start, next_start, sign=1.0, tail=None, lead=0):
        tails.append(tail)
        real(mix, wav, start, next_start, sign, tail, lead)

    monkeypatch.setattr(_plan, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(_render, "place", place)
    voice = _noise_voice(tmp_path / "v")
    plan = voice.plan(_score(), options=toki.SingOptions(tail=True))
    one = voice.render(plan)
    assert pools == [] and not (tmp_path / "cache").exists()
    two = voice.render(plan, workers=2, cache=tmp_path / "cache")  # the branch with a thread pool, filling the cache
    assert pools == [2] and two.reused == 0 and len(list((tmp_path / "cache").glob("*.npy"))) == 2
    three = voice.render(plan, cache=tmp_path / "cache")  # both phrases from the cache
    assert pools == [2] and three.reused == 2
    ends = [_render.sung_end(ph.ph, ph.durs) for ph in one.phrases]
    assert tails == ends * 3 and None not in ends  # every branch fades from the phrase's last sung frame
    assert (one.audio == two.audio).all() and (one.audio == three.audio).all()
    for song in (two, three):
        for ph, end in zip(song.phrases, ends):
            a = int((ph.start - _render.PAD) * SR) + end
            assert not song.audio[a + FADE : a + int(0.25 * SR)].any()


def test_turning_the_tail_on_or_off_sings_no_phrase_again(tmp_path):
    """The fade is made where a phrase is put into the song, after the cache: a phrase kept there is the same audio
    with and without it (the A/B of a whole song costs one singing, not two)."""
    from hinase_toki import plan as _plan

    voice = _noise_voice(tmp_path / "v")
    tailed = voice.plan(_score(), options=toki.SingOptions(tail=True))
    plain = voice.plan(_score())
    for a, b in zip(tailed.phrases, plain.phrases):
        assert _plan.phrase_key(voice._engine, a, tailed) == _plan.phrase_key(voice._engine, b, plain)
    first = voice.render(tailed, cache=tmp_path / "cache")
    second = voice.render(plain, cache=tmp_path / "cache")
    assert first.reused == 0 and second.reused == 2 and len(list((tmp_path / "cache").glob("*.npy"))) == 2
    assert all((a.wav == b.wav).all() for a, b in zip(first.phrases, second.phrases))
    assert not (first.audio == second.audio).all()  # the songs differ: only in the rests after the phrases
    other = voice.plan(_score(), options=toki.SingOptions(tail=True, vowel_br=-9))  # an option the phrase is sung with
    assert _plan.phrase_key(voice._engine, other.phrases[0], other) != _plan.phrase_key(
        voice._engine, tailed.phrases[0], tailed
    )


@pytest.mark.parametrize("wrong", ["false", "no", "off", "true", [1], 2.5, 1, 0])
def test_a_tail_that_is_not_true_or_false_is_refused_not_turned_on(voice, tmp_path, wrong):
    """Any truthy value turned the fade on: a quoted "false" in a project's options changed the sound."""
    score = toki.Score([toki.Note("か", "A4", 2), toki.Note.rest(2)], 120)
    with pytest.raises(toki.ScoreError, match="option tail: .* \\(true or false\\)"):
        voice.sing(score, options=toki.SingOptions(tail=wrong))
    f = tmp_path / "s.toki.yaml"  # and as `toki render` reads a project's options
    score.meta["options"] = {"tail": wrong}
    score.save(f)
    with pytest.raises(toki.ScoreError, match="option tail"):
        voice.sing(score, options=toki.SingOptions(**toki.Score.load(f).meta["options"]))


def test_true_false_and_off_are_the_tail_s_values(voice):
    score = toki.Score([toki.Note("か", "A4", 2), toki.Note.rest(2)], 120)
    assert voice.plan(score, options=toki.SingOptions(tail=True)).options.tail is True
    assert not voice.plan(score, options=toki.SingOptions(tail=np.bool_(False))).options.tail
    assert not voice.plan(score, options=toki.SingOptions(tail=toki.OFF)).options.tail
    assert not voice.plan(score).options.tail
