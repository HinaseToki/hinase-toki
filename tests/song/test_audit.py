"""toki check: a take measured against its score, frame by frame."""

import numpy as np
import pytest

import hinase_toki as toki
from hinase_toki._audio import FT, SR
from hinase_toki.song import audit as au


def _tone(midi, seconds, level=0.3):
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    return (level * (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t))).astype(np.float32)


def _put(y, at, tone):
    a = int(at * SR)
    y[a : a + len(tone)] = tone


def _score():
    N = toki.Note
    return toki.Score(
        [N("あ", 69, 2), N.rest(2), N.breath(1), N("い", 72, 2), N("う", 67, 2)], 120
    )  # 0-1 s, rest, breath 2-2.5, 2.5-3.5, 3.5-4.5


def test_a_clean_take_has_no_faults():
    y = np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])
    rep = au.audit(y, _score())
    assert (
        rep["squeaks"] == [] and rep["leaks"] == [] and rep["sung_breaths"] == [] and rep["notes"]["over_semitone"] == 0
    )


def test_squeak_leak_and_sung_breath_are_found_where_they_are():
    y = np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])
    _put(y, 2.8, _tone(79, 0.2))  # a fifth up inside い
    _put(y, 1.4, _tone(60, 0.3))  # sound in the rest
    _put(y, 2.0, _tone(71, 0.5))  # the breath sung
    rep = au.audit(y, _score())
    assert [round(s["at"], 1) for s in rep["squeaks"]] == [2.8] and rep["squeaks"][0]["note"] == "い 72"
    assert len(rep["leaks"]) == 1 and 1.3 < rep["leaks"][0]["at"] < 1.6
    assert [s["at"] for s in rep["sung_breaths"]] == [2.0]
    assert au.troubles(rep, 2.0, 4.5) == [2.8, 2.0] and au.troubles(rep, 0.0, 1.0) == []
    quiet = au.quiet_rests(y, _score())
    assert np.abs(quiet[int(1.45 * SR) : int(1.65 * SR)]).max() < 1e-3 and np.abs(quiet[: int(0.9 * SR)]).max() > 0.2


def test_mend_keeps_the_take_with_the_least_trouble_and_patch_replaces_only_its_stretch():
    score = _score()
    clean = np.concatenate([_tone(69, 1), np.zeros(int(1.5 * SR), np.float32), _tone(72, 1), _tone(67, 1)])
    bad = clean.copy()
    _put(bad, 2.8, _tone(79, 0.2))

    class Phrase:
        start, seconds = 2.6, 1.9

    class Song:
        def __init__(self, audio, seed):
            self.audio, self.seed, self.sample_rate = audio, seed, SR
            self.plan = type("Plan", (), {"phrases": [Phrase()]})()

    class Voice:
        asked = []

        def retake(self, song, *, phrase, seed):
            self.asked.append((phrase, seed))
            return Song(clean if seed == 2001 else bad, seed)

        def sing(self, part, seed=1):
            self.part = part
            return Song(clean * 0.5, seed)

    v = Voice()
    said = []
    out = au.mend(v, Song(bad, 1), score, log=said.append)
    assert out.seed == 2001 and v.asked == [(0, 1001), (0, 2001)] and len(said) == 2
    assert au.mend(v, Song(clean, 1), score).seed == 1  # nothing wrong: nothing sung
    patched = au.patch(v, bad, score, 2.4, 3.5, seed=7)
    assert [n.lyric for n in v.part] == ["", "", "", "い", ""]  # only the notes that start in the stretch
    assert np.allclose(patched[: int(2.3 * SR)], bad[: int(2.3 * SR)]) and np.allclose(
        patched[int(3.6 * SR) :], bad[int(3.6 * SR) :]
    )
    assert np.allclose(patched[int(2.7 * SR) : int(3.3 * SR)], clean[int(2.7 * SR) : int(3.3 * SR)] * 0.5)


def test_a_note_whispered_on_purpose_is_not_a_fault_and_each_fault_names_its_cure():
    N = toki.Note
    score = toki.Score([N("な", 69, 0.5), N("く", 69, 0.5), N("て", 69, 0.5), N("な", 67, 2), N("あ", 72, 2)], 120)
    y = np.concatenate(
        [_tone(69, 0.25), np.zeros(int(0.25 * SR), np.float32), _tone(69, 0.25), _tone(66.3, 1), _tone(72, 1)]
    )  # く silent, the long な 0.7 of a semitone flat
    rep = au.audit(y, score)
    assert rep["whispered"] == 1 and rep["notes"]["unvoiced"] == 0
    assert [(b["note"], b["index"], b["cure"]) for b in rep["bad_notes"]] == [("な 67", 3, "score")]
    sung_full = au.audit(y, score, devoice=False)  # the take was sung with the rule off: the hole is a fault
    assert sung_full["whispered"] == 0
    assert ("く 69", "retake") in [(b["note"], b["cure"]) for b in sung_full["bad_notes"]]
    high = toki.Score([n.replace(pitch=n.midi + 12) for n in score], 120)
    assert au.whispered(high) == [False] * 5 and au.whispered(high, devoice_top=None)[1]  # C5 and up stay voiced
    own = toki.Score([N("あ", 69, 1, voi=-30), N("あ", 69, 1)], 120)
    assert au.whispered(own, devoice=False) == [True, False]  # a note's own voi is always meant


@pytest.mark.parametrize("kind", ["breathy", "hoarse", "growl", "fry"])
def test_a_note_whispered_and_made_rough_on_purpose_has_no_pitch_to_be_off(kind):
    """`sweet@2` and `close@2` lay a light air on every note: what pitch is read in a whisper is no fault."""
    N = toki.Note
    rough = {"rough": 0.2, "rough_type": kind}
    score = toki.Score([N("な", 69, 0.5), N("く", 69, 0.5, **rough), N("て", 69, 0.5), N("な", 67, 2, **rough)], 120)
    y = np.concatenate([_tone(69, 0.25), _tone(67.9, 0.25), _tone(69, 0.25), _tone(66.1, 1)])
    rep = au.audit(y, score)
    assert rep["whispered"] == 1 and "く 69" not in [b["note"] for b in rep["bad_notes"]]
    if kind in ("breathy", "hoarse"):  # a rough note that is sung is still held to its pitch
        assert [b["note"] for b in rep["bad_notes"]] == ["な 67"]


def _sharp_voice(tmp_path, sharp=0.6, feel="plain"):
    from fakes import StandIn, make_voice_dir
    from hinase_toki.voice import Voice

    class Sharp(StandIn):
        def run(self, _, f):
            if self.kind == "pitch":
                return [f["pitch"] + sharp]
            return super().run(_, f)

    return Voice(make_voice_dir(tmp_path / "voice"), feel=feel, _session=Sharp)  # by default the voice alone


def _two_lines():
    N = toki.Note
    return toki.Score(
        [N("か", 69, 0.6), N("ら", 71, 0.6), N("と", 72, 0.6), N.rest(2), N("あ", 67, 0.6), N("か", 69, 0.6)], 120
    )


def test_the_plan_says_which_notes_were_whispered(tmp_path):
    voice = _sharp_voice(tmp_path, 0.0)
    N = toki.Note
    score = toki.Score([N("な", 69, 0.5), N("く", 69, 0.5), N("て", 69, 0.5), N("あ", 69, 1)], 120)
    song = voice.sing(score)
    assert au.whispered(score, song.plan) == [False, True, False, False]
    assert au.whispered(score, voice.sing(score, rules={"devoice": False}).plan) == [False] * 4
    assert au.audit(song.audio, score, plan=song.plan)["whispered"] == 1


def test_refine_writes_a_detune_on_notes_every_take_sings_off_and_keeps_what_helped(tmp_path):
    voice = _sharp_voice(tmp_path)
    score = _two_lines()
    said = []
    audio, mended, rep = au.refine(voice, score, seed=3, log=said.append)
    r = rep["refine"]
    assert r["before"]["within_third"] == 0.0 and r["after"]["within_third"] == 1.0
    assert r["rounds"][0] == {"round": 1, "kept": [1, 2], "taken_back": []} and r["phrases"] == 2
    cents = [c["cents"] for c in r["changed"]]  # about -75 % of the 60 cents measured
    assert len(cents) == 5 and all(-49 <= c <= -42 for c in cents) and all("cents" not in n.expr for n in score)
    assert rep["bad_notes"] == [] and len(said) >= 2
    again = voice.sing(mended, seed=3)  # the mended score sings the take that was kept
    assert np.allclose(again.audio[: len(audio)], audio, atol=1e-4)
    assert score == _two_lines()  # the score given is not changed


def test_refine_takes_back_a_change_that_did_not_help_and_does_not_try_it_again(tmp_path):
    voice = _sharp_voice(tmp_path)
    asked = []
    real = voice.retake

    def deaf(song, **kw):  # the phrase comes out the same whatever the score says
        asked.append(kw["phrase"])
        return real(song, phrase=kw["phrase"], seed=song.plan.phrases[kw["phrase"]].seed)

    voice.retake = deaf
    audio, mended, rep = au.refine(voice, _two_lines(), rounds=3, seeds=())
    assert mended == _two_lines() and rep["refine"]["changed"] == []
    assert rep["refine"]["rounds"] == [{"round": 1, "kept": [], "taken_back": [1, 2]}] and asked == [0, 1]


def test_a_retake_from_a_changed_score_sings_only_that_phrase_and_refuses_other_notes(tmp_path):
    import pytest

    voice = _sharp_voice(tmp_path, 0.0)
    score = _two_lines()
    song = voice.sing(score)
    notes = list(score)
    notes[4] = notes[4].replace(cents=50)
    new = voice.retake(song, phrase=1, score=toki.Score(notes, 120))
    cut = int(song.plan.phrases[1].start * SR) - int(0.4 * SR)
    assert np.array_equal(new.audio[:cut], song.audio[:cut]) and not np.allclose(new.audio[cut:], song.audio[cut:])
    assert new.plan.phrases[1].seed == song.plan.phrases[1].seed
    with pytest.raises(toki.ScoreError, match="phrases"):
        voice.retake(song, phrase=1, score=toki.Score(notes[:3], 120))
    with pytest.raises(toki.ScoreError, match="score="):
        voice.retake(song, at=(0.1, 0.3), score=score)


def test_a_note_rough_on_purpose_is_no_fault_and_its_octave_misreadings_are_doubtful():
    N = toki.Note
    score = toki.Score([N("あ", 69, 2), N.rest(1), N("い", 72, 2, rough=0.8, rough_type="growl")], 120)
    rng = np.random.default_rng(0)
    noisy = _tone(72, 1) + 0.25 * rng.standard_normal(SR).astype(np.float32) * np.abs(_tone(72, 1)).max()
    y = np.concatenate([_tone(69, 1), np.zeros(SR // 2, np.float32), noisy])
    _put(y, 1.9, _tone(60, 0.3))  # an octave under い: the growl's own sub-harmonic, as the tracker reads it
    rep = au.audit(y, score)
    assert rep["roughened"] == 1 and rep["squeaks"] == [] and rep["bad_notes"] == []
    assert [round(s["at"], 1) for s in rep["doubtful"]] == [1.9]
    plain = toki.Score([N("あ", 69, 2), N.rest(1), N("い", 72, 2)], 120)
    assert len(au.audit(y, plain)["squeaks"]) == 1 and au.audit(y, plain)["roughened"] == 0  # not asked for: a fault
    hoarse = toki.Score([N("あ", 69, 2), N.rest(1), N("い", 72, 2, rough=0.8)], 120)  # no sub-harmonics of its own
    assert au.audit(y, hoarse)["squeaks"] == []  # yet an octave under through the noise is the tracker, not her
    clean = np.concatenate([_tone(69, 1), np.zeros(SR // 2, np.float32), _tone(72, 1)])
    _put(clean, 1.9, _tone(77, 0.3))  # a fourth up: no misreading, a squeak whatever the note was asked to be
    assert len(au.audit(clean, hoarse)["squeaks"]) == 1
    curved = toki.Score([N("あ", 69, 2), N.rest(1), N("い", 72, 2)], 120)
    curved.curves["roughness"] = toki.Curve([(1.4, 0.6)])
    assert au.roughened(curved) == [(0.0, "hoarse"), (0.6, "hoarse")] and au.audit(y, curved)["roughened"] == 1


def test_refine_softens_what_the_engine_shaped_before_it_detunes_and_leaves_what_a_person_wrote(tmp_path):
    voice = _sharp_voice(tmp_path, feel=None)  # performs, as a voice does
    audio, mended, rep = au.refine(voice, _two_lines(), rounds=3, seeds=(), feel="lead", seed=3)
    r = rep["refine"]
    assert "lead" in r["feel"] and r["after"]["within_third"] == 1.0
    assert mended != _two_lines() and any("dyn" in n.expr for n in mended)  # the performed score, mended
    again = voice.sing(mended, seed=3)  # it carries its own expression: sung as written, the kept take
    assert again.plan.performance.plain and np.allclose(again.audio[: len(audio)], audio, atol=1e-4)
    # a person's cents on one note: that note is never detuned, the others are
    notes = list(_two_lines())
    notes[0] = notes[0].replace(cents=5)
    _, kept, rep2 = au.refine(voice, toki.Score(notes, 120), rounds=2, seeds=(), feel="lead", seed=3)
    assert kept[0].expr["cents"] == 5 and all(kept[i].expr["cents"] < -30 for i in (1, 2))
    # the engine's own scoop on an off note is taken back before a detune is tried; a person's scoop stays
    mine = {"feel": "lead", "elements": {"entry": 1.0}, "notes": [{"beat": 3.8, "scoop": 0.7}]}
    before = voice.perform(_two_lines(), mine, seed=3).score
    engine = [i for i, n in enumerate(before) if n.expr.get("scoop") and i != 4]
    assert engine and before[4].expr["scoop"] == 0.7
    _, eased, rep3 = au.refine(voice, _two_lines(), rounds=1, seeds=(), feel=mine, seed=3)
    assert {s["index"] for s in rep3["refine"]["softened"]} == set(engine)
    assert all("scoop" not in eased[i].expr and "cents" not in eased[i].expr for i in engine)
    assert eased[4].expr["scoop"] == 0.7 and "cents" in eased[4].expr  # hers: kept, and the note detuned instead


def _glide(midi, seconds, drop, over):
    """A tone that falls by `drop` semitones over its last `over` s (half a cosine, as the engine's `drop`)."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.clip((t - (seconds - over)) / over, 0, 1)
    hz = 440 * 2 ** ((midi - 69 - drop * (0.5 - 0.5 * np.cos(np.pi * x))) / 12)
    ph = 2 * np.pi * np.cumsum(hz) / SR
    return (0.3 * (np.sin(ph) + 0.4 * np.sin(2 * ph))).astype(np.float32)


def test_a_drop_the_note_asks_for_is_no_squeak_and_past_it_or_unasked_it_is():
    """A rock line's end falls 300 cents (`drop`): 50 cents past what a squeak is, on every one of them."""
    N = toki.Note
    asks = toki.Score([N("あ", 69, 2, drop=300, drop_ms=200), N.rest(1)], 120)
    plain = toki.Score([N("あ", 69, 2), N.rest(1)], 120)
    rest = np.zeros(SR // 2, np.float32)
    y = np.concatenate([_glide(69, 1, 3.0, 0.2), rest])
    assert au.audit(y, asks)["squeaks"] == [] and len(au.audit(y, plain)["squeaks"]) == 1
    deep = np.concatenate([_glide(69, 1, 7.0, 0.2), rest])  # four semitones further than asked
    assert len(au.audit(deep, asks)["squeaks"]) == 1
    up = y.copy()
    _put(up, 0.9, _tone(74, 0.1))  # where it was asked down, five semitones up
    assert len(au.audit(up, asks)["squeaks"]) == 1
    early = y.copy()
    _put(early, 0.3, _tone(66, 0.1))  # three semitones down where nothing was asked yet
    assert [round(s["at"], 1) for s in au.audit(early, asks)["squeaks"]] == [0.3]
    low, high = au.asked_moves(asks)[0]
    assert low[0] == 0.0 and low[-1] == pytest.approx(-3.0, abs=0.01) and not high.any()
    assert not any(a.any() or b.any() for a, b in au.asked_moves(toki.Score([N("あ", 69, 2, cents=80)], 120)))


def test_a_leap_the_plan_starts_early_is_no_squeak_and_what_the_plan_does_not_say_is():
    """A breathy take's leap of nine semitones was on its way 30 ms before the next note is written to start: the
    voice did what the plan says. The same sound where the plan says nothing of it is a squeak as before."""
    N = toki.Note
    score = toki.Score([N("あ", 74, 2), N("い", 65, 2)], 120)  # the seam at 1 s

    def plan(midis):
        pad = np.full(round(0.3 / FT), midis[0])
        row = np.concatenate([pad, midis]).astype(np.float32)
        inner = type("Inner", (), {"notes": [], "words": [], "durs": [], "ph_note": []})()
        lengths = [round(0.3 / FT), round(1 / FT), round(1 / FT)]
        said = {"start": 0.0, "pitch": row, "_plan": inner, "phonemes": ["SP", "a", "i"], "durations": lengths}
        one = type("Phrase", (), said)()
        return type("Plan", (), {"phrases": [one]})()

    y = np.concatenate([_tone(74, 1), _tone(65, 1)])
    _put(y, 0.955, _tone(70, 0.05))
    at = np.arange(int(2 / FT)) * FT
    gliding = np.where(at < 0.95, 74.0, np.where(at < 1.005, 70.0, 65.0))
    assert len(au.audit(y, score)["squeaks"]) == 1
    assert au.audit(y, score, plan=plan(gliding))["squeaks"] == []
    straight = np.where(at < 1.0, 74.0, 65.0)
    assert len(au.audit(y, score, plan=plan(straight))["squeaks"]) == 1
    past = y.copy()
    _put(past, 0.955, _tone(60, 0.05))  # under both notes: no way from one to the other
    under = np.where(at < 0.95, 74.0, np.where(at < 1.005, 60.0, 65.0))
    assert len(au.audit(past, score, plan=plan(under))["squeaks"]) >= 1
    inside = np.concatenate([_tone(74, 1), _tone(65, 1)])
    _put(inside, 0.5, _tone(70, 0.05))  # far from the seam, though the plan says so too
    middle = np.where((at >= 0.495) & (at < 0.555), 70.0, straight)
    assert len(au.audit(inside, score, plan=plan(middle))["squeaks"]) == 1


def test_refine_counts_squeaks_by_the_same_rule_before_and_after(tmp_path, monkeypatch):
    """A take is measured with its own plan both times: two rules for one count would keep or drop a change wrongly."""
    voice, seen, plans = _sharp_voice(tmp_path), [], []
    measure, sing, again = au._measure, voice.sing, voice.retake
    monkeypatch.setattr(
        au, "_measure", lambda *a, **k: seen.append((a[0], k.get("plan", (*a, None)[4]))) or measure(*a, **k)
    )

    def noted(sung):
        plans.append((sung.audio, sung.plan))
        return sung

    voice.sing = lambda *a, **k: noted(sing(*a, **k))
    voice.retake = lambda *a, **k: noted(again(*a, **k))
    au.refine(voice, _two_lines(), rounds=2, seeds=(), seed=3)
    assert len(seen) >= 3  # the first take and a retake a phrase
    for audio, plan in seen:
        assert plan is not None and any(audio is y and plan is p for y, p in plans)


def test_a_drop_is_looked_for_where_the_plan_ends_the_note(tmp_path):
    """The next note's consonant is sung at the end of a note's length: the fall the engine makes lies before it."""
    voice = _sharp_voice(tmp_path, 0.0)
    N = toki.Note
    score = toki.Score([N("あ", 69, 2, drop=300, drop_ms=200), N("か", 69, 2)], 120)
    plan = voice.plan(score)
    durs = plan.phrases[0].durations
    tail = durs[plan.phrases[0].phonemes.index("k")]
    assert tail >= 3
    without, given = au.asked_moves(score)[0][0], au.asked_moves(score, plan)[0][0]
    first = lambda low: int(np.argmax(low < -1.5))  # noqa: E731
    assert first(without) - first(given) == pytest.approx(tail, abs=1)
