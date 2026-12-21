"""Faults found reading song making (2026-12-16), each held by a test."""

import numpy as np
import pytest

from hinase_toki import cli
from hinase_toki._audio import SR
from hinase_toki.song import assemble as asm
from hinase_toki.song import judge as jd
from hinase_toki.song import midi_cover as mc
from hinase_toki.song import ust_score


def _cut_note(at: float, total: float) -> np.ndarray:
    """A tone that stops dead at `at` s (a note cut instead of ended)."""
    t = np.arange(int(total * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y[int(at * SR) :] = 0
    return y


@pytest.mark.parametrize("end", [5.0, 70.0, 150.0])
def test_a_cut_note_is_eased_wherever_it_is_in_the_song(end):
    """The level's frames are 220 samples apart, not 5 ms: after 66 s the note's end was outside the window."""
    y = _cut_note(end, end + 2)
    assert asm.ease_ends(y, SR, [jd.Sung("ら", 69, end - 1.0, 1.0)]) == 1


def test_fewer_morae_than_notes_start_on_the_first_note():
    notes = [(69, 0.0, 1.0), (71, 1.0, 1.0), (72, 2.0, 1.0)]
    out, src = mc.fit_indexed(["か"], notes)
    assert [o[0] for o in out] == ["か", "あ", "あ"] and src == [0, None, None]
    out, _ = mc.fit_indexed(["か", "ぜ"], notes + [(74, 3.0, 1.0)])
    assert [o[0] for o in out] == ["か", "あ", "ぜ", "え"]


def test_more_lines_than_twelve_on_a_melody_that_never_rests():
    notes = [(60 + i % 5, i * 0.5, 0.5) for i in range(40)]  # one phrase: no rest of `gap`
    lines = [["か"], ["ぜ"]] * 7  # 14 lines
    sung, info = mc.align_free(notes, lines)
    assert info["sung_notes"] and len([s for s in sung if s[0]]) >= 14


def test_lyrics_on_an_empty_melody_say_so():
    with pytest.raises(ValueError, match="no notes"):
        mc.align_free([], [["か"]])


def test_a_ust_that_shares_no_lyric_with_the_melody_says_so():
    ust = [(0.0, "- か", 1.0, 60), (1.0, "a き", 1.0, 62)]
    notes = [[0.0, "か", 1.0, 60], [1.0, "き", 1.0, 62]]
    with pytest.raises(SystemExit, match="share no lyric"):
        ust_score.align(ust, notes)


def test_a_song_tool_that_stops_says_why(tmp_path, capsys):
    spec = tmp_path / "song.yaml"
    spec.write_text("tempo: 120\n", encoding="utf-8")  # no score
    assert cli.main(["song", str(spec)]) != 0
    assert "toki:" in capsys.readouterr().err


def test_a_take_names_its_engine_and_sings_through_the_phrase_cache(tmp_path):
    from hinase_toki.song import parts as pt
    from hinase_toki.song import spec as sp
    from hinase_toki.song import takes as tk

    score = tmp_path / "s.txt"
    score.write_text("ら C4 1\n", encoding="utf-8")
    assert tk.recipe(sp.VOICE, score, 120, 1)["engine"] == pt.ENGINE  # another engine version: the take is sung again
    seen = []
    tk.sing(sp.VOICE, score, 120, tmp_path / "t", [1], runner=lambda args, log, threads: seen.append(args))
    at = seen[0].index("--cache")
    assert seen[0][at + 1] == str(tmp_path / "t" / "phrases")


def test_the_same_words_later_in_the_song_are_another_cached_phrase(tmp_path):
    """An export fed its noise draws it from (seed, phrase): a repeated line must not come back as its first take."""
    import json

    from fakes import StandIn, make_voice_dir
    from hinase_toki.song import _en as en
    from hinase_toki.song import parts as pt

    folder = make_voice_dir(tmp_path / "v")
    meta = json.loads((folder / "toki.json").read_text(encoding="utf-8"))
    (folder / "toki.json").write_text(json.dumps({**meta, "noise_inputs": True}), encoding="utf-8")
    v = en.Voice(folder, session=StandIn, seed=3)
    notes = [en.Note("か", 69, 2), en.Note("", None, 2), en.Note("か", 69, 2)]
    cache = pt.PhraseCache(tmp_path / "c")
    en.render(v, notes, 120, en.Options(), cache=cache)
    assert (cache.sung, cache.hits) == (2, 0)
    en.render(v, notes, 120, en.Options(), cache=cache)
    assert (cache.sung, cache.hits) == (2, 2) and not list((tmp_path / "c").glob("*.tmp.npz"))


def _song_yaml(tmp_path, **extra):
    import yaml

    (tmp_path / "s.txt").write_text("ら C4 1\n", encoding="utf-8")
    f = tmp_path / "song.yaml"
    f.write_text(yaml.safe_dump({"score": "s.txt", "tempo": 120, **extra}), encoding="utf-8")
    return f


@pytest.mark.parametrize(
    "extra, says",
    [
        ({"tempo": 0}, "tempo"),
        ({"tempo": "fast"}, "tempo"),
        ({"voice": "latest"}, "voice is settings by name"),
        ({"takes": {"seeds": 3}}, "takes.seeds"),
        ({"takes": {"seeds": []}}, "takes.seeds"),
        ({"voice": {"steps": "many"}}, "voice.steps"),
        ({"voice": {"vsteps": 0}}, "voice.vsteps"),
    ],
)
def test_a_song_s_settings_are_checked_when_it_is_read(tmp_path, extra, says):
    from hinase_toki.song import spec as sp

    with pytest.raises(ValueError, match=says):
        sp.load(_song_yaml(tmp_path, **extra))


def test_what_a_song_lacks_is_said_before_a_take_is_sung(tmp_path, monkeypatch):
    from hinase_toki.song import run as rn
    from hinase_toki.song import spec as sp
    from hinase_toki.song import takes as tk

    s = sp.load(_song_yaml(tmp_path, midi="gone.mid", melody_track=1, lyrics="words.txt"))
    assert [m.split(":")[0] for m in s.missing()] == ["midi", "lyrics"]
    sung = []
    monkeypatch.setattr(tk, "sing", lambda *a, **k: sung.append(a))
    with pytest.raises(SystemExit, match="gone.mid"):
        rn.build(s, listen=False)
    assert not sung
    assert sp.load(_song_yaml(tmp_path)).missing() == [
        "the band needs midi: (with melody_track:), band: {source: audio, audio: ...} or band: {source: none}"
    ]
    alone = sp.load(_song_yaml(tmp_path, band={"source": "none"}))  # the voices alone: nothing is missing
    assert alone.missing() == []
    from hinase_toki.song import band as bd

    L, R, info = bd.band(alone, tmp_path, 1000)
    assert len(L) == len(R) == 1000 and not L.any() and info["source"] == "none"


# ---------------------------------------------------------------- the performance engine adds no faults (17.0)
def _cases():
    import hinase_toki as toki

    N = toki.Note
    sag = [N("あ", 60, 1), *[N("と", 67, 0.5) for _ in range(8)], N("あ", 67, 2), N.rest(2)]  # short notes on one pitch
    quick = [N("と", 60 + (i * 5) % 12, 0.25) for i in range(16)] + [N.rest(1)]  # very short notes, leaping
    cut = []
    for i in range(12):  # a line cut by many tiny rests
        cut += [N("ら", 62 + i % 4, 0.8), N.rest(0.2)]
    song = [N("か", 60, 1), N("ら", 62, 1), N("と", 64, 0.5), N("あ", 65, 0.5), N("わ", 72, 3), N.rest(2)]
    return {
        "same pitch, short, repeated": toki.Score(sag * 2, 150),
        "very short notes": toki.Score(quick * 2, 120),
        "a line cut by tiny rests": toki.Score(cut, 120),
        "a line with a leap and a held note": toki.Score(song * 3, 120),
    }


@pytest.mark.parametrize("manner", [None, "lead", "sweet", "rock", "husky", "shout"])
def test_the_performance_engine_adds_no_faults_to_a_take(performer, manner):
    """`toki check` on the performed take against the plain one, with a voice that sings what it is told: no
    squeak, no note a semitone off, no more faulted notes, and where the engine made a note rough it is counted
    as meant, not as a fault."""
    from hinase_toki.song import audit

    for name, score in _cases().items():
        plain = performer.sing(score, feel="plain", rules=False)
        was = audit.audit(plain.audio, score, plan=plain.plan)
        song = performer.sing(score, feel=manner, rules=False)
        done = song.plan.performance
        now = audit.audit(song.audio, done.score, plan=song.plan)
        where = (name, manner)
        assert now["squeaks"] == [] and now["sung_breaths"] == [], where
        assert now["notes"]["over_semitone"] == 0, where
        assert len(now["bad_notes"]) <= len(was["bad_notes"]), (where, now["bad_notes"])
        assert now["notes"]["within_third"] >= was["notes"]["within_third"] - 0.02, where
        assert len(now["leaks"]) <= len(was["leaks"]), where
