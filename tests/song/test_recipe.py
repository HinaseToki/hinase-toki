"""The cover recipe of 2026-12-03: score rules, the harmony part, the mix's polish."""

import numpy as np
import pytest

from hinase_toki._audio import SR, loud_threshold
from hinase_toki.song import harmony_part as hp
from hinase_toki.song import mix as mx
from hinase_toki.song import score_rules as sr
from hinase_toki.song import _en as en

READ = {
    "く": ["k", "u"],
    "わ": ["w", "a"],
    "て": ["t", "e"],
    "な": ["n", "a"],
    "す": ["s", "u"],
    "あ": ["a"],
    "か": ["k", "a"],
    "ら": ["r", "a"],
    "ぼ": ["b", "o"],
}


def read(text):
    return READ[text.rstrip("っ")]


def test_the_loud_part_is_the_top_of_three_levels_and_none_without_one():
    lv = [-30, -29, -20, -21, -20, -14, -13, -14]
    assert -18 < loud_threshold(lv) < -14
    assert loud_threshold([-20, -20.2, -20.1, -19.9]) is None
    assert loud_threshold([-20, -10]) is None


def test_sokuon_comes_back_from_the_lyrics_on_the_note_before_the_geminate():
    notes = [en.Note(l, 69, 1) for l in "なてさけぶ"] + [en.Note("", None, 1)] + [en.Note(l, 69, 1) for l in "まてた"]
    changed = sr.restore_sokuon(notes, "なってさけぶ\nまってた")
    assert [n.lyric for n in notes if n.midi] == ["なっ", "て", "さ", "け", "ぶ", "まっ", "て", "た"]
    assert changed == ["なっ", "まっ"]
    assert sr.restore_sokuon(notes, "なってさけぶ\nまってた") == []  # already there: nothing twice


def test_a_short_devoiced_mora_is_whispered_and_a_long_or_voiced_one_is_not():
    notes = [
        en.Note("ぼ", 69, 0.5),
        en.Note("く", 69, 0.5),
        en.Note("わ", 69, 0.5),  # ぼくわ: く before わ
        en.Note("な", 69, 0.5),
        en.Note("く", 69, 0.5),
        en.Note("て", 69, 0.5),  # なくて: k-u-t
        en.Note("く", 69, 2),
        en.Note("て", 69, 0.5),  # held く: sung
        en.Note("す", 69, 0.5),
        en.Note("な", 69, 0.5),
    ]  # す before n: voiced next
    marked = sr.devoice(notes, 0.5, read)
    assert marked == ["くわ", "くて"]
    assert notes[1].expr["voi"] == -30.0 and notes[4].expr["br"] == 6.0
    assert "voi" not in notes[6].expr and "voi" not in notes[8].expr


def test_long_notes_get_center_and_flat_and_keep_their_own_marks():
    notes = [en.Note("あ", 69, 0.5), en.Note("あ", 69, 1), en.Note("あ", 69, 4, {"center": 0.0}), en.Note("", None, 4)]
    assert sr.long_notes(notes, 0.5) == (1, 1)  # notes[2] keeps its own center
    assert "center" not in notes[0].expr and notes[1].expr == {"center": 0.35}
    assert notes[2].expr == {"center": 0.0, "flat": 1.0}


def test_the_harmony_sings_only_where_the_band_is_loud(tmp_path):
    beat = 0.5
    notes = []
    for k in range(4):  # four phrases of two beats, a two-beat rest after each
        notes += [en.Note("あ", 69, 1), en.Note("あ", 72, 1), en.Note("", None, 2)]
    band = np.zeros(int(16 * beat * SR + SR))
    for k, amp in enumerate((0.01, 0.01, 0.2, 0.21)):  # the last two phrases loud
        a = int(k * 4 * beat * SR)
        band[a : a + int(4 * beat * SR)] = amp * np.sin(np.arange(int(4 * beat * SR)) * 0.1)
    band[:100] = 0.3  # (a click before the first phrase: not a phrase)
    band[int(0.2 * SR) : int(0.2 * SR) + 10] = 0.001
    spans = hp.loud_spans(notes, beat, band, SR)
    assert len(spans) == 2 and spans[0][0] > 3.5
    line = hp.score(notes, beat, spans, -2)
    assert [n.midi is not None for n in line] == [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
    ]
    assert all(n.midi < m.midi for n, m in zip(line, notes) if n.midi is not None)


def test_the_cover_s_harmony_is_fitted_to_the_band_unless_the_song_says_steps(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hinase_toki.song import spec as sp

    beat = 0.5
    notes = []
    for k in range(4):  # four phrases: C then E (a beat each... two beats), a two-beat rest after each
        notes += [en.Note("あ", 72, 2), en.Note("あ", 76, 2), en.Note("", None, 2)]
    lead = tmp_path / "lead.txt"
    en.write_score(lead, notes, 120)
    t = np.arange(int(6 * beat * SR)) / SR
    chord = sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in (60, 64, 67))  # C major
    band = np.concatenate([amp * chord for amp in (0.003, 0.003, 0.1, 0.1)])  # the last two phrases loud
    sung = {}

    def fake(voice, path, tempo, folder, seeds, **kw):
        sung["notes"] = en.read_score(path)
        return {seeds[0]: path}

    monkeypatch.setattr(hp.tk, "sing", fake)

    def spec(**harmony):
        return SimpleNamespace(
            harmony={**sp.HARMONY, **harmony}, beat=beat, tempo=120, work=tmp_path, voice=dict(sp.VOICE), takes={}
        )

    _, info = hp.sing(spec(), lead, band, SR)
    assert [n.midi for n in sung["notes"]] == [None] * 6 + [67, 72, None] * 2  # the fourth under C, the third under E
    assert info["harmony_fit"] == {"fourth": 2, "third": 2} and info["harmony_notes"] == 4
    _, info = hp.sing(spec(fit=False), lead, band, SR)
    assert [n.midi for n in sung["notes"]] == [None] * 6 + [69, 72, None] * 2 and info["harmony_fit"] is None
    _, info = hp.sing(spec(fit=False, steps=2), lead, band, SR)
    assert [n.midi for n in sung["notes"]][6:8] == [76, 79]  # steps keeps its meaning


def test_polish_takes_only_a_far_sharper_s_down_and_the_harmony_sits_under_the_lead():
    t = np.arange(2 * SR) / SR
    v = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    rng = np.random.default_rng(1)
    hiss = rng.standard_normal(int(0.1 * SR)) * 0.6
    v[SR : SR + len(hiss)] += hiss  # one far too sharp s
    out = mx.polish(v)
    db = lambda x, a, b: 20 * np.log10(np.sqrt(np.mean(x[a:b] ** 2)))  # noqa: E731
    from scipy.signal import butter, sosfilt

    hf = lambda x: sosfilt(butter(4, [5000, 10000], "bandpass", fs=SR, output="sos"), x)  # noqa: E731
    assert db(hf(out), SR, SR + len(hiss)) < db(hf(v), SR, SR + len(hiss)) - 3  # the s's 5-10 kHz down
    assert abs(db(out, 1000, 20000) - db(v, 1000, 20000)) < 1.5  # the voice itself kept
    mixed = mx.with_harmony(v, v * 2, db=-8.0)
    extra = mixed - v
    assert -9.5 < 20 * np.log10(np.sqrt(np.mean(extra[SR // 2 :] ** 2)) / np.sqrt(np.mean(v[SR // 2 :] ** 2))) < -6.5


@pytest.mark.parametrize("fit,followed", [(0.5, False), (0.9, True)])
def test_a_reference_that_does_not_fit_the_score_is_not_followed(monkeypatch, tmp_path, fit, followed):
    from hinase_toki.song import style
    from hinase_toki.song import judge as jd
    from hinase_toki._audio import write_wav

    monkeypatch.setattr(jd, "track", lambda y, sr: (np.arange(10) * 0.01, np.full(10, 69.0), None, np.zeros(10)))
    monkeypatch.setattr(style, "align", lambda notes, beat, t, m: (0.0, fit))
    monkeypatch.setattr(style, "follow", lambda *a: ({0: 1.0}, 3))
    monkeypatch.setattr(style, "lateness", lambda *a: 0.0)
    ref = tmp_path / "ref.wav"
    write_wav(ref, np.zeros(SR, np.float32), SR)
    info = style.apply([en.Note("あ", 69, 1)], 0.5, ref, push_on=False, fit_min=0.7)
    assert info.get("followed", True) is followed and (("scoops" in info) is followed)
