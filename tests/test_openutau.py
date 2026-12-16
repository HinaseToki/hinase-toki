"""A score baked for OpenUtau: what OpenUtau's renderer computes from the written project is what Toki sings.

OpenUtau is not run here. `openutau_pitch` is its own pitch computation for a part without vibrato or drawn pitch
points (RenderPhrase: the notes as steps, each note's pitch points, then PITD sampled every 5 ticks), read from
its source, so a change of the written format that would bend OpenUtau's base pitch fails here.
"""

import numpy as np
import pytest
import yaml

import hinase_toki as toki
from hinase_toki import _ustx, openutau

FT = 512 / 44100


def openutau_pitch(part: dict, bpm: float, ticks: np.ndarray) -> np.ndarray:
    """MIDI pitch at `ticks`, the way OpenUtau builds a phrase's pitch from notes and PITD (one tempo)."""
    notes = sorted(part["notes"], key=lambda n: n["position"])
    ms = lambda tick: tick / 480 * 60000 / bpm  # noqa: E731
    out = np.zeros(len(ticks))
    for i, x in enumerate(ticks):  # flat pitches: the first note that has not ended
        cur = next((n for n in notes if x < n["position"] + n["duration"]), notes[-1])
        out[i] = cur["tone"] * 100
    for k, n in enumerate(notes):  # pitch points: (pitch at the point) minus the base under it
        prev = notes[k - 1] if k and notes[k - 1]["position"] + notes[k - 1]["duration"] == n["position"] else None
        pts = [(n["position"] + p["x"] * 480 * bpm / 60000, p["y"] * 10 + n["tone"] * 100) for p in n["pitch"]["data"]]
        if pts[0][0] > n["position"]:
            pts.insert(0, (n["position"], pts[0][1]))
        end = n["position"] + n["duration"]
        if pts[-1][0] < end:
            pts.append((end, pts[-1][1]))
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            for i, x in enumerate(ticks):
                if x0 <= x < x1:
                    pitch = y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1e-9)
                    base = (
                        prev["tone"] * 100
                        if prev is not None and x < prev["position"] + prev["duration"]
                        else n["tone"] * 100
                    )
                    out[i] += pitch - base
        assert (n.get("vibrato") or {}).get("length", 0) == 0  # a vibrato would replace the steps
    pitd = next((c for c in part["curves"] if c["abbr"] == "pitd"), None)
    if pitd:
        out += np.interp(ticks, pitd["xs"], pitd["ys"])
    assert ms(0) == 0
    return out / 100


@pytest.fixture
def voice(tmp_path):
    """A stand-in voice that takes gender (the acoustic graph's key-shift input), as the real one does."""
    from fakes import StandIn, make_voice_dir
    from hinase_toki.voice import Voice

    folder = make_voice_dir(tmp_path / "voice")
    (folder / "acoustic" / "dsconfig.yaml").write_text("use_key_shift_embed: true\n", encoding="utf-8")
    return Voice(folder, _session=StandIn)


def song():
    notes = [
        toki.Note("か", "A4", 1, dyn=-3),
        toki.Note("ぜ", "C5", 1, br=4),
        toki.Note("ら", "B4", 2, vib=0.4, scoop=0.3),
        toki.Note.rest(2),
        toki.Note("と", "G4", 1, cents=30, gen=0.5),
        toki.Note("あ", "A4", 3),
    ]
    return toki.Score(notes, tempo=100)


def test_openutau_computes_the_pitch_toki_sings(voice, tmp_path):
    score = song()
    report = openutau.bake(voice, score, tmp_path / "b.ustx", seed=2)
    doc = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))
    part = doc["voice_parts"][0]
    plan = voice.plan(score, seed=2)
    assert report["notes"] == 5 and report["breaths"] >= 1 and "pitd" in report["curves"]
    for p in plan.phrases:
        pl = p._plan
        # compare inside the phrase's notes (its margins are silence), away from note edges by a frame
        t = p.start - 0.3 + np.arange(len(p.pitch)) * FT
        first = p.start + 0.02
        last = p.start + sum(n.beats for n in pl.notes[1:-1]) * 0.6 - 0.02
        inside = (t > first) & (t < last)
        ticks = np.array([_ustx._ticks_at(score, float(x)) for x in t[inside]])
        # OpenUtau computes its pitch on a 5-tick grid and reads the frames off that
        grid = np.arange(ticks.min() // 5 * 5, ticks.max() + 10, 5)
        got = np.interp(ticks, grid, openutau_pitch(part, 100, grid))
        want = np.asarray(p.pitch[inside], float)
        # the stand-in pitch graph steps from note to note within one frame (a real voice glides): next to such a
        # step the two grids (frames, ticks) read different sides of it, so those frames are left out
        jump = np.abs(np.diff(want, prepend=want[0])) > 0.5
        steady = ~(jump | np.roll(jump, 1) | np.roll(jump, -1) | np.roll(jump, 2) | np.roll(jump, -2))
        assert steady.mean() > 0.8
        assert np.abs(got - want)[steady].max() < 0.03  # 3 cents: PITD is whole cents, sampled every 5 ticks


def test_the_engine_s_own_shaping_is_written_in_openutau_s_units(voice, tmp_path):
    score = song()
    openutau.bake(voice, score, tmp_path / "b.ustx")
    part = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    curves = {c["abbr"]: c for c in part["curves"]}
    at = lambda abbr, beat: float(np.interp(beat * 480, curves[abbr]["xs"], curves[abbr]["ys"]))  # noqa: E731
    assert at("dyn", 0.6) == pytest.approx(-30, abs=2)  # か dyn=-3 dB, in 0.1 dB
    # ぜ br=4 dB and the voice's own vowel_br -3: +1 dB on its vowel, 0.12 dB a step
    assert at("brec", 1.4) == pytest.approx(1 / 0.12, abs=2)
    assert at("brec", 0.6) == pytest.approx(-3 / 0.12, abs=2)  # vowel_br alone
    assert at("genc", 6.6) == pytest.approx(-0.5 * 100 * 5 / 12, abs=2)  # と gen=0.5: up, so GENC is negative
    assert all(n["pitch"]["snap_first"] is False and n["vibrato"]["length"] == 0 for n in part["notes"])
    assert {n["lyric"] for n in part["notes"]} >= {"AP", "か", "ぜ"}
    assert "steps 40" in part["comment"] and "depth" in part["comment"]


def test_ustx_curves_are_read_and_written_as_openutau_means_them(tmp_path):
    s = toki.Score([toki.Note("か", "A4", 4)], tempo=120)
    s.curves["breathiness"] = toki.Curve([(0.0, 6.0)], unit="dB")
    s.curves["voicing"] = toki.Curve([(0.0, -6.0)], unit="dB")
    s.curves["gender"] = toki.Curve([(0.0, 0.5)])
    s.curves["velocity"] = toki.Curve([(0.0, 2.0)], mode="scale")
    s.save(tmp_path / "c.ustx")
    part = yaml.safe_load((tmp_path / "c.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    ys = {c["abbr"]: c["ys"][0] for c in part["curves"]}
    assert ys["brec"] == pytest.approx(50) and ys["voic"] == pytest.approx(50)  # 6 dB is 50 steps of 0.12
    assert ys["genc"] == pytest.approx(-0.5 * 100 * 5 / 12, abs=0.01) and ys["velc"] == pytest.approx(200)
    back = toki.Score.load(tmp_path / "c.ustx")
    assert back.curves["breathiness"].points[0][1] == pytest.approx(6.0)
    assert back.curves["voicing"].points[0][1] == pytest.approx(-6.0)
    assert back.curves["gender"].points[0][1] == pytest.approx(0.5, abs=1e-3)
    assert back.curves["velocity"].points[0][1] == pytest.approx(2.0)


def test_a_consonant_the_engine_moved_is_moved_in_openutau_too(voice, tmp_path):
    score = toki.Score([toki.Note("か", "A4", 2), toki.Note("か", "C5", 2, ph_len=[0.15, None])], tempo=120)
    report = openutau.bake(voice, score, tmp_path / "b.ustx", rules=False)
    part = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    second = [n for n in part["notes"] if n["lyric"] == "か"][1]
    moved = [o for o in second["phoneme_overrides"] if "offset" in o]
    # the stand-in duration model shares a word evenly (the consonant 0.5 s before its note); ph_len makes it
    # 0.15 s: 0.35 s later, 0.7 of a beat at 120
    assert report["consonants_moved"] >= 1 and moved[0]["index"] == 0
    assert moved[0]["offset"] == pytest.approx(0.7 * 480, abs=6)


def test_bake_from_the_command(tmp_path, voice, monkeypatch, capsys):
    import json

    from hinase_toki import cli
    from hinase_toki import voice as voice_mod

    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice)
    src = tmp_path / "s.txt"
    src.write_text("tempo: 100\nか A4 1\nぜ C5 1\n- 0 2\nら B4 2\n", encoding="utf-8")
    assert cli.main(["bake", str(src), "-o", str(tmp_path / "b.ustx"), "--no-devoice"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["notes"] == 3 and report["set_in_openutau"]["steps"] == 40
    back = toki.Score.load(tmp_path / "b.ustx")  # a project toki reads too
    assert [n.lyric for n in back if n.midi is not None and n.lyric != "AP"] == ["か", "ぜ", "ら"]


def test_a_phrase_s_end_is_not_drawn_over_by_the_next_phrase_s_margin(voice, tmp_path):
    """The next phrase is planned with 0.3 s of silence before it, which lies over the end of this one: its
    pitch there (the next phrase's first note) was written over the last notes of the phrase before."""
    score = toki.Score(
        [toki.Note("か", "A4", 2), toki.Note("ら", "C5", 2), toki.Note.rest(1), toki.Note("と", "E4", 2)], tempo=120
    )
    openutau.bake(voice, score, tmp_path / "b.ustx", rules=False)
    part = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    pitd = next(c for c in part["curves"] if c["abbr"] == "pitd")
    last = [y for x, y in zip(pitd["xs"], pitd["ys"]) if 1700 <= x < 1915]  # the end of ら (C5), ticks
    assert last and max(abs(y) for y in last) < 60  # the stand-in sings 20 cents over the note, not E4 (-800)
