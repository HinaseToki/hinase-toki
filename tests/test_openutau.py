"""A score baked for OpenUtau: what OpenUtau's renderer computes from the written project is what Toki sings.

OpenUtau is not run here. `openutau_pitch` is its own pitch computation for a part without vibrato or drawn pitch
points (RenderPhrase: the notes as steps, each note's pitch points, then PITD sampled every 5 ticks), read from
its source, so a change of the written format that would bend OpenUtau's base pitch fails here.
"""

import contextlib

import numpy as np
import pytest
import yaml

import hinase_toki as toki
from fakes import StandIn
from hinase_toki import _ustx, openutau

FT = 512 / 44100


def openutau_pitch(part: dict, bpm: float, ticks: np.ndarray) -> np.ndarray:
    """MIDI pitch at `ticks` (every 5th tick from where the phrase starts), the way OpenUtau builds a phrase's pitch
    from notes and PITD (one tempo). A note's points are walked from the grid tick at or before the first of them,
    which can lie before the note: there OpenUtau adds the point's pitch to the tone of the note before."""
    notes = sorted(part["notes"], key=lambda n: n["position"])
    out = np.zeros(len(ticks))
    for i, x in enumerate(ticks):  # flat pitches: the first note that has not ended
        cur = next((n for n in notes if x < n["position"] + n["duration"]), notes[-1])
        out[i] = cur["tone"] * 100
    for k, n in enumerate(notes):  # pitch points: (pitch at the point) minus the base under it
        prev = notes[k - 1] if k else None
        pts = [(n["position"] + p["x"] * 480 * bpm / 60000, p["y"] * 10 + n["tone"] * 100) for p in n["pitch"]["data"]]
        if pts[0][0] > n["position"]:
            pts.insert(0, (n["position"], pts[0][1]))
        end = n["position"] + n["duration"]
        if pts[-1][0] < end:
            pts.append((end, pts[-1][1]))
        i = max(0, int((pts[0][0] - ticks[0]) / 5))
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            while i < len(ticks) and ticks[i] < x1:
                pitch = y0 + (y1 - y0) * (ticks[i] - x0) / (x1 - x0) if x1 - x0 >= 0.001 else y1
                under = prev if prev is not None and ticks[i] < prev["position"] + prev["duration"] else n
                out[i] += pitch - under["tone"] * 100
                i += 1
        assert (n.get("vibrato") or {}).get("length", 0) == 0  # a vibrato would replace the steps
    pitd = next((c for c in part["curves"] if c["abbr"] == "pitd"), None)
    if pitd:
        out += np.interp(ticks, pitd["xs"], pitd["ys"])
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
    assert ys["genc"] == round(-0.5 * 100 * 5 / 12) == -21 and ys["velc"] == 200  # whole steps: UCurve's ys are ints
    back = toki.Score.load(tmp_path / "c.ustx")
    assert back.curves["breathiness"].points[0][1] == pytest.approx(6.0)
    assert back.curves["voicing"].points[0][1] == pytest.approx(-6.0)
    assert back.curves["gender"].points[0][1] == pytest.approx(21 * 12 / 5 / 100)  # 0.504: a step of GENC is 0.024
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


def test_the_pitch_holds_at_note_edges_that_are_off_openutau_s_grid(tmp_path):
    """OpenUtau samples a phrase every 5 ticks from wherever the phrase starts. With notes that end between those
    ticks and a voice that glides from note to note, the step OpenUtau's base makes at the note's end has to be
    taken out by PITD on exactly that tick: on any of the five grids the pitch read back is the engine's."""
    from fakes import StandIn, make_voice_dir
    from hinase_toki.voice import Voice

    class Glide(StandIn):
        """A pitch graph that glides between the notes (a raised-cosine average over 0.25 s), as a voice does."""

        def run(self, out, f):
            got = super().run(out, f)
            if self.kind == "pitch":
                w = np.hanning(23)
                return [
                    np.convolve(np.pad(got[0][0], 11, mode="edge"), w / w.sum(), mode="valid")[None].astype("float32")
                ]
            return got

    voice = Voice(
        make_voice_dir(tmp_path / "v"), feel="plain", _session=Glide
    )  # the voice alone: the pitch that is baked
    beats = [0.61, 0.83, 1.17, 0.39, 1.4]  # at 97 bpm none of these ends on a multiple of 5 ticks
    notes = [toki.Note("ら", p, b) for p, b in zip(("A4", "D5", "F4", "C5", "G4"), beats)]
    score = toki.Score(notes, tempo=97)
    openutau.bake(voice, score, tmp_path / "b.ustx", rules=False)
    part = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    assert any((n["position"] + n["duration"]) % 5 for n in part["notes"])
    p = voice.plan(score, rules=False).phrases[0]
    t = p.start - 0.3 + np.arange(len(p.pitch)) * FT
    inside = (t > p.start + 0.02) & (t < p.start + sum(beats) * 60 / 97 - 0.02)
    ticks = t[inside] * 97 / 60 * 480  # where each frame is, in ticks (not rounded: the glide is steep)
    worst = []
    for phase in range(5):
        grid = np.arange(int(ticks.min()) // 5 * 5 - 5 + phase, ticks.max() + 10, 5)
        got = np.interp(ticks, grid, openutau_pitch(part, 97, grid))
        worst.append(float(np.abs(got - p.pitch[inside]).max()))
    # the notes are 5 to 9 semitones apart: a PITD that sloped over the edge left up to half of that (250-450
    # cents) in the pitch. What is left is OpenUtau's 5-tick grid reading a glide the engine has frame by frame
    # (a frame is 11.6 ms, 5 ticks here 6.4 ms: where the glide bends between two grid ticks, a few cents).
    assert max(worst) < 0.08, worst


def _ustx_with(tmp_path, notes):
    s = toki.Score([toki.Note("か", "A4", 2), toki.Note("ら", "C5", 2)], tempo=120)
    s.save(tmp_path / "p.ustx")
    doc = yaml.safe_load((tmp_path / "p.ustx").read_text(encoding="utf-8"))
    for n, change in zip(doc["voice_parts"][0]["notes"], notes):
        n.update(change)
    (tmp_path / "p.ustx").write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return tmp_path / "p.ustx"


def test_pitch_drawn_on_a_note_in_openutau_is_sung(tmp_path):
    """A scoop drawn on a note (its pitch points) was not read: only OpenUtau sang it."""
    scoop = {
        "data": [
            {"x": -25, "y": 0, "shape": "io"},
            {"x": 40, "y": -8, "shape": "io"},
            {"x": 240, "y": 0, "shape": "io"},
        ],
        "snap_first": True,
    }
    f = _ustx_with(tmp_path, [{}, {"pitch": scoop}])
    c = toki.Score.load(f).curves["pitch"]
    at = lambda t: float(np.interp(t, [p[0] for p in c.points], [p[1] for p in c.points]))  # noqa: E731
    assert c.unit == "cents" and c.mode == "add"
    assert at(1.04) == pytest.approx(-80, abs=1)  # 0.8 semitone under, 40 ms into the second note (it starts at 1 s)
    assert at(1.14) == pytest.approx(-40, abs=3)  # halfway back, eased
    assert at(0.5) == 0 and at(1.5) == pytest.approx(0, abs=1)  # the first note and the rest of the second: untouched
    plain = toki.Score.load(_ustx_with(tmp_path, [{}, {}]))
    assert "pitch" not in plain.curves  # the glide OpenUtau gives every note is not a bend of its own


def test_a_drawn_bend_is_added_to_the_pitch_curve_that_is_there(tmp_path):
    f = _ustx_with(
        tmp_path,
        [
            {},
            {
                "pitch": {
                    "data": [{"x": 0, "y": 5, "shape": "l"}, {"x": 100, "y": 5, "shape": "l"}],
                    "snap_first": False,
                }
            },
        ],
    )
    doc = yaml.safe_load(f.read_text(encoding="utf-8"))
    doc["voice_parts"][0]["curves"] = [{"xs": [0, 1920], "ys": [20, 20], "abbr": "pitd"}]
    f.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    c = toki.Score.load(f).curves["pitch"]
    at = lambda t: float(np.interp(t, [p[0] for p in c.points], [p[1] for p in c.points]))  # noqa: E731
    assert at(0.5) == pytest.approx(20) and at(1.05) == pytest.approx(70, abs=1) and at(1.9) == pytest.approx(70, abs=1)


def test_a_phoneme_moved_by_hand_in_openutau_stays_moved_when_baked(voice, tmp_path):
    f = _ustx_with(tmp_path, [{}, {"phoneme_overrides": [{"index": 0, "offset": 25}]}])
    score = toki.Score.load(f)
    assert score.meta["openutau_offsets"] == {"960": {"0": 25}}
    openutau.bake(voice, score, tmp_path / "b.ustx", rules=False)
    part = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    engine_only = toki.Score.load(_ustx_with(tmp_path, [{}, {}]))
    openutau.bake(voice, engine_only, tmp_path / "c.ustx", rules=False)
    other = yaml.safe_load((tmp_path / "c.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
    off = lambda p: next((o.get("offset", 0) for o in p["notes"][-1]["phoneme_overrides"] if o["index"] == 0), 0)  # noqa: E731
    assert off(part) - off(other) == 25


def test_a_slice_bakes_a_phoneme_moved_by_hand_on_its_own_note(voice, tmp_path):
    notes = [toki.Note(k, "A4", 1) for k in "かぜらとあ"]
    by_hand = toki.Score(notes, 120)
    by_hand.meta = {"openutau_offsets": {"480": {"0": -60}}}  # ぜ's first phoneme, moved 60 ticks earlier

    def offsets(score):
        openutau.bake(voice, score, tmp_path / "b.ustx", rules=False)
        part = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]
        first = lambda n: next((o.get("offset", 0) for o in n["phoneme_overrides"] if o["index"] == 0), 0)  # noqa: E731
        return {n["lyric"]: first(n) for n in part["notes"]}

    for start, moved in ((1, {"ぜ": -60}), (2, {})):
        got, engine = offsets(by_hand[start:]), offsets(toki.Score(notes, 120)[start:])
        assert {k: got[k] - engine[k] for k in got if got[k] != engine[k]} == moved


@pytest.mark.parametrize(
    "name, singer",
    [("toki-1.6", "HinaseToki_1.5"), ("toki-1.5", "HinaseToki_1.5"), ("toki-1.4", "HinaseToki_1.4"), ("x", None)],
)
def test_a_voice_without_a_voicebank_is_baked_for_the_newest_voicebank(voice_dir, tmp_path, name, singer):
    """Toki 1.6 ships no OpenUtau voicebank (no openutau/ on Hugging Face): its baked project names Toki 1.5's,
    the newest there is, never a HinaseToki_1.6 OpenUtau cannot find. Older voices keep their own."""
    import json

    from fakes import StandIn
    from hinase_toki import hub
    from hinase_toki.voice import Voice

    raw = json.loads((voice_dir / "toki.json").read_text(encoding="utf-8"))
    (voice_dir / "toki.json").write_text(json.dumps({**raw, "name": name}), encoding="utf-8")
    score = toki.Score([toki.Note("か", "A4", 1), toki.Note("ら", "B4", 2)], tempo=100)
    report = openutau.bake(Voice(voice_dir, feel="plain", _session=StandIn), score, tmp_path / "b.ustx", rules=False)
    track = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["tracks"][0]
    want = singer or _ustx.SINGER
    assert track["singer"] == report["singer"] == want
    assert _ustx.SINGER == "HinaseToki_" + hub.VOICEBANK.split("-", 1)[1] == "HinaseToki_1.5"
    comment = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["comment"]
    assert ("has no OpenUtau voicebank" in comment) == (name == "toki-1.6")


def _performed():
    notes = [toki.Note("か", "A4", 1), toki.Note("ぜ", "C5", 1), toki.Note("ら", "B4", 4), toki.Note.rest(2)] * 3
    return toki.Score(notes, tempo=100)


def test_a_plain_bake_drops_nothing_a_performance_asks_for(voice, tmp_path):
    report = openutau.bake(voice, song(), tmp_path / "b.ustx")
    assert "dropped" not in report and "too_high" not in report  # the report as it always was, unless asked
    report = openutau.bake(voice, song(), tmp_path / "b.ustx", dropped=True)
    assert set(report["dropped"]) <= {"voicing_raise"}
    assert openutau.bake_part(voice, song()).dropped == report["dropped"]


def test_the_report_names_everything_a_performance_asks_for_that_openutau_cannot_carry(voice, tmp_path):
    score = _performed()
    done = voice.perform(score, "rock:1")
    asked = {k for n in done.score for k in n.expr if k in openutau.DROPPED and n.expr[k]}
    assert {"fit", "tilt", "art", "rough"} <= asked  # what this manner writes for Toki's own renderer
    report = openutau.bake(voice, score, tmp_path / "b.ustx", feel="rock:1", dropped=True)
    dropped = report["dropped"]
    assert asked <= set(dropped)  # every dropped key has its row
    for key in asked:
        values = [n.expr[key] for n in done.score if n.expr.get(key)]
        row = dropped[key]
        assert row["notes"] == len(values) and row["unit"] == openutau.DROPPED[key]
        assert row["median"] == pytest.approx(float(np.median(np.abs(values))), abs=0.006)
        assert row["most"] == pytest.approx(max(values, key=abs), abs=0.006)
    assert dropped["tilt"]["unit"] == "dB" and dropped["rough"]["unit"] == "amount"
    plain = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))
    assert {c["abbr"] for c in plain["voice_parts"][0]["curves"]} <= {"pitd", "dyn", "brec", "voic", "genc", "velc"}


def test_a_key_written_up_and_down_is_reported_by_its_size(voice, tmp_path):
    notes = [
        toki.Note(k, 67 + i % 3, 1, tilt=4.0 if i % 2 else -4.0, fit=-3.0 if i < 5 else 1.0)
        for i, k in enumerate("からとあからとあ")
    ]
    score = toki.Score([*notes, toki.Note.rest(1)], 120)
    dropped = openutau.bake(voice, score, tmp_path / "b.ustx", dropped=True)["dropped"]
    assert dropped["tilt"] == {"notes": 8, "median": 4.0, "most": -4.0, "unit": "dB"}  # not 0: every note loses 4
    assert dropped["fit"]["median"] == 3.0 and dropped["fit"]["most"] == -3.0  # five notes at 3, three at 1


def test_the_tone_keys_of_the_styles_are_dropped_keys_before_the_engine_writes_them():
    assert {"pres", "press", "asp", "sib", "body", "shine", "fmt", "drive", "atk", "ten"} <= set(openutau.DROPPED)


def test_a_voicing_the_engine_raised_is_reported_with_its_notes_and_size(voice, tmp_path):
    score = toki.Score([toki.Note("か", "A4", 2, voi=6), toki.Note("ら", "B4", 2), toki.Note.rest(1)], tempo=100)
    row = openutau.bake_part(voice, score, rules=False).dropped["voicing_raise"]
    assert row == {"notes": 1, "median": 6.0, "most": 6.0, "unit": "dB"}


def test_a_curve_openutau_s_renderer_does_not_take_is_reported(voice, tmp_path):
    score = song()
    score.curves["roughness"] = toki.Curve([(0.0, 0.2), (2.0, 0.6)])
    dropped = openutau.bake(voice, score, tmp_path / "b.ustx", dropped=True)["dropped"]
    assert dropped["roughness_curve"] == {"points": 2, "most": 0.6, "unit": "amount"}


@pytest.mark.parametrize("name, warned", [("toki-1.6", True), ("toki-1.5", True), ("toki-1.4", False)])
def test_a_bake_warns_of_notes_the_voicebank_cannot_hold(voice_dir, tmp_path, caplog, name, warned):
    """The baked notes are sung by Toki 1.5's voicebank whatever voice planned them: it fails from C6."""
    import json
    import logging

    from fakes import StandIn
    from hinase_toki.voice import Voice

    raw = json.loads((voice_dir / "toki.json").read_text(encoding="utf-8"))
    (voice_dir / "toki.json").write_text(json.dumps({**raw, "name": name}), encoding="utf-8")
    score = toki.Score([toki.Note("か", "A5", 1), toki.Note("ら", "C6", 2), toki.Note.rest(1)], tempo=100)
    v = Voice(voice_dir, feel="plain", _session=StandIn)
    with caplog.at_level(logging.WARNING, logger="hinase_toki"):
        report = openutau.bake(v, score, tmp_path / "b.ustx", rules=False)
    said = [r.getMessage() for r in caplog.records if "C6" in r.getMessage()]
    assert len(said) == (1 if warned else 0)  # toki-1.5 itself: said once, when it is planned
    assert report.get("too_high") == ({"notes": 1, "from": "C6", "highest": "C6"} if warned else None)
    if name == "toki-1.6":
        assert "HinaseToki_1.5 sings them in OpenUtau" in said[0]
    low = openutau.bake(v, toki.Score(list(score)[:1], tempo=100), tmp_path / "c.ustx", rules=False)
    assert "too_high" not in low


def test_a_breath_before_a_high_note_is_no_note_the_voicebank_fails_on(voice_dir, tmp_path, caplog):
    """A breath is written as a note at its neighbour's tone: the notes counted at C6 are the sung ones, with or
    without breaths, and as many as `Voice.plan` counts."""
    import json
    import logging

    from fakes import StandIn
    from hinase_toki.voice import Voice

    rows = [("か", "C6", 2), ("ら", "A5", 2), None, ("と", "C6", 2), ("あ", "A4", 2), None]
    score = toki.Score([toki.Note(*r) if r else toki.Note.rest(3) for r in rows], tempo=120)
    raw = json.loads((voice_dir / "toki.json").read_text(encoding="utf-8"))
    for name, said_by in (("toki-1.6", "HinaseToki_1.5 sings them"), ("toki-1.5", "toki-1.5 loses its pitch")):
        (voice_dir / "toki.json").write_text(json.dumps({**raw, "name": name}), encoding="utf-8")
        v = Voice(voice_dir, feel="plain", _session=StandIn)
        for breaths in ("auto", "none"):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="hinase_toki"):
                report = openutau.bake(
                    v, score, tmp_path / "b.ustx", rules=False, options=toki.SingOptions(breaths=breaths)
                )
            assert report["breaths"] == (1 if breaths == "auto" else 0) and report["notes"] == 4  # before と
            assert report["too_high"] == {"notes": 2, "from": "C6", "highest": "C6"}, (name, breaths)
            said = [r.getMessage() for r in caplog.records if "C6" in r.getMessage()]
            assert len(said) == 1 and said[0].startswith("2 notes at C6 or above") and said_by in said[0]


def test_bake_from_the_command_takes_a_feel_and_single_elements(tmp_path, voice, monkeypatch, capsys):
    import json

    from hinase_toki import cli, perform
    from hinase_toki import voice as voice_mod

    monkeypatch.setattr(voice_mod, "load", lambda *a, **k: voice)
    src = tmp_path / "s.txt"
    _performed().save(src)
    seen = []
    real = openutau.bake_part

    def spy(*a, **k):
        seen.append(k.get("feel"))
        return real(*a, **k)

    monkeypatch.setattr(openutau, "bake_part", spy)
    out = str(tmp_path / "b.ustx")
    assert cli.main(["bake", str(src), "-o", out]) == 0
    io = capsys.readouterr()
    plain_bytes = (tmp_path / "b.ustx").read_bytes()
    assert seen == ["plain"] and "not carried" not in io.err  # the default: the voice alone, as before
    assert set(json.loads(io.out)["dropped"]) <= {"voicing_raise"}
    sets = ["--set", "vibrato=0.9", "--set", "rough=0.5"]
    assert cli.main(["bake", str(src), "-o", out, "--feel", "rock:1", *sets]) == 0
    io = capsys.readouterr()
    feel = seen[-1]
    assert isinstance(feel, perform.Feel) and (feel.manner, feel.strength) == ("rock", 1.0)
    assert feel.elements == {"vibrato": 0.9, "rough": 0.5}
    report = json.loads(io.out)
    assert {"fit", "tilt", "rough"} <= set(report["dropped"])
    assert io.err.startswith("not carried into OpenUtau") and "rough (" in io.err and "tilt (" in io.err
    assert (tmp_path / "b.ustx").read_bytes() != plain_bytes  # the performance is in the project
    assert cli.main(["--quiet", "bake", str(src), "-o", out, "--feel", "rock:1"]) == 0
    assert capsys.readouterr().err == ""
    assert cli.main(["bake", str(src), "-o", out, "--set", "vibrato=0.2"]) == 0  # no manner named: the default
    assert seen[-1].manner == perform.DEFAULT and seen[-1].elements == {"vibrato": 0.2}
    capsys.readouterr()
    assert cli.main(["bake", str(src), "-o", out, "--set", "vibrato"]) == cli.EXIT_SCORE
    assert "ELEMENT=VALUE" in capsys.readouterr().err


# ---------------------------------------------------------------- what OpenUtau does with a project, read and written
def _project(path, notes, **part):
    """A .ustx of one part at 120 BPM. notes: [(beats, tone, lyric, {more})] one after another; lyric None: a rest."""
    out, at = [], 0
    for beats, tone, lyric, more in notes:
        if lyric is not None:
            out.append({"position": at, "duration": round(beats * 480), "tone": tone, "lyric": lyric, **more})
        at += round(beats * 480)
    doc = {"ustx_version": "0.6", "resolution": 480, "tempos": [{"position": 0, "bpm": 120}], "tracks": [{}]}
    doc["voice_parts"] = [{"position": 0, "track_no": 0, "duration": at, "notes": out, **part}]
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _cents(score, t):
    points = score.curves["pitch"].points
    return float(np.interp(t, [p[0] for p in points], [p[1] for p in points], left=0, right=0))


def _points(*points, snap=True):
    return {"pitch": {"data": [{"x": x, "y": y, "shape": s} for x, y, s in points], "snap_first": snap}}


def test_a_baked_project_read_again_has_no_drawn_pitch(voice, tmp_path):
    """The pitch points a bake writes keep OpenUtau's steps where the notes change: they bend nothing."""
    openutau.bake(voice, song(), tmp_path / "b.ustx", rules=False)
    doc = yaml.safe_load((tmp_path / "b.ustx").read_text(encoding="utf-8"))
    doc["voice_parts"][0]["curves"] = []
    (tmp_path / "b.ustx").write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    assert "pitch" not in toki.Score.load(tmp_path / "b.ustx").curves


@pytest.mark.parametrize(
    "lyric, phonemes, written, overrides",
    [
        ("か", ["k", "a", "cl"], "k a cl", []),  # OpenUtau overrides the phonemes a lyric has: the cl was lost
        ("あ", ["s", "a"], "s a", []),  # and so was the vowel here: it sang an s
        ("か", ["k", "o"], "か", [{"index": 0, "phoneme": "k"}, {"index": 1, "phoneme": "o"}]),
    ],
)
def test_more_phonemes_than_the_lyric_has_are_written_as_the_lyric(tmp_path, lyric, phonemes, written, overrides):
    toki.Score([toki.Note(lyric, "A4", 1, phonemes=phonemes)], 120).save(tmp_path / "p.ustx")
    (note,) = yaml.safe_load((tmp_path / "p.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["notes"]
    assert note["lyric"] == written and note["phoneme_overrides"] == overrides
    assert list(toki.Score.load(tmp_path / "p.ustx")[0].phonemes) == phonemes


def test_an_override_past_the_lyric_s_phonemes_is_left_out_as_openutau_leaves_it_out(tmp_path):
    stale = {"phoneme_overrides": [{"index": 2, "phoneme": "cl"}]}  # left from when the lyric was longer
    every = {"phoneme_overrides": [{"index": i, "phoneme": p} for i, p in enumerate(("k", "a", "cl"))]}
    ka, whole = toki.Score.load(_project(tmp_path / "o.ustx", [(1, 60, "か", stale), (1, 60, "か", every)]))
    assert ka.phonemes in (None, ("k", "a"))
    assert whole.phonemes == ("k", "a", "cl")  # how Score.save wrote more phonemes than a lyric has, up to 17.5


def test_a_bend_drawn_over_the_note_before_is_read_from_that_note(tmp_path):
    """Before a note starts OpenUtau adds the drawn pitch to the note before (RenderPhrase.BuildNotePitches): a
    slide up from C4 to E4 was read as one that comes from under C4."""
    slide = _points((-100, 0, "l"), (-30, -10, "l"), (50, 0, "l"))  # the first point is on the note before
    s = toki.Score.load(_project(tmp_path / "s.ustx", [(1, 60, "か", {}), (1, 64, "ら", slide)]))
    assert _cents(s, 0.4) == pytest.approx(0, abs=1)
    assert _cents(s, 0.47) == pytest.approx(300, abs=1)  # E4 less 1 semitone, over C4
    assert _cents(s, 0.499) == pytest.approx(336, abs=1)
    assert _cents(s, 0.501) == pytest.approx(-61.25, abs=1)  # and under E4 once it has started
    assert _cents(s, 0.56) == pytest.approx(0, abs=1)


def test_a_bend_over_a_rest_is_read_from_its_own_note(tmp_path):
    slide = _points((-100, 0, "l"), (-30, -10, "l"), (50, 0, "l"))
    s = toki.Score.load(_project(tmp_path / "s.ustx", [(1, 60, "か", {}), (1, 60, None, {}), (1, 64, "ら", slide)]))
    assert _cents(s, 0.97) == pytest.approx(-100, abs=1)  # the first point is on the note itself: nothing before it


def test_two_notes_bends_that_overlap_are_added(tmp_path):
    held = _points((0, 5, "l"), (100, 5, "l"), snap=False)  # 50 cents over か to its end
    slide = _points((-100, 0, "l"), (-50, 10, "l"), (50, 0, "l"))  # ら starts on か and passes over it
    s = toki.Score.load(_project(tmp_path / "s.ustx", [(1, 60, "か", held), (1, 60, "ら", slide)]))
    assert _cents(s, 0.45) == pytest.approx(150, abs=1) and _cents(s, 0.2) == pytest.approx(50, abs=1)


@pytest.mark.parametrize(
    "written, lyric, phonemes",
    [
        ("か[s a]", "か", ("s", "a")),  # a phonetic hint is sung in place of the lyric
        ("[k a]", "k a", ("k", "a")),
        ("か [k o]", "か", ("k", "o")),
        ("か[x q]", "か", None),  # a hint of another voice's phonemes: the lyric
        ("ka", "か", None),
        ("sha", "しゃ", None),
        ("+2", "ー", None),
        ("+*", "ー", None),
        ("a", "a", ("a",)),  # a phoneme stays one
    ],
)
def test_a_lyric_openutau_sings_is_read(tmp_path, written, lyric, phonemes):
    s = toki.Score.load(_project(tmp_path / "l.ustx", [(1, 60, "か", {}), (1, 60, written, {})]))
    assert (s[1].lyric, s[1].phonemes) == (lyric, phonemes)


def test_a_hint_takes_the_phonemes_overridden_on_its_note(tmp_path):
    more = {"phoneme_overrides": [{"index": 1, "phoneme": "o"}]}
    (n,) = toki.Score.load(_project(tmp_path / "l.ustx", [(1, 60, "か[s a]", more)]))
    assert n.phonemes == ("s", "o")


def _dyn(path):
    curves = yaml.safe_load(path.read_text(encoding="utf-8"))["voice_parts"][0]["curves"]
    return next(c for c in curves if c["abbr"] == "dyn")


def test_the_bottom_of_dyn_is_silence(tmp_path):
    """OpenUtau mutes a DYN of -240 and nothing over it: -239 is -23.9 dB."""
    curves = [{"xs": [0, 240, 480, 960], "ys": [0, 0, -240, -240], "abbr": "dyn"}]
    s = toki.Score.load(_project(tmp_path / "d.ustx", [(2, 60, "か", {}), (1, 60, "か", {})], curves=curves))
    points = s.curves["dynamics"].points
    at = lambda t: float(np.interp(t, [p[0] for p in points], [p[1] for p in points]))  # noqa: E731
    assert at(0.375) == pytest.approx(-12, abs=0.1)  # the ramp down is OpenUtau's: its middle is -12 dB
    assert at(0.498) == pytest.approx(-23.9, abs=0.2) and at(0.6) <= -90 and at(1.2) == 0
    s.save(tmp_path / "again.ustx")
    again = _dyn(tmp_path / "again.ustx")
    assert np.interp([240, 360, 479, 480, 960], again["xs"], again["ys"]).tolist() == pytest.approx(
        [0, -120, -239, -240, -240], abs=1
    )


@pytest.mark.parametrize("db, y", [(-23.9, -239), (-24.0, -239), (-30.0, -239), (-40.0, -240), (-60.0, -240)])
def test_a_quiet_passage_is_not_muted(voice, tmp_path, db, y):
    s = toki.Score([toki.Note("か", "A4", 2)], 120)
    s.curves["dynamics"] = toki.Curve([(0.0, db)], unit="dB")
    openutau.bake(voice, s, tmp_path / "b.ustx", rules=False)
    assert set(_dyn(tmp_path / "b.ustx")["ys"][1:-2]) <= {y} and y in _dyn(tmp_path / "b.ustx")["ys"]
    if db < -23.9:
        with pytest.warns(UserWarning, match="DYN") if db > -40 else contextlib.nullcontext():
            s.save(tmp_path / "s.ustx")
        assert set(_dyn(tmp_path / "s.ustx")["ys"]) == {y}


def test_a_note_s_tuning_and_a_vibrato_s_drift_are_read(tmp_path):
    vib = {"length": 50, "period": 200, "depth": 40, "in": 0, "out": 20, "shift": 0, "drift": 50, "vol_link": 0}
    notes = [(1, 60, "か", {"tuning": 25}), (2, 60, "ら", {"vibrato": vib}), (1, 60, "か", {})]
    s = toki.Score.load(_project(tmp_path / "t.ustx", notes))
    assert s[0].expr == {"cents": 25} and s[2].expr == {}
    # ら is 1 s long from 0.5 s: its vibrato sings from 1.0 s, 40 x 50 % = 20 cents up, and fades over its last 0.1 s
    assert [round(_cents(s, t)) for t in (0.9, 1.1, 1.35, 1.45, 1.6)] == [0, 20, 20, 10, 0]
    s.save(tmp_path / "u.ustx")
    written = yaml.safe_load((tmp_path / "u.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["notes"]
    assert [n.get("tuning", 0) for n in written] == [25, 0, 0]


def test_a_bend_from_a_tuned_note_starts_on_its_tuning(tmp_path):
    slide = _points((-100, 0, "l"), (-50, 0, "l"), (50, 10, "l"))
    s = toki.Score.load(_project(tmp_path / "t.ustx", [(1, 60, "か", {"tuning": 50}), (1, 60, "ら", slide)]))
    assert _cents(s, 0.4) == pytest.approx(0, abs=1) and _cents(s, 0.45) == pytest.approx(-50, abs=1)


def test_a_vibrato_s_shift_is_said_to_be_left_out(tmp_path):
    vib = {"length": 50, "period": 200, "depth": 40, "in": 10, "out": 10, "shift": 25, "drift": 0, "vol_link": 0}
    f = _project(tmp_path / "v.ustx", [(1, 60, "か", {}), (2, 60, "ら", {"vibrato": vib})])
    with pytest.warns(UserWarning, match="shift.*tick 480"):
        s = toki.Score.load(f)
    assert s[1].expr["vib"] == 0.4


@pytest.mark.parametrize(
    "expr, said, kept",
    [
        ({"vib": 0.03}, "vib", {"depth": 5}),  # OpenUtau's own range: 5 to 200 cents, 5 to 500 ms
        ({"vib": 3.0}, "vib", {"depth": 200}),
        ({"vib": 0.3, "vib_rate": 1.5}, "vib_rate", {"period": 500, "depth": 30}),
        ({"vib": 0.3, "vib_rate": 0}, "vib_rate", {"length": 0}),
        ({"vib": 0.004}, "vib", {"length": 0}),
        ({"vib": -0.3}, "vib below 0", {"depth": 30, "shift": 50}),
        ({"vib": 0.3}, None, {"depth": 30, "shift": 0}),
    ],
)
def test_a_vibrato_openutau_would_clamp_is_clipped_and_said(tmp_path, expr, said, kept):
    s = toki.Score([toki.Note("か", "A4", 2, **expr)], 120)
    with pytest.warns(UserWarning, match=said) if said else contextlib.nullcontext():
        s.save(tmp_path / "v.ustx")
    (n,) = yaml.safe_load((tmp_path / "v.ustx").read_text(encoding="utf-8"))["voice_parts"][0]["notes"]
    assert {k: n["vibrato"][k] for k in kept} == kept


class _Tensed(StandIn):
    """The stand-in graphs and a tension predictor, as Toki 1.6 has one."""

    def run(self, out, f):
        if self.kind == "tenling":
            return [np.zeros((1, f["tokens"].shape[1], 4), "float32"), np.zeros((1, f["tokens"].shape[1]), bool)]
        if self.kind == "tenvar":
            return [np.linspace(-1, 1, f["pitch"].shape[1], dtype="float32")[None]]
        return super().run(out, f)


@pytest.fixture
def tense(tmp_path):
    from fakes import TOKI_JSON, make_voice_dir
    from hinase_toki.voice import Voice

    said = {**TOKI_JSON, "name": "toki-1.6", "tension": {"folder": "tension", "bias": 1.9}}
    d = make_voice_dir(tmp_path / "tense", said)
    (d / "acoustic" / "dsconfig.yaml").write_text("use_tension_embed: true\n", encoding="utf-8")
    (d / "tension").mkdir()
    for name in ("tenling.x.linguistic.onnx", "tenvar.x.variance.onnx"):
        (d / "tension" / name).write_bytes(b"")
    (d / "tension" / "x.phonemes.json").write_bytes((d / "acoustic" / "x.phonemes.json").read_bytes())
    return Voice(d, feel="plain", _session=_Tensed)


def test_tension_is_baked_for_the_voicebank_that_takes_it(tense, tmp_path):
    score = toki.Score([toki.Note("か", "A4", 2), toki.Note("ら", "B4", 2, ten=-1.5), toki.Note.rest(1)], 120)
    score.curves["tension"] = toki.Curve([(0.0, 1.0)], unit="logit")
    own = openutau.bake(tense, score, tmp_path / "b.ustx", rules=False, singer="HinaseToki_1.6", dropped=True)
    curves = {
        c["abbr"]: c for c in yaml.safe_load((tmp_path / "b.ustx").read_text("utf-8"))["voice_parts"][0]["curves"]
    }
    at = lambda beat: float(np.interp(beat * 480, curves["tenc"]["xs"], curves["tenc"]["ys"]))  # noqa: E731
    assert at(1) == pytest.approx(20, abs=1) and at(3) == pytest.approx(-10, abs=1)  # 20 steps a logit
    assert not {"ten", "tension_curve"} & set(own["dropped"]) and "tension_cut_short" not in own
    other = openutau.bake(tense, score, tmp_path / "c.ustx", rules=False, dropped=True)  # Toki 1.5's bank has none
    assert "tenc" not in other["curves"] and {"ten", "tension_curve"} <= set(other["dropped"])


def test_tension_beyond_tenc_is_said_to_be_cut_short(tense, tmp_path):
    score = toki.Score([toki.Note("か", "A4", 2, ten=-6.0), toki.Note.rest(1)], 120)
    report = openutau.bake(tense, score, tmp_path / "b.ustx", rules=False, singer="HinaseToki_1.6")
    assert report["tension_cut_short"]["most"] == pytest.approx(1.0, abs=0.01)  # TENC's -100 is 5 logit down
