"""A song's structure read once: bars, sections, and the older readings carried as they were."""

import mido
import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song import _band_reading as br
from hinase_toki.song import _en as en
from hinase_toki.song import harmony_part as hp
from hinase_toki.song import structure as sx

BEAT = 0.5  # 120 bpm: a bar is two seconds
# bars: 0-3 nobody sings, 4-11 sung without drums, 12-19 sung with drums, 20-25 drums alone, 26-29 sung with
# drums, 30-33 nobody
SUNG = [(4, 8), (8, 12), (12, 20), (26, 30)]  # four phrases; the second a little louder than the first
DRUMS = [(12, 30)]
BARS = 34


def _notes(sung=SUNG, bars=BARS):
    out, at = [], 0
    for a, b in sung:
        if a > at:
            out.append(en.Note("", None, 4.0 * (a - at)))
        out += [en.Note("ら", 69, 2.0) for _ in range(2 * (b - a) - 1)] + [
            en.Note("ら", 69, 1.0),
            en.Note("", None, 1.0),
        ]
        at = b
    if bars > at:
        out.append(en.Note("", None, 4.0 * (bars - at)))
    return out


def _band(loud=((12, 20), (26, 30)), bars=BARS):
    rng = np.random.default_rng(3)
    n = int(bars * 4 * BEAT * SR)
    g = np.full(n, 0.05)
    g[int(8 * 2 * SR) : int(12 * 2 * SR)] = 0.1
    for a, b in loud:
        g[int(a * 2 * SR) : int(b * 2 * SR)] = 0.4
    return (g * rng.standard_normal(n)).astype(np.float32), (g * rng.standard_normal(n)).astype(np.float32)


def _midi(tmp_path, drums=DRUMS, bars=BARS):
    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    mel = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000)])
    mel += [mido.Message("note_on", note=69, velocity=90, time=0), mido.Message("note_off", note=69, time=480)]
    piano = mido.MidiTrack([mido.Message("program_change", program=0, time=0)])
    for _ in range(bars):
        piano += [mido.Message("note_on", note=48, velocity=80, time=0), mido.Message("note_off", note=48, time=1920)]
    kit, last = mido.MidiTrack(), 0
    for a, b in drums:
        for bar in range(a, b):
            for q in range(4):
                tick = (bar * 4 + q) * 480
                kit += [
                    mido.Message("note_on", channel=9, note=36, velocity=100, time=tick - last),
                    mido.Message("note_off", channel=9, note=36, time=60),
                ]
                last = tick + 60
    mf.tracks += [mel, piano, kit]
    f = tmp_path / "song.mid"
    mf.save(f)
    return f


def test_the_old_readings_are_carried_unchanged(tmp_path):
    notes, (L, R) = _notes(), _band()
    st = sx.read(notes, BEAT, L, R, _midi(tmp_path), 0)
    assert st.loud_spans == hp.loud_spans(notes, BEAT, (L + R) / 2, SR)
    assert st.loud_spans  # the loud bars are found
    assert st.energy == pytest.approx(br.energy(L, R, BEAT, len(st.energy)))
    assert st.starts == br.section_starts(L, R, 4 * BEAT)


def test_sections_follow_the_drums_and_the_voice(tmp_path):
    L, R = _band()
    st = sx.read(_notes(), BEAT, L, R, _midi(tmp_path), 0)
    assert [s.kind for s in st.sections] == ["intro", "verse", "chorus", "inst", "chorus", "outro"]
    assert st.sections[2].level > st.sections[1].level
    assert st.sections[0].start == 0 and st.sections[-1].end == pytest.approx(BARS * 2.0)
    assert all(a.end == b.start for a, b in zip(st.sections, st.sections[1:]))
    assert st.bars[12].drums and not st.bars[4].drums and st.bars[4].sung and not st.bars[22].sung
    assert sx.spans(st, "chorus") == [
        (st.sections[2].start, st.sections[2].end),
        (st.sections[4].start, st.sections[4].end),
    ]


def test_a_stretch_under_six_seconds_joins_the_one_before(tmp_path):
    L, R = _band()
    midi = _midi(tmp_path, drums=[(12, 15), (17, 30)])  # two sung bars without drums inside the chorus
    st = sx.read(_notes(), BEAT, L, R, midi, 0)
    assert [s.kind for s in st.sections] == ["intro", "verse", "chorus", "inst", "chorus", "outro"]


def test_without_a_midi_the_loudest_bars_are_the_chorus():
    L, R = _band()
    st = sx.read(_notes(), BEAT, L, R)
    kinds = [s.kind for s in st.sections]
    assert kinds[:3] == ["intro", "verse", "chorus"] and kinds[-1] == "outro"
    assert all(b.chord is None and not b.drums for b in st.bars)


def test_save_and_load_give_the_same_structure(tmp_path):
    L, R = _band()
    st = sx.read(_notes(), BEAT, L, R, _midi(tmp_path), 0)
    assert sx.load(sx.save(st, tmp_path / "cover" / "structure.json")) == st


def test_a_song_nobody_sings_is_one_inst_section():
    L, R = _band()
    st = sx.read([en.Note("", None, 4.0 * BARS)], BEAT, L, R)
    assert [s.kind for s in st.sections] == ["inst"] and st.loud_spans == []


def test_an_empty_band_is_read_without_a_crash():
    st = sx.read(_notes(), BEAT, np.zeros(0, np.float32), np.zeros(0, np.float32))
    assert len(st.bars) == 1 and np.isfinite(st.bars[0].db)


def test_a_structure_that_cannot_be_read_does_not_stop_a_cover(tmp_path, monkeypatch):
    # the structure is read after every take is sung: a fault in it must not cost the cover
    from hinase_toki.song import _run_finish as rf
    from hinase_toki.song import spec as sp

    (tmp_path / "s.txt").write_text("ら A4 2\n- 0 2\n" * 6, encoding="utf-8")
    (tmp_path / "song.yaml").write_text("name: t\nscore: s.txt\ntempo: 120\nband: {source: audio, audio: b.wav}\n")
    s = sp.load(tmp_path / "song.yaml")
    L, R = _band(bars=6)
    real = sx.read
    monkeypatch.setattr(sx, "read", lambda *a, **k: 1 / 0)
    st = rf.structure(s, tmp_path / "s.txt", L, R)
    assert st.sections == [] and st.loud_spans == sx.loud_spans(
        en.read_score(tmp_path / "s.txt"), s.beat, (L + R) / 2, SR
    )
    assert not (s.work / "structure.json").exists()
    monkeypatch.setattr(sx, "read", lambda n, b, L, R, midi=None, *a, **k: 1 / 0 if midi else real(n, b, L, R))
    s.midi = tmp_path / "x.mid"  # a MIDI that makes the reading fail: read again without it
    assert rf.structure(s, tmp_path / "s.txt", L, R).sections and (s.work / "structure.json").is_file()


def test_a_profile_that_cannot_be_measured_does_not_stop_a_cover(monkeypatch):
    from hinase_toki.song import _run_finish as rf
    from hinase_toki.song import profile as pf

    st = np.random.default_rng(0).standard_normal((SR, 2)) * 0.1
    assert rf.against_profile(st, None)["against"] == "band"
    monkeypatch.setattr(pf, "measure", lambda *a, **k: 1 / 0)
    assert rf.against_profile(st, None) is None
