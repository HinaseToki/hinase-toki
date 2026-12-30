"""Song making at its edges: what it read, timed, placed or left out wrongly on legal input."""

from pathlib import Path

import mido
import numpy as np
import pytest
import yaml

import hinase_toki as toki
from hinase_toki._audio import SR, write_wav
from hinase_toki.song import _band_reading as br
from hinase_toki.song import _en as en
from hinase_toki.song import assemble as asm
from hinase_toki.song import cover as cv
from hinase_toki.song import harmony as hm
from hinase_toki.song import judge as jd
from hinase_toki.song import midi_cover as mc
from hinase_toki.song import mix as mx
from hinase_toki.song import post as po
from hinase_toki.song import stems as stm
from hinase_toki.song import structure as sx
from hinase_toki.song import style as sy
from hinase_toki.song import ust_score as us
from hinase_toki.song._midi import MidiFile, beat_clock

ON, OFF = "note_on", "note_off"


def _midi(path, *tracks, tempos=((0, 120),), type_=1):
    """A MIDI of `tracks`, each [(tick, note_on | note_off, note[, channel])] in the file's order."""
    m = mido.MidiFile(type=type_, ticks_per_beat=480)
    head, last = mido.MidiTrack(), 0
    for tick, bpm in tempos:
        head.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=tick - last))
        last = tick
    if type_ == 1:
        m.tracks.append(head)
    for ev in tracks:
        tr, last = head if type_ == 0 else mido.MidiTrack(), 0
        for tick, kind, note, *ch in ev:
            vel = 90 if kind == ON else 0
            tr.append(mido.Message(kind, note=note, velocity=vel, channel=(ch or [0])[0], time=tick - last))
            last = tick
        m.tracks.append(tr)
    m.save(str(path))
    return path


def _events(notes, ch=0):
    """[(start tick, end tick, note)] as events, a note's end before the next one's start at the same tick."""
    ev = [(a, ON, p, ch) for a, _, p in notes] + [(b, OFF, p, ch) for _, b, p in notes]
    return sorted(ev, key=lambda e: (e[0], e[1] == ON))


# ---------------------------------------------------------------- scores from a MIDI keep its time
def _beats(text, tmp_path):
    (tmp_path / "s.txt").write_text(text, encoding="utf-8")
    return sum(n.beats for n in en.read_score(tmp_path / "s.txt"))


@pytest.mark.parametrize("step, length", [(240, 236), (160, 160)])  # gaps too short for a rest; triplets
def test_a_score_from_a_midi_does_not_run_ahead_of_it(tmp_path, step, length):
    f = _midi(tmp_path / "x.mid", _events([(i * step, i * step + length, 60 + i % 5) for i in range(900)]))
    end = (899 * step + length) / 480
    text, _ = mc.score(f, ["ら"] * 900, 1)
    assert _beats(text, tmp_path) == pytest.approx(end, abs=0.002)
    line = mc.web_score([("ら", *n) for n in mc.melody(f, 1)[1]], None, 0.0)
    assert _beats(line, tmp_path) == pytest.approx(end, abs=0.002)
    assert "- 0" not in line and "\nR " not in text  # still no rests of a hundredth of a beat


# ---------------------------------------------------------------- MIDI reading
STRUCK_AGAIN = [(0, ON, 60), (480, ON, 60), (480, OFF, 60), (960, ON, 62), (960, OFF, 60), (1440, OFF, 62)]


def test_a_note_struck_again_as_it_ends_is_two_notes_everywhere(tmp_path):
    from hinase_toki.song import _band_flourish as bf
    from hinase_toki.song import piano_band as pb

    f = _midi(tmp_path / "x.mid", STRUCK_AGAIN)
    want = [(0.0, 1.0, 60), (1.0, 1.0, 60), (2.0, 1.0, 62)]
    assert [(s, d, p) for p, s, d in mc.melody(f, 1)[1]] == want
    assert us.midi_melody(f, 1) == want
    assert [(s, d, p) for s, d, p, _ in sorted(br.midi_notes(f, set())[0])] == want
    assert sorted(br.midi_parts(f, 1, 3)[2]) == want
    assert [(s, d, p) for s, d, p, _ in pb.midi_tracks(f)[0][1][1]] == want
    m = mido.MidiFile(str(f))
    m.tracks[1].insert(0, mido.MetaMessage("track_name", name="Music Box"))
    m.save(str(f))
    assert bf.intro_hook(f, 9.0) == want


def test_a_strike_never_ended_does_not_take_the_end_of_the_next(tmp_path):
    f = _midi(tmp_path / "x.mid", [(0, ON, 60), (480, ON, 60), (960, OFF, 60)])
    assert MidiFile(f).spans(1) == [(60, 480, 960)]


@pytest.mark.parametrize("tempos", [((960, 150), (1920, 90)), ((960, 150),)])
def test_a_file_whose_first_tempo_comes_late_starts_at_120(tmp_path, tempos):
    f = _midi(tmp_path / "x.mid", _events([(i * 480, i * 480 + 400, 60) for i in range(8)]), tempos=tempos)
    whole, (notes, tempo) = MidiFile(f), br.midi_notes(f, set())
    assert tempo == pytest.approx(120) == whole.bpm
    assert [n[0] for n in notes] == pytest.approx([whole.beats(i * 480) for i in range(8)])
    beat, _ = beat_clock(mido.MidiFile(str(f)))
    assert beat(1920) == pytest.approx(whole.beats(1920)) == pytest.approx(3.6)


# ---------------------------------------------------------------- the song's structure
def _noise(seconds):
    return np.random.default_rng(0).normal(0, 0.1, int(seconds * SR)).astype(np.float32)


@pytest.mark.parametrize("per_bar", [3.0, 3.5, 4.0, 6.0])
def test_sections_lie_on_the_songs_own_bars(tmp_path, per_bar):
    hits = [(b * 480, b * 480 + 60, 36) for b in range(int(20 * per_bar), int(30 * per_bar))]
    f = _midi(tmp_path / "x.mid", _events(hits, 9))
    L = _noise(40 * per_bar * 0.5)
    st = sx.read([en.Note("ら", 60, 40 * per_bar)], 0.5, L, L, f, None, per_bar)
    chorus = [(s.start, s.end) for s in st.sections if s.kind == "chorus"]
    assert chorus == [(pytest.approx(20 * per_bar * 0.5), pytest.approx(30 * per_bar * 0.5))]


def _one_track(path, type_):
    tune = _events([(i * 480, i * 480 + 470, 69 + i % 3) for i in range(96)])
    bass = _events([(i * 480, i * 480 + 470, 40) for i in range(96)], 1)
    kit = _events([(i * 480, i * 480 + 60, 36) for i in range(32, 64)], 9)
    if type_ == 1:
        return _midi(path, tune, bass, kit)
    return _midi(path, sorted(tune + bass + kit, key=lambda e: e[0]), type_=0)


def _song(tmp_path, midi, track, source="synth"):
    from hinase_toki.song import spec as sp

    (tmp_path / "s.txt").write_text("ら A4 96\n", encoding="utf-8")
    (tmp_path / "song.yaml").write_text(
        f"name: t\nscore: s.txt\ntempo: 120\nmidi: {midi.name}\nmelody_track: {track}\nband: {{source: {source}}}\n",
        encoding="utf-8",
    )
    return sp.load(tmp_path / "song.yaml")


def test_a_one_track_midi_has_the_sections_of_its_many_track_twin(tmp_path):
    from hinase_toki.song import _run_finish as rf

    L, got = _noise(48), {}
    for type_, track in ((1, 1), (0, 0)):
        d = tmp_path / str(type_)
        d.mkdir()
        st = rf.structure(_song(d, _one_track(d / "m.mid", type_), track), d / "s.txt", L, L)
        got[type_] = [(s.kind, s.start, s.end) for s in st.sections], [b.chord for b in st.bars]
    assert got[1][0] == [("verse", 0.0, 16.0), ("chorus", 16.0, 32.0), ("verse", 32.0, 48.0)]
    assert got[0] == got[1]


def test_the_players_a_one_track_midi_lacks_follow_its_bass_not_its_tune(tmp_path, monkeypatch):
    from hinase_toki.song import _band_layers as bl

    seen = []
    real = bl.band_layer_parts
    monkeypatch.setattr(bl, "band_layer_parts", lambda midi, *a: seen.append(midi) or real(midi, *a))
    play = lambda path, soundfont=None: (np.full(SR, 0.1, np.float32),) * 2
    stm.render(_song(tmp_path, _one_track(tmp_path / "m.mid", 0), 0, "stems"), tmp_path / "w", play=play)
    drums, bass, tune = br.midi_parts(seen[0], 0, 96)
    assert int(drums.sum()) == 32 and bass == [4] * 96 and len(tune) == 96


def test_a_stem_note_without_length_ends(tmp_path):
    f = _midi(tmp_path / "x.mid", [(0, ON, 60), (0, OFF, 60), (480, ON, 62), (720, OFF, 62)])
    mf = MidiFile(f)
    out = MidiFile(stm._write(mf, [mf.tracks[1]], tmp_path / "o.mid"))
    assert out.spans(1) == [(60, 0, 1), (62, 480, 720)]
    kind = [(m.type, m.note) for _, m in out.tracks[1][1]]
    assert kind == [(ON, 60), (OFF, 60), (ON, 62), (OFF, 62)]


# ---------------------------------------------------------------- the reference vocal
def _sung(notes, beat, sr=SR, scoop=0.0):
    """The notes as a clean voice, each coming up from `scoop` semitones below over its first 0.1 s."""
    hz = np.zeros(int(sum(n.beats for n in notes) * beat * sr))
    at = 0.0
    for n in notes:
        a, b = int(at * sr), int((at + n.beats * beat) * sr)
        if n.midi is not None:
            t = np.arange(b - a) / sr
            hz[a:b] = 440 * 2 ** ((n.midi - scoop * np.clip(1 - t / 0.1, 0, 1) - 69) / 12)
        at += n.beats * beat
    ph = 2 * np.pi * np.cumsum(hz) / sr
    return np.where(hz > 0, 0.3 * np.sin(ph) + 0.15 * np.sin(2 * ph), 0.0)


TUNE = (60, 64, 62, 67, 65, 60, 64, 69)


def _apart(tune=TUNE * 2):
    return [x for m in tune for x in (en.Note("か", m, 1.0), en.Note("", None, 1.0))]


@pytest.mark.parametrize("sr", [22050, 48000])
def test_a_reference_at_another_rate_is_followed(tmp_path, sr):
    write_wav(tmp_path / "r.wav", _sung(_apart(), 0.5, sr, scoop=1.0), sr)
    notes = _apart()
    info = sy.apply(notes, 0.5, tmp_path / "r.wav", push_on=False, fit_min=0.7)
    assert info.get("followed", True) and info["fit"] > 0.9 and info["scoops"] == 16


def test_a_reference_is_placed_where_all_of_it_fits_not_where_a_part_does(tmp_path):
    notes = _apart()  # rests between the notes: many places fit what overlaps
    t, m, _, _ = jd.track(_sung(notes, 0.5), SR)
    assert abs(sy.align(notes, 0.5, t, m)[0]) <= 0.051
    twice = [
        x for i, p in enumerate(TUNE * 2) for x in [en.Note("か", p, 1.0)] + [en.Note("", None, 2.0)] * (i % 4 == 3)
    ]
    t, m, _, _ = jd.track(_sung(twice, 0.5, scoop=1.0), SR)  # the same eight notes twice: not one time round late
    assert abs(sy.align(twice, 0.5, t, m)[0]) <= 0.051


def _glide(gap=False):
    """(times, pitch, level) of a voice that goes 60 -> 64 at 2 s over 80 ms, or stops and comes in at 63."""
    t = np.arange(0, 4, 0.005)
    m = np.where(t < 2, 60.0, np.minimum(64.0, 60 + (t - 2) / 0.08 * 4))
    if gap:
        m[(t >= 1.95) & (t < 2.01)] = np.nan
        m[(t >= 2.01) & (t < 2.06)] = 63.0
    return t, m, np.full(len(t), -20.0)


def test_the_way_up_from_the_note_before_is_no_scoop():
    notes = [en.Note("ら", 60, 4), en.Note("ら", 64, 4)]
    assert sy.follow(notes, 0.5, *_glide(), 0.0)[1] == 0 and "scoop" not in notes[1].expr
    assert sy.follow(notes, 0.5, *_glide(gap=True), 0.0)[1] == 1 and notes[1].expr["scoop"] == 1.2  # it comes in low


def test_the_report_counts_the_levels_that_were_written(tmp_path):
    write_wav(tmp_path / "r.wav", _sung(_apart(), 0.5), SR)
    notes = _apart()
    info = sy.apply(notes, 0.5, tmp_path / "r.wav", push_on=False)
    assert info["levels"] == sum("dyn" in n.expr for n in notes) == 0
    notes = _apart()
    notes[0].expr["dyn"] = 1.0  # its own level stays
    info = sy.apply(notes, 0.5, tmp_path / "r.wav", push_on=True)
    assert info["levels"] == 15


# ---------------------------------------------------------------- harmony
def test_a_harmony_line_does_not_jump_an_octave_inside_a_phrase():
    high = [en.Note("ら", m, 1.0) for m in (84, 83, 81, 83, 84, 81, 79)]
    got = [n.midi for n in hm.harmony(high, 2, (0, "major"))]
    assert got == [76, 74, 72, 74, 76, 72, 71]  # E D C D E C B, all an octave down
    rest = [en.Note("", None, 2.0)]
    two = [n.midi for n in hm.harmony(high + rest + [en.Note("ら", 72, 1.0)], 2, (0, "major"))]
    assert two == [*got, None, 76]  # the next phrase is where it was


def _band_of(*bars):
    """(frame times, chroma) of a band that holds each bar's pitch classes for 2 s."""
    t = np.arange(0, 2.0 * len(bars), 0.05)
    c = np.full((len(t), 12), 1e-4)
    for i, x in enumerate(t):
        c[i, list(bars[int(x // 2)])] = 1 / len(bars[int(x // 2)])
    return t, c


def test_a_harmony_note_that_rubs_against_the_chord_goes_to_a_note_the_band_plays():
    C, E = (0, 4, 7), (4, 8, 11)
    lead = [en.Note("ら", m, 4.0) for m in (72, 76, 80, 83)]  # C E over C major, G# B over E major: another key
    line = [n.midi for n in hm.fitted(lead, 0.5, _band_of(C, C, E, E), in_key=(0, "major"))]
    assert line[:2] == [67, 72]  # what fits stays as it was
    assert [m % 12 in E for m in line[2:]] == [True, True]  # not F and G, a semitone from E and G#
    assert all(3 <= a.midi - b <= 9 for a, b in zip(lead, line))
    # nothing the band plays is near enough below: left as it was
    alone = [n.midi for n in hm.fitted(lead[2:3], 0.5, _band_of((4, 7)), in_key=(0, "major"))]
    assert alone == [76]


# ---------------------------------------------------------------- the assembled voice
@pytest.mark.parametrize("at", [2.0, 240.0])
def test_a_dead_stop_is_eased_where_it_is_however_late_in_the_song(at):
    y = np.zeros(int((at + 3) * SR))
    t = np.arange(len(y)) / SR
    notes = [jd.Sung("ら", 60, at, 1.0), jd.Sung("ら", 60, at + 1.4, 1.0)]
    for n in notes:
        y[(t >= n.start) & (t < n.start + n.dur)] = 0.3
    y *= np.sin(2 * np.pi * 262 * t)
    was = y.copy()
    assert asm.ease_ends(y, SR, notes) == 2
    moved = np.flatnonzero(np.abs(y - was) > 1e-6) / SR
    ends = [at + 1.0, at + 2.4]
    assert all(min(abs(e - x) for e in ends if x <= e + 0.07) <= 0.2 for x in moved[:: SR // 200])
    assert not ((moved > at + 1.35) & (moved < at + 2.1)).any()  # the next note's start is left alone
    for e in ends:
        last = slice(int((e - 0.01) * SR), int(e * SR))
        assert np.abs(y[last]).max() < 0.5 * np.abs(was[last]).max()


def test_a_breath_from_another_take_ends_before_the_next_notes_consonant():
    rng = np.random.default_rng(0)
    t = np.arange(int(3.5 * SR)) / SR

    def take(consonant, breath):
        y = np.where((t >= 0.2) & (t < 1.2) | (t >= 2.0) & (t < 3.0), 0.3 * np.sin(2 * np.pi * 261.6 * t), 0.0)
        for a, b, g in ((2.0 - consonant, 2.0, 0.05), (1.6, 1.8, breath)):
            w = (t >= a) & (t < b)
            y[w] += g * rng.standard_normal(w.sum())
        return y

    for lyric, consonant in (("す", 0.15), ("ま", 0.07), ("あ", 0.0)):
        sung = [jd.Sung("ら", 60, 0.2, 1.0), jd.Sung(lyric, 60, 2.0, 1.0)]
        v = take(consonant, 0.0)
        was = v.copy()
        assert po.add_breaths(v, {"b": take(consonant, 0.01)}, SR, sung) == [2.0]
        added = v - was
        assert np.abs(added[(t > 1.65) & (t < 1.75)]).max() > 0
        if consonant:
            assert np.abs(added[t >= 2.0 - consonant]).max() == 0


# ---------------------------------------------------------------- toki cover
def test_a_second_voice_at_another_tempo_sings_in_time_with_the_lead(tmp_path):
    (tmp_path / "lead.txt").write_text("tempo: 120\nら A4 4\nら B4 4\n", encoding="utf-8")
    (tmp_path / "v.txt").write_text("tempo: 60\nら E4 2\nら F#4 2\n", encoding="utf-8")
    path = cv.prepare(tmp_path / "lead.txt", tmp_path / "out", voices=[(tmp_path / "v.txt", 0.0, -8.0)])
    tempo = yaml.safe_load(path.read_text(encoding="utf-8"))["tempo"]
    part = en.read_score(tmp_path / "out" / "voice1.txt")
    assert [n.beats * 60 / tempo for n in part] == [2.0, 2.0]
    assert en.score_tempo(tmp_path / "out" / "voice1.txt") == tempo


@pytest.mark.parametrize("tempo", [120, [(0, 120), (4, 60)]])
def test_a_covers_score_keeps_its_curves_as_the_notes_own_levels(tmp_path, capsys, tempo):
    s = toki.Score([toki.Note("ら", "A4", 4), toki.Note("ら", "B4", 4)], tempo)
    s.curves["dynamics"] = toki.Curve([(0, -12), (1.9, -12), (2, 0)], unit="dB")
    s.curves["pitch"] = toki.Curve([(0, 0), (1, 80), (2, 0)], unit="cents")
    s.save(tmp_path / "s.toki.yaml")
    cv.prepare(tmp_path / "s.toki.yaml", tmp_path / "out")
    a, b = en.read_score(tmp_path / "out" / "score.txt")
    assert a.expr["dyn"] == pytest.approx(-12, abs=0.2) and "dyn" not in b.expr
    said = capsys.readouterr().out
    assert "pitch" in said and "dynamics" not in said  # what a .txt cannot hold is said
    assert yaml.safe_load((tmp_path / "out" / "song.yaml").read_text(encoding="utf-8"))["feel"] == "exact"


def test_a_covers_curves_do_not_choose_how_it_is_sung(tmp_path):
    """A cover is exact unless --feel says else, curves or not; a score whose own notes are shaped is sung as written."""

    def feel(name, asked=None, **expr):
        s = toki.Score([toki.Note("ら", "A4", 4, **expr), toki.Note("ら", "B4", 4)], 120)
        s.curves["dynamics"] = toki.Curve([(0, -6), (2, 0)], unit="dB")
        s.save(tmp_path / f"{name}.toki.yaml")
        spec = cv.prepare(tmp_path / f"{name}.toki.yaml", tmp_path / name, feel=asked)
        return yaml.safe_load(Path(spec).read_text(encoding="utf-8")).get("feel")

    assert feel("a") == "exact" and feel("b", "rock") == "rock" and feel("c", scoop=0.5) is None


# ---------------------------------------------------------------- very short sound
@pytest.mark.parametrize("seconds", [0.03, 1.0, 1.99])
def test_a_clip_under_two_seconds_can_be_mixed(seconds):
    v = np.sin(np.arange(int(SR * seconds)) * 0.05) * 0.3
    for name in ({}, {"profile": "band"}):
        st = mx.mix(v, v * 0.1, v * 0.1, mx.preset("sweet", **name))
        assert st.shape == (len(v), 2) and np.isfinite(st).all()


def test_the_band_stays_where_its_clarity_cannot_be_measured():
    t = np.arange(3 * SR) / SR
    v = np.where(t < 0.2, 0.3 * np.sin(2 * np.pi * 440 * t), 0.0)  # too little is sung to measure
    band = _noise(3) * 0.5
    assert jd.clarity(v, v, SR) is None
    _, down, clear = mx.mix_clear(v, band, band.copy(), mx.preset("sweet"))
    assert down == 0.0 and clear is None


# ---------------------------------------------------------------- scores in words
def test_ust_score_reads_whatever_is_a_score(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("\ufefftempo:120\nsignature: 3/4\nあ C4 1\nAP 0 0.5\n- 0 0.5\nか D4 1 dyn=2\n", encoding="utf-8")
    assert us.read_score(f) == ([[0.0, "あ", 1.0, 60], [2.0, "か", 1.0, 62]], 3.0)


def test_a_problem_is_named_by_its_line_whatever_heads_the_score(tmp_path):
    from hinase_toki.song import tidy as td

    f = tmp_path / "s.txt"
    f.write_text("tempo:120\nsignature: 3/4\nあ C4 1\n", encoding="utf-8")
    assert td.note_lines(f) == [3]


def test_a_long_vowel_in_the_words_is_held_not_silent(tmp_path):
    from hinase_toki.song import auto_melody as am

    lines = am.read_lines("ラーメン たべたい\nさあー\nか - き")
    assert lines[0][:4] == ["ら", "ー", "め", "ん"] and lines[1] == ["さ", "あ", "ー"]
    assert lines[2] == ["か", "-", "き"]  # a rest written as one stays
    f = am.write_parts(*am.compose(lines), tmp_path, 4)[0]
    notes = en.read_score(f)
    assert notes[1].lyric == "ー" and notes[1].midi is not None
