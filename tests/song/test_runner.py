"""cover-run: the phrase runner with saved state (ai/cover/runner.py), stand-in voice and ears."""

import json

import numpy as np
import pytest

from hinase_toki.song import runner as rn
from hinase_toki.song import spec as sp
from hinase_toki.song import _en as en
from test_cover import SR


class StandIn:
    """plan_phrase / voice_phrase stand-ins: one tone per sung note, in tune."""

    voiced = 0

    def __init__(self, *a, **k):
        pass

    def plan(self, notes, beat, o):
        ns = [en.Note("", None, en.PAD / beat), *notes, en.Note("", None, en.PAD / beat)]
        nf = en.frame_counts([n.beats * beat for n in ns])
        ph, own, durs = [], [], []
        for i, (n, f) in enumerate(zip(ns, nf)):
            p = ["SP"] if n.midi is None else ["r", "a"]
            ph += p
            own += [i] * len(p)
            durs += [f] if len(p) == 1 else [max(1, f // 4), f - max(1, f // 4)]
        return en.Plan(ns, nf, ph, durs, own, [], np.zeros((1, sum(durs)), "float32"), {})

    def voice(self, plan, o):
        StandIn.voiced += 1
        beat_s = [n.beats for n in plan.notes]
        total = sum(f for f in plan.nf) * en.FT
        y, pos = np.zeros(int(total * SR) + 1), 0.0
        sec = [f * en.FT for f in plan.nf]
        for n, d in zip(plan.notes, sec):
            if n.midi is not None:
                a, b = int(pos * SR), int((pos + d) * SR)
                t = np.arange(b - a) / SR
                hz = 440 * 2 ** ((n.midi + n.expr.get("cents", 0) / 100 - 69) / 12)
                y[a:b] = (
                    sum(0.3 / h * np.sin(2 * np.pi * hz * h * t) for h in range(1, 5))
                    * np.clip(t / 0.01, 0, 1)
                    * np.clip((t[-1] - t) / 0.01, 0, 1)
                )
            pos += d
        return y.astype("float32")


def make_song(tmp_path, cents=None):
    rows = [("ら", "A4", 1), ("ら", "B4", 1), ("ら", "C#5", 1), ("ら", "A4", 2), ("-", "0", 2)] * 3
    if cents is not None:
        rows[cents] = (rows[cents][0], rows[cents][1], rows[cents][2], "cents=-30")
    (tmp_path / "s.txt").write_text("".join(f"{' '.join(map(str, r))}\n" for r in rows), encoding="utf-8")
    (tmp_path / "m.mid").write_bytes(b"")
    (tmp_path / "song.yaml").write_text(
        "name: t\nscore: s.txt\ntempo: 120\nmidi: m.mid\nmelody_track: 1\nworkers: 1\nmix: {loudness: -16}\n",
        encoding="utf-8",
    )
    return sp.load(tmp_path / "song.yaml")


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    from hinase_toki.song import band as bd
    from hinase_toki.song import corrector as co

    monkeypatch.setattr(co, "DATA", tmp_path / "corrector")  # never the real build/corrector
    StandIn.voiced = 0
    monkeypatch.setattr(
        bd,
        "band",
        lambda s, work, n=0: (
            (np.random.default_rng(0).standard_normal(max(n, 20 * SR)) * 0.02,) * 2 + ({"source": "stub"},)
        ),
    )
    monkeypatch.setattr(rn, "to_mp3", lambda w, *a, **k: w)
    return dict(make_worker=lambda s, seed: StandIn(), ears=None, mos=None)


def test_a_cover_run_with_stand_ins_makes_a_vocal_a_mix_and_a_report(tmp_path, stubs):
    s = make_song(tmp_path)
    r = rn.build(s, "v1", **stubs)
    assert (tmp_path / "t_toki_vocal_v1.wav").exists() and (tmp_path / "t_toki_mix_v1.wav").exists()
    assert r["passed"] == 1.0 and set(r["timing"]) >= {"prepare", "phrases", "assemble", "mix"}
    rep = json.loads((s.work / "report_v1.json").read_text(encoding="utf-8"))
    assert rep["unfinished"] == [] and (s.work / "report_v1.md").exists()


def test_a_second_run_sings_no_finished_phrase_again(tmp_path, stubs):
    s = make_song(tmp_path)
    rn.build(s, "v1", **stubs)
    first = StandIn.voiced
    rn.build(s, "v2", **stubs)
    assert first > 0 and StandIn.voiced == first


def test_a_changed_note_sings_only_its_phrase_again(tmp_path, stubs):
    s = make_song(tmp_path)
    rn.build(s, "v1", **stubs)
    first = StandIn.voiced
    s = make_song(tmp_path, cents=6)  # a note of the second phrase
    rn.build(s, "v2", **stubs)
    assert StandIn.voiced - first == first // 3


def test_spec_reads_the_run_settings(tmp_path):
    (tmp_path / "s.txt").write_text("か A4 1\n", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("score: s.txt\ntempo: 120\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("score: s.txt\ntempo: 120\nsearch: {k: 4, foo: 1}\n", encoding="utf-8")
    s = sp.load(tmp_path / "a.yaml")
    assert (
        s.budget_minutes == 30
        and s.search == {"k": 8, "m": 2, "rounds": 4, "accept": 0.1, "mos": "final"}
        and s.workers == 3
    )
    with pytest.raises(ValueError, match="foo"):
        sp.load(tmp_path / "b.yaml")


def test_without_an_aligner_timing_and_pronunciation_do_not_count():
    from hinase_toki.song import judge as jd

    st = StandIn()
    plan = st.plan([en.Note("ら", 69, 2), en.Note("ら", 71, 2)], 0.5, en.Options())
    r = rn.scored(st.voice(plan, en.Options()), plan, 0.5, None, None)
    assert r["passed"] and max(r["note_bad"]) < 0.3


def test_naturalness_is_scored_on_the_kept_candidates_and_counts_in_the_phrase(tmp_path, stubs):
    s = make_song(tmp_path)
    r = rn.build(s, "v1", **{**stubs, "mos": lambda wav: 2.5})
    k0 = json.loads((s.work / "run" / "phrase_000.json").read_text(encoding="utf-8"))
    best = k0["cands"][k0["best"]]
    assert best["mos"] == 2.5 and best["bad"] >= 2.0 and r["passed"] == 0.0


def test_scored_gives_the_signed_offset_of_each_note():
    st_ = StandIn()
    plan = st_.plan([en.Note("ら", 69, 2), en.Note("ら", 71, 2, {"cents": 40})], 0.5, en.Options())
    r = rn.scored(st_.voice(plan, en.Options()), plan, 0.5, None, None)
    assert len(r["off"]) == 2 and abs(r["off"][0]) < 0.1 and 0.3 < r["off"][1] < 0.5


def test_phrases_are_sung_by_the_search(tmp_path, stubs):
    s = make_song(tmp_path)
    s.search = {**s.search, "k": 2, "m": 1, "rounds": 1}
    rn.build(s, "v1", **stubs)
    k0 = json.loads((s.work / "run" / "phrase_000.json").read_text(encoding="utf-8"))
    assert k0["rounds"] == 1 and all("round" in c for c in k0["cands"]) and "moves_kept" in k0


def test_the_corrector_shapes_the_notes_before_singing_and_learns_from_the_run(tmp_path, stubs, monkeypatch):
    from hinase_toki.song import corrector as co

    added = []

    class Up:
        def predict(self, X):
            p = np.zeros((len(X), 4))
            p[:, 0] = 0.2
            return p

    monkeypatch.setattr(co, "load", lambda fp: Up())
    monkeypatch.setattr(co, "add_many", lambda fp, items: added.extend((len(X), src) for X, _, src in items) or 0)
    s = make_song(tmp_path)
    r = rn.build(s, "v1", **stubs)
    k0 = json.loads((s.work / "run" / "phrase_000.json").read_text(encoding="utf-8"))
    assert r["corrector"]["cents"] > 0 and k0["corrected_won"] is not None
    assert added and all(n == 4 for n, _ in added) and len({src for _, src in added}) == len(added)


def test_without_a_model_the_report_says_how_much_data_there_is(tmp_path, stubs, monkeypatch):
    from hinase_toki.song import corrector as co

    monkeypatch.setattr(co, "load", lambda fp: None)
    monkeypatch.setattr(co, "notes_of_data", lambda fp: 120)
    monkeypatch.setattr(co, "add_many", lambda *a: 0)
    s = make_song(tmp_path)
    r = rn.build(s, "v1", **stubs)
    assert r["corrector"] == {"off": True, "notes_of_data": 120, "data_after": 0, "model_after": False}
    assert "prediction correction: off (data notes 120, from 300)" in (s.work / "report_v1.md").read_text(
        encoding="utf-8"
    )


def test_a_note_the_corrector_detuned_is_learnt_as_the_voice_singing_it_in_tune(tmp_path, stubs, monkeypatch):
    from hinase_toki.song import corrector as co

    class Up:  # every note predicted .2 sharp: -15 cents; the stand-in sings it
        def predict(self, X):
            p = np.zeros((len(X), 4))
            p[:, 0] = 0.2
            return p

    monkeypatch.setattr(co, "load", lambda fp: Up())
    s = make_song(tmp_path)
    r = rn.build(s, "v1", **stubs)
    z = np.load(co.data_file(rn.voice_fp(s)))
    assert r["corrector"]["data_after"] == len(z["X"]) > 0 and np.nanmax(np.abs(z["Y"][:, 0])) < 0.05
    rep = (s.work / "report_v1.md").read_text(encoding="utf-8")
    assert "prediction correction: of notes 12 cents 12" in rep and "rounds (per phrase)" in rep


def test_learning_data_takes_back_the_corrections_and_the_model_is_retrained_once(tmp_path, stubs, monkeypatch):
    from hinase_toki.song import corrector as co
    from hinase_toki.song import search as se

    calls, trained = [], []
    monkeypatch.setattr(co, "candidate_rows", lambda X, cand, base: calls.append(base) or (X, np.zeros((len(X), 4))))
    monkeypatch.setattr(co, "train", lambda fp: trained.append(fp))
    s = make_song(tmp_path)
    rn.build(s, "v1", **stubs)
    # the base is the notes as written (with ai/render/style.py's expression, on by default): no correction in it
    assert calls and len(trained) == 1
    assert all(len(b) == 4 and all(row[0] == 0.0 for row in b) for b in calls)
