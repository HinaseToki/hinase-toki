import numpy as np
import pytest

from hinase_toki.song import score as sc
from hinase_toki.song import search as se
from hinase_toki.song import state as st
from hinase_toki.song import _en as en

BEAT = 0.5


def plan_of(notes, off=0.0, voicing_dip=(), cons=2):
    """A plan whose pitch is `off` semitones from every note (plus its cents); voicing_dip: sung notes whose
    vowel is 20 dB under the rest."""
    ns = [en.Note("", None, en.PAD / BEAT), *notes, en.Note("", None, en.PAD / BEAT)]
    nf = en.frame_counts([n.beats * BEAT for n in ns])
    ph, own, durs, pitch, voicing = [], [], [], [], []
    k = -1
    for i, (n, f) in enumerate(zip(ns, nf)):
        if n.midi is None:
            ph, own, durs = ph + ["SP"], own + [i], durs + [f]
            pitch += [60.0] * f
            voicing += [-60.0] * f
            continue
        k += 1
        ph, own, durs = ph + ["r", "a"], own + [i, i], durs + [cons, f - cons]
        pitch += [n.midi + n.expr.get("cents", 0) / 100 + off] * f
        voicing += [-60.0] * cons + [(-40.0 if k in voicing_dip else -20.0)] * (f - cons)
    return en.Plan(ns, nf, ph, durs, own, [], np.array([pitch], "float32"), {"voicing": np.array([voicing], "float32")})


def notes(n=4):
    return [en.Note("ら", 69 + i, 1) for i in range(n)]


def test_proxy_ranks_a_plan_off_pitch_below_one_on_pitch():
    ns = notes()
    assert se.proxy(plan_of(ns, 0)) < se.proxy(plan_of(ns, 0.5))
    assert se.proxy_items(plan_of(ns, 0.5))[:, 0] == pytest.approx([0.8] * 4)
    assert se.proxy_items(plan_of(ns, 0, voicing_dip=(2,)))[:, 3].tolist() == [0, 0, 1, 0]
    held = se.proxy_items(plan_of(ns, 0, cons=1))[:, 1]  # r at one frame: at its minimum
    assert held == pytest.approx([0.5] * 4) and se.proxy_items(plan_of(ns, 0, cons=6))[:, 1].tolist() == [0] * 4


def test_moves_pick_the_largest_item_of_each_bad_note():
    b = np.zeros((5, 7))
    b[0, 0] = 0.8  # pitch
    b[1, [4, 6]] = [0.9, 0.2]  # rough
    b[2, 6] = 1.0  # quiet
    b[3, 3] = 0.6  # unsung
    b[4, 0] = 0.2  # under .3: no move
    ms = se.moves(b, off=np.array([0.6, 0, 0, 0, 0]))
    assert [(m.note, m.kind) for m in ms] == [(0, "cents"), (1, "br"), (2, "dyn"), (3, "vowel_share")]
    assert ms[0].value == pytest.approx(-45) and se.moves(b, off=None)[0].kind == "br"  # no direction: no pitch move


def test_apply_moves_the_notes_within_their_limits():
    ns = [en.Note("ら", 69, 1, {"cents": 100}), en.Note("", None, 1), en.Note("ら", 70, 1, {"br": -28})]
    out, share = se.apply(
        ns, [se.Move(0, "cents", 45), se.Move(1, "br", -6), se.Move(1, "vowel_share", 0.08), se.Move(0, "resample", 0)]
    )
    assert (
        out[0].expr == {"cents": 110}
        and out[2].expr == {"br": -30.0}
        and share == 0.08
        and ns[0].expr == {"cents": 100}
    )
    with pytest.raises(ValueError):
        se.apply(ns, [se.Move(2, "dyn", 2)])


class Worker:
    """Plans drawn in turn from `offs` (each plan's pitch offset); the voice is the plan itself."""

    def __init__(self, offs):
        self.offs, self.planned, self.voiced = list(offs), 0, 0

    def plan(self, ns, beat, o):
        off = self.offs[self.planned % len(self.offs)]
        self.planned += 1
        return plan_of(ns, off)

    def voice(self, plan, o):
        self.voiced += 1
        return np.array([0.0])


def measure_by_pitch(wav, plan):
    """The sung offset is the plan's offset from the note itself (cents included in the plan, not the target)."""
    sung = [n for n in plan.notes if n.midi is not None]
    start = np.concatenate([[0], np.cumsum(plan.nf)])
    off = []
    for j, n in enumerate(plan.notes):
        if n.midi is not None:
            off.append(float(plan.pitch[0, start[j] + plan.nf[j] // 2]) - n.midi)
    b = np.zeros((len(sung), 7))
    b[:, 0] = np.clip((np.abs(off) - 0.10) / 0.50, 0, 1)
    nb = sc.note_bad(b)
    raw = np.full((len(sung), 7), 0.0)
    raw[:, 0] = np.abs(off)
    raw[:, 3], raw[:, 4], raw[:, 6] = 1, 20, 0
    pb = sc.phrase_bad(nb, None)
    return {
        "bad": pb,
        "note_bad": nb.tolist(),
        "raw": raw.tolist(),
        "mos": None,
        "passed": sc.passes(nb, pb),
        "off": off,
    }


SEARCH = {"k": 8, "m": 2, "rounds": 4, "accept": 0.1, "mos": "final"}


def test_search_stops_when_the_phrase_passes(tmp_path):
    w = Worker([0.0])
    r = se.search_phrase(
        w, 0, notes(), BEAT, en.Options(), None, None, st.Store(tmp_path), SEARCH, 60, measure=measure_by_pitch
    )
    assert r["passed"] and r["rounds"] == 1 and w.planned == 8 and w.voiced == 2 and len(r["cands"]) == 2
    assert st.Store(tmp_path).cand_path(0, 1).exists() and r["corrected_won"] is None
    assert set(r["cands"][0]) >= {"id", "bad", "note_bad", "raw", "passed", "round", "corrected", "moves", "sung_expr"}
    assert r["cands"][0]["sung_expr"] == [[0, 0, 0]] * 4


def test_a_flat_voice_is_detuned_until_it_passes(tmp_path):
    w = Worker([-0.6])  # every plan sings .6 flat unless the score detunes it
    r = se.search_phrase(
        w, 0, notes(), BEAT, en.Options(), None, None, st.Store(tmp_path), SEARCH, 60, measure=measure_by_pitch
    )
    assert r["moves_kept"] >= 1 and r["rounds"] >= 2 and w.planned == 8 + 4 * (r["rounds"] - 1)
    best = next(c for c in r["cands"] if c["id"] == r["best"])
    assert best["bad"] < r["cands"][0]["bad"] - 0.1 and best["moves"][0]["kind"] == "cents"


def test_a_move_is_kept_only_when_the_phrase_gets_better(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "moves", lambda b, off=None, threshold=0.3: [se.Move(0, "resample", 0)])
    w = Worker([-0.6])  # new plans of the same notes: no better
    r = se.search_phrase(
        w, 0, notes(), BEAT, en.Options(), None, None, st.Store(tmp_path), SEARCH, 60, measure=measure_by_pitch
    )
    assert r["moves_kept"] == 0 and r["rounds"] == 4 and not r["passed"] and r["best"] in (0, 1)


def test_budget_out_still_returns_the_best_so_far(tmp_path):
    w = Worker([-0.6, -0.3])
    r = se.search_phrase(
        w, 0, notes(), BEAT, en.Options(), None, None, st.Store(tmp_path), SEARCH, 0, measure=measure_by_pitch
    )
    assert r["rounds"] == 1 and not r["passed"] and w.voiced == 2
    assert r["best"] == min(r["cands"], key=lambda c: c["bad"])["id"]


def test_corrected_and_uncorrected_compete_in_round_one(tmp_path):
    ns = notes()
    fixed = [en.Note(n.lyric, n.midi, n.beats, {"cents": 60}) for n in ns]  # the corrector's notes make up for -.6
    w = Worker([-0.6])
    r = se.search_phrase(
        w,
        0,
        ns,
        BEAT,
        en.Options(),
        None,
        None,
        st.Store(tmp_path),
        SEARCH,
        60,
        corrected=fixed,
        measure=measure_by_pitch,
    )
    assert r["corrected_won"] is True and r["passed"] and r["rounds"] == 1


def test_a_longer_vowel_moves_the_phrases_vowel_share():
    o = se._with_share(en.Options(vowel_share=0.46), 0.08)
    assert (
        o.vowel_share == pytest.approx(0.54) and se._with_share(en.Options(vowel_share=0.68), 0.08).vowel_share == 0.7
    )
    assert se._with_share(en.Options(), 0).vowel_share is None


def test_search_runs_with_the_runners_scoring_and_its_stand_in_worker(tmp_path):
    from test_runner import StandIn

    StandIn.voiced = 0
    ns = [en.Note("ら", 69, 1), en.Note("ら", 71, 1), en.Note("ら", 72, 2)]
    r = se.search_phrase(StandIn(), 3, ns, BEAT, en.Options(), None, None, st.Store(tmp_path), SEARCH, 60)
    assert r["passed"] and r["rounds"] == 1 and StandIn.voiced == 2 and r["best"] in (0, 1)
    assert np.load(st.Store(tmp_path).cand_path(3, r["best"])).ndim == 1
