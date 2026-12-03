"""P3: one phrase searched until it passes (design of 2026-11-30).

Round 1: `k` plans (the cheap graphs; with a corrector, half from its corrected notes and half from the notes as
they were), ranked by a proxy that needs no acoustic graph; the `m` best are voiced and scored (P1), at least the
best of each source (the proxy cannot tell which source sings better: it measures a plan against its own notes). Later rounds:
for each note of the best candidate with bad > .3 one move on its worst item (pitch: detune the other way,
rough or hissing: less breathiness, quiet: louder, unsung: a longer vowel, mispronounced: just new plans),
k/2 plans of the moved notes, m voiced; a round is kept only when it takes more than `accept` off the
phrase or makes it pass. Stops on a pass, after `rounds` rounds or when the phrase's budget is spent (round 1 always runs).
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

import numpy as np

from .._audio import SR
from . import _en as en
from . import judge as jd
from . import score as sc

MOVE_OVER = 0.3
CENTS_GAIN, CENTS_LIMIT, BR_CUT, BR_LIMIT, DYN_UP, DYN_LIMIT, SHARE_UP, SHARE_LIMIT = (
    75,
    110,
    -6.0,
    -30.0,
    2.0,
    6.0,
    0.08,
    0.7,
)
SHARE_START = 0.46  # a vowel-share move where the voice had it off (spec default)
VOICED_UNDER = 8.0  # dB under the phrase's median vowel voicing


# ---------------------------------------------------------------- the proxy
def proxy_items(plan: en.Plan) -> np.ndarray:
    """(n_sung, 7) badness in score.COLS order from a plan alone: pitch (its curve on 25-85 % of the note
    against the note and its cents), voiced (share of the note's vowel frames more than 8 dB under the phrase's
    median vowel voicing) and, in the timing column, .5 x the share of its consonants held at their minimum."""
    pitch = np.asarray(plan.pitch, float).reshape(-1)
    voicing = plan.curves.get("voicing")
    voicing = np.asarray(voicing, float).reshape(-1) if voicing is not None else None
    frame_of = np.repeat(np.arange(len(plan.ph)), plan.durs)  # phoneme of each frame
    vowel = np.isin(np.array(plan.ph, dtype=object)[frame_of], list(en.SUNG)) if len(frame_of) else np.zeros(0, bool)
    owner = np.array(plan.ph_note)[frame_of] if len(frame_of) else np.zeros(0, int)
    med = float(np.median(voicing[vowel])) if voicing is not None and vowel.any() else None
    start = np.concatenate([[0], np.cumsum(plan.nf)])
    out = []
    for j, n in enumerate(plan.notes):
        if not n.sung:
            continue
        b = np.zeros(7)
        a, z = int(start[j] + 0.25 * plan.nf[j]), int(start[j] + 0.85 * plan.nf[j])
        seg = pitch[a : max(a + 1, z)]
        if len(seg):
            d = abs(float(np.median(seg)) - (n.midi + n.expr.get("cents", 0) / 100))  # type: ignore[operator]  # moved code: the value is set on this path
            b[0] = np.clip((d - 0.10) / 0.50, 0, 1)
        mine = (owner == j) & vowel
        if med is not None and mine.any():
            b[3] = float((voicing[mine] < med - VOICED_UNDER).mean())  # type: ignore[index]  # moved code: the value is set on this path
        cons = [k for k, (p, own) in enumerate(zip(plan.ph, plan.ph_note)) if own == j and p not in en.VOWELS]
        if cons:
            floor = [max(1, round(max(en.MIN_CONS, en.MIN_DUR.get(plan.ph[k], 0.0)) / en.FT)) for k in cons]
            b[1] = 0.5 * float(np.mean([plan.durs[k] <= f for k, f in zip(cons, floor)]))
        out.append(b)
    return np.array(out, float).reshape(-1, 7)


def proxy(plan: en.Plan) -> float:
    """A plan's phrase bad without singing it (sum of score.note_bad over proxy_items)."""
    b = proxy_items(plan)
    return float(sc.note_bad(b).sum()) if len(b) else 0.0


# ---------------------------------------------------------------- moves
@dataclass
class Move:
    note: int  # sung note of the phrase (0-based)
    kind: str  # cents | br | dyn | vowel_share | resample | snap
    value: float


ITEM_MOVE = {0: "cents", 1: "snap", 2: "resample", 3: "vowel_share", 4: "br", 5: "br", 6: "dyn"}


def moves(b: np.ndarray, off: np.ndarray | None = None, threshold: float = MOVE_OVER) -> list[Move]:
    """One move per note whose bad is over `threshold`, on its largest weighted item. off: the signed pitch
    offset of each note (semitones; a pitch move needs its direction, none where it is unknown)."""
    b = np.asarray(b, float).reshape(-1, 7)
    nb = sc.note_bad(b) if len(b) else np.zeros(0)
    out = []
    for i in np.flatnonzero(nb > threshold):
        item = int(np.argmax(sc.WEIGHTS * b[i]))
        kind = ITEM_MOVE[item]
        if kind == "cents":
            o = float(off[i]) if off is not None and i < len(off) else float("nan")
            if not np.isfinite(o):
                continue
            out.append(Move(int(i), kind, -CENTS_GAIN * float(np.clip(o, -1, 1))))
        else:
            out.append(Move(int(i), kind, {"br": BR_CUT, "dyn": DYN_UP, "vowel_share": SHARE_UP}.get(kind, 0.0)))
    return out


def apply(notes: list[en.Note], ms: list[Move]) -> tuple[list[en.Note], float]:
    """New notes with the moves (cents within +-110, br down to -30, dyn up to +6) and how much to add to the
    phrase's vowel_share (resample and snap change no note: new plans are drawn anyway, and the reference snap
    is the score step's)."""
    out = [n.copy() for n in notes]
    sung = [n for n in out if n.sung]
    share = 0.0
    for m in ms:
        if not 0 <= m.note < len(sung):
            raise ValueError(f"move on sung note {m.note} of {len(sung)}")
        e = sung[m.note].expr
        if m.kind == "cents":
            e["cents"] = round(float(np.clip(e.get("cents", 0) + m.value, -CENTS_LIMIT, CENTS_LIMIT)))
        elif m.kind == "br":
            e["br"] = round(max(BR_LIMIT, e.get("br", 0) + m.value), 1)
        elif m.kind == "dyn":
            e["dyn"] = round(min(DYN_LIMIT, e.get("dyn", 0) + m.value), 1)
        elif m.kind == "vowel_share":
            share = max(share, m.value)
    return out, share


def _with_share(o: en.Options, add: float) -> en.Options:
    if not add:
        return o
    base = o.vowel_share if o.vowel_share is not None else SHARE_START
    return dataclasses.replace(o, vowel_share=min(SHARE_LIMIT, base + add))


# ---------------------------------------------------------------- the search
def sung_expr(notes: list[en.Note]) -> list[list[float]]:
    """[cents, br, dyn] of each sung note a candidate was sung from: what learning from it has to take back
    (corrector data: the voice's own offset is the measured one minus the cents it was given)."""
    return [
        [float(n.expr.get("cents", 0)), float(n.expr.get("br", 0)), float(n.expr.get("dyn", 0))]
        for n in notes
        if n.sung
    ]


def signed_off(wav: np.ndarray, plan: en.Plan, beat: float) -> np.ndarray:
    """Each sung note's signed offset from its note (judge.analyse), for the direction of a pitch move."""
    from .runner import sung_of

    sung, _ = sung_of(plan, beat)
    return jd.analyse(np.asarray(wav, float), SR, sung)[:, 1] if sung else np.zeros(0)


def search_phrase(
    worker,
    k: int,
    notes: list[en.Note],
    beat: float,
    o: en.Options,
    targets: list[float] | None,
    ears,
    store,
    search: dict,
    budget_s: float,
    mos=None,
    corrected: list[en.Note] | None = None,
    measure=None,
) -> dict:
    """runner.sing_phrase's job with the search: candidates' audio to store.cand_path(k, id); returns {cands:
    [{id, bad, note_bad, raw, mos, passed, round, corrected, moves}], best, passed, rounds, moves_kept,
    corrected_won}. corrected: the corrector's notes (None: `notes` are the only ones). measure(wav, plan) ->
    runner.scored's dict (default: runner.scored with targets and ears, no MOS: the main process scores the
    kept candidates)."""
    if measure is None:
        from .runner import scored

        measure = lambda wav, plan: scored(wav, plan, beat, targets, ears, mos)  # noqa: E731
    K, m, rounds, accept = int(search["k"]), int(search["m"]), int(search["rounds"]), float(search["accept"])
    t0 = time.perf_counter()
    cands: list[dict] = []

    def try_round(sources: list[tuple[list[en.Note], en.Options, bool]], n_plans: int, r: int, mv: list[Move]) -> dict:
        plans = []
        for i in range(n_plans):
            ns, oo, cor = sources[i % len(sources)]
            p = worker.plan(ns, beat, oo)
            plans.append((proxy(p), i, p, ns, oo, cor))
        plans.sort(key=lambda x: (round(x[0], 6), x[1]))
        chosen = list({x[5]: x for x in reversed(plans)}.values())  # the best plan of each source is voiced
        chosen += [x for x in plans if all(x is not c for c in chosen)][: max(0, max(1, m) - len(chosen))]
        best = None
        for _, _, p, ns, oo, cor in sorted(chosen, key=lambda x: (round(x[0], 6), x[1])):
            wav = worker.voice(p, oo)
            cid = len(cands)
            np.save(store.cand_path(k, cid), wav)
            c = {
                "id": cid,
                **measure(wav, p),
                "round": r,
                "corrected": cor,
                "moves": [dataclasses.asdict(x) for x in mv],
                "sung_expr": sung_expr(ns),
            }
            c["_notes"], c["_o"], c["_plan"], c["_wav"] = ns, oo, p, wav
            cands.append(c)
            if best is None or c["bad"] < best["bad"]:
                best = c
        return best  # type: ignore[return-value]  # moved code: the value is set on this path

    sources = [(corrected, o, True), (notes, o, False)] if corrected is not None else [(notes, o, False)]
    best = try_round(sources, K, 1, [])
    corrected_won = bool(best["corrected"]) if corrected is not None else None
    done, kept = 1, 0
    while not best["passed"] and done < rounds and time.perf_counter() - t0 < budget_s:
        raw = np.array([[np.nan if x is None else x for x in row] for row in best["raw"]], float).reshape(-1, 7)
        b = sc.badness(raw) if len(raw) else np.zeros((0, 7))
        from .runner import not_aligned

        if len(b) and not_aligned(raw, ears):
            b[:, 1:3] = 0  # as runner.scored: not measured, not half bad
        off = (
            np.asarray(best["off"], float)
            if best.get("off") is not None
            else signed_off(best["_wav"], best["_plan"], beat)
        )
        mv = moves(b, off)
        if not mv:
            break
        ns, add = apply(best["_notes"], mv)
        done += 1
        new = try_round([(ns, _with_share(best["_o"], add), best["corrected"])], max(1, K // 2), done, mv)
        if new["bad"] < best["bad"] - accept or (new["passed"] and not best["passed"]):  # a pass is always kept
            best, kept = new, kept + 1
    out = [{k_: v for k_, v in c.items() if not k_.startswith("_")} for c in cands]
    return {
        "cands": out,
        "best": best["id"],
        "passed": bool(best["passed"]),
        "rounds": done,
        "moves_kept": kept,
        "corrected_won": corrected_won,
    }
