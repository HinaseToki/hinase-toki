"""Predicting part of a plan again around what is kept: the pitch and variance graphs' retake masks."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ._audio import FT, Array
from ._lanes import apply as apply_lane
from ._lanes import frame_times, per_note
from ._pitch import consonant_tails
from ._types import Options, Plan

if TYPE_CHECKING:
    from ._voice import Voice


def repredict(v: Voice, plan: Plan, o: Options, pitch: Array | None, curves: Array | None) -> Plan:
    """The plan with its pitch (frames where `pitch` [n] is True) and its voice curves (where `curves` [n] is
    True) predicted again around what is kept; None: kept as they are. The phonemes and their lengths stay."""
    from ._voice import fill_rests, rest_notes

    idx = np.array([v.ids[x] for x in plan.ph], np.int64)[None]
    div = np.array([[len(w) for w in plan.words]], np.int64)
    wdur = np.array([plan.nf], np.int64)
    enc, _ = v.run("linguistic", {"tokens": idx, "word_div": div, "word_dur": wdur})
    ph_dur = np.array([plan.durs], np.int64)
    n = int(sum(plan.durs))
    mids = fill_rests([x.midi for x in plan.notes])
    new_pitch = np.array(plan.pitch, copy=True)
    raw = None if plan.raw_pitch is None else np.array(plan.raw_pitch, copy=True)
    vib = plan.vib
    if pitch is not None and pitch.any():
        times = frame_times(v.t0, n, FT)
        expr = per_note(plan.nf, [x.expr.get("expr", 1.0) for x in plan.notes])
        expr = apply_lane(expr, v.lanes.get("expr"), times)
        note_midi, note_rest, note_dur = rest_notes(plan.notes, plan.nf)
        got = v.run(
            "pitch",
            {
                "encoder_out": enc,
                "ph_dur": ph_dur,
                "note_midi": np.array([note_midi], np.float32),
                "note_rest": np.array([note_rest]),
                "note_dur": np.array([note_dur], np.int64),
                "pitch": plan.pitch.astype(np.float32),
                "expr": expr.astype(np.float32),
                "retake": pitch[None].astype(bool),
                "steps": np.array(o.vsteps, np.int64),
            },
        )[0]
        if raw is not None and raw.shape == got.shape:
            raw[0, pitch] = got[0, pitch]
        # the model's own line is shaped like a first plan's (notes on pitch, vibrato, scoops, the pitch lane)
        # before the frames asked for are taken from it: a phrase predicted again is sung like the rest
        base = np.concatenate([np.full(f, m, np.float32) for f, m in zip(plan.nf, mids)])[None]
        fits = base.shape == got.shape
        shaped, again = got, None
        if fits:  # with the vibratos of the line shaped just now
            tails = consonant_tails(plan.words, plan.durs, plan.ph_note)
            shaped, again = v.shaped(np.array(got, copy=True), base, plan.notes, plan.nf, o, plan.beat, tails)
        new_pitch[0, pitch] = shaped[0, pitch]
        if again is not None:  # (a level that follows the vibrato follows the new pitch on these frames)
            if vib is None or vib.shape != again.shape:
                vib = again
            else:
                vib = np.array(vib, copy=True)
                vib[0, pitch] = again[0, pitch]
    new_curves = {k: np.array(v, copy=True) for k, v in plan.curves.items()}
    if curves is not None and curves.any():
        kinds = v._kinds()
        got_c = v.run(
            "variance",
            {
                "encoder_out": enc,
                "ph_dur": ph_dur,
                "pitch": new_pitch.astype(np.float32),
                **{k: plan.curves[k].astype(np.float32) for k in kinds},
                "retake": np.repeat(curves[None, :, None], len(kinds), axis=2).astype(bool),
                "steps": np.array(o.vsteps, np.int64),
            },
        )
        for k, arr in zip(kinds, got_c):
            new_curves[k][0, curves] = arr[0, curves]
        if v.ten_dir is not None:  # the tension predictor's part, around the tension kept
            got_t = v.tension(plan.ph, plan.durs, new_pitch, o, plan.curves["tension"], curves)
            new_curves["tension"][0, curves] = got_t[0, curves]
    return replace(plan, pitch=new_pitch, curves=new_curves, raw_pitch=raw, vib=vib)
