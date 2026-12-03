"""The one-run cover's preparation: the voice's worker, the score made ready, phrases scored."""

from __future__ import annotations

from typing import Any
from dataclasses import dataclass
import numpy as np
from .._audio import SR, read_wav
from . import _en as en
from . import arrange as ar
from . import corrector as co
from . import judge as jd
from . import reference as rf
from . import score as sc
from . import spec as sp
from . import tidy as td
from ._runner_mix import _auto_mos, _quiet_curve, _quiet_spans, add_mos, note_costs, place, write_report  # noqa: E402,F401  (moved; the names stay)


def _rn():  # noqa: ANN202 (the module this was moved from, imported when first used: no import cycle)
    from . import runner

    return runner


def options(s: sp.Spec) -> en.Options:
    v = s.voice
    return en.Options(
        steps=int(v["steps"]),
        vsteps=int(v["vsteps"]),
        vowel_share=v.get("vowel_share"),
        floor=v["floor"],
        center=v["center"],
        vibrato=v.get("vibrato", True),
        attack=v.get("attack"),
        hold=v.get("hold"),
        high=v.get("high"),
        vowel_br=v.get("vowel_br"),
    )


class Worker:
    """One voice in one process; its graphs run with `threads` threads."""

    def __init__(self, s: sp.Spec, seed: int, threads: int | None = None):
        import onnxruntime as ort

        threads = threads or s.threads
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        have = ort.get_available_providers()
        make = lambda p: ort.InferenceSession(
            str(p), so, providers=[x for x in ("CUDAExecutionProvider", "CPUExecutionProvider") if x in have]
        )  # noqa: E731
        self.v = en.Voice(sp.model_dir(s.voice["timbre"]), session=make, seed=seed)  # type: ignore[arg-type]  # moved code: the value is set on this path

    def plan(self, notes: list[en.Note], beat: float, o: en.Options) -> en.Plan:
        return self.v.plan_phrase(notes, beat, o)

    def voice(self, plan: en.Plan, o: en.Options) -> np.ndarray:
        return self.v.voice_phrase(plan, o).wav


@dataclass
class Prepared:
    notes: list[en.Note]
    beat: float
    segs: list[tuple[float, list[en.Note]]]
    total_beats: float
    targets: list[float] | None  # per sung note: where its vowel should start (song seconds)
    issues: list[dict]
    tidy: dict | None
    shifts: list[float]
    moved: int
    offset: float
    corrected: list[tuple[float, list[en.Note]]] | None  # the corrector's notes, phrase by phrase (same phrases)
    corrector: dict
    features: np.ndarray  # corrector features per sung note (song order)


def voice_fp(s: sp.Spec) -> str:
    d = sp.model_dir(s.voice["timbre"])
    try:
        from ._fingerprint import fingerprint

        return fingerprint(d) if d and d.exists() else str(s.voice["timbre"])
    except Exception:  # noqa: BLE001
        return str(s.voice["timbre"])


def prepare(s: sp.Spec, o: en.Options, read=None) -> Prepared:
    beat, read = s.beat, read or _rn().reader(s)
    notes = en.read_score(s.score)
    problems = td.check(notes, read, td.note_lines(s.score))
    if problems:
        raise SystemExit(f"{s.score}: lyrics the voice cannot sing:\n" + "\n".join(problems))
    tidied = None
    if s.tidy is not None:
        notes, tidied = td.tidy(notes, beat, read, s.tidy["legato"], s.tidy["borrow"])
    targets: Any = None
    issues: list[Any] = []
    shifts: list[Any] = []
    moved, off = 0, 0.0
    rv = rf.vocal(s)
    if rv is not None:
        y, sr = read_wav(rv)
        t, m, ap, _ = jd.track(y, sr)
        m = np.where(ap < 0.35, m, np.nan)
        ons = rf.onsets(y, sr)
        pos, score_on = 0.0, []
        for n in notes:
            if n.sung:
                score_on.append(pos * beat)
            pos += n.beats
        off = rf.offset(ons, np.array(score_on))
        notes, shifts = rf.shift_phrases(notes, beat, t, m, off)
        notes, moved = rf.snap(notes, beat, ons, off)
        targets = rf.targets(notes, beat, ons, off)
        issues = rf.issues(notes, beat, t, m, off)
    if s.style.get("push") or s.style.get("follow"):  # hinase_toki/song/style.py; the reference has set the timing
        from . import style as sy

        sy.apply(
            notes,
            beat,
            rv if s.style.get("follow") else None,
            bool(s.style.get("push")),
            late=False,
            fit_min=float(s.style.get("follow_fit") or 0),
        )
    a = s.arrange
    ar.vibrato(notes, beat, a["vibrato_from"], tuple(a["vibrato_depth"]), a["vibrato_scale"])
    if s.voice.get("high_phrases"):  # these phrases with the high-note treatment
        notes = en.mark_high(notes, beat, {int(x) for x in s.voice["high_phrases"]}, o.split, o.max_seconds)
    segs, total = en.phrases(notes, beat, o.split, o.max_seconds)
    feats = co.features(notes, beat, read)
    model, csegs = co.load(voice_fp(s)), None
    if model is not None:
        cnotes, cinfo = co.apply(notes, model.predict(feats))
        csegs, _ = en.phrases(cnotes, beat, o.split, o.max_seconds)
        cinfo = {"off": False, **cinfo}
    else:
        cinfo = {"off": True, "notes_of_data": co.notes_of_data(voice_fp(s))}
    return Prepared(notes, beat, segs, total, targets, issues, tidied, shifts, moved, off, csegs, cinfo, feats)


def sung_of(plan: en.Plan, beat: float) -> tuple[list[jd.Sung], list[list[str]]]:
    """A plan's sung notes (times from the start of its audio) and each one's phonemes (no SP/AP)."""
    sung, phon, pos = [], [], 0.0
    for j, n in enumerate(plan.notes):
        if n.sung:
            sung.append(jd.Sung(n.lyric, n.midi, pos * beat, n.beats * beat))
            phon.append([p for p, k in zip(plan.ph, plan.ph_note) if k == j and p not in ("SP", "AP")])
        pos += n.beats
    return sung, phon


def not_aligned(raw, ears) -> bool:
    """Timing and pronunciation were not measured for the whole phrase: no aligner, or it could not align it."""
    raw = np.asarray(raw, float).reshape(-1, 7)
    return ears is None or (len(raw) > 0 and bool(np.isnan(raw[:, 1:3]).all()))


def scored(wav: np.ndarray, plan: en.Plan, beat: float, targets: list[float] | None, ears, mos=None) -> dict:
    sung, phon = sung_of(plan, beat)
    raw, rows = sc.measure_all(wav, SR, sung, phon, targets, ears)
    b = sc.badness(raw)
    if not_aligned(raw, ears):  # not measured (no aligner, or it could not align the
        b[:, 1:3] = 0  # phrase): left out, not half bad
    nb = sc.note_bad(b) if len(raw) else np.zeros(0)
    m = mos(wav) if mos else None
    pb = sc.phrase_bad(nb, m)
    off = rows[:, 1] if len(rows) else np.zeros(0)
    return {
        "bad": pb,
        "note_bad": nb.tolist(),
        "raw": np.where(np.isnan(raw), None, raw).tolist(),
        "mos": m,
        "off": [None if not np.isfinite(x) else float(x) for x in off],
        "passed": sc.passes(nb, pb),
    }
