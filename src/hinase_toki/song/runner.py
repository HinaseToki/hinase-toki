"""A cover in one run, phrase by phrase (design of 2026-11-30):

    toki song run songs/mysong/v_run1/song.yaml [--version v1]

1. prepare   the score tidied (tidy), moved onto the reference vocal if the song has one (reference), vibrato
             marked (arrange), readings checked
2. phrases   each phrase planned and voiced by a worker process and scored per note (score); saved in cover/run/
             with a key of what it was made from, so a stopped run goes on and a changed phrase alone is sung again
3. assemble  the m best candidates of every phrase as m takes, each piece from the one with the fewest spoiled notes
4. mix       the band and the voice (mix_clear), phrases that stay hard to hear in it a little quieter
5. report    cover/report_<v>.{json,md}: scores per item, phrases that did not pass, where the score and the
             reference disagree, seconds per stage
"""

from __future__ import annotations

from . import _ko, hooks

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .._audio import SR, mmss, read_wav, to_mp3, write_wav
from . import _en as en
from . import arrange as ar
from . import assemble as asm
from . import band as bd
from . import corrector as co
from . import judge as jd
from . import mix as mx
from . import reference as rf
from . import search as se
from . import score as sc
from . import spec as sp
from . import state as st
from . import tidy as td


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


def reader(s: sp.Spec):
    from .run import reader as r

    return r(s)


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
        self.v = en.Voice(sp.model_dir(s.voice["timbre"]), session=make, seed=seed)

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
    beat, read = s.beat, read or reader(s)
    notes = en.read_score(s.score)
    problems = td.check(notes, read, td.note_lines(s.score))
    if problems:
        raise SystemExit(f"{s.score}: lyrics the voice cannot sing:\n" + "\n".join(problems))
    tidied = None
    if s.tidy is not None:
        notes, tidied = td.tidy(notes, beat, read, s.tidy["legato"], s.tidy["borrow"])
    targets, issues, shifts, moved, off = None, [], [], 0, 0.0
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


def sing_phrase(
    worker,
    k: int,
    notes: list[en.Note],
    beat: float,
    o: en.Options,
    targets: list[float] | None,
    ears,
    store: st.Store,
    search: dict,
    budget_s: float,
    mos=None,
    corrected: list[en.Note] | None = None,
) -> dict:
    """One phrase: the search (hinase_toki/song/search.py) over cheap plans and voiced candidates."""
    return se.search_phrase(
        worker, k, notes, beat, o, targets, ears, store, search, budget_s, mos=mos, corrected=corrected
    )


# ---------------------------------------------------------------- workers
_W: dict = {}


def _init(s, seed_box, threads):
    with seed_box.get_lock():
        seed_box.value += 1
        seed = seed_box.value
    _W["worker"] = Worker(s, seed, threads)
    try:
        _W["ears"] = sc.AlignerEars()
    except Exception as e:  # noqa: BLE001  no torch here: timing and pronunciation unknown
        print(f"aligner off: {type(e).__name__}: {e}", flush=True)
        _W["ears"] = None


def _job(args):
    k, ns, beat, o, targets, store_dir, search, budget_s, cns = args
    return k, sing_phrase(
        _W["worker"], k, ns, beat, o, targets, _W["ears"], st.Store(store_dir), search, budget_s, corrected=cns
    )


def _run_jobs(s: sp.Spec, jobs: list, make_worker, ears):
    if make_worker is not None or s.workers <= 1:
        w = make_worker(s, 1) if make_worker else Worker(s, 1)
        e = ears if ears != "auto" else _auto_ears()
        for k, ns, beat, o, targets, store_dir, search, budget_s, cns in jobs:
            yield k, sing_phrase(w, k, ns, beat, o, targets, e, st.Store(store_dir), search, budget_s, corrected=cns)
        return
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    box = ctx.Value("i", 0)
    with ctx.Pool(s.workers, initializer=_init, initargs=(s, box, s.threads)) as pool:
        yield from pool.imap_unordered(_job, sorted(jobs, key=lambda j: -sum(n.beats for n in j[1])))


def _auto_ears():
    try:
        return sc.AlignerEars()
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- assembly
def place(into: np.ndarray, wav: np.ndarray, start_s: float, until_s: float | None = None) -> None:
    """A phrase's audio at its time, trimmed and faded as engine.render does; until_s: where the next phrase
    begins (song seconds), where this one's release ends (engine.end_cut)."""
    head, tail = int((en.PAD - 0.04) * SR), int((en.PAD - 0.28) * SR)
    f1, f2 = int(0.02 * SR), int(0.05 * SR)
    y = np.asarray(wav, np.float32).copy()
    y[:head] = 0
    y[len(y) - tail :] = 0
    y[head : head + f1] *= np.linspace(0, 1, f1)
    y[len(y) - tail - f2 : len(y) - tail] *= np.linspace(1, 0, f2)
    at = int((start_s - en.PAD) * SR)
    if until_s is not None:
        en.end_cut(y, int(until_s * SR) - at)
    a = max(at, 0)
    y = y[a - at :][: len(into) - a]
    into[a : a + len(y)] += y


def _quiet_spans(spans, clarity: list[float]) -> list[list[list[float]]]:
    """Per phrase hard to hear in the mix, its band dip as [time, dB] points."""
    out = []
    for (a, b), c in zip(spans, clarity):
        if c < 0.85:
            d = -2.0 if c < 0.80 else -1.2
            out.append(
                [[round(a - 0.6, 2), 0.0], [round(a - 0.3, 2), d], [round(b + 0.2, 2), d], [round(b + 0.5, 2), 0.0]]
            )
    return out


def _quiet_curve(base: list, dips: list[list[list[float]]]) -> list[list[float]]:
    """mix.quiet points: the song's own curve (base) plus the deepest phrase dip at each time. Dips of neighbouring
    phrases overlap; sorted together as one list their points interleave and the dip between them is lost."""

    def at(points, t, outside=None):  # base holds its ends as mix.mix reads it; a dip is 0 outside
        if not points:
            return 0.0
        return float(np.interp(t, [p[0] for p in points], [p[1] for p in points], left=outside, right=outside))

    times = sorted({float(p[0]) for p in base} | {float(p[0]) for d in dips for p in d})
    return [[t, round(at(base, t) + min([at(d, t, 0.0) for d in dips] + [0.0]), 3)] for t in times]


def _auto_mos(s: sp.Spec | None = None):
    """The phrase MOS, unless the spec turns it off (judge.naturalness false, search.mos off) or torch is missing."""
    from . import natural as nt

    if s is not None and str(s.search.get("mos", "final")).lower() in ("off", "false", "none"):
        return None
    if not nt.wanted(s.judge.get("naturalness", "auto") if s is not None else "auto"):
        return None
    try:
        import certifi
        import os

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # the first use downloads the predictor
    except ImportError:
        pass
    return lambda wav: nt.phrase_mos(wav, SR)


def note_costs(cand: dict) -> list[float]:
    """A candidate's notes' badness with its phrase's naturalness penalty shared out over them, so the choice of
    pieces between candidates weighs how natural each sounds too (score.phrase_bad)."""
    nb = list(cand["note_bad"])
    extra = float(cand["bad"]) - float(sum(nb))
    return [x + extra / len(nb) for x in nb] if nb and extra > 1e-9 else nb


def add_mos(res: dict, store: st.Store, k: int, m: int, mos) -> bool:
    """MOS on the m best candidates of a phrase (once each); their phrase badness and the phrase's choice follow."""
    order = sorted(range(len(res["cands"])), key=lambda c: res["cands"][c]["bad"])[:m]
    changed = False
    for c in order:
        cand = res["cands"][c]
        if cand.get("mos") is None:
            cand["mos"] = float(mos(np.load(store.cand_path(k, cand["id"]))))
            nb = np.array(cand["note_bad"])
            cand["bad"] = sc.phrase_bad(nb, cand["mos"])
            cand["passed"] = sc.passes(nb, cand["bad"])
            changed = True
    if changed:
        res["best"] = min(order, key=lambda c: res["cands"][c]["bad"])
        res["passed"] = res["cands"][res["best"]]["passed"]
    return changed


def build(s: sp.Spec, version: str | None = None, make_worker=None, ears="auto", mos="auto") -> dict:
    from .run import next_version

    if s.midi is None and s.band["source"] != "audio":
        raise SystemExit("cover-run: the spec has no 'midi' for the band (or band.source audio with band.audio)")
    mos = _auto_mos(s) if mos == "auto" else mos
    t0 = time.perf_counter()
    timing: dict[str, float] = {}
    s.work.mkdir(parents=True, exist_ok=True)
    version = version or next_version(s.folder, s.name)
    o = options(s)
    prep = prepare(s, o)
    beat, store = prep.beat, st.Store(s.work / "run")
    timing["prepare"] = round(time.perf_counter() - t0, 1)
    # 2. phrases
    t1 = time.perf_counter()
    fp = voice_fp(s)
    budget_s = s.budget_minutes * 60 * 0.7
    total_len = sum(sum(n.beats for n in ns) for _, ns in prep.segs) or 1.0
    jobs, results, gi, first, learnt, done_before = [], {}, 0, {}, [], []

    def learn(k: int) -> None:
        """What this voice did with phrase k's notes: the corrector's data (add_many skips a source it has)."""
        r = results[k]
        n_sung = len(r["cands"][0]["note_bad"]) if r["cands"] else 0
        X = prep.features[first[k] : first[k] + n_sung]
        base = se.sung_expr(prep.segs[k][1])  # the notes as written: corrections are taken back
        for c in r["cands"]:
            if len(c["note_bad"]) == len(X):
                Xc, Yc = co.candidate_rows(X, c, base)
                if len(Xc):
                    learnt.append((Xc, Yc, f"{s.name}:{k}:{r['key'][:10]}:{c['id']}"))

    from . import parts as pt

    per, warns = pt.resolve(s.parts, prep.notes, beat, o, s.beats_per_bar)
    for w in warns:
        print("parts:", w, flush=True)
    base_o = o
    for k, (start, ns) in enumerate(prep.segs):
        o, seed = en.phrase_options(base_o, per.get(k + 1))
        if seed is not None:
            print(f"parts: phrase {k + 1} seed {seed} ignored here (cover-run searches its own takes)", flush=True)
        first[k] = gi
        cns = prep.corrected[k][1] if prep.corrected else None
        n_sung = sum(n.sung for n in ns)
        tg = None
        if prep.targets is not None:
            tg = [x - (start * beat - en.PAD) for x in prep.targets[gi : gi + n_sung]]
        gi += n_sung
        key = st.key(
            [[n.lyric, n.midi, n.beats, n.expr] for n in ns],
            beat,
            fp,
            vars(o),
            tg,
            s.search,
            [[n.expr] for n in cns] if cns else None,
        )
        old = store.get(k)
        if old and old.get("key") == key:
            results[k] = old
            done_before.append(k)  # a stopped run's phrase: its data still goes in (once)
            continue
        jobs.append((k, ns, beat, o, tg, store.folder, s.search, budget_s * sum(n.beats for n in ns) / total_len, cns))
        results[k] = {"key": key}
    o = base_o  # the song's options again after the per-phrase ones
    for k, r in _run_jobs(s, jobs, make_worker, ears):
        results[k] = {**r, "key": results[k]["key"]}
        store.put(k, results[k])
        learn(k)
        print(
            f"phrase {k + 1}/{len(prep.segs)}: {results[k]['cands'][results[k]['best']]['bad']:.2f} spoiled notes"
            + (" (passed)" if results[k]["passed"] else ""),
            flush=True,
        )
    for k in done_before:
        learn(k)
    if learnt:  # written once, then the next run starts from this one
        prep.corrector["data_after"] = co.add_many(fp, learnt)
        prep.corrector["model_after"] = co.train(fp) is not None
    if mos:
        tm = time.perf_counter()
        for k in range(len(prep.segs)):
            if add_mos(results[k], store, k, int(s.search["m"]), mos):
                store.put(k, results[k])
        timing["naturalness"] = round(time.perf_counter() - tm, 1)
    timing["phrases"] = round(time.perf_counter() - t1, 1)
    # 3. assemble
    t2 = time.perf_counter()
    m = int(s.search["m"])
    n = int((prep.total_beats * beat + 2) * SR)
    takes = {f"r{r}": np.zeros(n, np.float32) for r in range(m)}
    nb_takes: dict[str, list[float]] = {f"r{r}": [] for r in range(m)}
    for k, (start, _) in enumerate(prep.segs):
        res = results[k]
        # the phrase's chosen candidate first (the one the report scores), then the others by badness
        order = [res["best"]] + sorted(
            (c for c in range(len(res["cands"])) if c != res["best"]),
            key=lambda c: (mos is not None and res["cands"][c].get("mos") is None, res["cands"][c]["bad"]),
        )
        nxt = prep.segs[k + 1][0] * beat if k + 1 < len(prep.segs) else None
        for r in range(m):
            c = order[min(r, len(order) - 1)]
            place(takes[f"r{r}"], np.load(store.cand_path(k, res["cands"][c]["id"])), start * beat, nxt)
            nb_takes[f"r{r}"] += note_costs(res["cands"][c])
    sung = jd.sung_notes(prep.notes, beat)
    spans = jd.phrase_spans(prep.notes, beat, o.split, o.max_seconds)
    A = s.assemble
    P = jd.pieces(sung, spans, A["split_rest"])
    nbs = {k: np.array(v) for k, v in nb_takes.items()}
    pick = [
        min(takes, key=lambda r: (float(nbs[r][g].sum()) if len(nbs[r]) == len(sung) else 0.0, r)) for g in P.groups
    ]
    voice = asm.join(takes, P.spans, pick, sung, P.groups, SR, P.cuts)
    tr = jd.track(voice, SR)
    breaths = asm.quiet_breaths(voice, SR, sung, A["breath_under"], tr)
    ends = asm.ease_ends(voice, SR, sung)
    rests = (
        asm.clean_rests(voice, SR, sung, A["release"], A["lead"], A["inner_release"], A["inner_lead"])
        if A["clean_rests"]
        else 0
    )
    mended = asm.declick(voice, SR) if A["declick"] else 0
    voice *= 0.9 / max(1e-9, float(np.abs(voice).max()))
    vocal = s.folder / f"{s.name}_toki_vocal_{version}.wav"
    write_wav(vocal, voice, SR)
    timing["assemble"] = round(time.perf_counter() - t2, 1)
    # 4. mix
    t3 = time.perf_counter()
    mix_s = dict(s.mix)
    L, R, band_info = bd.band(s, s.work, len(voice))
    fir = np.load(s.file(mix_s["band_eq"])) if mix_s.get("band_eq") else None
    stereo, lowered, clear = mx.mix_clear(voice, L, R, mix_s, fir)
    clean = mx.voice_chain(np.pad(voice, (0, max(0, len(L) - len(voice))))[: len(L)])
    mono = stereo.mean(1)

    def phrase_clarity(a: float, b: float) -> float:
        x, y = clean[int(a * SR) : int(b * SR)], mono[int(a * SR) : int(b * SR)]
        return jd.clarity(x, y, SR) if min(len(x), len(y)) > 0.5 * SR else 1.0

    clarity = [phrase_clarity(a, b) for a, b in spans]
    quiet = _quiet_spans(spans, clarity)
    if quiet:
        mix_s["quiet"] = _quiet_curve(sorted(mix_s.get("quiet") or []), quiet)
        stereo, lowered, clear = mx.mix_clear(voice, L, R, mix_s, fir)
    out = s.folder / f"{s.name}_toki_mix_{version}.wav"
    from .master import write as write_stereo

    write_stereo(out, stereo)
    to_mp3(out)
    timing["mix"] = round(time.perf_counter() - t3, 1)
    # 5. report
    best = [results[k]["cands"][results[k]["best"]] for k in range(len(prep.segs))]
    raws = (
        np.array([row for c in best for row in c["raw"]], dtype=float)
        if any(c["raw"] for c in best)
        else np.zeros((0, 7))
    )
    b = sc.badness(raws) if len(raws) else np.zeros((0, 7))
    timing["total"] = round(time.perf_counter() - t0, 1)
    r = {
        "version": version,
        "vocal": str(vocal),
        "mix": str(out.with_suffix(".mp3")),
        "scores": {c: round(float(b[:, i].mean()), 3) for i, c in enumerate(sc.COLS)} if len(b) else {},
        "spoiled_notes": round(float(sum(c["bad"] for c in best)), 2),
        "passed": round(sum(results[k]["passed"] for k in range(len(prep.segs))) / max(1, len(prep.segs)), 3),
        "unfinished": [mmss(start * beat) for k, (start, _) in enumerate(prep.segs) if not results[k]["passed"]],
        "rounds": [results[k].get("rounds", 1) for k in range(len(prep.segs))],
        "score_issues": prep.issues,
        "shifts": prep.shifts,
        "onsets_moved": prep.moved,
        "reference_offset": round(prep.offset, 3),
        "tidy": prep.tidy,
        "corrector": prep.corrector,
        "corrected_won": [results[k].get("corrected_won") for k in range(len(prep.segs))],
        "moves_kept": [results[k].get("moves_kept", 0) for k in range(len(prep.segs))],
        "judge": jd.summary(jd.analyse(voice, SR, sung)),
        "clarity": round(clear, 3),
        "quiet_phrases": len(quiet),
        "band": band_info,
        "breaths_lowered": breaths,
        "ends_eased": ends,
        "rests_cleaned": rests,
        "clicks_mended": mended,
        "timing": timing,
        "budget_used": round(timing["total"] / (s.budget_minutes * 60), 2),
    }
    write_report(s, r)
    return r


def write_report(s: sp.Spec, r: dict) -> None:
    (s.work / f"report_{r['version']}.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    sc_ = ", ".join(f"{k} {v}" for k, v in r["scores"].items())
    lines = [
        f"# {s.name} {r['version']} (cover-run)",
        "",
        f"- Mix: `{r['mix']}`",
        f"- Vocal: `{r['vocal']}`",
        "",
        "## Scores",
        f"- spoiled notes in all: {r['spoiled_notes']}, share of phrases passed: {r['passed']}",
        f"- mean per item (0 fine .. 1 spoiled): {sc_}",
        f"- earlier judge: fault score {r['judge'].get('faults')}, within half a semitone {r['judge'].get('within_half')}",
        f"- phrases not passed: {', '.join(r['unfinished']) or 'none'}",
        "",
        "## Score",
        f"- offset of the original: {r['reference_offset']} s, phrases moved: {r['shifts'] or 'none'}, note starts matched: {r['onsets_moved']}",
    ]
    if r["tidy"]:
        lines.append(f"- score tidied: rests joined {r['tidy']['legato']}, notes lent length {r['tidy']['borrowed']}")
    for i in r["score_issues"][:20]:
        lines.append(
            f"- differs from the original at {mmss(i['at'])}: "
            + ("pitch" if i["kind"] == "pitch" else "singing not in the score")
        )
    c, won = r.get("corrector") or {}, [x for x in r.get("corrected_won") or [] if x is not None]
    lines += [
        "",
        "## Correction and search",
        (
            "- prediction correction: off (data notes " + str(c.get("notes_of_data", 0)) + f", from {co.MIN_NOTES})"
            if c.get("off")
            else f"- prediction correction: of notes {c.get('notes')} cents {c.get('cents')}, breath {c.get('br')}, level {c.get('dyn')}"
        )
        + (f", data notes after this run {c['data_after']}" if c.get("data_after") is not None else ""),
        *([f"- with/without correction: with won in {sum(won)}/{len(won)} phrases"] if won else []),
        f"- rounds (per phrase): {r.get('rounds')}, fixes accepted {sum(r.get('moves_kept') or [])}",
    ]
    lines += [
        "",
        "## Mix",
        f"- clarity (STOI) {r['clarity']}, band lowered in phrases {r['quiet_phrases']}",
        "",
        "## Time",
        f"- {r['timing']} ({int(100 * r['budget_used'])}% of the budget)",
    ]
    text = "\n".join(lines) + "\n"
    (s.work / f"report_{r['version']}.md").write_text(
        _ko.to_ko(text) if hooks.report_lang == "ko" else text, encoding="utf-8"
    )


def main():
    ap = argparse.ArgumentParser(
        prog="toki song run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("spec", type=Path)
    ap.add_argument("--version")
    a = ap.parse_args()
    r = build(sp.load(a.spec), a.version)
    print(f"{r['mix']}\npassed {r['passed']}, spoiled notes {r['spoiled_notes']}, {r['timing']['total']} s")


if __name__ == "__main__":
    main()
