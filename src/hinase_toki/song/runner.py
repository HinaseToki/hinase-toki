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

from typing import Any


import argparse
import time
from pathlib import Path

import numpy as np

from .._audio import SR, mmss, to_mp3, write_wav
from . import _en as en
from . import assemble as asm
from . import band as bd
from . import corrector as co
from . import judge as jd
from . import mix as mx
from . import search as se
from . import score as sc
from . import spec as sp
from . import state as st


def reader(s: sp.Spec):
    from .run import reader as r

    return r(s)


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
    jobs: list[Any] = []
    results: dict[Any, Any] = {}
    gi = 0
    first: dict[Any, Any] = {}
    learnt: list[Any] = []
    done_before: list[Any] = []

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
    fir = np.load(s.file(mix_s["band_eq"])) if mix_s.get("band_eq") else None  # type: ignore[arg-type]  # moved code: the value is set on this path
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


from ._runner_mix import _auto_mos, _quiet_curve, _quiet_spans, add_mos, note_costs, place, write_report  # noqa: E402,F401  (moved; the names stay)
from ._runner_prepare import Prepared, Worker, not_aligned, options, prepare, scored, sung_of, voice_fp  # noqa: E402,F401  (moved; the names stay)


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
