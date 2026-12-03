"""A cover in one command:

    toki song songs/mysong/song.yaml [--listen | --no-listen] [--version v36]

0. tidy      short inner rests joined, short notes lent time, lyrics checked -> cover/score_0.txt
1. arrange   vibrato marked on long notes                          -> cover/score_1.txt
2. takes     the whole song sung with takes.seeds                  -> cover/takes/a<seed>.wav
             (takes.probe: with the probe seeds at the probe steps -> cover/takes/p<seed>.wav, never chosen)
3. habit     each note's slip shared by those takes taken back, notes rough in most of them given less
             breathiness                                           -> cover/score_2.txt
4. again     only the phrases the habit moved or that sound wrong (with a probe: every phrase), with
             takes.again                                           -> cover/takes/b<seed>.wav
5. fix       a phrase still wrong where most takes are wrong the same way: the score mended there (detune,
             breathiness) and the phrase sung once more            -> cover/score_3.txt, cover/takes/f<seed>.wav
   retake    each takes.retake round: the phrases still over `over` faults whose faults are mostly ones new
             seeds can mend; a phrase a round took less than a fifth off is left -> cover/takes/r<n>-<seed>.wav
   every take is measured (judge), heard (listen.here in this process; listen.remote by a host) and, where torch is,
   given a naturalness score (judge.naturalness), and the next round is chosen from that
6. assemble  each piece (a phrase, split at its inner rests) from the take that sings it best
                                                                   -> <name>_toki_vocal_<v>.wav
7. mix       the band (band.source: the MIDI on a soundfont, synthesised, or a recording) and the voice at
             mix.loudness                                          -> <name>_toki_mix_<v>.wav / .mp3
8. report    numbers against the previous version, places to listen to -> cover/report_<v>.md

Takes are kept and sung again only when the score or the voice settings change; what was heard and scored is
kept next to each take.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from . import _ko, hooks
from .._audio import SR, mmss, read_wav, to_mp3, write_wav
from . import _en as en
from . import arrange as ar
from . import assemble as asm
from . import judge as jd
from . import listen as ls
from . import band as bd
from . import harmony_part as hp
from . import mix as mx
from . import natural as nt
from . import score_rules as sr
from . import spec as sp
from . import takes as tk
from . import tidy as td


def next_version(folder: Path, name: str) -> str:
    seen = [
        int(m.group(1)) for f in folder.glob(f"{name}_toki_mix_v*.wav") if (m := re.search(r"_v(\d+)\.wav$", f.name))
    ]
    return f"v{max(seen, default=0) + 1}"


def measured(wav: Path, notes: list[jd.Sung]) -> np.ndarray:
    """judge.analyse rows, kept next to the take (.judge.npy) for as long as the take and its notes stay."""
    key = hashlib.sha1(
        f"{wav.stat().st_size}:{wav.stat().st_mtime_ns}:{[(n.midi, round(n.start, 4)) for n in notes]}".encode()
    ).hexdigest()
    cache = wav.with_suffix(".judge.npz")
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return z["rows"]
    y, sr = read_wav(wav)
    rows = jd.analyse(y, sr, notes)
    np.savez(cache, rows=rows, key=key)
    return rows


def _cache(s: sp.Spec, w: Path, ext: str) -> Path:
    """Next to a take; for anything else (the final vocal) in cover/."""
    return w.with_suffix(ext) if w.parent == s.work / "takes" else s.work / f"{w.stem}{ext}"


def hear(
    s: sp.Spec, wavs: dict[str, Path], segs: list, texts: list[str], sang: dict[str, set | None] | None = None
) -> dict:
    """Letters misheard per phrase and take, kept next to each take (.heard.json) for as long as it and the
    phrase times stay. listen.here: written down in this process, else by the host's hooks.hear_remote."""
    sang = sang or {}
    out, todo = {}, {}
    for k, w in wavs.items():
        only = sang.get(k)
        key = hashlib.sha1(
            json.dumps(
                [
                    w.stat().st_size,
                    w.stat().st_mtime_ns,
                    segs,
                    texts,
                    s.listen["model"],
                    sorted(only) if only is not None else None,
                ]
            ).encode()
        ).hexdigest()
        cache = _cache(s, w, ".heard.json")
        if cache.exists() and (c := json.loads(cache.read_text(encoding="utf-8"))).get("key") == key:
            out[k] = c["scored"]
        else:
            todo[k] = (w, cache, key)
    if not todo:
        return out
    if s.listen.get("here"):
        heard = ls.transcribe_here({k: v[0] for k, v in todo.items()}, segs, s.listen["model"], sang)
        scored = ls.score(heard, texts)
    else:
        if hooks.hear_remote is None:
            raise RuntimeError("listen.here is off and no host hears the takes (hinase_toki.song.hooks.hear_remote)")
        scored = hooks.hear_remote(s, {k: v[0] for k, v in todo.items()}, segs, texts, sang)
    for k, (w, cache, key) in todo.items():
        if k in scored:
            out[k] = scored[k]
            cache.write_text(json.dumps({"key": key, "scored": scored[k]}, ensure_ascii=False), encoding="utf-8")
    return out


def naturalness(s: sp.Spec, wavs: dict[str, Path], segs: list, sang: dict[str, set | None]) -> dict:
    """Each phrase's predicted MOS per take, kept next to the take (.mos.json)."""
    out, todo = {}, {}
    for k, w in wavs.items():
        only = sang.get(k)
        key = hashlib.sha1(
            json.dumps(
                [
                    w.stat().st_size,
                    w.stat().st_mtime_ns,
                    segs,
                    s.judge["model"],
                    sorted(only) if only is not None else None,
                ]
            ).encode()
        ).hexdigest()
        cache = _cache(s, w, ".mos.json")
        if cache.exists() and (c := json.loads(cache.read_text(encoding="utf-8"))).get("key") == key:
            out[k] = c["mos"]
        else:
            todo[k] = (w, cache, key)
    if todo:
        got = nt.phrases({k: v[0] for k, v in todo.items()}, segs, sang, s.judge["model"])
        for k, (w, cache, key) in todo.items():
            out[k] = got[k]
            cache.write_text(json.dumps({"key": key, "mos": got[k]}), encoding="utf-8")
    return out


def moved_notes(before: list[en.Note], after: list[en.Note]) -> list[int]:
    """Sung notes (judge.sung_notes order) whose cents or breathiness the habit changed."""
    sung = lambda ns: [x for x in ns if x.sung]  # noqa: E731
    return [
        i
        for i, (x, y) in enumerate(zip(sung(before), sung(after)))
        if x.expr.get("cents") != y.expr.get("cents") or x.expr.get("br") != y.expr.get("br")
    ]


def _parts(s: sp.Spec) -> dict:
    """tk.sing's parts argument, only when the song has parts."""
    return {"parts": (s.parts, s.beats_per_bar)} if s.parts else {}


def reader(s: sp.Spec):
    """Lyric -> phonemes with the singing voice's dictionary."""
    d = sp.model_dir(s.voice["timbre"])
    f = d / "acoustic" / "dictionary-ja.txt" if d else None
    if f is None or not f.exists():  # the voice is not here: the package's Japanese dictionary
        f = Path(__file__).resolve().parents[1] / "data" / "dictionary-ja.txt"
    dic = en.read_dictionary(f)
    return lambda text, prev="a": en.kana_phonemes(dic, text, prev)


def _style(s: sp.Spec, score: Path, beat: float) -> dict | None:
    """The score with hinase_toki/song/style.py's expression (None when the spec turns it off)."""
    if not (s.style.get("push") or s.style.get("follow")):
        return None
    from . import style as sy
    from . import reference as rf

    notes = en.read_score(score)
    ref = rf.vocal(s) if s.style.get("follow") else None
    info = sy.apply(notes, beat, ref, bool(s.style.get("push")), fit_min=float(s.style.get("follow_fit") or 0))
    return {**info, "notes": notes}


def build(s: sp.Spec, listen: bool | None = None, version: str | None = None) -> dict:
    s.work.mkdir(parents=True, exist_ok=True)
    version = version or next_version(s.folder, s.name)
    beat = s.beat
    A, t = s.assemble, s.takes
    # 0. tidy
    score0, tidied = s.score, None
    if s.tidy is not None:
        read, notes0 = reader(s), en.read_score(s.score)
        problems = td.check(notes0, read, td.note_lines(s.score))
        if problems:
            raise SystemExit(f"{s.score}: lyrics the voice cannot sing:\n" + "\n".join(problems))
        notes0, tidied = td.tidy(notes0, beat, read, s.tidy["legato"], s.tidy["borrow"])
        score0 = s.work / "score_0.txt"
        en.write_score(score0, notes0)
        print(
            f"tidy: {tidied['legato']} short rests joined, {tidied['borrowed']} notes lent time, "
            f"{len(tidied['short'])} still short",
            flush=True,
        )
    # 0b. style (hinase_toki/song/style.py): the push, and the reference vocal's scoops and levels
    styled = _style(s, score0, beat)
    if styled:
        score0 = s.work / "score_0s.txt"
        en.write_score(score0, styled["notes"])
        print("style:", {k: v for k, v in styled.items() if k != "notes"}, flush=True)
    # 0c. score rules (hinase_toki/song/score_rules.py): っ back from the lyrics, devoiced morae whispered, long notes on pitch
    # and level
    notes_r = en.read_score(score0)
    rules = sr.apply(notes_r, beat, reader(s), s.arrange, s.lyrics)
    if rules:
        score0 = s.work / "score_0r.txt"
        en.write_score(score0, notes_r)
        print("score rules:", rules, flush=True)
    # 1. arrange
    score1 = s.work / "score_1.txt"
    info = ar.prepare(score0, score1, s.tempo, s.arrange)
    print(f"arrange: {info['notes']} notes, vibrato on {info['vibrato_notes']}", flush=True)
    # 2. whole takes (with a probe: cheap ones, only to find the habit)
    probe, timing = t.get("probe"), {}
    notes1 = en.read_score(score1)
    sung = jd.sung_notes(notes1, beat)
    clock = time.perf_counter()
    if probe:
        got = tk.sing(
            {**s.voice, "steps": probe["steps"]},
            score1,
            s.tempo,
            s.work / "takes",
            probe["seeds"],
            t["jobs"],
            t["threads"],
            tag="p",
            **_parts(s),
        )
        found = {f"p{k}": measured(w, sung) for k, w in got.items()}
        rows, wavs = {}, {}
    else:
        got = tk.sing(
            s.voice, score1, s.tempo, s.work / "takes", t["seeds"], t["jobs"], t["threads"], tag="a", **_parts(s)
        )
        rows = {f"a{k}": measured(w, sung) for k, w in got.items()}
        wavs = {f"a{k}": w for k, w in got.items()}
        found = rows
    timing["probe" if probe else "takes"] = round(time.perf_counter() - clock, 1)
    have: dict[str, set | None] = {k: None for k in wavs}
    origin = {k: 1 for k in wavs}  # the score each take was sung from (1, 2, 3)
    # 3. habit
    notes2 = en.read_score(score1)
    moved = ar.correct(notes2, jd.habit(list(found.values())), s.arrange["habit_over"], s.arrange["habit_gain"])
    smoothed = ar.smooth_rough(notes2, list(found.values()), s.arrange["rough_br"], s.arrange["rough_share"])
    score2 = s.work / "score_2.txt"
    en.write_score(score2, notes2)
    print(f"habit: {moved} notes given a small detune, {smoothed} rough ones less breathiness", flush=True)
    spans = jd.phrase_spans(notes2, beat)
    P = jd.pieces(sung, spans, A["split_rest"])
    segs, texts = ls.phrases_text(sung, spans)
    listening = listen if listen is not None else s.listen["on"]
    nat_on, nat_note = nt.wanted(s.judge["naturalness"]), None
    heard, natural = {}, {}
    sung_phrases = 0 if probe else len(spans) * len(got)  # full-quality phrases; the probe's are counted apart
    probe_phrases = len(spans) * len(got) if probe else 0

    listen_note = None

    def measure(new: dict[str, Path]):
        nonlocal nat_on, nat_note, listening, listen_note
        if listening:
            try:
                heard.update(hear(s, new, segs, texts, have))
            except Exception as e:  # as the predictor: a help, not a reason to stop
                if not s.listen.get("here"):
                    raise
                listening, listen_note = False, f"{type(e).__name__}: {str(e)[:160]}"
                heard.clear()
                print(f"listening off: {listen_note}", flush=True)
        if nat_on:
            try:
                natural.update(naturalness(s, new, segs, have))
            except Exception as e:  # the predictor is a help, never a reason to stop
                nat_on, nat_note = False, f"{type(e).__name__}: {str(e)[:160]}"
                natural.clear()
                print(f"naturalness off: {nat_note}", flush=True)

    def choice():
        mh = {k: v["phrases"] for k, v in heard.items()} or None
        base, pick = asm.choose(
            rows,
            P.groups,
            mh,
            A["margin"],
            A["listen_weight"],
            A["rough"],
            have,
            P.owner,
            natural or None,
            A["naturalness_weight"],
            A["listen_floor"],
        )
        return base, pick, mh

    stuck: set[int] = set()
    kept: set[int] = set()  # wrong the same way in every seed, nothing to mend in the score
    group = {p: [i for j, g in enumerate(P.groups) if P.owner[j] == p for i in g] for p in range(len(spans))}
    since = np.ones(len(sung), int)  # the score each note took its present form in
    since[moved_notes(notes1, notes2)] = 2

    def took(p: int, level: int) -> list[str]:
        """The takes that sang phrase p from score `level` or later (what can judge a note of that form)."""
        return [k for k in rows if origin[k] >= level and asm._sang(have, k, p)]

    def split(p: int) -> tuple[set[int], set[int]]:
        systematic, random = set(), set()
        for level in sorted({int(since[i]) for i in group[p]}):
            g = [i for i in group[p] if since[i] == level]
            a, b = asm.classify({k: rows[k] for k in took(p, level)}, g, have, p, t["share"], A["rough"])
            systematic, random = systematic | a, random | b
        return systematic, random

    def faults_now() -> dict[int, float]:
        """Each phrase's faults in the pieces chosen for it (what is measured, not what a recogniser guessed:
        on a fast song it mishears every phrase and would have them all sung again)."""
        _, pick, _ = choice()
        per: dict[int, float] = {}
        for j, c in enumerate(asm.costs(rows, P.groups, pick, None, 0, A["rough"], P.owner)):
            per[P.owner[j]] = per.get(P.owner[j], 0) + c
        return per

    def over() -> list[int]:
        return sorted(p for p, c in faults_now().items() if c > t["retake"]["over"])

    def wrong() -> list[int]:
        """Phrases still over takes.retake.over faults that new seeds can still help: not stuck, and at least
        half of their faults on notes most takes get right (the rest are kept for a listen)."""
        _, pick, _ = choice()
        out = []
        kept.clear()
        for p in over():
            if p in stuck:
                continue
            if asm.random_share(rows, P.groups, P.owner, pick, p, split(p)[0], A["rough"]) < 0.5:
                kept.add(p)
            else:
                out.append(p)
        return out

    def retake(seeds: list[int], score: Path, tag: str, todo: list[int], level: int = 2):
        nonlocal sung_phrases
        whole = len(todo) == len(spans)
        got = tk.sing(
            s.voice,
            score,
            s.tempo,
            s.work / "takes",
            seeds,
            t["jobs"],
            t["threads"],
            tag=tag,
            phrases=None if whole else [p + 1 for p in todo],
            **_parts(s),
        )
        new = {f"{tag}{k}": w for k, w in got.items()}
        for k, w in new.items():
            rows[k] = measured(w, sung)
            have[k] = None if whole else set(todo)
            origin[k] = level
        wavs.update(new)
        sung_phrases += len(todo) * len(seeds)
        measure(new)

    clock = time.perf_counter()
    if wavs:
        measure(dict(wavs))
        timing["takes"] = round(timing["takes"] + time.perf_counter() - clock, 1)
    # 4. the phrases the habit moved or that sound wrong (after a probe: all of them), sung again from score_2
    rounds = []
    if t["again"]:
        clock = time.perf_counter()
        if probe:
            todo = list(range(len(spans)))
        else:
            todo = sorted(
                {P.owner[j] for j, g in enumerate(P.groups) for i in moved_notes(notes1, notes2) if i in g}
                | set(wrong())
            )
        if todo:
            retake(t["again"], score2, "b", todo)
        rounds.append({"round": "again", "phrases": [p + 1 for p in todo], "seeds": t["again"] if todo else []})
        timing["again"] = round(time.perf_counter() - clock, 1)
    # 5. a fault every seed shares is mended in the score and the phrase sung once more; the rest get new seeds
    score_now, fixed = score2, []
    clock = time.perf_counter()
    notes3 = en.read_score(score2)
    offsets = np.full(len(sung), np.nan)
    for p in over():
        systematic, _ = split(p)
        for i in sorted(systematic):
            ks = took(p, int(since[i]))
            if np.mean([jd.pitch_fault(rows[k])[i] for k in ks]) >= t["share"] - 1e-9:
                offsets[i] = float(np.nanmedian([rows[k][i, 1] for k in ks]))
            elif np.mean([jd.rough_fault(rows[k])[i] for k in ks]) >= t["share"] - 1e-9:
                ar.smooth_rough(notes3, [rows[k] for k in ks], s.arrange["rough_br"], t["share"], only={i})
    ar.correct(notes3, offsets, s.arrange["habit_over"], s.arrange["habit_gain"])
    changed = moved_notes(notes2, notes3)
    fixed = [p for p in range(len(spans)) if set(changed) & set(group[p])]
    if fixed:
        seeds = (t["again"] or t["seeds"])[:1]
        score_now = s.work / "score_3.txt"
        en.write_score(score_now, notes3)
        since[changed] = 3
        print(f"fix: phrases {[p + 1 for p in fixed]} mended in the score, sung once more", flush=True)
        retake(seeds, score_now, "f", fixed, level=3)
        rounds.append({"round": "fix", "phrases": [p + 1 for p in fixed], "seeds": seeds})
        timing["fix"] = round(time.perf_counter() - clock, 1)
    for r in range(1, int(t["retake"]["rounds"]) + 1):
        todo = wrong()
        if not todo or not t["retake"]["seeds"]:
            break
        clock = time.perf_counter()
        seeds = [100 * r + i for i in range(1, int(t["retake"]["seeds"]) + 1)]
        print(f"retake {r}: phrases {[p + 1 for p in todo]} with seeds {seeds}", flush=True)
        before = asm.best_faults(rows, P.groups, P.owner, have, A["rough"])
        retake(seeds, score_now, f"r{r}-", todo, level=3 if fixed else 2)
        after = asm.best_faults(rows, P.groups, P.owner, have, A["rough"])
        stuck.update(p for p in todo if asm.stuck(before[p], after[p]))  # new seeds hardly help: leave it
        rounds.append({"round": r, "phrases": [p + 1 for p in todo], "seeds": seeds})
        timing[f"retake{r}"] = round(time.perf_counter() - clock, 1)
    wrong()  # what is left wrong the same way in every take
    # 6. assemble
    base, pick, misheard = choice()
    audio = {k: read_wav(w)[0] for k, w in wavs.items()}
    voice = asm.join(
        audio, P.spans, pick, sung, P.groups, SR, P.cuts, lambda k, j: have[k] is None or P.owner[j] in have[k]
    )
    tr = jd.track(voice, SR)
    breaths = asm.quiet_breaths(voice, SR, sung, A["breath_under"], tr)
    ends = asm.ease_ends(voice, SR, sung)
    rests = (
        asm.clean_rests(voice, SR, sung, A["release"], A["lead"], A["inner_release"], A["inner_lead"])
        if A["clean_rests"]
        else 0
    )
    mended = asm.declick(voice, SR) if A["declick"] else 0
    post_info = None
    if A.get("post"):  # 6b. a clean note from another take where this one is rough,
        from . import post as po  # softened attacks, breaths from the whole takes, a small booth

        whole = {k: audio[k] for k in audio if have[k] is None}
        voice, _, post_info = po.process(voice, SR, sung, audio, whole)
        voice = np.asarray(voice, np.float32)
        print(
            f"post: {len(post_info.get('spliced', []))} notes spliced, faults {post_info['before']['faults']} -> "
            f"{post_info['after']['faults']}, {len(post_info.get('breaths', []))} breaths",
            flush=True,
        )
    voice *= 0.9 / max(1e-9, float(np.abs(voice).max()))
    vocal = s.folder / f"{s.name}_toki_vocal_{version}.wav"
    write_wav(vocal, voice, SR)
    final_rows = jd.analyse(voice, SR, sung)
    final_heard = final_mos = None
    if listening and s.listen.get("here"):
        try:
            final_heard = hear(s, {"final": vocal}, segs, texts)["final"]
        except Exception as e:
            listen_note = f"{type(e).__name__}: {str(e)[:160]}"
    if nat_on:
        try:
            final_mos = naturalness(s, {"final": vocal}, segs, {})["final"]
        except Exception as e:
            nat_note = f"{type(e).__name__}: {str(e)[:160]}"
    # 7. mix
    m = s.mix
    if s.midi is None and s.band["source"] != "audio":
        raise SystemExit("mix: the spec has no 'midi' for the band")
    L, R, band_info = bd.band(s, s.work, len(voice))
    fir = np.load(s.file(m["band_eq"])) if m.get("band_eq") else None
    sung_voice = mx.polish(voice) if m.get("tame") else voice
    harm_wav, harm_info = hp.sing(s, score0, (L + R) / 2, SR)  # 7a. the harmony under the choruses
    band_info.update(harm_info)
    if harm_wav is not None:
        sung_voice = mx.with_harmony(sung_voice, read_wav(harm_wav)[0], float(s.harmony["db"]))
        print(f"harmony: {harm_info['harmony_phrases']} phrases, {harm_info['harmony_notes']} notes", flush=True)
    st, lowered, clear = mx.mix_clear(sung_voice, L, R, m, fir)
    band_info["lowered_db"] = lowered
    out = s.folder / f"{s.name}_toki_mix_{version}.wav"
    from .master import write as write_stereo

    write_stereo(out, st)
    to_mp3(out)
    # 8. report
    tr2 = jd.track(voice, SR)
    phrase_pick = [sorted({pick[j] for j in range(len(pick)) if P.owner[j] == p}) for p in range(len(spans))]
    result = {
        "version": version,
        "vocal": str(vocal),
        "mix": str(out.with_suffix(".mp3")),
        "base": base,
        "phrases_from_other_takes": sum(any(k != base for k in ks) for ks in phrase_pick),
        "phrases": len(spans),
        "spans": [[round(a, 3), round(b, 3)] for a, b in spans],
        "pieces": len(P.spans),
        "pieces_from_other_takes": sum(k != base for k in pick),
        "pick": pick,
        "takes": {k: round(jd.faults(r), 1) for k, r in rows.items() if have[k] is None},
        "probe": {k: round(jd.faults(r), 1) for k, r in found.items()} if probe else None,
        "fixed": [p + 1 for p in fixed],
        "kept": sorted(p + 1 for p in kept if p not in fixed),
        "timing": timing,
        "retakes": rounds,
        "sung_phrases": sung_phrases,
        "whole_takes_equal": round(sung_phrases / max(1, len(spans)), 1),
        "probe_phrases": probe_phrases,
        "probe_steps": probe["steps"] if probe else None,
        "notes": jd.summary(final_rows),
        "manner": jd.manner(voice, SR, sung, tr2),
        "breaths": jd.breaths(voice, SR, sung, tr2),
        "breaths_lowered": breaths,
        "ends_eased": ends,
        "clicks": jd.clicks(voice, SR),
        "rests_cleaned": rests,
        "clicks_mended": mended,
        "clarity": round(clear, 3),
        "tidy": tidied,
        "habit_notes": moved,
        "rough_notes_smoothed": smoothed,
        "misheard": {k: v["misheard"] for k, v in heard.items() if have.get(k) is None} if heard else None,
        "final_misheard": final_heard["misheard"] if final_heard else None,
        "naturalness": nt.mean(final_mos) if final_mos else None,
        "naturalness_takes": {k: nt.mean(v) for k, v in natural.items() if have.get(k) is None} or None,
        "naturalness_note": nat_note,
        "listen_note": listen_note,
        "band": band_info,
        "rules": rules,
        "post": post_info and {k: post_info[k] for k in ("before", "after")},
        "listen_here": listen_here(final_rows, P, spans, pick, misheard, final_mos, kept - set(fixed)),
    }
    write_report(s, result)
    return result


def listen_here(rows, P, spans, pick, misheard, mos=None, first=()) -> list[dict]:
    """The phrases most worth a listen: first the ones wrong the same way in every take (`first`), then the
    most faults in the final voice (and what was misheard there, how natural it sounds)."""
    items = []
    for p, (a, b) in enumerate(spans):
        js = [j for j in range(len(P.groups)) if P.owner[j] == p]
        f = sum(jd.faults(rows, P.groups[j]) for j in js)
        got = [
            misheard[pick[j]][p] for j in js if misheard and pick[j] in misheard and misheard[pick[j]][p] is not None
        ]
        mh = max(got) if got else None
        m = mos[p] if mos else None
        items.append(
            {
                "at": mmss(a),
                "phrase": p + 1,
                "faults": round(f, 1),
                "misheard": mh,
                "mos": m,
                "every_take": p in first,
                "score": f + 4 * (mh or 0) + (max(0.0, 3.5 - m) if m is not None else 0),
            }
        )
    items = [i for i in items if i["score"] > 0 or i["every_take"]]
    return [
        {k: v for k, v in i.items() if k != "score"}
        for i in sorted(items, key=lambda i: (not i["every_take"], -i["score"]))[:6]
    ]


def previous_reports(work: Path, version: str) -> list[Path]:
    """The other versions' reports, oldest first: numbered ones (v36) by number, any other name (vfinal) before them."""

    def num(p: Path) -> int:
        m = re.fullmatch(r"report_v(\d+)", p.stem)
        return int(m.group(1)) if m else -1

    return sorted(
        (p for p in work.glob("report_v*.json") if p.stem != f"report_{version}"),
        key=lambda p: (num(p), p.stat().st_mtime),
    )


def write_report(s: sp.Spec, r: dict) -> Path:
    prev = previous_reports(s.work, r["version"])
    old = json.loads(prev[-1].read_text(encoding="utf-8")) if prev else None
    (s.work / f"report_{r['version']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    n, o = r["notes"], (old or {}).get("notes", {})
    vs = lambda k, x: f"{x}" + (f" (before {o[k]})" if k in o and o[k] != x else "")  # noqa: E731
    lines = [
        f"# {s.name} {r['version']}",
        "",
        f"- Mix: `{r['mix']}`",
        f"- Vocal: `{r['vocal']}`",
        "",
        "## Notes",
        f"- within half a semitone: {vs('within_half', n['within_half'])}, within 0.3 semitone: {vs('within_third', n['within_third'])}",
        f"- weak notes {vs('unvoiced', n['unvoiced'])}, quiet notes {vs('quiet', n['quiet'])}, rough notes {vs('rough', n['rough'])}, fault score {vs('faults', n['faults'])}",
        f"- movement of long notes (10/50/90%, cents) {r['manner']['movement']}, vibrato {r['manner']['vibrato']}",
        f"- breath sounds (dB against the voice) typical {r['breaths']['median_db']}, loudest {r['breaths']['loudest_db']}",
        f"- clicks {r['clicks']}, hasty ends eased {r['ends_eased']} places, breaths lowered {r['breaths_lowered']} places",
        f"- rests cleaned {r.get('rests_cleaned', 0)} places, clicks mended {r.get('clicks_mended', 0)} places",
        *(
            [
                f"- score tidied: rests joined {r['tidy']['legato']}, notes lent length {r['tidy']['borrowed']}, short notes left "
                + (", ".join(mmss(x) for x in r["tidy"]["short"]) or "none")
            ]
            if r.get("tidy")
            else []
        ),
        "",
        "## Choosing",
        f"- base take {r['base']}, phrases from other takes {r['phrases_from_other_takes']}/{r['phrases']}"
        + (f", pieces {r['pieces_from_other_takes']}/{r['pieces']}" if r.get("pieces") else ""),
        f"- fault score per take: {r['takes']}",
        f"- pitch habit corrected: notes {r['habit_notes']}"
        + (
            f", rough notes made less breathy: notes {r['rough_notes_smoothed']}"
            if r.get("rough_notes_smoothed")
            else ""
        ),
    ]
    if r.get("probe"):
        lines.append(f"- probe takes (to find the habit, never chosen) fault score: {r['probe']}")
    for d in r.get("retakes") or []:
        name = {"again": "again after the habit", "fix": "again after the score fix"}.get(
            d["round"], f"retake {d['round']}"
        )
        lines.append(f"- {name}: phrases {d['phrases'] or 'none'}" + (f", seeds {d['seeds']}" if d["seeds"] else ""))
    if r.get("sung_phrases") is not None:
        lines.append(
            f"- phrases sung {r['sung_phrases']} ({r['whole_takes_equal']} times the whole song)"
            + (
                f", before {old['whole_takes_equal']}"
                if old and old.get("whole_takes_equal") not in (None, r["whole_takes_equal"])
                else ""
            )
            + (
                f", probe phrases apart {r['probe_phrases']} (steps {r['probe_steps']})"
                if r.get("probe_phrases")
                else ""
            )
        )
    if r.get("kept"):
        lines.append(f"- the same fault in every take (not sung again): phrases {r['kept']}")
    if r.get("timing"):
        names = {"probe": "probe", "takes": "takes", "again": "again", "fix": "fix"}
        lines.append(
            "- time taken: "
            + ", ".join(f"{names.get(k, k.replace('retake', 'retake '))} {v:.0f} s" for k, v in r["timing"].items())
        )
    b = r.get("band") or {}
    lines += [
        "",
        "## Mix",
        f"- clarity (STOI) {r['clarity']}"
        + (f" (before {old['clarity']})" if old and old.get("clarity") != r["clarity"] else ""),
    ]
    if b:
        lines.append(
            f"- band: {b.get('source')}"
            + (f" ({b['note']})" if b.get("note") else "")
            + (f", placed at {b['offset']:+.3f} s" if b.get("offset") is not None else "")
            + (f", drift at most {b['drift_ms']} ms" if b.get("drift_ms") is not None else "")
            + (f", lowered for the voice by {b['lowered_db']} dB" if b.get("lowered_db") else "")
        )
    if r.get("naturalness") is not None or r.get("naturalness_note"):
        lines += ["", "## Naturalness (SingMOS)"]
        if r.get("naturalness") is not None:
            prev = old.get("naturalness") if old else None
            lines.append(
                f"- final vocal mean {r['naturalness']}"
                + (f" (before {prev})" if prev not in (None, r["naturalness"]) else "")
            )
        if r.get("naturalness_takes"):
            lines.append(f"- per take: {r['naturalness_takes']}")
        if r.get("naturalness_note"):
            lines.append(f"- off: {r['naturalness_note']}")
    if r.get("listen_note"):
        lines += ["", "## Transcription (Whisper)", f"- off: {r['listen_note']}"]
    if r["misheard"]:
        lines += [
            "",
            "## Transcription (Whisper)",
            f"- letters misheard per take: { {k: f'{v:.1%}' for k, v in r['misheard'].items()} }",
        ]
        if r.get("final_misheard") is not None:
            prev = old.get("final_misheard") if old else None
            lines.append(
                f"- final vocal: {r['final_misheard']:.1%}"
                + (f" (before {prev:.1%})" if prev not in (None, r["final_misheard"]) else "")
            )
    lines += ["", "## Places to listen to"] + [
        f"- {i['at']}: "
        + ("the same fault in every take, " if i.get("every_take") else "")
        + f"fault score {i['faults']}"
        + (f", letters misheard {i['misheard']:.0%}" if i.get("misheard") is not None else "")
        + (f", MOS {i['mos']}" if i.get("mos") is not None else "")
        for i in r["listen_here"]
    ]
    p = s.work / f"report_{r['version']}.md"
    text = "\n".join(lines) + "\n"
    p.write_text(_ko.to_ko(text) if hooks.report_lang == "ko" else text, encoding="utf-8")
    print(p.read_text(encoding="utf-8"), flush=True)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--listen", action="store_true", help="have Whisper write the takes down (listen.on)")
    g.add_argument("--no-listen", action="store_true")
    ap.add_argument("--version", help="output version, e.g. v36 (default: the next free one)")
    a = ap.parse_args()
    build(sp.load(a.spec), True if a.listen else False if a.no_listen else None, a.version)


if __name__ == "__main__":
    main()
