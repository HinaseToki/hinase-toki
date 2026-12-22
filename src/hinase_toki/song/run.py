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

from typing import Any

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .._audio import SR, read_wav, write_wav
from .._audio import to_mp3  # noqa: F401  (the mix stage calls run.to_mp3, which a test or host may replace)
from . import _en as en
from . import arrange as ar
from . import assemble as asm
from . import judge as jd
from . import listen as ls
from . import natural as nt
from . import spec as sp
from . import takes as tk


def reader(s: sp.Spec):
    """Lyric -> phonemes with the singing voice's dictionary."""
    d = sp.model_dir(s.voice["timbre"])
    f = d / "acoustic" / "dictionary-ja.txt" if d else None
    if f is None or not f.exists():  # the voice is not here: the package's Japanese dictionary
        f = Path(__file__).resolve().parents[1] / "data" / "dictionary-ja.txt"
    dic = en.read_dictionary(f)
    return lambda text, prev="a": en.kana_phonemes(dic, text, prev)


def voice_name(s: sp.Spec) -> str:
    """The name of the song's voice: its toki.json's, else its folder's ("" when it is nowhere)."""
    d = sp.model_dir(s.voice["timbre"])
    if d is None:
        return ""
    try:
        return str(json.loads((d / "toki.json").read_text(encoding="utf-8")).get("name", d.name))
    except (OSError, ValueError):
        return d.name


def too_high(s: sp.Spec, notes: list) -> str | None:
    """One line when the score has notes the song's voice does not hold its pitch on (Toki 1.5 from C6)."""
    from .. import _limits

    name = voice_name(s)
    high = _limits.too_high(name, [n.midi for n in notes if n.lyric not in ("", "AP")])
    if not high:
        return None
    return (
        f"{high['notes']} notes at {high['from']} or above (the highest {high['highest']}): {name} loses its pitch "
        "there (voice: {timbre: latest} holds it higher)"
    )


def build(s: sp.Spec, listen: bool | None = None, version: str | None = None) -> dict:
    lacking = s.missing()
    if lacking:  # before a take is sung
        raise SystemExit(f"{s.path}: " + "; ".join(lacking))
    s.work.mkdir(parents=True, exist_ok=True)
    version = version or next_version(s.folder, s.name)
    beat = s.beat
    A, t = s.assemble, s.takes
    score0, score1, tidied, rules = prepare_scores(s, beat)
    # 2. whole takes (with a probe: cheap ones, only to find the habit)
    probe, timing = t.get("probe"), {}
    notes1 = en.read_score(score1)
    high = too_high(s, notes1)
    if high:
        print(high, flush=True)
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
    spans = jd.phrase_spans(notes2, beat, breaths=s.voice["breaths"])  # as the takes number them
    P = jd.pieces(sung, spans, A["split_rest"])
    segs, texts = ls.phrases_text(sung, spans)
    listening = listen if listen is not None else s.listen["enabled"]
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
        systematic: set[Any] = set()
        random: set[Any] = set()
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
        audio,
        P.spans,
        pick,
        sung,
        P.groups,
        SR,
        P.cuts,
        lambda k, j: have[k] is None or P.owner[j] in have[k],  # type: ignore[operator]  # moved code: the value is set on this path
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
        voice, _, post_info = po.process(voice, SR, sung, audio, whole, po.chosen(A["post"]))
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
    return _mix_and_report(
        s,
        voice=voice,
        score0=score0,
        version=version,
        pick=pick,
        spans=spans,
        P=P,
        base=base,
        timing=timing,
        rounds=rounds,
        sung_phrases=sung_phrases,
        probe_phrases=probe_phrases,
        breaths=breaths,
        ends=ends,
        rests=rests,
        mended=mended,
        tidied=tidied,
        moved=moved,
        smoothed=smoothed,
        nat_note=nat_note,
        listen_note=listen_note,
        rules=rules,
        vocal=vocal,
        probe=probe,
        final_rows=final_rows,
        sung=sung,
        heard=heard,
        final_heard=final_heard,
        final_mos=final_mos,
        post_info=post_info,
        misheard=misheard,
        fixed=fixed,
        kept=kept,
        rows=rows,
        have=have,
        found=found,
        natural=natural,
    )


from ._run_steps import _cache, hear, measured, moved_notes, naturalness, next_version  # noqa: E402,F401  (moved; the names stay)


from ._run_report import listen_here, previous_reports, write_report  # noqa: E402,F401  (moved; the names stay)
from ._run_finish import _mix_and_report  # noqa: E402,F401  (moved; the names stay)


from ._run_prepare import _parts, _style, prepare_scores  # noqa: E402,F401  (moved; the names stay)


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
