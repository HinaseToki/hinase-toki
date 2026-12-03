"""The one-run cover's mix and report: phrases placed, the band made quiet, MOS, the report."""

from __future__ import annotations
from . import _ko, hooks
import json
import numpy as np
from .._audio import SR, mmss
from . import _en as en
from . import corrector as co
from . import score as sc
from . import spec as sp
from . import state as st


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
