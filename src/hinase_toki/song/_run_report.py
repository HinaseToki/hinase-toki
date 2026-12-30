"""The cover's report: places to listen to, the markdown next to the mix."""

from __future__ import annotations
import json
import re
from pathlib import Path
from . import _ko, hooks
from .._audio import mmss
from . import judge as jd
from . import spec as sp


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
    items = [i for i in items if i["score"] > 0 or i["every_take"]]  # type: ignore[operator]  # moved code: the value is set on this path
    return [
        {k: v for k, v in i.items() if k != "score"}
        for i in sorted(items, key=lambda i: (not i["every_take"], -i["score"]))[:6]  # type: ignore[operator]  # moved code: the value is set on this path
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
        f"- clarity (STOI) {r['clarity'] if r['clarity'] is not None else 'not measured (too little is sung)'}"
        + (f" (before {old['clarity']})" if old and old.get("clarity") not in (None, r["clarity"]) else ""),
    ]
    if b:
        lines.append(
            f"- band: {b.get('source')}"
            + (f" ({b['note']})" if b.get("note") else "")
            + (f", placed at {b['offset']:+.3f} s" if b.get("offset") is not None else "")
            + (f", drift at most {b['drift_ms']} ms" if b.get("drift_ms") is not None else "")
            + (f", lowered for the voice by {b['lowered_db']} dB" if b.get("lowered_db") else "")
        )
    if r.get("profile"):
        from .profile import table

        lines += ["", *table(r["profile"]["rows"], r["profile"]["against"])]
    if r.get("naturalness") is not None or r.get("naturalness_note"):
        lines += ["", "## Naturalness (SingMOS)"]
        if r.get("naturalness") is not None:
            prev = old.get("naturalness") if old else None  # type: ignore[assignment]  # moved code: the value is set on this path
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
            prev = old.get("final_misheard") if old else None  # type: ignore[assignment]  # moved code: the value is set on this path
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
