"""A cover's score made ready before any take: tidied, styled, the score rules, arranged (stages 0-1)."""

from __future__ import annotations

from pathlib import Path

from . import _en as en
from . import arrange as ar
from . import score_rules as sr
from . import spec as sp
from . import tidy as td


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


def _parts(s: sp.Spec) -> dict:
    """tk.sing's parts argument, only when the song has parts."""
    return {"parts": (s.parts, s.beats_per_bar)} if s.parts else {}


def prepare_scores(s: sp.Spec, beat: float) -> tuple[Path, Path, dict | None, dict]:
    """(score0, score1, what tidy did, what the score rules did): the score as the takes will sing it."""
    from . import run  # its reader, so a test or host can replace it

    # 0. tidy
    score0, tidied = s.score, None
    if s.tidy is not None:
        read, notes0 = run.reader(s), en.read_score(s.score)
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
    rules = sr.apply(notes_r, beat, run.reader(s), s.arrange, s.lyrics)
    if rules:
        score0 = s.work / "score_0r.txt"
        en.write_score(score0, notes_r)
        print("score rules:", rules, flush=True)
    # 1. arrange
    score1 = s.work / "score_1.txt"
    info = ar.prepare(score0, score1, s.tempo, s.arrange)
    print(f"arrange: {info['notes']} notes, vibrato on {info['vibrato_notes']}", flush=True)
    return score0, score1, tidied, rules
