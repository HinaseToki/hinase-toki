"""A cover's score made ready before any take: tidied, performed, styled, the score rules, arranged (stages 0-1)."""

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


def _voice_says(s: sp.Spec) -> dict:
    """What the song's voice takes, how its tension follows the dynamics and who it is to a style (perform's
    `controls`, `tension` and `singer`), as `toki sing` gives them; {} when the voice cannot be found here (the engine then writes only what every voice
    takes)."""
    folder = sp.model_dir(s.voice.get("timbre"))
    if folder is None or not (folder / "acoustic").is_dir():
        return {}
    from ..styles import Singer
    from ..voice import Voice

    v = Voice(folder)  # its graphs are opened only when it sings
    singer = Singer(v.info.name, s.voice.get("vowel_share"))
    return {"controls": v.info.controls, "tension": v._engine.ten_map, "singer": singer}


def _perform(s: sp.Spec, score: Path) -> Path:
    """The score as the performance engine sings it (hinase_toki.perform), written next to the takes with the
    choices it made (cover/feel.yaml); the score itself when the song is sung plain."""
    from .. import perform as pf
    from ..score import Score
    from ..styles import OPTIONS
    from . import feel as fl

    written = Score.load(score)
    written.tempo = float(s.tempo)
    done = pf.perform(written, s.feel, **_voice_says(s))  # ten (tension) and gen where the voice takes them
    for k, v in done.options.items():  # what a style asks of the voice, where the song left its setting alone
        if s.voice.get(k) == sp.VOICE.get(k):
            s.voice[k] = v
    if done.plain:
        if done.chosen:
            print(done.line, flush=True)
        return score
    notes = list(done.score)
    if s.style.get("follow") and (s.reference or s.reference_vocal):  # a person's scoops are copied in the next
        for i, got in done.touched.items():  # step: the engine's guesses make room for them
            mine = done.pinned.get(i, set())
            gone = [k for k in ("scoop", "scoop_ms", "ovs") if k in got and k not in mine]
            if gone:
                notes[i] = notes[i].replace(**dict.fromkeys(gone))
    # the .txt the takes sing keeps no mark of who wrote a value. Where every ten in it is the engine's, the takes
    # are told so (takes.command): kept inside the tension the voice was trained on, as `toki sing` keeps it, and
    # not warned about. One ten of a person's (in the score, on a note in the feel file) and none is: all are
    # sung as written, and the warning of a score that leaves the range says so.
    tens = ["ten" in n._auto for n in notes if "ten" in n.expr]
    if tens and all(tens):
        s.voice["engine_ten"] = True
    else:
        s.voice.pop("engine_ten", None)
    out = s.work / "score_0f.txt"
    sung = done.score._with(notes)
    sung.meta.pop(OPTIONS, None)  # they are the song's own settings from here on (s.voice)
    fl.bake(sung).save(out)  # a .txt holds no curves: the fades as the notes' own level
    done.save(s.work / "feel.yaml")
    print(done.line.split("; --feel plain")[0], flush=True)
    print(
        f"  every choice is in {s.work / 'feel.yaml'}: copy it, change it and name it in song.yaml (feel: FILE); "
        "feel: plain sings the voice alone",
        flush=True,
    )
    return out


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
    # 0a. the performance (hinase_toki/perform.py): timing, entries, releases, vibrato, dynamics, rough voice
    score0 = _perform(s, score0)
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
