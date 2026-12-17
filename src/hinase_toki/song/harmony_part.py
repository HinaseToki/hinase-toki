"""The cover's harmony (spec `harmony:`): a second voice under the lead in the phrases where the band plays loud - the
choruses - and rests elsewhere. With `fit` (the default) each note is a third, a fourth or a sixth below, whichever
the band plays most while it sounds (hinase_toki/song/harmony.py `fitted`); with fit: false, or a song without a
band, every note is `steps` scale degrees from the lead, as before 16.0. Sung like a take
(hinase_toki/song/takes.py, kept until its score or voice changes) and kept on pitch (center .35, attack .08: left to
itself the model drifted two semitones under a held A5 and clashed with the lead, 2026-12-02).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .._audio import db, loud_threshold
from . import _en as en
from . import harmony as hm
from . import takes as tk


def loud_spans(notes: list[en.Note], beat: float, band: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """The phrases (engine.phrases, seconds) where the band is loudest (core.audio.loud_threshold over the phrases'
    band levels)."""
    segs, _ = en.phrases(notes, beat)
    spans = [(s * beat, (s + sum(n.beats for n in ns)) * beat) for s, ns in segs]
    lv = []
    for a, b in spans:
        lv.append(db(band[int(a * sr) : int(b * sr)]))
    th = loud_threshold(lv)
    if th is None:  # no louder part to speak of: no harmony
        return []
    return [sp for sp, l in zip(spans, lv) if l >= th]


def score(
    notes: list[en.Note],
    beat: float,
    spans: list[tuple[float, float]],
    steps: int,
    line: list[en.Note] | None = None,
) -> list[en.Note]:
    """The harmony line in the spans, rests elsewhere (same lengths as the lead). line: the harmony's notes when
    they are not `steps` from the lead all through (a fitted line)."""
    line = hm.harmony(notes, steps) if line is None else line
    out, t = [], 0.0
    for lead, h in zip(notes, line):
        on = lead.midi is not None and any(a - 1e-6 <= t < b for a, b in spans)
        out.append(h if on else en.Note("", None, lead.beats))
        t += lead.beats * beat
    return out


def _starts(notes: list[en.Note], beat: float) -> list[float]:
    out, t = [], 0.0
    for n in notes:
        out.append(t)
        t += n.beats * beat
    return out


def sing(s, lead_score: Path, band: np.ndarray, sr: int) -> tuple[Path | None, dict]:
    """(the harmony take, info) for a spec; None when harmony is off or the song has no loud part."""
    h = s.harmony
    if not h.get("enabled"):
        return None, {"harmony": "off"}
    notes = en.read_score(lead_score)
    spans = loud_spans(notes, s.beat, band, sr)
    if not spans:
        return None, {"harmony": "no loud part"}
    fit = bool(h.get("fit")) and float(np.abs(band).max()) > 1e-6
    chosen: dict[str, int] = {}
    if fit:  # each note's interval by what the band plays under it
        from . import band as bd

        chroma = bd.chroma(np.asarray(band, float))
        on = [n.sung and any(a - 1e-6 <= t < b for a, b in spans) for n, t in zip(notes, _starts(notes, s.beat))]
        for st, sung in zip(hm.choose(notes, s.beat, chroma), on):
            if sung and st is not None:
                chosen[hm.BELOW[st]] = chosen.get(hm.BELOW[st], 0) + 1
        line = score(notes, s.beat, spans, int(h["steps"]), hm.fitted(notes, s.beat, chroma))
    else:
        line = score(notes, s.beat, spans, int(h["steps"]))
    path = s.work / "score_harmony.txt"
    en.write_score(path, line, s.tempo)
    voice = {**s.voice, "center": 0.35, "attack": 0.08}
    wav = tk.sing(
        voice,
        path,
        s.tempo,
        s.work / "takes",
        [int(h["seed"])],
        tag="h",
        jobs=1,
        threads=int(s.takes.get("threads", 5)),
    )[int(h["seed"])]
    return wav, {
        "harmony_phrases": len(spans),
        "harmony_notes": sum(n.midi is not None for n in line),
        "harmony_spans": [[round(a, 1), round(b, 1)] for a, b in spans],
        "harmony_fit": chosen if fit else None,
    }
