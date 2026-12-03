"""The cover's harmony (spec `harmony:`): a second voice `steps` scale degrees from the lead (hinase_toki/song/harmony.py,
in the song's key) in the phrases where the band plays loud - the choruses - and rests elsewhere; sung like a take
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


def score(notes: list[en.Note], beat: float, spans: list[tuple[float, float]], steps: int) -> list[en.Note]:
    """The harmony line in the spans, rests elsewhere (same lengths as the lead)."""
    line = hm.harmony(notes, steps)
    out, t = [], 0.0
    for lead, h in zip(notes, line):
        on = lead.midi is not None and any(a - 1e-6 <= t < b for a, b in spans)
        out.append(h if on else en.Note("", None, lead.beats))
        t += lead.beats * beat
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
    }
