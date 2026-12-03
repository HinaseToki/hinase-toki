"""The score made singable before any take: vibrato marked on long notes, and after a first round of takes,
each note's habitual slip taken back with a small detune (`cents`) so the next round lands on the note, and a
note that comes out rough in most takes given less breathiness (`br`) - that note alone: a cut over the whole
song weakens the consonants.

Both only add expression to the score's lines (engine.EXPRESSION); a note's lyric, pitch and length stay.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import _en as en


def vibrato(notes: list[en.Note], beat: float, start: float = 0.5, depth=(0.16, 0.30), scale: float = 1.35) -> int:
    """A note of `start` seconds or more gets vib = depth growing with its length (capped), times `scale`;
    a note that already has a vib keeps it. Returns how many were marked."""
    n = 0
    for x in notes:
        sec = x.beats * beat
        if x.midi is None or "vib" in x.expr or sec < start:
            continue
        x.expr["vib"] = round(scale * min(depth[1], depth[0] + 0.12 * (sec - start)), 3)
        n += 1
    return n


def correct(
    notes: list[en.Note], offsets: np.ndarray, over: float = 0.28, gain: float = 0.75, limit: float = 110
) -> int:
    """For each sung note whose shared offset (semitones, from judge.habit) is beyond `over`, add
    -gain*offset as cents (on top of any detune it has, within +-limit). Returns how many changed."""
    sung = [x for x in notes if x.sung]
    if len(sung) != len(offsets):
        raise ValueError(f"{len(offsets)} offsets for {len(sung)} sung notes")
    n = 0
    for x, e in zip(sung, offsets):
        if np.isfinite(e) and abs(e) > over:
            x.expr["cents"] = float(
                np.clip(x.expr.get("cents", 0) - 100 * gain * float(np.clip(e, -1, 1)), -limit, limit)
            )
            x.expr["cents"] = round(x.expr["cents"])
            n += 1
    return n


def smooth_rough(
    notes: list[en.Note],
    rows: list[np.ndarray],
    cut: float = -15.0,
    share: float = 0.5,
    limit: float = -30,
    only: set[int] | None = None,
) -> int:
    """Each sung note rough (judge clean < 3 dB) in at least `share` of the takes gets br += cut (down to
    `limit`); only: these sung notes (judge.sung_notes order), the rest left. br reaches the note's vowels only
    (engine.phoneme_curve), so a note whose consonant is breath (s, h, ts, ch) keeps its consonant. Returns how
    many changed."""
    sung = [x for x in notes if x.sung]
    if not rows or not cut:
        return 0
    rough = np.mean([r[:, 4] < 3 for r in rows], axis=0)
    if len(rough) != len(sung):
        raise ValueError(f"{len(rough)} rows for {len(sung)} sung notes")
    n = 0
    for i, (x, r) in enumerate(zip(sung, rough)):
        if r >= share and (only is None or i in only):
            br = round(max(limit, x.expr.get("br", 0) + cut), 1)
            if br != x.expr.get("br", 0):
                x.expr["br"] = br
                n += 1
    return n


def prepare(score: Path, out: Path, tempo: float, settings: dict) -> dict:
    notes = en.read_score(score)
    n = vibrato(
        notes, 60 / tempo, settings["vibrato_from"], tuple(settings["vibrato_depth"]), settings["vibrato_scale"]
    )
    en.write_score(out, notes)
    return {"vibrato_notes": n, "notes": sum(x.midi is not None for x in notes)}
