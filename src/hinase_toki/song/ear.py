"""Are the words understood?  A speech recogniser writes down each line of a take, and the letters it gets wrong
are counted against the score's lyrics: the character error rate (CER), 0 understood, 1 nothing right.

    toki check vocal.wav score.ust --ear            (faster-whisper, model medium, on the CPU; the [listen] extra)
    toki check vocal.wav score.ust --ear small      (quicker, and less sure)

The lines are the score's: notes with less than GAP seconds of rest between them.  Each is cut out with MARGIN
seconds around it, brought to one level and heard alone.  Text is compared as it sounds, not as it is spelt (the
method of the voice's own evaluation): both sides become hiragana (kanji read by pykakasi), the particles は, へ, を
count as わ, え, お, ぢ and づ as じ and ず, and everything but kana is dropped.  A line's CER is capped at 1 (a
recogniser that loops on a word counts as every letter wrong, no worse); the take's is over all the letters.

A recogniser trained on speech is not a listener: it mishears singing that people understand and it guesses
words from context.  Read the CER of two takes of one song against each other, and the worst lines as places to
listen to, not as a verdict.  The recogniser is anything that turns 16 kHz audio into text (`Recognizer`), so a
test or a host can give its own.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .._audio import SR, resample
from ..errors import MissingExtra
from ..score import Score
from ._ja import edit_distance
from ._ja import normalize as _normalize

Recognizer = Callable[[np.ndarray], str]  # 16 kHz mono float32 -> what was heard
RATE = 16000
GAP = 0.3  # s of rest that end a line
MARGIN = 0.15  # s heard around a line
MODEL = "medium"
NOT_WORDS = ("", "AP", "SP", "R", "-", "ー")


def normalize(text: str) -> str:
    """Text as it sounds: hiragana only, particles as sung, marks dropped."""
    return _normalize(text)


def cer(want: str, heard: str) -> float:
    """Letters wrong over the letters meant (0..1, capped at 1)."""
    w, h = normalize(want), normalize(heard)
    return min(1.0, edit_distance(w, h) / max(1, len(w)))


def lines(score: Score) -> list[tuple[float, float, str]]:
    """(start s, end s, lyrics) of each sung line: notes with less than GAP s of rest between them."""
    out: list[tuple[float, float, str]] = []
    beat = 0.0
    for n in score:
        a, e = score.time_at(beat), score.time_at(beat + n.beats)
        beat += n.beats
        if n.midi is None or n.lyric in ("", "AP", "SP", "R"):
            continue
        text = "" if n.lyric in NOT_WORDS else n.lyric
        if out and a - out[-1][1] < GAP:
            out[-1] = (out[-1][0], e, out[-1][2] + text)
        else:
            out.append((a, e, text))
    return [x for x in out if normalize(x[2])]


def whisper(model: str = MODEL, threads: int | None = None) -> Recognizer:
    """faster-whisper on the CPU (int8), Japanese, greedy and without carrying text from line to line."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise MissingExtra("hearing the words (toki check --ear)", "listen") from None
    import os

    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads or os.cpu_count() or 4)

    def hear(x: np.ndarray) -> str:
        found, _ = m.transcribe(x, language="ja", beam_size=1, temperature=0.0, condition_on_previous_text=False)
        return "".join(s.text for s in found)

    return hear


def clip(audio: np.ndarray, sr: int, a: float, e: float) -> np.ndarray:
    """A line as the recogniser hears it: MARGIN s around it, at 16 kHz, its peak at 0.7, 0.3 s of silence each side."""
    x = np.asarray(audio, np.float64)[int(max(0.0, a - MARGIN) * sr) : int((e + MARGIN) * sr)]
    x = resample(x, sr, RATE) if sr != RATE else x
    pad = np.zeros(int(0.3 * RATE))
    return np.concatenate([pad, x / (np.abs(x).max() + 1e-9) * 0.7, pad]).astype(np.float32)


def hear(
    audio: np.ndarray, score: Score, sr: int = SR, *, recognizer: Recognizer | None = None, worst: int = 3
) -> dict[str, Any]:
    """The take's lines written down by the recogniser (None: `whisper()`) and scored against the lyrics: `cer`
    over every letter, `lines` (from, to, want, heard, cer) and the `worst` lines, worst first."""
    hear_one = recognizer or whisper()
    rows: list[dict[str, Any]] = []
    for a, e, want in lines(score):
        got = hear_one(clip(audio, sr, a, e)).strip()
        rows.append(
            {"from": round(a, 2), "to": round(e, 2), "want": want, "heard": got, "cer": round(cer(want, got), 3)}
        )
    letters = [len(normalize(r["want"])) for r in rows]
    total = sum(r["cer"] * n for r, n in zip(rows, letters)) / max(1, sum(letters))
    bad = sorted((r for r in rows if r["cer"] > 0), key=lambda r: -r["cer"])[:worst]
    return {"cer": round(total, 3) if rows else None, "lines": rows, "worst": bad}


def report(rep: dict[str, Any]) -> list[str]:
    """`toki check`'s lines for a hearing."""
    if rep["cer"] is None:
        return ["heard: no sung line with words"]
    out = [f"heard: CER {rep['cer']:.3f} over {len(rep['lines'])} lines (a speech recogniser, not a listener)"]
    for r in rep["worst"]:
        out.append(f"    {r['from']:.1f}-{r['to']:.1f} s  CER {r['cer']:.2f}  sung {r['want']}  heard {r['heard']}")
    return out
