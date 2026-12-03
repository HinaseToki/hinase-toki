"""What a listener hears: a speech recogniser (Whisper) writes down each phrase of each take, and the letters
it got wrong are counted against the lyrics.

Takes are heard in this process (`listen.here`: faster-whisper, or openai-whisper where torch has a GPU; the
[listen] extra), or elsewhere through a host's hook (hinase_toki.song.hooks.hear_remote). A retake that sang only
some phrases is heard only there (None elsewhere).

    python -m hinase_toki.song.listen score heard.json texts.json out.json     # [prep env: kanji readings]

Spelling differences that are the same sound are not errors: a long o written おう or おお (そう, sung そお),
a long e (えい), 君 read くん.
"""

from __future__ import annotations

from typing import Any

import json
import sys
from pathlib import Path


def phrases_text(notes, spans) -> tuple[list[tuple[float, float]], list[str]]:
    """Each phrase's window (a quarter second either side) and its lyrics as sung."""
    segs, texts = [], []
    for a, b in spans:
        segs.append((round(max(0.0, a - 0.25), 3), round(b + 0.25, 3)))
        texts.append("".join(n.lyric for n in notes if a - 0.02 <= n.start < b))
    return segs, texts


# ---------------------------------------------------------------- counting
LONG_O, LONG_E = "おこそとのほもよろごぞどぼぽょ", "えけせてねへめれげぜでべぺ"


def same_sound(x: str) -> str:
    x = x.replace("くん", "きみ").replace("ー", "")
    out = ""
    for c in x:
        if out and ((c in "うお" and out[-1] in LONG_O) or (c in "いえ" and out[-1] in LONG_E)):
            continue
        out += c
    return out


def edits(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def score(heard: dict[str, list], texts: list[str], normalize=None) -> dict:
    """Per take: each phrase's share of letters misheard (capped at 1: a hallucinated line counts once; None
    where the take did not sing it) and the take's share over the letters of the phrases it sang."""
    if normalize is None:
        from ._ja import normalize
    want = [same_sound(normalize(t)) for t in texts]
    out: dict[str, Any] = {}
    for take, lines in heard.items():
        per = [
            None if h is None else min(1.0, edits(w, same_sound(normalize(h))) / max(1, len(w)))
            for w, h in zip(want, lines)
        ]
        total = sum(len(w) for w, p in zip(want, per) if p is not None)
        out[take] = {
            "phrases": [None if p is None else round(p, 3) for p in per],
            "misheard": round(sum(p * len(w) for p, w in zip(per, want) if p is not None) / max(1, total), 4),
        }
    return out


# ---------------------------------------------------------------- here (this process)
_MODELS: dict = {}


def whisper_name(model: str) -> str:
    """faster-whisper's large-v3-turbo is openai-whisper's turbo."""
    return {"large-v3-turbo": "turbo"}.get(model, model)


def transcribe_here(
    wavs: dict[str, Path], segs: list, model: str = "large-v3-turbo", sang: dict[str, set | None] | None = None
) -> dict[str, list]:
    """Each take's phrases written down in this process (openai-whisper, on the GPU when there is one; without
    it faster-whisper on the CPU, int8, as a remote listening run would); a phrase the take did not sing is None."""
    import numpy as np

    from .._audio import read_wav, resample

    try:
        import torch
        import whisper
    except ImportError:  # a Mac without torch: faster-whisper
        return _transcribe_fast(wavs, segs, model, sang)
    name, gpu = whisper_name(model), torch.cuda.is_available()
    if name not in _MODELS:
        _MODELS[name] = whisper.load_model(name, device="cuda" if gpu else "cpu")
    m, out = _MODELS[name], {}
    for k, w in wavs.items():
        y, sr = read_wav(w)
        y = resample(y, sr, 16000).astype(np.float32)
        only = (sang or {}).get(k)
        lines: list[Any] = []
        for p, (a, b) in enumerate(segs):
            if only is not None and p not in only:
                lines.append(None)
                continue
            x = y[int(max(0, a) * 16000) : int(b * 16000)]
            x = np.concatenate(
                [np.zeros(4800, np.float32), x / (np.abs(x).max() + 1e-6) * 0.7, np.zeros(4800, np.float32)]
            )
            r = m.transcribe(x, language="ja", temperature=0.0, condition_on_previous_text=False, fp16=gpu, beam_size=3)
            lines.append(r["text"])
        out[k] = lines
    return out


def _clips(wavs: dict[str, Path], segs: list, sang: dict[str, set | None] | None):
    """{take: [phrase audio at 16 kHz, padded and levelled, or None]} as both listeners hear them."""
    import numpy as np

    from .._audio import read_wav, resample

    out = {}  # type: ignore[var-annotated]  # moved code: the value is set on this path
    for k, w in wavs.items():
        y, sr = read_wav(w)
        y = resample(y, sr, 16000).astype(np.float32)
        only = (sang or {}).get(k)
        out[k] = []
        for p, (a, b) in enumerate(segs):
            if only is not None and p not in only:
                out[k].append(None)
                continue
            x = y[int(max(0, a) * 16000) : int(b * 16000)]
            out[k].append(
                np.concatenate(
                    [np.zeros(4800, np.float32), x / (np.abs(x).max() + 1e-6) * 0.7, np.zeros(4800, np.float32)]
                )
            )
    return out


def _transcribe_fast(
    wavs: dict[str, Path], segs: list, model: str, sang: dict[str, set | None] | None
) -> dict[str, list]:
    import os

    from faster_whisper import WhisperModel

    key = f"fw:{model}"
    if key not in _MODELS:
        _MODELS[key] = WhisperModel(
            model, device="cpu", compute_type="int8", cpu_threads=max(1, (os.cpu_count() or 4) - 2)
        )
    m = _MODELS[key]
    out = {}
    for k, xs in _clips(wavs, segs, sang).items():
        out[k] = [
            None
            if x is None
            else "".join(
                s.text
                for s in m.transcribe(x, language="ja", beam_size=3, temperature=0.0, condition_on_previous_text=False)[
                    0
                ]
            )
            for x in xs
        ]
    return out


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "score":
        heard = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        texts = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
        Path(sys.argv[4]).write_text(json.dumps(score(heard, texts), ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
