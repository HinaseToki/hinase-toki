"""The note-score rules (hinase_toki/song/score.py) on a finished vocal: per item, the share of notes the old judge calls clean
that get badness 0 (the rules should leave clean notes alone), and the mean badness.

    python -m hinase_toki.song.score_check vocal.wav score.txt TEMPO [--voice onnx_jamerge2d]
"""

from __future__ import annotations


import argparse
from pathlib import Path

import numpy as np

from .._audio import SR, read_wav, resample
from . import _en as en
from . import judge as jd
from . import score as sc
from . import spec as sp


def check(vocal: Path, score: Path, tempo: float, voice: str = "onnx_jamerge2d", ears=None) -> dict:
    y, sr = read_wav(vocal)
    y = resample(y, sr, SR) if sr != SR else y
    notes, beat = en.read_score(score), 60 / tempo
    dic = en.read_dictionary(sp.model_dir(voice) / "acoustic" / "dictionary-ja.txt")  # type: ignore[operator]  # moved code: the value is set on this path
    ears = ears if ears is not None else sc.AlignerEars()
    sung = jd.sung_notes(notes, beat)
    raws, prev = [], "a"
    phon = []
    for n in sung:
        p = en.kana_phonemes(dic, n.lyric, prev)
        prev = en.last_vowel(p) or prev
        phon.append(p)
    for a, b in jd.phrase_spans(notes, beat):
        idx = [i for i, n in enumerate(sung) if a - 0.02 <= n.start < b]
        if not idx:
            continue
        lo = max(0.0, a - en.PAD)
        seg = y[int(lo * SR) : int((b + 0.3) * SR)]
        mine = [jd.Sung(sung[i].lyric, sung[i].midi, sung[i].start - lo, sung[i].dur) for i in idx]
        raws.append(sc.measure(seg, SR, mine, [phon[i] for i in idx], None, ears))
    raw = np.concatenate(raws)
    rows = jd.analyse(y, SR, sung)
    clean = (rows[:, 2] >= 0.4) & (rows[:, 0] <= 0.3) & (rows[:, 3] >= -12) & (rows[:, 4] >= 3)
    bad = sc.badness(raw)
    return {
        "notes": len(sung),
        "clean_notes": int(clean.sum()),
        "zero_share_of_clean": {c: round(float((bad[clean, i] == 0).mean()), 3) for i, c in enumerate(sc.COLS)},
        "mean": {c: round(float(bad[:, i].mean()), 3) for i, c in enumerate(sc.COLS)},
        "raw_median_clean": {c: round(float(np.nanmedian(raw[clean, i])), 3) for i, c in enumerate(sc.COLS)},
        "raw_p80_clean": {c: round(float(np.nanpercentile(raw[clean, i], 80)), 3) for i, c in enumerate(sc.COLS)},
        "raw_p20_clean": {c: round(float(np.nanpercentile(raw[clean, i], 20)), 3) for i, c in enumerate(sc.COLS)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocal", type=Path)
    ap.add_argument("score", type=Path)
    ap.add_argument("tempo", type=float)
    ap.add_argument("--voice", default="onnx_jamerge2d")
    a = ap.parse_args()
    import json

    print(json.dumps(check(a.vocal, a.score, a.tempo, a.voice), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
