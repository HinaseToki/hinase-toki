"""P2: what a voice will get wrong on a note, predicted before singing and corrected in the score
(design of 2026-11-30).

Per voice (its export fingerprint) a ridge regression predicts the signed pitch offset of a note and three
logistic regressions whether its clean, voiced and level badness will be over .5, from the note's place in
the melody and its lyric. Data: every take and candidate on disk scored against its score
(build/corrector/<fp>.npz); the model (build/corrector/<fp>.json) is off under 300 notes of data.

    python -m hinase_toki.song.corrector ingest songs/              # every take under it, with the score it was sung from
    python -m hinase_toki.song.corrector train <voice>              # a short name, an export folder or a fingerprint
"""

from __future__ import annotations


import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _paths as paths
from . import _en as en

MIN_NOTES = 300
DATA: Path | None = None  # where what the corrector learnt is kept (default <TOKI_HOME>/song/corrector)


def _data() -> Path:
    return DATA or paths.work() / "corrector"


ONSETS = ("V", "plosive", "fricative", "nasal", "r", "other")
VOWEL = ("a", "i", "u", "e", "o", "N")
NAMES = (
    "midi",
    "from_prev",
    "to_next",
    "dur",
    "first",
    "last",
    "rest_before",
    *(f"onset_{x}" for x in ONSETS),
    *(f"vowel_{x}" for x in VOWEL),
    "tempo",
)
TARGETS = ("off", "clean", "voiced", "level")
CENTS_OVER, CENTS_GAIN, CENTS_LIMIT = 0.15, 0.75, 110
BR_CUT, BR_LIMIT, DYN_UP, DYN_LIMIT = -6.0, -30.0, 2.0, 6.0


def onset_class(ph: list[str]) -> str:
    p = ph[0] if ph else ""
    if not p:  # unreadable
        return "other"
    if p in en.VOWELS and p != "cl":
        return "V"
    if p[0] in "kgtdpbc":  # k g t d p b, ky gy ..., ch, ts
        return "plosive"
    if p in ("s", "sh", "h", "f", "z", "j", "hy") or p[0] in "szhfj":
        return "fricative"
    if p[0] in "nm":
        return "nasal"
    if p[0] == "r":
        return "r"
    return "other"


def vowel_of(ph: list[str]) -> str | None:
    v = next((p for p in ph if p in en.SUNG), None)
    if v is None:
        return None
    return "N" if v == "N" else v[-1] if v[-1] in "aiueo" else None


def features(notes: list[en.Note], beat: float, read, split: float = 1.0) -> np.ndarray:
    """(n_sung, len(NAMES)): one row per sung note (judge.sung_notes order). Intervals in semitones (0 at the
    edges of a phrase: rests of `split` beats or more), lengths in seconds, the rest before capped at 2 s."""
    rows, prev_midi, prev_vowel = [], None, "a"
    tempo = 60 / beat / 200
    idx = [i for i, n in enumerate(notes) if n.sung]
    first_of = set()
    for k, i in enumerate(idx):  # a phrase starts after a long rest
        gap = sum(n.beats for n in notes[(idx[k - 1] + 1 if k else 0) : i] if n.midi is None)
        if k == 0 or gap >= split:
            first_of.add(i)
    for k, i in enumerate(idx):
        n = notes[i]
        gap_before = sum(x.beats for x in notes[(idx[k - 1] + 1 if k else 0) : i] if x.midi is None) * beat
        nxt = idx[k + 1] if k + 1 < len(idx) else None
        last = nxt is None or nxt in first_of
        first = i in first_of
        try:
            ph = read(n.lyric, prev_vowel)
        except ValueError:
            ph = []
        prev_vowel = en.last_vowel(ph) or prev_vowel
        on, vw = onset_class(ph), vowel_of(ph)
        frm = 0.0 if first or prev_midi is None else n.midi - prev_midi  # type: ignore[operator]  # moved code: the value is set on this path
        to = 0.0 if last else notes[nxt].midi - n.midi  # type: ignore[index, operator]  # moved code: the value is set on this path
        rows.append(
            [
                n.midi,
                frm,
                to,
                n.beats * beat,
                float(first),
                float(last),
                min(2.0, gap_before),
                *(float(on == x) for x in ONSETS),
                *(float(vw == x) for x in VOWEL),
                tempo,
            ]
        )
        prev_midi = n.midi
    return np.array(rows, float).reshape(-1, len(NAMES))


def targets(rows: np.ndarray) -> np.ndarray:
    """(n, 4) from judge.analyse rows: signed offset (nan where unsung) and the clean, voiced and level badness
    (score.badness rules; level against the song or phrase the rows were measured on)."""
    r = np.asarray(rows, float).reshape(-1, 5)
    clip = lambda x: np.clip(x, 0, 1)  # noqa: E731
    return np.column_stack([r[:, 1], clip((6 - r[:, 4]) / 6), clip((0.7 - r[:, 2]) / 0.4), clip((-r[:, 3] - 6) / 8)])


# ---------------------------------------------------------------- the model
@dataclass
class Model:
    mean: np.ndarray
    std: np.ndarray
    ridge: np.ndarray  # intercept first
    logit: np.ndarray  # (3, 1 + F): clean, voiced, level
    n: int

    @staticmethod
    def fit(X: np.ndarray, Y: np.ndarray, lam: float = 1.0, steps: int = 300) -> "Model":
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        mean, std = X.mean(0), X.std(0)
        std = np.where(std > 1e-9, std, 1.0)
        Z = np.column_stack([np.ones(len(X)), (X - mean) / std])
        pen = lam * np.eye(Z.shape[1])
        pen[0, 0] = 0  # the intercept is not shrunk
        ok = np.isfinite(Y[:, 0])
        ridge = np.linalg.solve(Z[ok].T @ Z[ok] + pen, Z[ok].T @ Y[ok, 0]) if ok.sum() > 1 else np.zeros(Z.shape[1])
        logit = np.array([_logistic(Z, (Y[:, j] > 0.5).astype(float), pen, steps) for j in (1, 2, 3)])
        return Model(mean, std, ridge, logit, len(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mean) / self.std])
        return np.column_stack([Z @ self.ridge, 1 / (1 + np.exp(-(Z @ self.logit.T)))])

    def to_json(self) -> dict:
        return {
            "n": self.n,
            "names": list(NAMES),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "ridge": self.ridge.tolist(),
            "logit": self.logit.tolist(),
        }

    @staticmethod
    def from_json(d: dict) -> "Model":
        if d.get("names") != list(NAMES):
            raise ValueError("the model was made with other features: train it again")
        return Model(np.array(d["mean"]), np.array(d["std"]), np.array(d["ridge"]), np.array(d["logit"]), int(d["n"]))


def _logistic(Z: np.ndarray, y: np.ndarray, pen: np.ndarray, steps: int) -> np.ndarray:
    """L2-penalised logistic regression by Newton's method (a class seen in every row or none: its rate)."""
    w = np.zeros(Z.shape[1])
    m = y.mean() if len(y) else 0.0
    if m in (0.0, 1.0):
        w[0] = np.log((m * len(y) + 0.5) / ((1 - m) * len(y) + 0.5))
        return w
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) + pen @ w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + pen + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


# ---------------------------------------------------------------- data and files
def data_file(fp: str) -> Path:
    return _data() / f"{fp}.npz"


def model_file(fp: str) -> Path:
    return _data() / f"{fp}.json"


def add(fp: str, X: np.ndarray, Y: np.ndarray, source: str) -> int:
    """Rows of one take or candidate (`source`: its path and time, so it is added once). Returns the notes now."""
    return add_many(fp, [(X, Y, source)])


def add_many(fp: str, items: list[tuple[np.ndarray, np.ndarray, str]]) -> int:
    """Several (X, Y, source) at once, the file read and written once; a source already there is skipped."""
    f = data_file(fp)
    if f.exists():
        with np.load(f, allow_pickle=False) as z:  # closed before the file is replaced (Windows)
            Xs, Ys, sources = [z["X"]], [z["Y"]], z["sources"].tolist()
    else:
        Xs, Ys, sources = [np.zeros((0, len(NAMES)))], [np.zeros((0, len(TARGETS)))], []
    seen, n0 = set(sources), len(sources)
    for X, Y, source in items:
        if source in seen:
            continue
        seen.add(source)
        Xs.append(np.asarray(X, float).reshape(-1, len(NAMES)))
        Ys.append(np.asarray(Y, float).reshape(-1, len(TARGETS)))
        sources.append(source)
    X, Y = np.vstack(Xs), np.vstack(Ys)
    if len(sources) == n0:
        return len(X)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez(tmp, X=X, Y=Y, sources=np.array(sources))
    tmp.replace(f)
    return len(X)


def train(fp: str) -> Model | None:
    """Fit from the voice's data and save it; None (and no model file) under MIN_NOTES notes."""
    f = data_file(fp)
    if not f.exists():
        return None
    with np.load(f, allow_pickle=False) as z:
        X, Y = z["X"], z["Y"]
    if len(X) < MIN_NOTES:
        model_file(fp).unlink(missing_ok=True)
        return None
    m = Model.fit(X, Y)
    model_file(fp).write_text(json.dumps(m.to_json()), encoding="utf-8")
    return m


def notes_of_data(fp: str) -> int:
    f = data_file(fp)
    if not f.exists():
        return 0
    with np.load(f, allow_pickle=False) as z:
        return len(z["X"])


def load(fp: str) -> Model | None:
    """The voice's model, or None (no model, under MIN_NOTES notes, or made with other features)."""
    f = model_file(fp)
    if not f.exists():
        return None
    try:
        m = Model.from_json(json.loads(f.read_text(encoding="utf-8")))
    except (ValueError, KeyError):
        return None
    return m if m.n >= MIN_NOTES else None


def candidate_rows(X: np.ndarray, cand: dict, base: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Data from one scored cover-run candidate: X, the phrase's sung notes' features; cand, a search candidate
    (raw, off, sung_expr); base, [cents, br, dyn] of those notes as the score wrote them (search.sung_expr). A
    note is learnt as the voice sings the score: its offset less the cents added to it, and only where its br and
    dyn were left as written (a correction must not be learnt as the voice's own)."""
    raw = np.array([[np.nan if v is None else v for v in row] for row in cand["raw"]], float).reshape(-1, 7)
    off = np.array([np.nan if v is None else v for v in (cand.get("off") or [np.nan] * len(raw))], float)
    sung = np.asarray(cand.get("sung_expr") or base, float).reshape(-1, 3)
    base_arr = np.asarray(base, float).reshape(-1, 3)
    if not (len(X) == len(raw) == len(off) == len(sung) == len(base_arr)):
        raise ValueError(f"{len(X)} notes, {len(raw)} measured, {len(sung)} sung, {len(base)} in the score")
    rows = np.column_stack([raw[:, 0], off - (sung[:, 0] - base_arr[:, 0]) / 100, raw[:, 3], raw[:, 6], raw[:, 4]])
    keep = (sung[:, 1] == base_arr[:, 1]) & (sung[:, 2] == base_arr[:, 2])
    return X[keep], targets(rows)[keep]


# ---------------------------------------------------------------- the correction
def apply(notes: list[en.Note], pred: np.ndarray) -> tuple[list[en.Note], dict]:
    """New notes with the spec's rules on each sung note's prediction (rows in judge.sung_notes order): an
    offset over .15 is taken back three quarters (cents, within +-110), a likely rough note gets br -6 (vowels
    only, down to -30), a likely quiet one dyn +2 (up to +6)."""
    out = [n.copy() for n in notes]
    sung = [n for n in out if n.sung]
    pred = np.asarray(pred, float).reshape(-1, len(TARGETS))
    if len(pred) != len(sung):
        raise ValueError(f"{len(pred)} predictions for {len(sung)} sung notes")
    info = {"notes": len(sung), "cents": 0, "br": 0, "dyn": 0}
    for n, (off, clean, _voiced, level) in zip(sung, pred):
        if np.isfinite(off) and abs(off) > CENTS_OVER:
            n.expr["cents"] = round(
                float(np.clip(n.expr.get("cents", 0) - CENTS_GAIN * 100 * off, -CENTS_LIMIT, CENTS_LIMIT))
            )
            info["cents"] += 1
        if clean > 0.5 and n.expr.get("br", 0) > BR_LIMIT:
            n.expr["br"] = round(max(BR_LIMIT, n.expr.get("br", 0) + BR_CUT), 1)
            info["br"] += 1
        if level > 0.5 and n.expr.get("dyn", 0) < DYN_LIMIT:
            n.expr["dyn"] = round(min(DYN_LIMIT, n.expr.get("dyn", 0) + DYN_UP), 1)
            info["dyn"] += 1
    return out, info


# ---------------------------------------------------------------- takes on disk
def fingerprint_of(voice: dict | str) -> str:
    """The export fingerprint of a take's voice (its timbre), or the name when the export is not here."""
    from . import spec as sp
    from ._fingerprint import fingerprint

    name = voice.get("timbre") if isinstance(voice, dict) else voice
    d = sp.model_dir(name) if name else None
    if d is not None and d.exists() and (d / "acoustic").exists():
        return fingerprint(d)
    return str(name)


def take_rows(wav: Path, recipe: dict, read) -> tuple[np.ndarray, np.ndarray]:
    """Features and targets of the notes a take sang (a retake: only its phrases)."""
    from .._audio import read_wav
    from . import judge as jd
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        sc = Path(t) / "s.txt"
        sc.write_text(recipe["score"], encoding="utf-8")
        notes = en.read_score(sc)
    beat = 60 / float(recipe["tempo"])
    sung = jd.sung_notes(notes, beat)
    X = features(notes, beat, read)
    y, sr = read_wav(wav)
    rows = jd.analyse(y, sr, sung)
    expr = [n.expr for n in notes if n.sung]
    # the take was sung from a score the habit and fix steps had corrected (cents, br, dyn): learnt as the voice
    # sings the notes, its offset is taken back by the cents it was given and a note with br or dyn is left out
    rows[:, 1] -= np.array([e.get("cents", 0) for e in expr], float) / 100
    plain = np.array([not e.get("br") and not e.get("dyn") for e in expr], bool)
    Y = targets(rows)
    keep = set(np.flatnonzero(plain).tolist())
    if recipe.get("phrases"):
        spans = jd.phrase_spans(notes, beat)
        keep &= {i for p in recipe["phrases"] if 0 < p <= len(spans) for i in jd.notes_in(sung, [spans[p - 1]])[0]}
    rows_kept = sorted(keep)
    return X[rows_kept], Y[rows_kept]


def ingest(folder: Path) -> dict[str, int]:
    """Every take (a wav with its recipe .json next to it) under `folder` into its voice's data."""
    from .run import reader
    from . import spec as sp

    got: dict[str, int] = {}
    for js in sorted(Path(folder).rglob("*.json")):
        wav = js.with_suffix(".wav")
        if not wav.exists():
            continue
        try:
            recipe = json.loads(js.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(recipe, dict) or not {"voice", "score", "tempo"} <= set(recipe):
            continue
        fp = fingerprint_of(recipe["voice"])
        s = sp.Spec(
            js, js.parent, "x", js, float(recipe["tempo"]), None, None, None, voice={**sp.VOICE, **recipe["voice"]}
        )
        try:
            X, Y = take_rows(wav, recipe, reader(s))
        except (ValueError, OSError) as e:
            print(f"skipped {wav}: {e}", flush=True)
            continue
        got[fp] = add(fp, X, Y, f"{wav.resolve()}:{wav.stat().st_mtime_ns}")
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").add_argument("folder", type=Path)
    sub.add_parser("train").add_argument("voice")
    a = ap.parse_args()
    if a.cmd == "ingest":
        for fp, n in ingest(a.folder).items():
            print(f"{fp}: {n} notes")
    else:
        fp = a.voice if data_file(a.voice).exists() else fingerprint_of(a.voice)
        m = train(fp)
        print(
            f"{fp}: "
            + (
                f"model from {m.n} notes -> {model_file(fp)}"
                if m
                else f"{notes_of_data(fp)} notes, under {MIN_NOTES}: no model"
            )
        )


if __name__ == "__main__":
    main()
