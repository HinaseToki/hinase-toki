"""onnxruntime sessions: providers, threads, the process-wide seed, export folders, noise inputs."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ._audio import Array
from .errors import NotAVoice, TokiError

# ---------------------------------------------------------------- the exported voice
Session = Any
NOISE_GRAPHS = {"pitch": 1, "variance": 2, "acoustic": 3, "ten": 4}  # graphs that draw noise, and their part of its key


def _noise_shape(session: Session, feeds: dict[str, Array], kind: str) -> tuple[int, ...] | None:
    """[1, C, B, frames] when the graph takes its noise as an input (None: it draws its own)."""
    inputs = getattr(session, "get_inputs", None)
    if inputs is None:
        return None
    spec = next((i for i in inputs() if i.name == "noise"), None)
    if spec is None:
        return None
    frames = int((feeds["f0"] if kind == "acoustic" else feeds["pitch"]).shape[1])
    return (*(int(d) for d in spec.shape[:-1]), frames)


SessionFactory = Callable[[Path], Session]


def _set_seed(seed: int) -> None:
    import onnxruntime as ort

    ort.set_seed(seed)


def ort_sessions(providers: Sequence[str] | None = None, threads: int | None = None) -> SessionFactory:
    """A factory of onnxruntime sessions.

    providers: execution providers in order of preference; None is the CPU (and CUDA where it is installed).
    ``"CoreMLExecutionProvider"`` runs only the vocoder on CoreML (the other graphs have dynamic shapes it cannot
    run); if CoreML fails the vocoder falls back to the CPU with a warning. threads: intra-op threads
    (default ``$TOKI_THREADS``, else onnxruntime's own choice).
    """
    if threads is None and os.environ.get("TOKI_THREADS"):
        try:
            threads = max(1, int(os.environ["TOKI_THREADS"]))
        except ValueError:
            raise TokiError(f"TOKI_THREADS is a number of threads, not {os.environ['TOKI_THREADS']!r}") from None
    coreml = os.environ.get("TOKI_COREML") == "vocoder" or (
        providers is not None and "CoreMLExecutionProvider" in providers
    )

    def make(path: Path) -> Session:
        import onnxruntime as ort

        have = ort.get_available_providers()
        if coreml and "vocoder" in Path(path).parts and "CoreMLExecutionProvider" in have:
            try:
                core = ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL", "ModelFormat": "MLProgram"})
                return ort.InferenceSession(str(path), providers=[core, "CPUExecutionProvider"])
            except Exception as e:  # noqa: BLE001 (any CoreML failure: the CPU instead)
                warnings.warn(f"CoreML could not load {path.name} ({e}); using the CPU", RuntimeWarning, stacklevel=2)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        wanted = [
            p
            for p in (providers or ("CUDAExecutionProvider", "CPUExecutionProvider"))
            if p != "CoreMLExecutionProvider"
        ]
        chosen = [p for p in wanted if p in have] or ["CPUExecutionProvider"]
        return ort.InferenceSession(str(path), so, providers=chosen)

    return make


def _one(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise NotAVoice(f"{folder}: expected one {pattern}, found {len(hits)} (is this a DiffSinger export folder?)")
    return hits[0]


def _flags(folder: Path) -> dict[str, bool]:
    """use_* / predict_* switches of an export's dsconfig.yaml (which inputs its graphs take)."""
    f = folder / "dsconfig.yaml"
    if not f.exists():
        return {}
    rows = (line.split(":", 1) for line in f.read_text(encoding="utf-8").splitlines() if ":" in line)
    return {k.strip(): v.strip() == "true" for k, v in rows if k.startswith(("use_", "predict_"))}
