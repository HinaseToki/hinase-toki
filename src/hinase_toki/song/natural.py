"""How natural a phrase sounds: a singing MOS predictor (SingMOS, Tang et al.; torch.hub
South-Twilight/SingMOS, MIT) on each phrase of each take, 16 kHz mono. Needs torch and s3prl (the [judge] extra);
`judge.naturalness: auto` turns it on only where they are installed.

The score is a predicted mean opinion score, higher is better; the choice uses it only relative to the other
takes of the same phrase (assemble.choose), the report shows its average.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HUB = "South-Twilight/SingMOS:v1.1.2"
_PREDICTORS: dict = {}


def wanted(setting) -> bool:
    """auto: where torch and s3prl can be imported (the [judge] extra); true / false as said."""
    if setting is True or setting is False:
        return setting
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("torch", "s3prl"))


def phrase_mos(y: np.ndarray, sr: int, name: str = "singmos_pro") -> float:
    """One clip's MOS (in memory, any sample rate)."""
    from .._audio import resample

    return predict([resample(np.asarray(y, np.float32), sr, 16000)], name)[0]


def old_torchaudio(package: str = "torchaudio") -> None:
    """s3prl imports parts of torchaudio that 2.x dropped (set_audio_backend, sox_effects, ...); SingMOS uses
    none of them. Each missing one becomes a stand-in that fails only if something calls it. Self-contained:
    a remote scoring run can carry this function's source."""
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import sys
    import types

    def gone(name):
        def f(*a, **k):
            raise NotImplementedError(f"{name}: not in this torchaudio")

        return f

    class Stub(types.ModuleType):
        def __getattr__(self, attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return gone(f"{self.__name__}.{attr}")

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if not name.startswith(package + "."):
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                if f.find_spec(name, path, target) is not None:
                    return None
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

        def create_module(self, spec):
            m = Stub(spec.name)
            m.__path__ = []
            return m

        def exec_module(self, module):
            pass

    if not any(type(f).__name__ == "Finder" and getattr(f, "package", None) == package for f in sys.meta_path):
        finder = Finder()
        finder.package = package  # type: ignore[attr-defined]  # moved code: the value is set on this path
        sys.meta_path.append(finder)
    try:
        top = importlib.import_module(package)
    except ImportError:
        return
    for attr in ("set_audio_backend", "get_audio_backend"):
        if not hasattr(top, attr):
            setattr(top, attr, (lambda *a, **k: None) if attr.startswith("set") else (lambda: "soundfile"))


def predictor(name: str = "singmos_pro"):
    import torch

    old_torchaudio()
    if name not in _PREDICTORS:
        p = torch.hub.load(HUB, name, trust_repo=True)
        _PREDICTORS[name] = p.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return _PREDICTORS[name]


def predict(clips: list[np.ndarray], name: str = "singmos_pro", score=None) -> list[float]:
    """One MOS per 16 kHz clip. score(clip) replaces the predictor (tests)."""
    if score is not None:
        return [float(score(c)) for c in clips]
    import torch

    p = predictor(name)
    dev = next(p.parameters()).device
    out = []
    with torch.no_grad():
        for c in clips:
            w = torch.from_numpy(np.asarray(c, np.float32)).unsqueeze(0).to(dev)
            out.append(float(p(w, torch.tensor([w.shape[1]], dtype=torch.long, device=dev)).reshape(-1)[0]))
    return out


def phrases(
    wavs: dict[str, Path], segs: list, sang: dict[str, set | None] | None = None, name: str = "singmos_pro", score=None
) -> dict[str, list]:
    """Per take, each phrase's MOS (None where the take did not sing it)."""
    from .._audio import read_wav, resample

    out = {}
    for k, w in wavs.items():
        y, sr = read_wav(w)
        y = resample(y, sr, 16000)
        only = (sang or {}).get(k)
        idx = [p for p in range(len(segs)) if only is None or p in only]
        clips = []
        for p in idx:
            a, b = segs[p]
            x = y[int(max(0, a) * 16000) : int(b * 16000)]
            clips.append(x / (np.abs(x).max() + 1e-6) * 0.7)
        got = dict(zip(idx, predict(clips, name, score)))
        out[k] = [round(got[p], 3) if p in got else None for p in range(len(segs))]
    return out


def mean(per: list) -> float | None:
    v = [x for x in per if x is not None]
    return round(float(np.mean(v)), 3) if v else None
