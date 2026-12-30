"""An OpenUtau voicebank from a Toki voice: `toki voicebank toki-1.6 -o HinaseToki_1.6.zip` (needs the [export] extra).

OpenUtau runs a DiffSinger voice's graphs itself, and two things of a Toki voice are not as it expects them:

- the graphs take their noise as an input (hinase_toki.export). OpenUtau gives none: each graph draws its own here;
- from Toki 1.6 on, tension has networks of its own, and OpenUtau asks one graph for every voice curve. The three are
  joined: the tension network reads the phonemes, and since OpenUtau hands the voice-curve graph only `encoder_out`,
  the linguistic graph sends the phoneme numbers along as one more channel of it. The voice's tension bias is in the
  joined graph.

What the graphs compute is unchanged. Their large weights are stored in half precision (`half`), which moves the mel
by about 0.01 dB, where two takes of one note differ by dB, and the zip is a third smaller.

The vocoder is not in the zip: OpenUtau takes it as a dependency of its own (the `vocoder` named in dsconfig.yaml).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .._text import kana_phonemes, read_dictionary
from .._ustx import own_bank
from ..errors import MissingExtra, VoiceNotFound

__all__ = ["build", "entries"]

# syllables of borrowed words the voice's own dictionary has no line for
_BORROWED = (
    "いぇ うぁ うぃ うぇ うぉ きぇ ぎぇ くぁ くぃ くぇ くぉ ぐぁ ぐぃ ぐぇ ぐぉ しぇ じぇ すぃ ずぃ "
    "ぢぇ ぢゃ ぢゅ ぢょ ちぇ つぁ つぃ つぇ つぉ てぃ てゅ でぃ でゅ とぅ どぅ にぇ ひぇ びぇ ぴぇ "
    "ふぁ ふぃ ふぇ ふぉ ふゅ みぇ りぇ ゔぁ ゔぃ ゔぇ ゔぉ ゔゅ"
).split()
# The romaji OpenUtau's Japanese phonemizer looks a kana lyric up by (csharp-kana's), where it is not the syllable's
# phonemes in a row: しゃ is asked for as "sha", and "sh ya" gives "shya".
_ROMAJI = {
    **{"しゃ": "sha", "しゅ": "shu", "しょ": "sho", "いぇ": "ye", "うぃ": "wi", "うぇ": "we", "うぉ": "wo"},
    **{"くぁ": "kwa", "くぃ": "kwi", "くぇ": "kwe", "くぉ": "kwo", "ぐぁ": "gwa", "ぐぃ": "gwi", "ぐぇ": "gwe"},
    **{"ぐぉ": "gwo", "すぃ": "swi", "ずぃ": "zwi", "ゔぁ": "va", "ゔぃ": "vi", "ゔ": "vu", "ゔぇ": "ve", "ゔぉ": "vo"},
}
_FOLDERS = {"dsdur": "dur", "dspitch": "pitch", "dsvariance": "variance"}
_VOWELS = {"a", "i", "u", "e", "o", "ya", "yu", "yo", "wa", "N", "SP", "AP"}


def _onnx() -> Any:
    try:
        import onnx
    except ImportError:
        raise MissingExtra("making a voicebank", "export") from None
    return onnx


def entries(dictionary: dict[str, list[str]]) -> dict[str, list[str]]:
    """What the voicebank's singer can be given as a lyric -> its phonemes: the voice's dictionary, borrowed
    syllables, katakana, romaji, and the spellings of UTAU's VCV banks ("- か", "a か"; "a R" is silence)."""
    out = {k: list(v) for k, v in dictionary.items()}
    for k in _BORROWED:
        out.setdefault(k, kana_phonemes(dictionary, k))
    for k in list(out):
        if all("ぁ" <= c <= "ゖ" for c in k):
            out.setdefault("".join(chr(ord(c) + 96) for c in k), out[k])
    for k, romaji in _ROMAJI.items():
        out.setdefault(romaji, kana_phonemes(dictionary, k))
    kana = [k for k in out if not k.isascii()]
    for k in kana:
        if out[k] and out[k][-1] not in ("cl", "N") and "ぁ" <= k[0] <= "ゖ":
            out.setdefault("".join(out[k]), out[k])
    for k in kana:
        for v in "-aiueonN":
            out.setdefault(f"{v} {k}", out[k])
    for v in "aiueonN":
        for r in ("R", "-"):
            out.setdefault(f"{v} {r}", ["SP"])
    return out


def _dsdict(words: dict[str, list[str]], phonemes: list[str]) -> str:
    said = json.dumps
    rows = ["symbols:"]
    rows += [f"  - {{symbol: {p}, type: {'vowel' if p in _VOWELS else 'consonant'}}}" for p in phonemes]
    rows += ["entries:"]
    rows += [f"  - {{grapheme: {said(k, ensure_ascii=False)}, phonemes: [{', '.join(v)}]}}" for k, v in words.items()]
    return "\n".join(rows) + "\n"


def _load(path: Path) -> Any:
    onnx = _onnx()
    m = onnx.load(str(path))
    version = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    del m.opset_import[:]
    m.opset_import.extend([onnx.helper.make_opsetid("", version)])
    return m


def _const(name: str, value: Any) -> Any:
    return _onnx().numpy_helper.from_array(np.asarray(value), name)


def _first(g: Any, nodes: list[Any]) -> None:
    old = list(g.node)
    del g.node[:]
    g.node.extend(nodes + old)


def _halved(m: Any) -> Any:
    """The large weights kept in half precision, and widened when the graph is loaded."""
    onnx = _onnx()
    kept, wide = [], []
    for t in m.graph.initializer:
        a = onnx.numpy_helper.to_array(t) if t.data_type == onnx.TensorProto.FLOAT else None
        if a is not None and a.size > 4096 and float(np.abs(a).max()) < 60000:
            kept.append(_const(t.name + "/half", a.astype(np.float16)))
            wide.append(onnx.helper.make_node("Cast", [t.name + "/half"], [t.name], to=onnx.TensorProto.FLOAT))
        else:
            kept.append(t)
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    _first(m.graph, wide)
    return m


def _draw(name: str, dims: list[int], frames: str) -> tuple[list[Any], list[Any]]:
    """(nodes, initializers) that draw the noise `name` [*dims, frames of the input `frames`]."""
    onnx = _onnx()
    node, zero = onnx.helper.make_node, onnx.helper.make_tensor("zero", onnx.TensorProto.FLOAT, [1], [0.0])
    n = f"bank/{name}"
    return [
        node("Shape", [frames], [n + "/n"], start=1, end=2),
        node("Concat", [n + "/dims", n + "/n"], [n + "/shape"], axis=0),
        node("ConstantOfShape", [n + "/shape"], [n + "/zero"], value=zero),
        node("RandomNormalLike", [n + "/zero"], [name], mean=0.0, scale=1.0),
    ], [_const(n + "/dims", np.array(dims, np.int64))]


def _noise(m: Any, frames: str) -> Any:
    """The graph with its input `noise`, if it has one, drawn inside."""
    g = m.graph
    noise = next((v for v in g.input if v.name == "noise"), None)
    if noise is None:
        return m
    nodes, inits = _draw("noise", [d.dim_value for d in noise.type.tensor_type.shape.dim][:-1], frames)
    g.input.remove(noise)
    g.initializer.extend(inits)
    _first(g, nodes)
    return m


def _prefixed(m: Any, prefix: str) -> Any:
    """Every name of the graph, in the bodies of its loops too, under a prefix."""
    onnx = _onnx()

    def named(x: str) -> str:
        return prefix + x if x else x

    def walk(g: Any) -> None:
        for n in g.node:
            n.name = named(n.name)
            n.input[:] = [named(x) for x in n.input]
            n.output[:] = [named(x) for x in n.output]
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)
        for v in [*g.input, *g.output, *g.initializer, *g.value_info]:
            v.name = named(v.name)

    walk(m.graph)
    return m


def _telling(m: Any) -> tuple[Any, int]:
    """(the linguistic graph with its tokens as the last channel of encoder_out, the channels before it)"""
    onnx = _onnx()
    g, node, flt = m.graph, onnx.helper.make_node, onnx.TensorProto.FLOAT
    for n in g.node:
        n.input[:] = ["bank/encoded" if x == "encoder_out" else x for x in n.input]
        n.output[:] = ["bank/encoded" if x == "encoder_out" else x for x in n.output]
    g.initializer.append(_const("bank/axis", np.array([2], np.int64)))
    g.node.extend(
        [
            node("Cast", ["tokens"], ["bank/tokens"], to=flt),
            node("Unsqueeze", ["bank/tokens", "bank/axis"], ["bank/channel"]),
            node("Concat", ["bank/encoded", "bank/channel"], ["encoder_out"], axis=2),
        ]
    )
    out = next(v for v in g.output if v.name == "encoder_out")
    size = int(out.type.tensor_type.shape.dim[2].dim_value)
    out.type.tensor_type.shape.dim[2].dim_value = size + 1
    return m, size


def _joined(curves: Any, words: Any, tension: Any, size: int, bias: float) -> Any:
    """The voice's curves, its tension's linguistic graph and its tension in one graph with OpenUtau's inputs."""
    onnx = _onnx()
    h, tp = onnx.helper, onnx.TensorProto
    node, value = h.make_node, h.make_tensor_value_info
    kinds = [v.name.removesuffix("_pred") for v in curves.graph.output]
    count = len(kinds)
    dims = {
        k: next([d.dim_value for d in v.type.tensor_type.shape.dim][:-1] for v in m.graph.input if v.name == "noise")
        for k, m in (("curves", curves), ("tension", tension))
        if any(v.name == "noise" for v in m.graph.input)
    }
    parts = {"curves/": curves, "words/": words, "tension/": tension}
    opset = max(m.opset_import[0].version for m in parts.values())
    for prefix, m in parts.items():
        _prefixed(m, prefix)
    frames = [1, "n_frames"]
    inputs = [
        value("encoder_out", tp.FLOAT, [1, "n_tokens", size + 1]),
        value("ph_dur", tp.INT64, [1, "n_tokens"]),
        *[value(k, tp.FLOAT, frames) for k in ("pitch", *kinds, "tension")],
        value("retake", tp.BOOL, [1, "n_frames", count + 1]),
        value("steps", tp.INT64, []),
    ]
    inits = [_const(f"bank/{v}", np.array([v], np.int64)) for v in sorted({0, 2, count, count + 1, size, size + 1})]
    inits += [_const("bank/bias", np.float32(bias)), _const("bank/half", np.float32(0.5))]
    nodes = [
        node("Slice", ["encoder_out", "bank/0", f"bank/{size}", "bank/2"], ["curves/encoder_out"]),
        node("Slice", ["encoder_out", f"bank/{size}", f"bank/{size + 1}", "bank/2"], ["bank/channel"]),
        node("Squeeze", ["bank/channel", "bank/2"], ["bank/said"]),
        node("Add", ["bank/said", "bank/half"], ["bank/up"]),
        node("Floor", ["bank/up"], ["bank/whole"]),
        node("Cast", ["bank/whole"], ["words/tokens"], to=tp.INT64),
        node("Slice", ["retake", "bank/0", f"bank/{count}", "bank/2"], ["curves/retake"]),
        node("Slice", ["retake", f"bank/{count}", f"bank/{count + 1}", "bank/2"], ["tension/retake"]),
        node("Sub", ["tension", "bank/bias"], ["tension/tension"]),
        node("Identity", ["ph_dur"], ["words/ph_dur"]),
    ]
    nodes += [node("Identity", [k], ["curves/" + k]) for k in ("ph_dur", "pitch", "steps", *kinds)]
    nodes += [node("Identity", [k], ["tension/" + k]) for k in ("ph_dur", "pitch", "steps")]
    for k, d in dims.items():
        n, i = _draw(k + "/noise", d, "pitch")
        nodes += n
        inits += i
    nodes += [*curves.graph.node, *words.graph.node]
    nodes += [node("Identity", ["words/encoder_out"], ["tension/encoder_out"]), *tension.graph.node]
    nodes += [node("Identity", [f"curves/{k}_pred"], [f"{k}_pred"]) for k in kinds]
    nodes += [node("Add", ["tension/tension_pred", "bank/bias"], ["tension_pred"])]
    outputs = [value(f"{k}_pred", tp.FLOAT, frames) for k in (*kinds, "tension")]
    inits += [t for m in parts.values() for t in m.graph.initializer]
    g = h.make_graph(nodes, "voice_curves", inputs, outputs, inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)], producer_name="hinase-toki")
    m.ir_version = 8
    return m


def build(voice: str | Path, out: str | Path, *, half: bool = True) -> dict[str, Any]:
    """`voice` (a folder, or a name to download) as an OpenUtau voicebank zip at `out`. Returns what was made."""
    onnx = _onnx()
    folder = Path(voice)
    if not folder.is_dir():
        from ..hub import fetch

        folder = Path(fetch(str(voice)))
    toki = json.loads((folder / "toki.json").read_text(encoding="utf-8")) if (folder / "toki.json").exists() else {}
    name = str(toki.get("name") or folder.name)
    singer = own_bank(name)
    configs = {}
    for part in ("acoustic", "variance"):
        file = folder / part / "dsconfig.yaml"
        if not file.exists():
            raise VoiceNotFound(f"{folder}: no {part}/dsconfig.yaml (not a Toki voice folder)")
        configs[part] = yaml.safe_load(file.read_text(encoding="utf-8"))
    ac, va = configs["acoustic"], configs["variance"]
    numbers = json.loads((folder / "acoustic" / ac["phonemes"]).read_text(encoding="utf-8"))
    words = entries(read_dictionary(folder / "acoustic" / "dictionary-ja.txt"))
    words = {k: v for k, v in words.items() if all(p in numbers for p in v)}
    dsdict = _dsdict(words, [p for p in numbers if p not in ("<PAD>",)])
    small = _halved if half else (lambda m: m)
    out = Path(out)

    def save(m: Any, path: Path) -> None:
        onnx.checker.check_model(m)
        onnx.save(m, str(path))

    def settle(target: Path, part: str, config: dict[str, Any]) -> None:
        for k in ("phonemes", "languages"):
            if config.get(k):
                shutil.copy2(folder / part / config[k], target / config[k])
        text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
        (target / "dsconfig.yaml").write_text(text, encoding="utf-8")
        for f in ("dsdict.yaml", "dsdict-ja.yaml"):
            (target / f).write_text(dsdict, encoding="utf-8")

    with tempfile.TemporaryDirectory(dir=out.resolve().parent) as tmp:
        root = Path(tmp) / singer
        root.mkdir()
        save(small(_noise(_load(folder / "acoustic" / ac["acoustic"]), "f0")), root / ac["acoustic"])
        settle(root, "acoustic", ac)
        ten = toki.get("tension")
        for sub, kind in _FOLDERS.items():
            target = root / sub
            target.mkdir()
            config = dict(va)
            linguistic = _load(folder / "variance" / va["linguistic"])
            graph = _load(folder / "variance" / va[kind])
            if kind == "variance" and ten:
                side = folder / ten["folder"]
                tc = yaml.safe_load((side / "dsconfig.yaml").read_text(encoding="utf-8"))
                if json.loads((side / tc["phonemes"]).read_text(encoding="utf-8")) != numbers:
                    raise ValueError(f"{side}: its phoneme numbers are not the voice's")
                linguistic, size = _telling(linguistic)
                said, curve = (small(_load(side / tc[k])) for k in ("linguistic", "variance"))
                graph = _joined(small(graph), said, curve, size, float(ten.get("bias", 0.0)))
                config["predict_tension"] = True
            else:
                graph = small(_noise(graph, "pitch"))
            save(small(linguistic), target / va["linguistic"])
            save(graph, target / va[kind])
            settle(target, "variance", config)
        shown = "ヒナセ トキ " + name.split("-", 1)[1] if name.startswith("toki-") else name
        (root / "character.txt").write_text(f"name={shown}\nauthor=Hinase Toki Project\n", encoding="utf-8")
        character = {
            "singer_type": "diffsinger",
            "text_file_encoding": "utf-8",
            "default_phonemizer": "OpenUtau.Core.DiffSinger.DiffSingerJapanesePhonemizer",
        }
        (root / "character.yaml").write_text(yaml.safe_dump(character, sort_keys=False), encoding="utf-8")
        terms = [
            f"Model license: {toki.get('license', 'see the voice')}",
            f"Vocoder: {ac.get('vocoder', '')}, installed separately.",
            f"Credit and training data: https://huggingface.co/HinaseToki/{name}",
        ]
        (root / "LICENSE.txt").write_text("\n".join(terms) + "\n", encoding="utf-8")
        whole = Path(tmp) / "bank.zip"
        with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f"{singer}/{f.relative_to(root).as_posix()}")
        whole.replace(out)  # only a finished zip ever stands at `out`
    return {
        "path": str(out),
        "singer": singer,
        "lyrics": len(words),
        "tension": bool(ten),
        "vocoder": ac.get("vocoder"),
        "bytes": out.stat().st_size,
    }
