"""Turns the random draws of a DiffSinger export into graph inputs, so the caller decides the noise.

    python -m hinase_toki.export EXPORT_DIR OUT_DIR        # needs the [export] extra (onnx)

Each RandomNormalLike node (acoustic, pitch, variance) becomes an input `noise` of the same shape
([1, C, B, frames]); the weights are untouched. hinase_toki then draws the noise from (seed, phrase, graph), so a
take does not depend on what ran before it in the process. OUT_DIR gets the whole export with the rewritten graphs.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any


def _static_dims(g: Any, concat_name: str) -> list[int]:
    from onnx import numpy_helper

    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    concat = next(n for n in g.node if n.output[0] == concat_name)
    dims = []
    for i in concat.input[:-1]:
        v = inits.get(i, consts.get(i))
        if v is None:
            raise ValueError(f"{concat_name}: a non-constant dimension {i}")
        dims.append(int(v.reshape(-1)[0]))
    return dims


def rewrite(src: Path, dst: Path) -> bool:
    """One graph rewritten (True) or copied as it is (False: it draws no noise)."""
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError:
        from .errors import MissingExtra

        raise MissingExtra("rewriting an export", "export") from None
    m = onnx.load(str(src))
    g = m.graph
    rnd = [n for n in g.node if n.op_type == "RandomNormalLike"]
    if not rnd:
        if src != dst:
            shutil.copy2(src, dst)
        return False
    if len(rnd) != 1:
        raise ValueError(f"{src}: {len(rnd)} random nodes, expected one")
    node = rnd[0]
    shape_of = next(n for n in g.node if n.output[0] == node.input[0])  # ConstantOfShape(Concat(...))
    dims = _static_dims(g, shape_of.input[0])
    g.input.append(helper.make_tensor_value_info("noise", TensorProto.FLOAT, [*dims, "n_frames"]))
    ident = helper.make_node("Identity", ["noise"], [node.output[0]], name=node.name + "/noise")
    idx = list(g.node).index(node)
    g.node.remove(node)
    g.node.insert(idx, ident)
    onnx.checker.check_model(m, full_check=False)
    onnx.save(m, str(dst))
    return True


def main(argv: list[str]) -> int:
    """EXPORT_DIR OUT_DIR: the export copied with its noise as inputs (and toki.json saying so)."""
    if len(argv) != 2:
        print("usage: python -m hinase_toki.export EXPORT_DIR OUT_DIR", file=sys.stderr)
        return 2
    src, out = Path(argv[0]), Path(argv[1])
    if not src.is_dir():
        print(f"{src}: not an export folder", file=sys.stderr)
        return 2
    a, b = src.resolve(), out.resolve()
    if a == b or a in b.parents or b in a.parents:  # OUT_DIR is emptied first: it must not hold the export
        print(f"{out}: the output folder must be apart from the export ({src})", file=sys.stderr)
        return 2
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    for f in sorted(out.rglob("*.onnx")):
        if rewrite(f, f):
            print("noise input:", f.relative_to(out))
    meta = out / "toki.json"
    if meta.exists():
        import json

        raw = json.loads(meta.read_text(encoding="utf-8"))
        meta.write_text(
            json.dumps({**raw, "noise_inputs": True}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
