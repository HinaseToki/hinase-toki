"""Sessions, the export rewrite, downloads and the CLI's other commands."""

import json
import sys

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import hinase_toki as toki  # noqa: E402
from hinase_toki import cli, hub  # noqa: E402


def noisy_model(path):
    """y = x + RandomNormalLike(zeros shaped [1, 1, 2, T]), built the way a DiffSinger export draws its noise."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, "T"])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, "T"])
    inits = [numpy_helper.from_array(np.array([v], np.int64), f"c{v}") for v in (1, 2)]
    inits.append(numpy_helper.from_array(np.array(3, np.int64), "i3"))
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Gather", ["s", "i3"], ["t"]),
        helper.make_node("Unsqueeze", ["t", "ax"], ["tu"]),
        helper.make_node("Concat", ["c1", "c1", "c2", "tu"], ["/d/Concat_output_0"], axis=0),
        helper.make_node("ConstantOfShape", ["/d/Concat_output_0"], ["z"]),
        helper.make_node("RandomNormalLike", ["z"], ["r"], dtype=1),
        helper.make_node("Add", ["x", "r"], ["y"]),
    ]
    inits.append(numpy_helper.from_array(np.array([0], np.int64), "ax"))
    m = helper.make_model(
        helper.make_graph(nodes, "g", [x], [y], inits), opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    onnx.save(m, str(path))


def test_the_export_rewrite_feeds_the_noise(tmp_path):
    from hinase_toki import _session, export

    src, out = tmp_path / "src", tmp_path / "out"
    (src / "acoustic").mkdir(parents=True)
    noisy_model(src / "acoustic" / "acoustic.onnx")
    (src / "toki.json").write_text(json.dumps({"name": "t"}), encoding="utf-8")
    assert export.main([str(src), str(out)]) == 0
    assert json.loads((out / "toki.json").read_text(encoding="utf-8"))["noise_inputs"] is True
    sess = _session.ort_sessions(threads=1)(out / "acoustic" / "acoustic.onnx")
    x = np.zeros((1, 1, 2, 5), np.float32)
    noise = np.arange(10, dtype=np.float32).reshape(1, 1, 2, 5)
    assert np.array_equal(sess.run(None, {"x": x, "noise": noise})[0], noise)
    assert _session._noise_shape(sess, {"f0": np.zeros((1, 5))}, "acoustic") == (1, 1, 2, 5)


def test_downloads_say_what_went_wrong(monkeypatch, tmp_path):
    import huggingface_hub
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    monkeypatch.setenv("TOKI_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def raise_(exc):
        def f(*a, **k):
            raise exc

        return f

    resp = type("R", (), {"status_code": 404, "headers": {}, "request": None})()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", raise_(RepositoryNotFoundError("x", response=resp)))
    with pytest.raises(toki.VoiceNotFound):
        hub.fetch("toki-1.4")
    with pytest.raises(toki.VoiceNotFound):
        hub.fetch_files("HinaseToki/x", ["a"])
    monkeypatch.setattr(huggingface_hub, "snapshot_download", raise_(HfHubHTTPError("boom", response=resp)))
    with pytest.raises(toki.DownloadError):
        hub.fetch("toki-1.4")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    assert hub.fetch("toki-1.4") == tmp_path and hub.fetch_files("HinaseToki/x", ["a"]) == tmp_path


def test_cli_download_and_render(monkeypatch, tmp_path, voice_dir, capsys):
    from fakes import StandIn
    from hinase_toki.voice import Voice

    monkeypatch.setattr(hub, "fetch", lambda name, **k: tmp_path)
    assert cli.main(["download", "toki-1.4"]) == 0 and str(tmp_path) in capsys.readouterr().out
    real = Voice.__init__
    monkeypatch.setattr(Voice, "__init__", lambda self, folder, **kw: real(self, folder, **{**kw, "_session": StandIn}))
    proj = tmp_path / "p.toki.yaml"
    toki.Score([toki.Note("か", "A4", 2)], tempo=120).save(proj)
    text = proj.read_text(encoding="utf-8").replace("tempo: 120.0\n", f"tempo: 120.0\nvoice: {voice_dir}\nseed: 3\n")
    proj.write_text(text, encoding="utf-8")
    assert cli.main(["render", str(proj), "-o", str(tmp_path / "r.wav")]) == 0 and (tmp_path / "r.wav").exists()
    assert cli.main(["song", "explain"]) == 0
    assert sys.modules.get("hinase_toki.song") is not None


def test_to_mp3_without_ffmpeg_keeps_the_wav(tmp_path, monkeypatch):
    import shutil

    from hinase_toki import _audio

    monkeypatch.setattr(shutil, "which", lambda name: None)
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")
    with pytest.warns(UserWarning, match="ffmpeg"):
        assert _audio.to_mp3(wav) == wav
