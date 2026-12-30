"""An OpenUtau voicebank made from a voice: the joined graph gives what the voice's own graphs give, nothing asks for
noise any more, and the dictionary reads what OpenUtau projects have in their lyrics. The graphs are made up here."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto as T  # noqa: E402
from onnx import helper as h  # noqa: E402

from hinase_toki import Score, cli  # noqa: E402
from hinase_toki._text import kana_phonemes  # noqa: E402
from hinase_toki._ustx import _dictionary  # noqa: E402
from hinase_toki.openutau import bank  # noqa: E402

PHONEMES = sorted({p for v in _dictionary().values() for p in v} | {"SP", "AP"})
HIDDEN = 4


def _save(path: Path, nodes, inputs, outputs, inits=()):
    v = [h.make_tensor_value_info(*x) for x in inputs], [h.make_tensor_value_info(*x) for x in outputs]
    g = h.make_graph(nodes, "g", *v, [onnx.numpy_helper.from_array(np.asarray(a), n) for n, a in inits])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def _linguistic(path: Path, scale: float, spare=()):
    """encoder_out: the token numbers times `scale`, in every channel (a table large enough to be halved)."""
    table = np.tile(np.arange(len(PHONEMES) + 1, dtype=np.float32)[:, None] * scale, (1, HIDDEN))
    table = np.concatenate([table, np.zeros((2000, HIDDEN), np.float32)])
    nodes = [
        h.make_node("Gather", ["table", "tokens"], ["encoder_out"]),
        h.make_node("Greater", ["tokens", "zero"], ["x_masks"]),
    ]
    outs = [("encoder_out", T.FLOAT, [1, "n_tokens", HIDDEN]), ("x_masks", T.BOOL, [1, "n_tokens"])]
    inputs = [("tokens", T.INT64, [1, "n_tokens"]), *spare]
    _save(path, nodes, inputs, outs, [("table", table), ("zero", np.int64(0))])


def _curves(path: Path, kinds, bins: int):
    """Each curve: the encoder's mean + the pitch + the noise's mean over its bins, and the curve given."""
    nodes = [
        h.make_node("ReduceMean", ["encoder_out"], ["level"], keepdims=0),
        h.make_node("ReduceMean", ["noise"], ["hiss"], axes=[1, 2], keepdims=0),
        h.make_node("Add", ["pitch", "level"], ["a"]),
        h.make_node("Add", ["a", "hiss"], ["b"]),
        *[h.make_node("Add", ["b", k], [k + "_pred"]) for k in kinds],
    ]
    frames = [1, "n_frames"]
    inputs = [
        ("encoder_out", T.FLOAT, [1, "n_tokens", HIDDEN]),
        ("ph_dur", T.INT64, [1, "n_tokens"]),
        *[(k, T.FLOAT, frames) for k in ("pitch", *kinds)],
        ("retake", T.BOOL, [1, "n_frames", len(kinds)]),
        ("steps", T.INT64, []),
        ("noise", T.FLOAT, [1, len(kinds), bins, "n_frames"]),
    ]
    _save(path, nodes, inputs, [(k + "_pred", T.FLOAT, frames) for k in kinds])


@pytest.fixture
def voice(tmp_path):
    root = tmp_path / "voice"
    numbers = {p: i + 1 for i, p in enumerate(PHONEMES)}
    words = "".join(f"{k}\t{' '.join(v)}\n" for k, v in _dictionary().items())
    for part in ("acoustic", "variance", "tension"):
        (root / part).mkdir(parents=True)
        (root / part / "phonemes.json").write_text(json.dumps(numbers))
        (root / part / "dictionary-ja.txt").write_text(words, encoding="utf-8")
    frames = [1, "n_frames"]
    _save(
        root / "acoustic" / "a.onnx",
        [h.make_node("Add", ["noise", "f0"], ["mel"])],
        [("f0", T.FLOAT, frames), ("noise", T.FLOAT, [1, 1, 8, "n_frames"])],
        [("mel", T.FLOAT, [1, 1, 8, "n_frames"])],
    )
    _linguistic(root / "variance" / "l.onnx", 1.0, [("word_div", T.INT64, [1, "w"]), ("word_dur", T.INT64, [1, "w"])])
    _linguistic(root / "tension" / "l.onnx", 10.0, [("ph_dur", T.INT64, [1, "n_tokens"])])
    _curves(root / "variance" / "v.onnx", ("energy", "breathiness", "voicing"), 3)
    _curves(root / "variance" / "p.onnx", ("expr",), 3)
    _curves(root / "variance" / "d.onnx", ("expr",), 3)
    _curves(root / "tension" / "v.onnx", ("tension",), 5)
    (root / "acoustic" / "dsconfig.yaml").write_text(
        yaml.safe_dump({"phonemes": "phonemes.json", "acoustic": "a.onnx", "vocoder": "voc", "use_tension_embed": True})
    )
    variance = {"linguistic": "l.onnx", "dur": "d.onnx", "pitch": "p.onnx", "variance": "v.onnx"}
    (root / "variance" / "dsconfig.yaml").write_text(
        yaml.safe_dump({"phonemes": "phonemes.json", **variance, "predict_tension": False})
    )
    (root / "tension" / "dsconfig.yaml").write_text(
        yaml.safe_dump({"phonemes": "phonemes.json", "linguistic": "l.onnx", "variance": "v.onnx"})
    )
    toki = {"name": "toki-9.9", "license": "L", "tension": {"folder": "tension", "bias": 1.5}}
    (root / "toki.json").write_text(json.dumps(toki))
    return root


@pytest.fixture
def made(voice, tmp_path):
    report = bank.build(voice, tmp_path / "bank.zip")
    with zipfile.ZipFile(tmp_path / "bank.zip") as z:
        assert z.testzip() is None
        z.extractall(tmp_path / "out")
    return report, tmp_path / "out" / "HinaseToki_9.9"


def _run(path, feeds):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    return dict(zip(names, s.run(None, {k: v for k, v in feeds.items() if k in {i.name for i in s.get_inputs()}})))


def test_the_joined_graph_gives_each_curve_what_its_own_graph_gives(voice, made):
    _, root = made
    n = 60000  # frames: enough for the noise, which the bank draws itself, to average out
    tokens = np.array([[3, 7, 11]], np.int64)
    given = {"energy": 1, "breathiness": 2, "voicing": 3, "tension": 4}
    feeds = {
        "tokens": tokens, "word_div": np.array([[3]]), "word_dur": np.array([[n]]),
        "ph_dur": np.array([[n - 2, 1, 1]]), "pitch": np.full((1, n), 60, np.float32),
        **{k: np.full((1, n), v, np.float32) for k, v in given.items()},
        "retake": np.ones((1, n, 4), bool), "steps": np.array(1, np.int64),
    }  # fmt: skip
    feeds["encoder_out"] = _run(root / "dsvariance" / "l.onnx", feeds)["encoder_out"]
    assert feeds["encoder_out"].shape == (1, 3, HIDDEN + 1)
    got = {k: float(v.mean()) for k, v in _run(root / "dsvariance" / "v.onnx", feeds).items()}
    assert got == pytest.approx(
        {
            "energy_pred": 60 + 7 + 1,
            "breathiness_pred": 60 + 7 + 2,
            "voicing_pred": 60 + 7 + 3,
            "tension_pred": 60 + 70 + 4,  # the bias comes off the curve given and on again; the tokens arrived whole
        },
        abs=0.05,
    )


def test_openutau_is_asked_for_no_noise(made):
    _, root = made
    for f in root.rglob("*.onnx"):
        assert "noise" not in {i.name for i in onnx.load(str(f)).graph.input}, f


def test_every_folder_is_whole_and_says_what_it_predicts(made):
    report, root = made
    assert report["singer"] == "HinaseToki_9.9" and report["tension"]
    for sub, kind in (("", "acoustic"), ("dsdur", "dur"), ("dspitch", "pitch"), ("dsvariance", "variance")):
        config = yaml.safe_load((root / sub / "dsconfig.yaml").read_text())
        assert (root / sub / config[kind]).exists() and (root / sub / config["phonemes"]).exists()
        assert (root / sub / "dsdict-ja.yaml").exists()
        assert not sub or bool(config["predict_tension"]) == (sub == "dsvariance")
    assert "name=ヒナセ トキ 9.9" in (root / "character.txt").read_text(encoding="utf-8")


def test_the_dictionary_says_only_what_the_voice_can_sing(made):
    _, root = made
    d = yaml.safe_load((root / "dsdict-ja.yaml").read_text(encoding="utf-8"))
    words = {e["grapheme"]: e["phonemes"] for e in d["entries"]}
    known = {s["symbol"] for s in d["symbols"]}
    assert all(set(p) <= known for p in words.values())
    for k, p in _dictionary().items():
        assert words[k] == p
    assert words["じぇ"] == ["j", "e"] and words["ジェ"] == ["j", "e"] and words["ふゅ"] == ["f", "yu"]
    assert words["- か"] == words["a か"] == words["ka"] == ["k", "a"]
    assert words["a R"] == ["SP"]


@pytest.mark.parametrize(
    ("kana", "romaji"),
    [
        *(
            ("しゃ", "sha"),
            ("しゅ", "shu"),
            ("しょ", "sho"),
            ("いぇ", "ye"),
            ("うぃ", "wi"),
            ("うぇ", "we"),
            ("うぉ", "wo"),
        ),
        *(("くぁ", "kwa"), ("くぃ", "kwi"), ("くぇ", "kwe"), ("くぉ", "kwo"), ("ぐぁ", "gwa"), ("ぐぃ", "gwi")),
        *(("ぐぇ", "gwe"), ("ぐぉ", "gwo"), ("すぃ", "swi"), ("ずぃ", "zwi")),
        *(("ゔぁ", "va"), ("ゔぃ", "vi"), ("ゔ", "vu"), ("ゔぇ", "ve"), ("ゔぉ", "vo")),
    ],
)
def test_the_dictionary_has_the_romaji_openutau_looks_a_kana_up_by(kana, romaji):
    """OpenUtau's Japanese phonemizer spells a kana lyric in romaji (csharp-kana's) before it asks the dictionary:
    しゃ was looked up as "sha", the bank had "shya", and OpenUtau sang no しゃ, しゅ or しょ."""
    words = bank.entries(_dictionary())
    assert words[romaji] == words[kana] == kana_phonemes(_dictionary(), kana)


def test_a_broken_run_leaves_no_zip(voice, tmp_path):
    (voice / "variance" / "v.onnx").unlink()
    with pytest.raises(Exception):  # noqa: B017
        bank.build(voice, tmp_path / "bank.zip")
    assert not (tmp_path / "bank.zip").exists()


def test_the_command(voice, tmp_path, capsys):
    assert cli.main(["voicebank", str(voice), "-o", str(tmp_path / "b.zip")]) == 0
    assert json.loads(capsys.readouterr().out)["singer"] == "HinaseToki_9.9"
    assert cli.main(["voicebank", str(voice), "-o", str(tmp_path / "b.txt")]) != 0


@pytest.mark.parametrize(
    ("kana", "phonemes"),
    [("ふゅ", "f yu"), ("ゔゅ", "b yu"), ("ぢゃ", "j a"), ("フュ", "f yu"), ("きゃ", "k ya"), ("ふゅー", "f yu u")],
)
def test_small_ya_yu_yo_after_any_consonant(kana, phonemes):
    assert kana_phonemes(_dictionary(), kana) == phonemes.split()


def test_a_ustx_written_for_a_vcv_voice_is_read(tmp_path):
    notes = [("- か", 0), ("a き", 480), ("i R", 960), ("k a", 1440), ("a 息", 1920)]
    raw = {
        "ustx_version": "0.6", "resolution": 480, "tempos": [{"position": 0, "bpm": 120}], "tracks": [{}],
        "voice_parts": [{
            "track_no": 0, "position": 0,
            "notes": [{"position": p, "duration": 480, "tone": 60, "lyric": y} for y, p in notes],
        }],
    }  # fmt: skip
    f = tmp_path / "a.ustx"
    f.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    got = [(n.lyric, n.midi) for n in Score.load(f)]
    assert got[:2] == [("か", 60), ("き", 60)]
    assert got[2][1] is None and got[3][1] == 60 and got[4][0] == "AP"
