import json

import numpy as np
import pytest

from hinase_toki.song import corrector as co
from hinase_toki.song import _en as en

READ = {"か": ["k", "a"], "ら": ["r", "a"], "さ": ["s", "a"], "あ": ["a"], "ん": ["N"], "な": ["n", "a"]}


def read(text, prev="a"):
    if text in ("ー", "-"):
        return [prev]
    if text not in READ:
        raise ValueError(f"no reading for {text!r}")
    return READ[text]


def _row(midi=69, **kw):
    x = dict(zip(co.NAMES, [0.0] * len(co.NAMES)))
    x.update(midi=midi, **kw)
    return [x[k] for k in co.NAMES]


def test_features_have_one_row_per_sung_note_and_no_nan():
    ns = [
        en.Note("か", 69, 1),
        en.Note("ら", 72, 0.5),
        en.Note("", None, 2),
        en.Note("さ", 67, 1),
        en.Note("ー", 67, 1),
        en.Note("AP", None, 0.5),
        en.Note("ぬ", 64, 1),
    ]
    X = co.features(ns, 0.5, read)
    assert X.shape == (5, len(co.NAMES)) and np.isfinite(X).all()
    f = {k: X[:, i] for i, k in enumerate(co.NAMES)}
    assert f["first"].tolist() == [1, 0, 1, 0, 0] and f["last"].tolist() == [0, 1, 0, 0, 1]
    assert f["from_prev"].tolist() == [0, 3, 0, 0, -3] and f["to_next"].tolist() == [3, 0, 0, -3, 0]
    assert (
        f["rest_before"][2] == 1.0
        and f["onset_plosive"][0] == 1
        and f["onset_r"][1] == 1
        and f["onset_fricative"][2] == 1
    )
    assert (
        f["onset_V"][3] == 1 and f["vowel_a"][3] == 1 and f["onset_other"][4] == 1
    )  # ー: the vowel before; ぬ unreadable
    assert f["tempo"][0] == pytest.approx(120 / 200)


def test_ridge_learns_a_flat_high_note():
    rng = np.random.default_rng(1)
    midi = rng.integers(60, 90, 400)
    X = np.array([_row(m, dur=rng.uniform(0.1, 1)) for m in midi])
    off = np.where(midi > 76, -0.3, 0) + rng.normal(0, 0.02, 400)
    Y = np.column_stack([off, np.zeros(400), np.zeros(400), np.zeros(400)])
    p = co.Model.fit(X, Y).predict(np.array([_row(84, dur=0.5), _row(64, dur=0.5)]))
    assert p[0, 0] < -0.2 and abs(p[1, 0]) < 0.1 and (p[:, 1:] < 0.1).all()


def test_logistic_learns_a_rough_fricative():
    rng = np.random.default_rng(2)
    fric = rng.random(400) < 0.3
    X = np.array([_row(70, onset_fricative=float(f), onset_V=float(not f)) for f in fric])
    Y = np.column_stack([np.zeros(400), np.where(fric, 0.8, 0.1), np.zeros(400), np.zeros(400)])
    p = co.Model.fit(X, Y).predict(np.array([_row(70, onset_fricative=1.0), _row(70, onset_V=1.0)]))
    assert p[0, 1] > 0.9 and p[1, 1] < 0.1


def test_apply_follows_the_rules():
    ns = [
        en.Note("か", 69, 1),
        en.Note("", None, 1),
        en.Note("ら", 69, 1, {"cents": 20}),
        en.Note("さ", 69, 1, {"br": -28}),
    ]
    pred = np.array([[0.2, 0.6, 0, 0.6], [0.1, 0, 0, 0], [-0.4, 0.9, 0, 0]])
    out, info = co.apply(ns, pred)
    assert out[0].expr == {"cents": -15, "br": -6.0, "dyn": 2.0} and out[2].expr == {"cents": 20}
    assert out[3].expr == {"br": -30.0, "cents": 30} and info == {"notes": 3, "cents": 2, "br": 2, "dyn": 1}
    assert ns[0].expr == {}  # the score given is left as it was
    with pytest.raises(ValueError, match="2 predictions for 3"):
        co.apply(ns, pred[:2])


def test_under_300_notes_there_is_no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(co, "DATA", tmp_path)
    X, Y = np.array([_row(70)] * 200), np.zeros((200, 4))
    assert co.add("fp", X, Y, "a.wav:1") == 200 and co.add("fp", X, Y, "a.wav:1") == 200  # one take once
    assert co.train("fp") is None and co.load("fp") is None and not co.model_file("fp").exists()
    assert co.add("fp", X, Y, "b.wav:1") == 400
    m = co.train("fp")
    assert m is not None and m.n == 400 and co.load("fp").n == 400
    d = json.loads(co.model_file("fp").read_text(encoding="utf-8"))
    d["names"] = d["names"][:-1]
    co.model_file("fp").write_text(json.dumps(d), encoding="utf-8")
    assert co.load("fp") is None  # made with other features


def test_targets_follow_the_score_rules():
    rows = np.array([[0.3, -0.3, 0.9, -2, 10], [1.5, np.nan, 0.1, -20, -6]])
    Y = co.targets(rows)
    assert Y[0].tolist() == [-0.3, 0, 0, 0] and np.isnan(Y[1, 0]) and Y[1, 1:].tolist() == [1, 1, 1]


def test_ingest_reads_each_take_once_with_its_phrases(tmp_path, monkeypatch):
    from hinase_toki._audio import write_wav
    from test_cover import tone
    from hinase_toki.song import judge as jd
    from hinase_toki.song import run as rn

    monkeypatch.setattr(co, "DATA", tmp_path / "data")
    monkeypatch.setattr(co, "fingerprint_of", lambda voice: "fp")
    monkeypatch.setattr(rn, "reader", lambda s: read)
    score = "".join(
        f"{a} {b} {c}\n"
        for a, b, c in [("か", "A4", 1), ("ら", "B4", 1), ("-", "0", 2), ("さ", "A4", 1), ("な", "A4", 1)]
    )
    t = tmp_path / "covers" / "x" / "cover" / "takes"
    t.mkdir(parents=True)
    notes = jd.sung_notes(_notes(tmp_path, score), 0.5)
    write_wav(t / "a1.wav", tone(notes, 6), 44100)
    (t / "a1.json").write_text(
        json.dumps({"voice": {"timbre": "v"}, "score": score, "tempo": 120, "seed": 1}), encoding="utf-8"
    )
    write_wav(t / "r1-1.wav", tone(notes, 6), 44100)
    (t / "r1-1.json").write_text(
        json.dumps({"voice": {"timbre": "v"}, "score": score, "tempo": 120, "seed": 1, "phrases": [2]}),
        encoding="utf-8",
    )
    (t / "a1.heard.json").write_text("{}", encoding="utf-8")  # not a recipe: left alone
    assert co.ingest(tmp_path / "covers") == {"fp": 4 + 2}
    assert co.ingest(tmp_path / "covers") == {"fp": 6}
    z = np.load(co.data_file("fp"))
    assert np.nanmax(np.abs(z["Y"][:, 0])) < 0.1


def _notes(tmp_path, text):
    f = tmp_path / "s.txt"
    f.write_text(text, encoding="utf-8")
    return en.read_score(f)


def test_a_candidate_is_learnt_as_the_voice_sings_the_score():
    X = np.array([_row(69), _row(71), _row(72)])
    cand = {
        "raw": [[0.1, 0, 0, 0.9, 10, 0, -1], [0.5, None, None, 0.9, 10, 0, -2], [0, 0, 0, 0.2, -2, 0, -20]],
        "off": [0.1, -0.5, 0.0],
        "sung_expr": [[0, 0, 0], [40, 0, 0], [0, -6, 0]],
    }
    Xk, Y = co.candidate_rows(X, cand, [[0, 0, 0]] * 3)
    assert len(Xk) == 2 and Y[:, 0] == pytest.approx([0.1, -0.9])  # -.5 sung with +40 cents: the voice is .9 flat
    with pytest.raises(ValueError):
        co.candidate_rows(X[:2], cand, [[0, 0, 0]] * 3)


def test_add_many_writes_once_and_skips_what_it_has(tmp_path, monkeypatch):
    monkeypatch.setattr(co, "DATA", tmp_path)
    X, Y = np.array([_row(70)] * 3), np.zeros((3, 4))
    assert co.add_many("fp", [(X, Y, "a"), (X, Y, "b"), (X, Y, "a")]) == 6
    assert co.add_many("fp", [(X, Y, "b")]) == 6 and co.add("fp", X, Y, "c") == 9
