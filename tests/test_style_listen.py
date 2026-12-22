"""tools/style_listen.py: the blind listening page, its key and the verdict."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fakes import StandIn
from hinase_toki._audio import SR, read_wav, write_wav

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("style_listen", ROOT / "tools" / "style_listen.py")
sl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sl)


def _takes(folder, count=3):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for k in range(1, count + 1):
        plain = write_wav(folder / f"{k}_plain.wav", np.full(SR // 10, 0.1, np.float32))
        styled = write_wav(folder / f"{k}_styled.wav", np.full(SR // 10, 0.2, np.float32))
        out.append((Path(plain), Path(styled)))
    return out


def test_the_page_plays_both_takes_blind_and_the_key_says_which_is_which(tmp_path):
    takes = _takes(tmp_path / "takes")
    path = sl.page("shout", takes, tmp_path / "listen", code="abc123", seed=5)
    text = path.read_text(encoding="utf-8")
    assert path.name == "listen_abc123.html" and "http" not in text  # nothing from the network
    assert text.count("<fieldset>") == 3 and text.count("<audio ") == 6
    for name in sl.NAMES:  # every way of singing is offered alike: the page does not say which one it is
        assert text.count(f'value="{name}"') == 3
    assert len(sl.NAMES) == 16 and "plain" not in text.lower().replace("plain voice", "") and "styled.wav" not in text
    key = json.loads((tmp_path / "listen" / "listen_abc123.key.json").read_text(encoding="utf-8"))
    assert key["style"] == "shout" and [t["take"] for t in key["takes"]] == [0, 1, 2]
    for t in key["takes"]:  # the styled take (0.2) is where the key says, under a name that says nothing
        letter = t["styled"].lower()
        audio, _ = read_wav(tmp_path / "listen" / f"abc123_{t['take'] + 1}{letter}.wav")
        assert np.abs(audio).max() == pytest.approx(0.2, abs=0.01)
        other, _ = read_wav(tmp_path / "listen" / f"abc123_{t['take'] + 1}{'b' if letter == 'a' else 'a'}.wav")
        assert np.abs(other).max() == pytest.approx(0.1, abs=0.01)


def test_the_order_is_drawn_for_each_take_and_the_same_for_the_same_seed(tmp_path):
    takes = _takes(tmp_path / "takes", 8)

    def order(seed, folder):
        sl.page("lead", takes, tmp_path / folder, code="c", seed=seed)
        key = json.loads((tmp_path / folder / "listen_c.key.json").read_text(encoding="utf-8"))
        return [t["styled"] for t in key["takes"]]

    assert order(1, "a") == order(1, "b")
    assert {*order(1, "a"), *order(2, "c")} == {"A", "B"}  # both orders occur
    drawn = sl.page("lead", takes[:1], tmp_path / "d")  # no code, no seed: drawn
    assert drawn.name.startswith("listen_") and len(drawn.stem) == len("listen_") + 6


def test_a_style_outside_the_list_is_added_to_the_pick(tmp_path):
    text = sl.page("mine", _takes(tmp_path / "t", 1), tmp_path / "o", code="x", seed=1).read_text(encoding="utf-8")
    assert text.count('value="mine"') == 1 and text.count('value="lead"') == 1


def test_the_verdict_needs_the_name_right_and_not_processed_on_two_of_three():
    key = {"code": "k", "style": "shout", "takes": [{"take": i, "styled": "A"} for i in range(3)]}

    def answers(*rows):
        return {
            "code": "k",
            "answers": [{"take": i, "styled": s, "name": n, "processed": p} for i, (s, n, p) in enumerate(rows)],
        }

    good = sl.verdict(answers(("A", "shout", "no"), ("B", "shout", "no"), ("A", "rock", "no")), key)
    assert good["passed"] and good["count"] == 2
    assert [t["told"] for t in good["takes"]] == [True, False, True] and [t["named"] for t in good["takes"]] == [
        True,
        True,
        False,
    ]
    processed = sl.verdict(answers(("A", "shout", "yes"), ("A", "shout", "yes"), ("A", "shout", "no")), key)
    assert not processed["passed"] and processed["count"] == 1
    assert not sl.verdict(answers(("A", "rock", "no"), ("A", "belt", "no"), ("A", "shout", "no")), key)["passed"]
    assert not sl.verdict({"code": "k", "answers": []}, key)["passed"]  # nothing answered
    with pytest.raises(ValueError, match="page"):
        sl.verdict({"code": "other", "answers": []}, key)


def test_the_command_sings_or_takes_stored_takes_and_gives_the_verdict(tmp_path, voice_dir, monkeypatch, capsys):
    import hinase_toki as toki
    from hinase_toki.voice import Voice

    with pytest.raises(SystemExit, match="--out"):
        sl.main(["shout"])
    with pytest.raises(SystemExit, match="--voice VOICE"):
        sl.main(["shout", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="no <n>_plain.wav"):
        sl.main(["shout", "--takes", str(tmp_path), "--out", str(tmp_path / "o")])
    _takes(tmp_path / "takes")
    assert sl.main(["shout:0.5", "--takes", str(tmp_path / "takes"), "--out", str(tmp_path / "o")]) == 0
    written = Path(capsys.readouterr().out.strip())
    key_path = written.with_name(written.stem + ".key.json")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert key["style"] == "shout" and len(key["takes"]) == 3

    N = toki.Note
    score = tmp_path / "s.toki.yaml"
    toki.Score([N("か", "A4", 1), N("ぜ", "C5", 2)], tempo=120).save(score)
    monkeypatch.setattr(toki, "load", lambda name: Voice(name, _session=StandIn))
    args = ["lead", "--voice", str(voice_dir), "--seeds", "1", "--score", str(score), "--out", str(tmp_path / "sung")]
    assert sl.main(args) == 0
    assert "listen_" in capsys.readouterr().out
    assert (tmp_path / "sung" / "takes" / "1_plain.wav").exists() and (
        tmp_path / "sung" / "takes" / "1_styled.wav"
    ).exists()

    answers = tmp_path / "answers.json"
    rows = [{"take": i, "styled": "A", "name": "shout", "processed": "no"} for i in range(3)]
    answers.write_text(json.dumps({"code": key["code"], "answers": rows}), encoding="utf-8")
    with pytest.raises(SystemExit, match="--key"):
        sl.main(["--verdict", str(answers)])
    assert sl.main(["--verdict", str(answers), "--key", str(key_path)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    rows[0]["processed"] = rows[1]["processed"] = "yes"
    answers.write_text(json.dumps({"code": key["code"], "answers": rows}), encoding="utf-8")
    assert sl.main(["--verdict", str(answers), "--key", str(key_path)]) == 1


def test_one_take_is_not_enough_to_pass():
    key = {"code": "k", "style": "shout", "takes": [{"take": 0, "styled": "A"}]}
    one = sl.verdict({"code": "k", "answers": [{"take": 0, "styled": "A", "name": "shout", "processed": "no"}]}, key)
    assert one["count"] == 1 and one["passed"] is False and one["needed"] == 2
    two = {"code": "k", "style": "shout", "takes": [{"take": i, "styled": "A"} for i in range(2)]}
    rows = [{"take": i, "styled": "A", "name": "shout", "processed": "no"} for i in range(2)]
    assert sl.verdict({"code": "k", "answers": rows}, two)["passed"] is True  # two that count, of two


def test_answers_that_are_not_answers_are_refused_by_name(tmp_path, capsys):
    key = {"code": "k", "style": "shout", "takes": [{"take": i, "styled": "A"} for i in range(3)]}
    for answers in ({"code": "k", "answers": "yes"}, {"code": "k", "answers": ["shout"]}, {"code": "k"}, ["k"]):
        with pytest.raises(ValueError, match="answers"):
            sl.verdict(answers, key)
    with pytest.raises(ValueError, match="key"):
        sl.verdict({"code": "k", "answers": []}, {"code": "k", "style": "shout", "takes": "all"})
    a, k = tmp_path / "a.json", tmp_path / "k.json"
    a.write_text('{"code": "k", "answers": "yes"}', encoding="utf-8")
    k.write_text(json.dumps(key), encoding="utf-8")
    with pytest.raises(SystemExit, match="a.json: .*answers"):
        sl.main(["--verdict", str(a), "--key", str(k)])
    a.write_text('{"code": "k", "ans', encoding="utf-8")
    with pytest.raises(SystemExit, match="a.json: not JSON"):
        sl.main(["--verdict", str(a), "--key", str(k)])
    for seeds in ("", "one", "0"):
        with pytest.raises(SystemExit, match="--seeds"):
            sl.main(["shout", "--voice", "none", "--out", str(tmp_path / "o"), "--seeds", seeds])


def test_a_page_of_more_takes_needs_two_of_every_three():
    def run(takes, right):
        key = {"code": "c", "style": "shout", "takes": [{"take": k, "styled": "A"} for k in range(takes)]}
        rows = [
            {"take": k, "name": "shout" if k < right else "lead", "processed": "no" if k < right else "yes"}
            for k in range(takes)
        ]
        return sl.verdict({"code": "c", "answers": rows}, key)

    assert run(10, 2)["passed"] is False and run(10, 2)["needed"] == 7 and run(10, 2)["count"] == 2
    assert run(10, 6)["passed"] is False and run(10, 7)["passed"] is True
    assert run(3, 2)["passed"] is True and run(3, 2)["needed"] == 2 and run(3, 1)["passed"] is False
    assert run(4, 2)["passed"] is False and run(4, 3)["passed"] is True and run(6, 4)["passed"] is True
    assert run(2, 2)["passed"] is True and run(1, 1)["passed"] is False  # never fewer than two


def test_answers_whose_take_is_no_number_are_refused_by_name(tmp_path, capsys):
    key = {"code": "c", "style": "shout", "takes": [{"take": k, "styled": "A"} for k in range(3)]}
    for take in ([0], {"a": 1}, "0", None, True, 1.5):
        with pytest.raises(ValueError, match="not what the page saves"):
            sl.verdict({"code": "c", "answers": [{"take": take, "name": "shout", "processed": "no"}]}, key)
    with pytest.raises(ValueError, match="the key is not"):
        sl.verdict({"code": "c", "answers": []}, {**key, "takes": [{"take": [0], "styled": "A"}]})
    answers, keyfile = tmp_path / "a.json", tmp_path / "k.json"
    answers.write_text(json.dumps({"code": "c", "answers": [{"take": [0]}]}), encoding="utf-8")
    keyfile.write_text(json.dumps(key), encoding="utf-8")
    with pytest.raises(SystemExit, match="a.json: the answers are not what the page saves"):
        sl.main(["--verdict", str(answers), "--key", str(keyfile)])
    with pytest.raises(SystemExit, match="--seeds"):
        sl.main(["shout", "--takes", str(tmp_path), "--out", str(tmp_path / "o"), "--seeds", "\u00b2"])


def _key(**more):
    return {"code": "c", "style": "shout", "takes": [{"take": k, "styled": "A"} for k in range(3)], **more}


def _answers(count=3, name="shout"):
    return {"code": "c", "answers": [{"take": k, "name": name, "processed": "no"} for k in range(count)]}


@pytest.mark.parametrize(
    "key",
    [
        _key(takes=[{"take": 0}, {"take": 1}, {"take": 2}]),  # no `styled`
        _key(takes=[{"take": 0, "styled": "C"}, {"take": 1, "styled": "A"}]),
        _key(takes=[{"take": 0, "styled": "A"}] * 3),  # one take three times: one answer would count three times
        _key(takes=[]),
        _key(style=None),
        _key(style=""),
        _key(style=["shout"]),
        {k: v for k, v in _key().items() if k != "style"},
    ],
)
def test_a_key_that_is_not_what_the_page_writes_is_refused_by_name(key, tmp_path):
    for answers in (_answers(), _answers(1), _answers(name=None)):
        with pytest.raises(ValueError, match="the key is not a page's listen_<code>.key.json"):
            sl.verdict(answers, key)
    a, k = tmp_path / "a.json", tmp_path / "k.json"
    a.write_text(json.dumps(_answers()), encoding="utf-8")
    k.write_text(json.dumps(key), encoding="utf-8")
    with pytest.raises(SystemExit, match="the key is not a page's"):
        sl.main(["--verdict", str(a), "--key", str(k)])


def test_a_page_on_which_no_way_of_singing_was_picked_does_not_pass_and_a_take_answered_twice_is_refused():
    got = sl.verdict(_answers(name=None), _key())  # the page saves a name not picked as null
    assert got["passed"] is False and got["count"] == 0 and [t["named"] for t in got["takes"]] == [False] * 3
    assert sl.verdict(_answers(), _key())["passed"] is True
    twice = {"code": "c", "answers": [*_answers(1)["answers"], *_answers(1)["answers"]]}
    with pytest.raises(ValueError, match="a take twice"):
        sl.verdict(twice, _key())


def test_the_listening_command_ends_with_a_message_and_not_with_a_traceback(tmp_path, voice_dir, monkeypatch):
    import hinase_toki as toki
    from hinase_toki.voice import Voice

    loaded = []
    monkeypatch.setattr(toki, "load", lambda name: loaded.append(name) or Voice(name, _session=StandIn))
    out = tmp_path / "listen"
    with pytest.raises(SystemExit, match="feel: one of .*not 'nosuchfeel'"):
        sl.main(["nosuchfeel", "--voice", str(voice_dir), "--out", str(out), "--seeds", "1"])
    with pytest.raises(SystemExit, match="--score: no such file: .*none.yaml"):
        sl.main(["lead", "--voice", str(voice_dir), "--out", str(out), "--score", str(tmp_path / "none.yaml")])
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    for source in (["--voice", str(voice_dir)], ["--takes", str(_takes(tmp_path / "takes")[0][0].parent)]):
        with pytest.raises(SystemExit, match="--out: .*file is a file"):
            sl.main(["lead", *source, "--out", str(file), "--seeds", "1"])
    with pytest.raises(SystemExit, match="--seeds: whole numbers from 1 to 999999999"):
        sl.main(["lead", "--voice", str(voice_dir), "--out", str(out), "--seeds", "9" * 30])
    assert loaded == [] and not out.exists()  # each said before a model is loaded
    binary = tmp_path / "b.toki.yaml"
    binary.write_bytes(bytes(range(256)))
    with pytest.raises(SystemExit, match="--score: .*b.toki.yaml: not a score that can be read"):
        sl.main(["lead", "--voice", str(voice_dir), "--out", str(out), "--seeds", "1", "--score", str(binary)])
