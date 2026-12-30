# ruff: noqa
# fmt: off
"""Checks of how the editor reads and writes files, run natively: python tests/studio/files.py
The Python inside engine.mjs against small made-up songs. Needs `pip install hinase-toki==17.6`."""
import io, json, re, sys, tempfile, types, zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here / "../../docs/studio/engine.mjs").resolve().read_text(encoding="utf-8")
py = re.sub(r"\\([\\`$])", r"\1", re.search(r"const PY = `(.*?)\n`;", src, re.S)[1])
ffi = types.ModuleType("pyodide.ffi"); ffi.run_sync = ffi.to_js = lambda x, *a, **k: x
sys.modules["pyodide"] = types.ModuleType("pyodide"); sys.modules["pyodide.ffi"] = ffi
work = tempfile.mkdtemp(); E = {"__name__": "engine"}
exec(compile(py.replace('"/work', f'"{work}/work').replace('"/cache', f'"{work}/cache'), "engine.mjs", "exec"), E)
import mido, yaml

class Js(bytes):
    def to_py(self): return bytes(self)
def load(name, data, pick=None): return json.loads(E["load"](name, Js(data.encode() if isinstance(data, str) else data), pick))
def refused(name, data):
    try: load(name, data)
    except Exception as e: return str(e) or type(e).__name__
    return ""
ok = bad = 0
def check(name, true, extra=""):
    global ok, bad
    if true: ok += 1
    else: bad += 1; print("FAIL", name, extra)
line = lambda p: [(round(n["start"], 4), round(n["len"], 4), n["tone"], n["lyric"]) for n in p["notes"]]
sung = lambda p: " ".join(n["lyric"] for n in p["notes"])

# ---- MusicXML
def note(step="C", dur=4, lyric=None, octave=4, more="", alter=None, voice=1, before="", syl="single"):
    words = lyric if isinstance(lyric, dict) else {1: lyric} if lyric else {}
    return (f"<note>{before}<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter is not None else "") + f"<octave>{octave}</octave></pitch><duration>{dur}</duration><voice>{voice}</voice>{more}"
            + "".join(f'<lyric number="{k}"><syllabic>{syl}</syllabic><text>{v}</text></lyric>' for k, v in words.items()) + "</note>")
REST = "<note><rest/><duration>{}</duration><voice>1</voice></note>"
HEAD = '<attributes><divisions>4</divisions><time><beats>{}</beats><beat-type>{}</beat-type></time></attributes>'
def score(*parts, names=None):
    names = names or [f"P{i}" for i in range(len(parts))]
    return ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd"><score-partwise version="4.0"><part-list>'
            + "".join(f'<score-part id="P{i}"><part-name>{n}</part-name></score-part>' for i, n in enumerate(names)) + "</part-list>"
            + "".join(f'<part id="P{i}">' + "".join(f'<measure number="{k + 1}">{m}</measure>' for k, m in enumerate(ms)) + "</part>" for i, ms in enumerate(parts)) + "</score-partwise>")
H = HEAD.format(4, 4); TEMPO = '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>90</per-minute></metronome></direction-type><sound tempo="90"/></direction>'
p = load("a.musicxml", score([H + TEMPO + note("C", 4, "さ") + note("D", 8, "く", more='<tie type="start"/>') + REST.format(4), note("D", 4, "ら", alter=1) + note("E", 12)]))
check("notes, a rest, words, a held note", line(p) == [(0, 1, 60, "さ"), (1, 2, 62, "く"), (4, 1, 63, "ら"), (5, 3, 64, "ー")], line(p)); check("tempo and metre", p["tempo"] == 90 and p["sig"] == [4, 4], [p["tempo"], p["sig"]])
p = load("a.xml", score([H + REST.format(12) + note("D", 4, "あ", more='<tie type="start"/>'), note("D", 16, more='<tie type="stop"/><tie type="start"/>'), note("D", 4, more='<tie type="stop"/>') + note("D", 12, "い")])); check("a tie over two bar lines", line(p) == [(3, 6, 62, "あ"), (9, 3, 62, "い")], line(p))
third = "<attributes><divisions>12</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>" + "".join(note("C", 4, x) for x in "かきく") + note("C", 12, "け")
p = load("a.xml", score([third])); check("triplets", [round(n["start"] * 3) for n in p["notes"]] == [0, 1, 2, 3] and abs(p["notes"][1]["start"] - 1 / 3) < 1e-6 and p["sig"] == [2, 4], line(p))
p = load("a.xml", score([H.replace("</attributes>", "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic><octave-change>-1</octave-change></transpose></attributes>") + note("C", 16, "あ", 5)])); check("a transposing part sounds lower", p["notes"][0]["tone"] == 72 - 14, line(p))
p = load("a.xml", score([H + REST.format(0).replace("<duration>0</duration>", "<duration>0</duration>") + note("C", 4, "あ"), note("D", 16, "い")])); check("a pickup keeps the bar lines", [x[0] for x in line(p)] == [3, 4], line(p))
REP, FWD = '<barline><repeat direction="backward"/></barline>', '<barline><repeat direction="forward"/></barline>'
end = lambda n, back="": f'<barline><ending number="{n}" type="start"/></barline>', lambda n, back="": f'<barline><ending number="{n}" type="stop"/>{back}</barline>'
p = load("a.xml", score([H + note("C", 16, "あ"), FWD + note("D", 16, {1: "い", 2: "う"}), end[0](1) + note("E", 16, "え") + end[1](1, '<repeat direction="backward"/>'), end[0](2) + note("F", 16, {2: "お"}) + end[1](2), note("G", 16, "か")]))
check("a repeat with two endings and two verses", sung(p) == "あ い え う お か" and [n["tone"] for n in p["notes"]] == [60, 62, 64, 62, 65, 67], line(p)); check("nothing left out", not [x for x in p["lost"] if "가사" in x], p["lost"])
p = load("a.xml", score([H + note("C", 16, {1: "あ", 2: "い", 3: "う"}) + REP, note("D", 16, "え")])); check("a repeat sings the second verse", sung(p) == "あ い え", sung(p)); check("the third verse is told", any("3절 가사" in x for x in p["lost"]), p["lost"])
s = lambda **k: "<direction><direction-type><words>x</words></direction-type><sound " + " ".join(f'{a}="{b}"' for a, b in k.items()) + "/></direction>"
p = load("a.xml", score([H + note("C", 16, "あ"), s(segno="1") + note("D", 16, "い"), note("E", 16, "う") + s(tocoda="1"), note("F", 16, "え") + s(dalsegno="1"), s(coda="1") + note("G", 16, "お")])); check("D.S. al Coda", sung(p) == "あ い う え い う お", sung(p))
w = lambda t: f"<direction><direction-type><words>{t}</words></direction-type></direction>"
p = load("a.xml", score([H + note("C", 16, "あ"), note("D", 16, "い") + w("Fine"), note("E", 16, "う") + w("D.C. al Fine")])); check("D.C. al Fine, only written", sung(p) == "あ い う あ い", sung(p))
p = load("a.xml", score([H + note("C", 4, "sa", syl="begin") + note("C", 4, "ku-", syl="middle") + note("C", 4, "kit", syl="begin") + note("C", 4, "to", syl="end")])); check("romaji", sung(p) == "さ く きっ と", sung(p))
p = load("a.xml", score([H + note("C", 4, "1. ゆ、") + note("C", 4, "사") + note("C", 4, "君") + '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><lyric><text>い</text><elision> </elision><text>の</text></lyric></note>'])); check("words as they are written", sung(p) == "ゆ 사 君 いの", sung(p))
p = load("a.xml", score([H + note("C", 8, "き") + note("E", 8, "っ")])); check("a stop on a note of its own closes the vowel held up to it", sung(p) == "き ーっ", sung(p))
p = load("a.xml", score([H + note("C", 8, "あ") + note("E", 8, before="<chord/>") + note("G", 8, "い") + "<note><grace/><pitch><step>A</step><octave>4</octave></pitch><voice>1</voice></note>"])); check("a chord: its top note with the words", line(p) == [(0, 2, 64, "あ"), (2, 2, 67, "い")], line(p)); check("chord and grace notes are told", any("화음" in x for x in p["lost"]) and any("꾸밈음 1개" in x for x in p["lost"]), p["lost"])
sop, alto = [H + "".join(note("C", 4, x, 5) for x in "さくらさ") + "<backup><duration>16</duration></backup>" + "".join(note("E", 4, None, 4, voice=2) for _ in range(4))] * 4, [H + note("C", 16, None, 3)] * 4
p = load("a.xml", score(sop, alto, names=["코러스", "피아노"])); check("voices of a part are named", [t["name"] for t in p["tracks"]] == ["코러스 1성부", "코러스 2성부", "피아노"], p["tracks"]); check("the words settle it", [t["can"] for t in p["tracks"]] == [True, False, False] and p["track"] == 0, p["tracks"])
q = load("a.xml", score(sop, alto, names=["코러스", "피아노"]), 1); check("the second voice sings the first one's words", q["track"] == 1 and q["notes"][0]["tone"] == 64 and sung(q)[:7] == "さ く ら さ", line(q)[:4])
tw = '<score-timewise><part-list><score-part id="A"><part-name>노래</part-name></score-part></part-list><measure number="1"><part id="A">' + H + note("C", 16, "あ") + '</part></measure><measure number="2"><part id="A">' + note("D", 16, "い") + "</part></measure></score-timewise>"; check("timewise", line(load("a.xml", tw)) == [(0, 4, 60, "あ"), (4, 4, 62, "い")])
p = load("a.xml", score([H + TEMPO + note("C", 16, "あ"), TEMPO.replace("90", "180") + note("D", 16, "い")])); check("a change of tempo is kept", p["tempo"] == 90 and p["tempos"] == [[4, 180]] and p["notes"][1]["len"] == 4 and not p["lost"], [line(p), p["tempos"], p["lost"]])
def mxl(files, method=zipfile.ZIP_DEFLATED):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", method) as z:
        for k, v in files.items(): z.writestr(k, v)
    return b.getvalue()
one = score([H + note("C", 16, "あ")]); box = '<container><rootfiles><rootfile full-path="{}"/></rootfiles></container>'
check(".mxl", sung(load("a.mxl", mxl({"META-INF/container.xml": box.format("s/x.xml"), "z.xml": "<no/>", "s/x.xml": one}))) == "あ"); check(".mxl without a container", sung(load("a.mxl", mxl({"x.musicxml": one}))) == "あ"); check("utf-16", sung(load("a.xml", one.replace("UTF-8", "UTF-16").encode("utf-16"))) == "あ")
# what may do harm
E["XML_MAX"] = 3_000_000
check("entities are refused", "XML" in refused("a.xml", '<!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><score-partwise>&b;</score-partwise>')); check("a file of this computer is not read", refused("a.xml", '<!DOCTYPE x [<!ENTITY a SYSTEM "file:///etc/passwd">]><score-partwise>&a;</score-partwise>'))
check("a zip bomb", "너무" in refused("a.mxl", mxl({"a.xml": b" " * 9_000_000}))); check("endless nesting", refused("a.xml", "<a>" * 100000)); check("nothing in it", refused("a.mxl", mxl({"a.txt": "x"}))); check("another XML", refused("a.xml", "<html><body/></html>")); check("cut short", refused("a.xml", one[:-60])); check("no zip", refused("a.mxl", b"PK\3\4junk"))
for a, b in (("<duration>16", "<duration>1e999"), ("<duration>16", "<duration>x"), ("<divisions>4", "<divisions>0"), ("<octave>4", "<octave>nan"), ("<beats>4", "<beats>99999999999"), ("<step>C", "<step>?")): r = refused("a.xml", one.replace(a, b)); check(f"odd numbers: {b}", r in ("", "음표가 없는 악보입니다"), r)
p = load("a.xml", score([H + note("C", 16, "あ"), note("C", 16, "い"), note("C", 16, "い"), note("C", 16, "い")], names=["&lt;img src=x onerror=alert(1)&gt;"])); check("a name is only text", p["tracks"][0]["name"].startswith("<img"), p["tracks"])

lone = [H + note("C", 16, {1: "あ", 2: "い"}), end[0](1) + note("D", 16, "う") + end[1](1, '<repeat direction="backward"/>'), note("E", 16, "え")]
p = load("a.xml", score(lone)); check("only the first ending has a bracket: passed over the last time", sung(p) == "あ う い え", sung(p)); p = load("a.xml", score([lone[0], lone[1].replace('number="1"', 'number="1, 2"'), lone[2]])); check("a bracket for two times, the third goes on", sung(p) == "あ う い う あ え", sung(p))
p = load("a.xml", score([*lone, note("F", 16, "お") + w("D.C.")])); check("after D.C. the last ending", sung(p) == "あ う い え お あ え お", sung(p))
p = load("a.xml", score([H + note("C", 16, "あ", more='<tie type="start"/>'), note("C", 16), note("C", 16, "い", more='<tie type="start"/>'), note("C", 16, "う")])); check("a tie whose end is not written; words of its own are sung", line(p) == [(0, 8, 60, "あ"), (8, 4, 60, "い"), (12, 4, 60, "う")], line(p))
p = load("a.xml", score([H + TEMPO.replace("90", "120") + TEMPO.replace("90", "100") + note("C", 16, "あ")])); check("two tempos in one place: the later one", p["tempo"] == 100 and not p["tempos"], [p["tempo"], p["tempos"]])
p = load("a.xml", score([H + note("C", 4, "ま") + note("D", 4, "っ") + note("E", 4, "て") + note("E", 4, "か")])); check("a stop between two syllables", sung(p) == "ま ーっ て か", sung(p))

# ---- MIDI
def track(notes, name=None, channel=0, program=None, words=None):
    t = mido.MidiTrack(); ev = []
    if name: t.append(mido.MetaMessage("track_name", name=name.encode().decode("latin-1")))
    if program is not None: t.append(mido.Message("program_change", program=program, channel=channel))
    for i, (a, d, n) in enumerate(notes): ev += [(a, 1, mido.Message("note_on", note=n, channel=channel)), (a + d, 0, mido.Message("note_off", note=n, channel=channel))]; ev += [(a, 0.5, mido.MetaMessage("lyrics", text=words[i % len(words)].encode().decode("latin-1")))] if words else []
    at = 0
    for a, _, m in sorted(ev, key=lambda x: x[:2]): t.append(m.copy(time=a - at)); at = a
    return t
def midi(*tracks, type=1):
    m = mido.MidiFile(type=type); m.tracks += tracks; b = io.BytesIO(); m.save(file=b); return b.getvalue()
tune = lambda n, up=0: [(480 * i, 480, 64 + up + i % 5) for i in range(n)]; chords = [(960 * i, 960, x) for i in range(20) for x in (60, 64, 67)]; bass = [(480 * i, 480, 36 + i % 4) for i in range(40)]
can = lambda p: [t["name"] for t in p["tracks"] if t["can"]]
p = load("a.mid", midi(track(chords, "반주"), track(tune(40), "가락"), track(bass, "Bass", 2), track(tune(40), "북", 9))); check("one melody: no question", can(p) == ["가락"] and p["notes"][0]["tone"] == 64, p["tracks"])
p = load("a.mid", midi(track(tune(40), "하나"), track(tune(40, 5), "둘", 1), track(chords, "반주", 2))); check("two melodies: a question", can(p) == ["하나", "둘"], p["tracks"]); q = load("a.mid", midi(track(tune(40), "하나"), track(tune(40, 5), "둘", 1), track(chords, "반주", 2)), 1); check("the one picked", q["track"] == 1 and q["notes"][0]["tone"] == 69, q["track"]); check("range and count", (p["tracks"][0]["notes"], p["tracks"][0]["low"], p["tracks"][0]["high"]) == (40, 64, 68), p["tracks"])
p = load("a.mid", midi(track(tune(40), "하나"), track(tune(40, 5), "둘", 1, words="さくら"))); check("the one with words", can(p) == ["둘"] and sung(p)[:5] == "さ く ら", p["tracks"])
def merged(*ts):
    ev = []
    for t in ts:
        at = 0
        for m in t: at += m.time; ev.append((at, m))
    out, at = mido.MidiTrack(), 0
    for a, m in sorted(ev, key=lambda x: x[0]): out.append(m.copy(time=a - at)); at = a
    return out
flat = midi(merged(track(chords, None, 0, 0), track(tune(40), None, 3, 73), track(bass, None, 1, 33)), type=0); p = load("a.mid", flat); check("all channels on one track: apart", can(p) == ["피리"] and line(p)[0] == (0, 1, 64, "ら"), p["tracks"])
p = load("a.mid", midi(track([]), track(tune(3), "a"))); check("a very short song", len(p["notes"]) == 3 and p["track"] == 1, p["tracks"]); check("no notes", refused("a.mid", midi(track([])))); check("broken", refused("a.mid", b"MThd\0\0\0\6\0\1")) 

p = load("a.mid", midi(track(tune(4), "노래", words=["바", "람", "불", "어"]))); check("Hangul stay Hangul", sung(p) == "바 람 불 어", sung(p)); p = load("a.mid", midi(track(tune(3), "노래", words=["ま", "っ", "て"]))); check("a stop on a note of its own", sung(p) == "ま ーっ て", sung(p))

# ---- USTX
def ustx(*tracks): return yaml.safe_dump({"ustx_version": "0.6", "resolution": 480, "tempos": [{"position": 0, "bpm": 100}], "time_signatures": [{"bar_position": 0, "beat_per_bar": 3, "beat_unit": 4}], "tracks": [{"track_name": n} for n, _ in tracks],
    "voice_parts": [{"name": "p", "track_no": k, "position": 0, "notes": [{"position": 480 * i, "duration": 480, "tone": t, "lyric": l} for i, (t, l) in enumerate(ns)]} for k, (_, ns) in enumerate(tracks)]}, allow_unicode=True).encode()
two = ustx(("빈 트랙", []), ("주 선율", [(60, "か")] * 20), ("화음", [(64, "き")] * 20)); p = load("a.ustx", two); check("ustx: the tracks with notes", can(p) == ["주 선율", "화음"] and sung(p)[:3] == "か か", p["tracks"]); p = load("a.ustx", two, 2); check("ustx: the one picked", p["track"] == 2 and p["notes"][0]["lyric"] == "き" and p["sig"] == [3, 4], p["track"])
p = load("a.ustx", ustx(("하나", [(60, "か")] * 3))); check("ustx: one track", len(p["tracks"]) == 1 and len(p["notes"]) == 3); check("ustx: a lyric that is no text", load("a.ustx", ustx(("a", [(60, ["x"] * 9)] * 3)))["notes"][0]["lyric"] in ("a", "あ"))
def one(*notes): return yaml.safe_dump({"ustx_version": "0.6", "resolution": 480, "tempos": [{"position": 0, "bpm": 100}], "tracks": [{"track_name": "a"}], "voice_parts": [{"name": "p", "track_no": 0, "position": 0, "notes": [{"position": 480 * i, "duration": 480, "tone": 60, **n} for i, n in enumerate(notes)]}]}, allow_unicode=True).encode()
p = load("a.ustx", one({"lyric": "か", "phoneme_overrides": [{"index": 1, "phoneme": "o"}]}, {"lyric": "っ"}, {"lyric": "た"})); check("ustx: a stop after a note with a phoneme of its own", p["notes"][0].get("phonemes") == ["k", "o", "cl"] and p["notes"][0]["len"] == 2, p["notes"][0])
p = load("a.ustx", one({"lyric": "か", "tuning": 30}, {"lyric": "た"})); check("ustx: a note's tuning is kept", p["notes"][0].get("expr") == {"cents": 30} and not p["lost"], [p["notes"][0], p["lost"]])
d, b = E["save"](json.dumps({"tempo": 100, "sig": [4, 4], "notes": [{"id": 1, "start": 0, "len": 1, "tone": 60, "lyric": "か", "expr": {"cents": 30}}]}), "ustx"); n = yaml.safe_load(b)["voice_parts"][0]["notes"][0]; check("ustx: and written", n.get("tuning") == 30 and not json.loads(d)["lost"], [n.get("tuning"), d])
wave = {"length": 50, "period": 175, "depth": 30, "in": 10, "out": 10, "drift": 0}; p = load("a.ustx", one({"lyric": "か", "vibrato": {**wave, "shift": 25}}, {"lyric": "た", "vibrato": {**wave, "shift": 0}})); check("ustx: where a vibrato's wave starts is said to be left out", any("비브라토" in x for x in p["lost"]), p["lost"]); p = load("a.ustx", one({"lyric": "か", "vibrato": {**wave, "shift": 0}}, {"lyric": "た", "vibrato": {**wave, "length": 0, "shift": 25}})); check("ustx: but not where there is none", not p["lost"], p["lost"])
p = load("a.toki.yaml", E["save"](json.dumps({"tempo": 120, "sig": [4, 4], "notes": [{"id": 1, "start": 0, "len": 1, "tone": 60, "lyric": "か"}]}), "toki.yaml")[1]); check("yaml as before", line(p) == [(0, 1, 60, "か")] and p["tracks"] == [], p)
print(f"{ok} passed, {bad} failed"); sys.exit(bool(bad))
