// A phrase that is kept is the phrase a fresh engine sings: the Python inside engine.mjs, natively, with graphs that answer every change
// of what they are given. Needs `pip install hinase-toki==17.4`; without it there is nothing to run here.
const { spawnSync } = require("child_process"), path = require("path"), root = path.join(__dirname, "../..");
const py = String.raw`
import copy, hashlib, json, random, re, sys, tempfile, types, logging
from pathlib import Path
try: import hinase_toki
except ImportError: print("hinase-toki is not installed: skipped\n0 passed, 0 failed"); sys.exit(0)
import numpy as np
root = Path(sys.argv[1]); sys.path.insert(0, str(root / "tests")); from fakes import TOKI_JSON, make_voice_dir
logging.disable(logging.CRITICAL)
src = (root / "docs/studio/engine.mjs").read_text(encoding="utf-8"); py = re.sub(r"\\([\\\x60$])", r"\1", re.search(r"const PY = \x60(.*?)\n\x60;", src, re.S)[1])
ffi = types.ModuleType("pyodide.ffi"); ffi.run_sync = ffi.to_js = lambda x, *a, **k: x; sys.modules["pyodide"] = types.ModuleType("pyodide"); sys.modules["pyodide.ffi"] = ffi
work = Path(tempfile.mkdtemp()); voice = make_voice_dir(work / "voice", {**TOKI_JSON, "noise_inputs": True, "tension": {"folder": "tension", "bias": 1.9}}); (voice / "tension").mkdir(); [(voice / "tension" / f"x.{k}.onnx").write_bytes(b"") for k in ("linguistic", "variance")]
(voice / "acoustic/dsconfig.yaml").write_text("".join(f"use_{k}_embed: true\n" for k in ("key_shift", "speed", "energy", "tension"))); E = {"__name__": "engine"}
exec(compile(py.replace('"/work', f'"{work}/work').replace('Path("/voice")', f'Path("{voice}")'), "engine.mjs", "exec"), E)
class Spec: name, shape = "noise", [1, 1, 4, -1]
class Graph:   # noise out of all that goes in: nothing can change unseen
    ran = 0
    def __init__(self, path): self.kind = path.name.split(".")[-2] if path.parent.name in ("variance", "tension") else path.parent.name
    def get_inputs(self): return [Spec] if self.kind in ("pitch", "variance", "acoustic") else []
    def run(self, _, f):
        Graph.ran += 1; h = hashlib.sha256(self.kind.encode())
        for k in sorted(f): a = np.ascontiguousarray(f[k]); h.update(f"{k}{a.shape}{a.dtype}".encode() + a.tobytes())
        r = np.random.default_rng(int(h.hexdigest()[:15], 16)); some = lambda *shape: r.standard_normal(shape).astype("float32")
        if self.kind == "linguistic": n = f["tokens"].shape[1]; return [some(1, n, 4), np.zeros((1, n), bool)]
        if self.kind == "dur": return [abs(some(1, f["ph_midi"].shape[1])) * 9 + 1]
        if self.kind == "pitch": return [f["pitch"] + some(*f["pitch"].shape) / 5]
        if self.kind == "variance": return [some(*f["pitch"].shape) - 20 for k in ("energy", "breathiness", "voicing", "tension") if k in f]
        return [some(1, f["f0"].shape[1], 8) if self.kind == "acoustic" else some(1, f["f0"].shape[1] * 512) / 9]
class Bridge:
    focus = staticmethod(lambda: 0); fresh = staticmethod(lambda: False); segments = staticmethod(lambda text: None)
    def stage(self, i, kind): self.sang += [i] if kind == "sing" else []
    def phrase(self, text, audio): self.told.append((text, np.array(audio).tobytes()))
E["WebSession"], E["bridge"] = Graph, (b := Bridge())
def sing(p):
    b.sang, b.told = [], []; report, audio = E["sing"](json.dumps(p)); report = json.loads(report); assert "error" not in report or "부를 음표" in report["error"], report; report.pop("reused", 0)
    return b.sang, (report, None if audio is None else np.asarray(audio).tobytes(), sorted(b.told))
def fresh(p):
    was, E["_kept"] = E["_kept"], {}
    try: return sing(p)[1]
    finally: E["_kept"] = was
ok = bad = 0
def check(name, true, extra=""):
    global ok, bad
    if true: ok += 1
    else: bad += 1; print("FAIL", name, extra)
def line(words, at=0, size=0.5, first=1, tone=60): return [{"id": first + i, "start": at + i * size, "len": size, "tone": tone + i % 5, "lyric": w} for i, w in enumerate(words)]
def song(*lines, **more): return {"tempo": 200, "sig": [4, 4], "feel": "plain", "takes": {}, "steps": 10, "whisper": True, "vibrato": True, "curves": {}, "notes": [n for l in lines for n in l], **more}

# a curve that moves only at the end of a phrase whose notes are shorter than a frame
tiny = song(line("らかなと" * 10, size=1 / 64), line("わ", 40 / 64, 1, 99)); end = 40 / 64 + 1; bend = lambda v: {**tiny, "curves": {"pitch": [[end + 1.14, 0], [end + 1.19, v], [end + 9, v]]}}
sing(bend(0)); check("a curve over the last frames of many very short notes is heard", sing(bend(200))[1] == fresh(bend(200)))

# what an edit asks to be sung again
A, B = line("かぜらとく", 8), line("なすてあわ", 18, first=11, tone=62); two = song(A, B); sing(two)
def again(name, p, want): got = sing(p); check(name, got[0] == want and got[1] == fresh(p), got[0])
again("nothing new: nothing is sung", two, []); again("one phrase edited: that one", song(A, [{**B[0], "tone": 70}, *B[1:]]), [1]); again("and back: none", two, [])
again("a phrase put in front: that one", song(line("ぼく", 0, first=30), A, B), [0])
again("another take of the second", {**two, "takes": {"13": 4}}, [1]); again("a curve over the first alone", {**two, "curves": {"dynamics": [[8, 0], [9, 5], [10, 0]]}}, [0]); again("a curve in the rest between them", {**two, "curves": {"dynamics": [[13, 0], [13.2, 5], [13.4, 0]]}}, [])
again("words sung twice alike: once", song(A, [{**n, "id": n["id"] + 20, "start": n["start"] + 24} for n in B], [{**n, "id": n["id"] + 40, "start": n["start"] + 48} for n in B]), [])

# songs and edits by chance
R = random.Random(5); words = [*"かぜらとあくわてなすぼ" * 2, "ー", "R", "AP"]; feels = ["exact", "plain", "", "lead", "rock", "husky"]; count = [100]
RANGE = {"vib": (0, 1), "cents": (-50, 50), "scoop": (0, 2), "fall": (0, 2), "dyn": (-6, 6), "br": (-6, 6), "ten": (-3, 3), "voi": (-30, 0), "tilt": (-3, 3), "vib_rate": (4, 7), "rough": (0, 1), "flat": (0, 1), "expr": (0, 1)}
LANE = {"pitch": (0, 150), "dynamics": (0, 6), "breathiness": (0, 6), "voicing": (0, 6), "velocity": (1, 1.5), "roughness": (0, 0.8), "tension": (0, 2)}
def new(at): count[0] += 1; return {"id": count[0], "start": at, "len": R.choice([0.125, 0.25, 1 / 3, 0.5, 1, 2]), "tone": R.randint(52, 80), "lyric": R.choice(words)}
def some():
    at, ns = R.choice([0, 0.5, 4]), []
    for _ in range(R.randint(2, 4)):
        for _ in range(R.randint(2, 6)): ns.append(new(at)); at += ns[-1]["len"]
        at += R.choice([0.5, 1, 2, 4])
    return song(ns, tempo=R.choice([60, 120, 133]), feel=R.choice(feels))
def edited(p):
    p = copy.deepcopy(p); ns = p["notes"]; n = R.choice(ns); end = max(x["start"] + x["len"] for x in ns); what = R.choice("tone lyric len expr expr del insert take feel whisper vibrato tempo tempos curve curve curve point shift later steps".split())
    if what in ("tone", "lyric", "len"): n[what] = new(0)[what]
    elif what == "expr": k = R.choice(list(RANGE)); n.setdefault("expr", {})[k] = round(R.uniform(*RANGE[k]), 2)
    elif what == "del" and len(ns) > 2: ns.remove(n)
    elif what == "insert": ns.append(new(end + R.choice([0, 0.5, 1, 4])))
    elif what == "take": p["takes"][str(n["id"])] = R.randint(1, 5)
    elif what == "feel": p["feel"] = R.choice(feels)
    elif what in ("whisper", "vibrato"): p[what] = not p[what]
    elif what == "tempo": p["tempo"] = R.choice([60, 90, 133, 200])
    elif what == "tempos": p["tempos"] = [[b, R.choice([60, 100, 150])] for b in sorted(R.sample([2, 4, 6.5, 8, 12], R.randint(0, 3)))]
    elif what == "curve": k = R.choice(list(LANE)); o, v = LANE[k]; a, d = R.uniform(0, end), R.choice([0.03, 0.5, 2, 30]); p["curves"][k] = [[a, o], [a + d / 3, o + (v - o) * R.random()], [a + d, R.choice([o, v])]]
    elif what == "point" and p["curves"]: R.choice(R.choice(list(p["curves"].values())))[1] += 0.1
    elif what == "shift": n["start"] = max(0, n["start"] + R.choice([-0.5, 0.25, 1]))
    elif what == "later":
        d = R.choice([1, 4, 1 / 3])
        for x in ns: x["start"] += d
        for c in p["curves"].values():
            for q in c: q[0] += d
    elif what == "steps": p["steps"] = 50 - p["steps"]
    return p, what
wrong = []
for _ in range(5):
    p, what = some(), "new"
    for _ in range(8):
        if sing(p)[1] != fresh(p): wrong.append(what)
        p, what = edited(p)
check("40 songs edited by chance: each as a fresh engine sings it, to the bit", not wrong, wrong)
print(f"{ok} passed, {bad} failed"); sys.exit(bool(bad))
`;
const r = spawnSync("python3", ["-", root], { input: py, encoding: "utf8" });
console.log(r.error ? "python3 is not here: skipped\n0 passed, 0 failed" : (r.stdout + r.stderr.split("\n").slice(-6).join("\n")).trim()); process.exit(r.error ? 0 : r.status);
