// The hinase-toki Python engine in a worker: Pyodide runs the package unchanged, its graphs run on onnxruntime-web.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const VOICE = "https://huggingface.co/HinaseToki/toki-1.5/resolve/main/";
const FILES = [
  "toki.json", "acoustic/dictionary-ja.txt", "acoustic/dsconfig.yaml", "acoustic/toki_jadur1x_acoustic.languages.json",
  "acoustic/toki_jadur1x_acoustic.phonemes.json", "acoustic/toki_jadur1x_acoustic.self_ja_1.onnx",
  "variance/dictionary-ja.txt", "variance/dsconfig.yaml", "variance/toki_jadur1x_variance.languages.json",
  "variance/toki_jadur1x_variance.phonemes.json", "variance/toki_jadur1x_variance.self_ja_1.linguistic.onnx",
  "variance/toki_jadur1x_variance.self_ja_1.dur.onnx", "variance/toki_jadur1x_variance.self_ja_1.pitch.onnx",
  "variance/toki_jadur1x_variance.self_ja_1.variance.onnx", "vocoder/vocoder.onnx",
];
const q = new URL(self.location.href).searchParams;
const backend = q.get("backend") === "webgpu" ? "webgpu" : "wasm";
const threads = Math.max(1, Number(q.get("threads") || 1));
const wheels = q.get("wheels"); // testing only: wheel URLs instead of PyPI
const status = (text) => self.postMessage({ type: "status", text });

let ort, py;
const T = { float32: Float32Array, int64: BigInt64Array, bool: Uint8Array, int32: Int32Array, float64: Float64Array };
const sessions = {};

async function fetched(path) { // a voice file, kept in the browser's cache after the first visit
  let cache = null, res = null;
  try { cache = await caches.open("toki-1.5"); res = await cache.match(VOICE + path); } catch (e) { cache = null; }
  if (!res) {
    res = await fetch(VOICE + path);
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    const size = Number(res.headers.get("content-length") || 0);
    if (size > 1e6) status(`목소리 내려받는 중: ${path.split("/").pop()} (${(size / 1e6).toFixed(0)} MB)`);
    const buf = await res.arrayBuffer();
    if (cache) { try { await cache.put(VOICE + path, new Response(buf)); } catch (e) { /* kept for this visit only */ } }
    return new Uint8Array(buf);
  }
  return new Uint8Array(await res.arrayBuffer());
}

const bridge = {
  async open(path) {
    const bytes = await fetched(path);
    status(`모델 여는 중: ${path.split("/").pop()}`);
    const s = await ort.InferenceSession.create(bytes, { executionProviders: backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"] });
    sessions[path] = s;
    const meta = (s.inputMetadata || []).map((m) => ({ name: m.name, shape: (m.shape || []).map((d) => (typeof d === "number" ? d : -1)) }));
    return { names: s.inputNames, meta };
  },
  async run(path, names, dtypes, shapes, datas) {
    const s = sessions[path], feeds = {};
    for (let i = 0; i < names.length; i++) {
      const A = T[dtypes[i]];
      const d = datas[i] instanceof A ? datas[i] : new A(datas[i].buffer, datas[i].byteOffset, datas[i].byteLength / A.BYTES_PER_ELEMENT);
      feeds[names[i]] = new ort.Tensor(dtypes[i], d, shapes[i]);
    }
    const out = await s.run(feeds);
    const res = [];
    for (const n of s.outputNames) res.push({ type: out[n].type, dims: out[n].dims, data: await out[n].getData() });
    return res;
  },
  progress(done, total) { self.postMessage({ type: "progress", done, total }); },
};

const PY = `
import sys, types, json, io, wave, re, os
from pathlib import Path
import numpy as np
from pyodide.ffi import run_sync, to_js
fake = types.ModuleType("onnxruntime"); fake.set_seed = lambda s: None; sys.modules["onnxruntime"] = fake

class _In:
    def __init__(self, name, shape): self.name, self.shape = name, shape

class WebSession:
    """An onnxruntime-web session behind the two calls the engine makes: get_inputs() and run(None, feeds)."""
    def __init__(self, path):
        self.rel = str(path).split("/voice/", 1)[1]
        info = run_sync(bridge.open(self.rel)).to_py()
        self._inputs = [_In(m["name"], [int(d) for d in m["shape"]]) for m in info["meta"]]
        self._names = set(info["names"])
    def get_inputs(self): return self._inputs
    def run(self, _, feeds):
        names, dtypes, shapes, datas = [], [], [], []
        for k, a in feeds.items():
            if k not in self._names: continue
            a = np.ascontiguousarray(a)
            names.append(k); dtypes.append("bool" if a.dtype == np.bool_ else str(a.dtype)); shapes.append(list(a.shape))
            datas.append(to_js(a.reshape(-1).view(np.uint8) if a.dtype == np.bool_ else a.reshape(-1)))
        got = run_sync(bridge.run(self.rel, to_js(names), to_js(dtypes), to_js(shapes), to_js(datas)))
        kinds = {"float32": np.float32, "int64": np.int64, "bool": np.bool_, "int32": np.int32, "float64": np.float64}
        return [np.frombuffer(o.data.to_py(), dtype=kinds[o.type]).reshape([int(d) for d in o.dims]).copy() for o in got]

import hinase_toki as toki
from hinase_toki import _rough
def _stft32(y, frames):   # the engine's sliding_window_view makes a view too big for 32-bit wasm
    pad = (_rough.NFFT - _rough.HOP) // 2
    x = np.pad(y, (pad, max(0, (frames - 1) * _rough.HOP + _rough.NFFT - pad - len(y))))
    n = min(frames, (len(x) - _rough.NFFT) // _rough.HOP + 1)
    idx = np.arange(n)[:, None] * _rough.HOP + np.arange(_rough.NFFT)[None, :]
    return np.fft.rfft(x[idx] * _rough._WIN, axis=1)
_rough._stft = _stft32

FT = 512 / 44100
PAD = 0.3
UNITS = {"pitch": "cents", "dynamics": "dB", "breathiness": "dB", "voicing": "dB", "gender": ""}
_voice = None
os.makedirs("/cache", exist_ok=True); os.makedirs("/work", exist_ok=True)

def voice():
    global _voice
    if _voice is None:
        _voice = toki.Voice(Path("/voice"), seed=1, _session=WebSession)
    return _voice

def to_score(project):
    """The editor's notes (start and length in beats, any order) as the engine's score: a line of notes and rests."""
    tempo = float(project["tempo"])
    notes, ids, at = [], [], 0.0
    for n in sorted(project["notes"], key=lambda n: n["start"]):
        start, length = max(float(n["start"]), at), float(n["len"])
        end = float(n["start"]) + length
        if end - start < 1e-6: continue        # hidden under the note before it
        if start - at > 1e-6:
            notes.append(toki.Note.rest(start - at)); ids.append(None)
        notes.append(toki.Note(n["lyric"], int(n["tone"]), end - start)); ids.append(n["id"])
        at = end
    notes.append(toki.Note.rest(1)); ids.append(None)
    score = toki.Score(notes, tempo=tempo)
    for lane, points in (project.get("curves") or {}).items():
        if points and lane in UNITS:
            score.curves[lane] = toki.Curve([(b * 60 / tempo, v) for b, v in points], unit=UNITS[lane])
    return score, ids

def from_score(score):
    tempo = score.tempo if isinstance(score.tempo, (int, float)) else score.tempo[0][1]
    notes, at = [], 0.0
    for n in score:
        if n.midi is not None and n.lyric not in ("", "AP", "SP"):
            notes.append({"start": at, "len": n.beats, "tone": int(n.midi), "lyric": n.lyric})
        at += n.beats
    curves = {}
    for lane, c in score.curves.items():
        if lane in UNITS and c.mode == "add":
            curves[lane] = [[t * float(tempo) / 60, v] for t, v in c.points]
    return {"tempo": float(tempo), "notes": notes, "curves": curves}

def sing(text):
    project = json.loads(text)
    score, ids = to_score(project)
    v = voice()
    feel = project.get("feel") or None
    try:
        plan = v.plan(score, feel=feel)
    except toki.errors.LyricError as e:
        m = re.search(r"note (\\d+)", str(e))
        i = int(m.group(1)) if m else -1
        return json.dumps({"error": str(e), "note": ids[i] if 0 <= i < len(ids) else None}), None
    song = v.render(plan, progress=lambda done, total: bridge.progress(done, total), cache="/cache")
    phrases = []
    for p in plan.phrases:
        t, ph = p.start - PAD, []
        for name, d in zip(p.phonemes, p.durations):
            ph.append([name, round(t, 4), round(d * FT, 4)]); t += d * FT
        phrases.append({"t0": round(p.start - PAD, 4), "ft": FT, "phonemes": ph, "pitch": [round(float(x), 2) for x in p.pitch[::2]]})
    line = plan.performance.line if getattr(plan, "performance", None) is not None else ""
    return json.dumps({"phrases": phrases, "line": line, "reused": int(song.reused or 0), "sr": song.sample_rate}), to_js(song.audio.astype(np.float32))

def load(name, data):
    path = "/work/" + re.sub(r"[^A-Za-z0-9._-]", "_", name)
    Path(path).write_bytes(bytes(data.to_py()))
    return json.dumps(from_score(toki.Score.load(path)))

def save(text, ext):
    score, _ = to_score(json.loads(text))
    path = "/work/out." + ext
    score.save(path)
    return to_js(Path(path).read_bytes())

def info():
    v = voice()
    return json.dumps({"name": v.info.name, "controls": sorted(v.info.controls), "license": v.info.license})
`;

async function boot() {
  status("엔진 준비 중: 계산 라이브러리");
  ort = await import(ORT + (backend === "webgpu" ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads : 1;
  status("엔진 준비 중: Python");
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "pyyaml", "micropip", "packaging"]);
  const micropip = py.pyimport("micropip");
  status("엔진 준비 중: hinase-toki");
  for (const w of wheels ? wheels.split(",") : ["mido", "hinase-toki==17.0"]) await micropip.install.callKwargs(w, { deps: false });
  for (const f of FILES) {
    py.FS.mkdirTree("/voice/" + f.split("/").slice(0, -1).join("/"));
    py.FS.writeFile("/voice/" + f, f.endsWith(".onnx") ? new Uint8Array(0) : await fetched(f));
  }
  py.globals.set("bridge", bridge);
  await py.runPythonAsync(PY);
  self.postMessage({ type: "ready", backend, threads: ort.env.wasm.numThreads, info: JSON.parse(py.globals.get("info")()) });
}

const ready = boot().catch((err) => { self.postMessage({ type: "fatal", text: String((err && err.message) || err) }); throw err; });

self.onmessage = async (e) => {
  const m = e.data;
  try {
    await ready;
    if (m.cmd === "sing") {
      const res = (await py.globals.get("sing").callPromising(JSON.stringify(m.project))).toJs();
      const report = JSON.parse(res[0]);
      if (report.error) self.postMessage({ type: "result", id: m.id, error: report.error, note: report.note });
      else self.postMessage({ type: "result", id: m.id, report, audio: res[1] }, [res[1].buffer]);
    } else if (m.cmd === "load") {
      const project = JSON.parse(await py.globals.get("load").callPromising(m.name, m.bytes));
      self.postMessage({ type: "result", id: m.id, project });
    } else if (m.cmd === "save") {
      const bytes = (await py.globals.get("save").callPromising(JSON.stringify(m.project), m.ext));
      self.postMessage({ type: "result", id: m.id, bytes });
    }
  } catch (err) {
    const text = String((err && err.message) || err);
    const last = text.trim().split("\n").pop();
    self.postMessage({ type: "result", id: m.id, error: last, detail: text });
  }
};
