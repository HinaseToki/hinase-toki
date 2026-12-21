// The hinase-toki Python engine in a worker: Pyodide runs the package unchanged, its graphs run on onnxruntime-web.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const REVISION = "88342e3366ea926b0d9a6645e38fb23491d74e9a"; // the voice files this page was tested with
const VOICE = `https://huggingface.co/HinaseToki/toki-1.5/resolve/${REVISION}/`;
const PACKAGES = ["mido==1.3.3", "hinase-toki==17.0"];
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
// testing only: wheels from this same local server instead of PyPI (ignored anywhere but localhost)
const local = ["127.0.0.1", "localhost"].includes(self.location.hostname);
const wheels = local && q.get("wheels") ? q.get("wheels").split(",").filter((u) => { try { return new URL(u).origin === self.location.origin; } catch (e) { return false; } }) : null;
const status = (text) => self.postMessage({ type: "status", text });

let ort, py, scipyReady = false;
const T = { float32: Float32Array, int64: BigInt64Array, bool: Uint8Array, int32: Int32Array, float64: Float64Array };
const sessions = {};

async function fetched(path) { // a voice file, kept in the browser's cache after the first visit
  let cache = null, res = null;
  try { cache = await caches.open("toki-1.5@" + REVISION.slice(0, 8)); res = await cache.match(VOICE + path); } catch (e) { cache = null; }
  if (!res) {
    try { res = await fetch(VOICE + path); } catch (e) { throw new Error(`목소리 파일을 받지 못했습니다 (huggingface.co, ${path}): ${e.message || e}`); }
    if (!res.ok) throw new Error(`목소리 파일을 받지 못했습니다 (huggingface.co, ${path}): HTTP ${res.status}`);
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
from hinase_toki._score_io import romaji_to_kana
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

LEAD = 1.0  # beats of silence before beat 0, so a note on beat 0 keeps its consonant and breath
HOLD = {"+", "+~", "+*", "-", "ー", "〜", "~"}

def sung_lyric(lyric):
    """A lyric as the engine reads it: OpenUtau's extension marks as a held vowel, romaji as kana, R as a rest."""
    t = (lyric or "").strip()
    if t in HOLD: return "ー"
    if t in ("R", "r", "SP"): return None
    if t == "AP": return "AP"
    if t.isascii() and t.isalpha(): return romaji_to_kana(t)
    return t

def to_score(project, lead=True):
    """The editor's notes (start and length in beats, any order) as the engine's score: a line of notes and rests.
    Where two notes overlap, the earlier one ends where the later starts (as OpenUtau's pen does); a note left with
    no length is not sung and is reported in dropped."""
    tempo = float(project["tempo"])
    order = sorted(project["notes"], key=lambda n: (float(n["start"]), n["id"]))
    spans, dropped = [], []
    for i, n in enumerate(order):
        start, end = float(n["start"]), float(n["start"]) + float(n["len"])
        nxt = order[i + 1] if i + 1 < len(order) else None
        if nxt is not None and float(nxt["start"]) < end: end = float(nxt["start"])
        if end - start < 1e-6: dropped.append(n["id"]); continue
        spans.append((start, end, n))
    notes, ids, at = ([toki.Note.rest(LEAD)], [None], 0.0) if lead else ([], [], 0.0)
    for start, end, n in spans:
        if start - at > 1e-6:
            notes.append(toki.Note.rest(start - at)); ids.append(None)
        lyric = sung_lyric(n["lyric"])
        if lyric is None:
            notes.append(toki.Note.rest(end - start)); ids.append(None)
        elif lyric == "AP":
            notes.append(toki.Note.breath(end - start)); ids.append(None)
        else:
            ph = n.get("phonemes") or None
            notes.append(toki.Note(lyric, int(n["tone"]), end - start, phonemes=list(ph) if ph else None)); ids.append(n["id"])
        at = end
    notes.append(toki.Note.rest(1)); ids.append(None)
    score = toki.Score(notes, tempo=tempo)
    lead_s = LEAD * 60 / tempo if lead else 0.0
    for lane, points in (project.get("curves") or {}).items():
        if points and lane in UNITS:
            score.curves[lane] = toki.Curve([(lead_s + b * 60 / tempo, v) for b, v in points], unit=UNITS[lane])
    return score, ids, dropped, lead_s

def from_score(score):
    """The score as the editor's notes and curves (beats), and what the editor cannot keep (reported, not silently lost)."""
    lost = []
    if score.tempo is None:
        score.tempo = 120.0; lost.append("템포가 없어 120 BPM으로 열었습니다")
    tmap = score.tempo_map
    tempo = float(tmap[0][1])
    if len(tmap) > 1: lost.append(f"템포 변화 {len(tmap) - 1}곳은 첫 템포({tempo:g} BPM) 하나로 바꿨습니다")
    total = sum(n.beats for n in score)
    def beats_at(t):  # the inverse of the tempo map: seconds -> beats
        lo, hi = 0.0, max(1.0, total) * 4 + 64
        for _ in range(60):
            mid = (lo + hi) / 2
            if score.time_at(mid) < t: lo = mid
            else: hi = mid
        return (lo + hi) / 2
    notes, at, expr, breaths = [], 0.0, 0, 0
    for n in score:
        if n.lyric == "AP": breaths += 1
        elif n.midi is not None and n.lyric not in ("", "SP"):
            note = {"start": at, "len": n.beats, "tone": int(n.midi), "lyric": n.lyric}
            if n.phonemes: note["phonemes"] = list(n.phonemes)
            if n.expr: expr += 1
            notes.append(note)
        at += n.beats
    curves, other = {}, []
    for lane, c in score.curves.items():
        if lane in UNITS and c.mode == "add" and c.unit in (UNITS[lane], ""):
            curves[lane] = {"points": [[beats_at(t), v] for t, v in c.points], "interp": c.interp}
        else: other.append(lane)
    if expr: lost.append(f"음표 {expr}개의 표현 값(비브라토, 세기 등)은 편집기에서 다루지 않아 빠졌습니다")
    if breaths: lost.append(f"숨 음표 {breaths}개는 빠졌습니다 (엔진이 숨을 알아서 넣습니다)")
    if other: lost.append("곡선 " + ", ".join(other) + "은(는) 편집기에서 다루지 않아 빠졌습니다")
    if score.phrase_seeds: lost.append("구절별 seed는 빠졌습니다")
    return {"tempo": tempo, "notes": notes, "curves": curves, "lost": lost}

def sing(text):
    project = json.loads(text)
    score, ids, dropped, lead = to_score(project)
    if not any(i is not None for i in ids):
        return json.dumps({"error": "부를 음표가 없습니다", "note": None, "dropped": dropped}), None
    v = voice()
    feel = project.get("feel") or None
    steps = int(project.get("steps") or 40)
    try:
        plan = v.plan(score, feel=feel, options=toki.SingOptions(steps=max(4, min(steps, 40))))
    except toki.errors.LyricError as e:
        m = re.search(r"note (\\d+)", str(e))
        i = int(m.group(1)) if m else -1
        return json.dumps({"error": str(e), "note": ids[i] if 0 <= i < len(ids) else None, "dropped": dropped}), None
    song = v.render(plan, progress=lambda done, total: bridge.progress(done, total), cache="/cache")
    kept = sorted(Path("/cache").glob("*"), key=lambda f: f.stat().st_mtime)  # the cache is memory here, not disk: keep it small
    for f in kept[:-max(80, 2 * len(plan.phrases))]: f.unlink(missing_ok=True)
    phrases = []
    for p in plan.phrases:
        t, ph = p.start - PAD, []
        for name, d in zip(p.phonemes, p.durations):
            ph.append([name, round(t, 4), round(d * FT, 4)]); t += d * FT
        phrases.append({"t0": round(p.start - PAD, 4), "ft": FT, "phonemes": ph, "pitch": [round(float(x), 2) for x in p.pitch[::2]]})
    line = plan.performance.line if getattr(plan, "performance", None) is not None else ""
    return json.dumps({"phrases": phrases, "line": line, "reused": int(song.reused or 0), "sr": song.sample_rate,
                       "lead": lead, "tempo": float(project["tempo"]), "dropped": dropped}), to_js(song.audio.astype(np.float32))

def load(name, data):
    path = "/work/" + re.sub(r"[^A-Za-z0-9._-]", "_", name)
    Path(path).write_bytes(bytes(data.to_py()))
    return json.dumps(from_score(toki.Score.load(path)))

def save(text, ext):
    score, _, dropped, _ = to_score(json.loads(text), lead=False)
    path = "/work/out." + ext
    score.save(path)
    return json.dumps({"dropped": dropped}), to_js(Path(path).read_bytes())

def align(notes_json, tempo, rec):
    """Where the backing lines up with the song: hinase_toki.song.band.align_score (needs scipy, loaded on first use)."""
    from hinase_toki.song import band
    notes = [(float(a), float(d), int(p)) for a, d, p in json.loads(notes_json)]
    y = np.frombuffer(rec.to_py(), dtype=np.float32).copy()
    return json.dumps(band.align_score(notes, y, float(tempo)))

def info():
    v = voice()
    return json.dumps({"name": v.info.name, "controls": sorted(v.info.controls), "license": v.info.license})
`;

async function boot() {
  status("엔진 준비 중: 계산 라이브러리");
  try { ort = await import(ORT + (backend === "webgpu" ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs")); }
  catch (e) { throw new Error(`계산 라이브러리를 받지 못했습니다 (cdn.jsdelivr.net): ${e.message || e}`); }
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads : 1;
  status("엔진 준비 중: Python");
  let loadPyodide;
  try { ({ loadPyodide } = await import(PYODIDE + "pyodide.mjs")); }
  catch (e) { throw new Error(`Python을 받지 못했습니다 (cdn.jsdelivr.net): ${e.message || e}`); }
  py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "pyyaml", "micropip", "packaging"]);
  const micropip = py.pyimport("micropip");
  status("엔진 준비 중: hinase-toki");
  try { for (const w of wheels && wheels.length ? wheels : PACKAGES) await micropip.install.callKwargs(w, { deps: false }); }
  catch (e) { throw new Error(`hinase-toki 패키지를 받지 못했습니다 (pypi.org): ${String(e.message || e).trim().split("\n").pop()}`); }
  py.globals.set("bridge", bridge);
  await py.runPythonAsync(PY);
  self.postMessage({ type: "ready", backend, threads: ort.env.wasm.numThreads });
}
async function adoptOldCache() { // the files cached under "main" before the revision was pinned are the same files
  try {
    const name = "toki-1.5@" + REVISION.slice(0, 8);
    for (const k of await caches.keys()) {
      if (!k.startsWith("toki-1.5") || k === name) continue;
      const old = await caches.open(k), now = await caches.open(name);
      for (const req of await old.keys()) {
        const path = req.url.split("/resolve/")[1]?.split("/").slice(1).join("/");
        if (path && !(await now.match(VOICE + path))) await now.put(VOICE + path, await old.match(req));
      }
      await caches.delete(k);
    }
  } catch (e) { /* the cache is a convenience: a failure only means downloading again */ }
}
async function bootVoice() { // the voice's small files; the graphs themselves load on the first sing
  try { await ready; } catch (e) { return false; } // the engine failed: that is reported once, as fatal
  await adoptOldCache();
  status("목소리 정보 받는 중");
  for (const f of FILES) {
    py.FS.mkdirTree("/voice/" + f.split("/").slice(0, -1).join("/"));
    py.FS.writeFile("/voice/" + f, f.endsWith(".onnx") ? new Uint8Array(0) : await fetched(f));
  }
  self.postMessage({ type: "voice", info: JSON.parse(py.globals.get("info")()) });
  return true;
}

const ready = boot().catch((err) => { self.postMessage({ type: "fatal", text: String((err && err.message) || err) }); throw err; });
const voiceReady = bootVoice().catch((err) => { if (py) self.postMessage({ type: "voicefail", text: String((err && err.message) || err) }); throw err; });
voiceReady.catch(() => {}); // a failed voice is reported above and again by the next sing

self.onmessage = async (e) => {
  const m = e.data;
  try {
    await ready;
    if (m.cmd === "sing") {
      if (!(await voiceReady)) throw new Error("엔진을 시작하지 못했습니다");
      const res = (await py.globals.get("sing").callPromising(JSON.stringify(m.project))).toJs();
      const report = JSON.parse(res[0]);
      if (report.error) self.postMessage({ type: "result", id: m.id, error: report.error, note: report.note, dropped: report.dropped });
      else self.postMessage({ type: "result", id: m.id, report, audio: res[1] }, [res[1].buffer]);
    } else if (m.cmd === "align") {
      if (!scipyReady) { status("자동 맞춤 준비 중: 분석 도구(scipy) 받는 중"); await py.loadPackage(["scipy"]); scipyReady = true; }
      const res = await py.globals.get("align").callPromising(JSON.stringify(m.notes), m.tempo, m.rec);
      self.postMessage({ type: "result", id: m.id, result: JSON.parse(res) });
    } else if (m.cmd === "load") {
      const project = JSON.parse(await py.globals.get("load").callPromising(m.name, m.bytes));
      self.postMessage({ type: "result", id: m.id, project });
    } else if (m.cmd === "save") {
      const res = (await py.globals.get("save").callPromising(JSON.stringify(m.project), m.ext)).toJs();
      self.postMessage({ type: "result", id: m.id, bytes: res[1], dropped: JSON.parse(res[0]).dropped });
    }
  } catch (err) {
    const text = String((err && err.message) || err);
    const last = text.trim().split("\n").pop();
    self.postMessage({ type: "result", id: m.id, error: last, detail: text });
  }
};
