// Throwaway spike: the hinase-toki Python engine in the browser (Pyodide), its graphs on onnxruntime-web.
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
const log = (t) => self.postMessage({ log: t });
const secs = (t) => ((performance.now() - t) / 1000).toFixed(2);

let ort;
const T = { float32: Float32Array, int64: BigInt64Array, bool: Uint8Array, int32: Int32Array, float64: Float64Array };
const sessions = {};

async function fetched(path) {             // a voice file, kept in the browser's cache after the first visit
  const cache = await caches.open("toki-1.5");
  let res = await cache.match(VOICE + path);
  if (!res) {
    const t = performance.now();
    res = await fetch(VOICE + path);
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    const size = Number(res.headers.get("content-length") || 0);
    if (size > 1e6) log(`내려받는 중: ${path} (${(size / 1e6).toFixed(0)} MB)`);
    const buf = await res.arrayBuffer();
    try { await cache.put(VOICE + path, new Response(buf)); } catch (e) { log(`보관 실패(${path}): ${e}`); }
    if (size > 1e6) log(`  받음 ${secs(t)} s`);
    return new Uint8Array(buf);
  }
  return new Uint8Array(await res.arrayBuffer());
}

const bridge = {
  async open(path) {
    const bytes = await fetched(path);
    const t = performance.now();
    const s = await ort.InferenceSession.create(bytes, { executionProviders: backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"] });
    sessions[path] = s;
    const meta = (s.inputMetadata || []).map((m) => ({ name: m.name, shape: (m.shape || []).map((d) => (typeof d === "number" ? d : -1)) }));
    log(`모델 열기 ${path.split("/").pop()}: ${secs(t)} s`);
    return { names: s.inputNames, meta };
  },
  async run(path, names, dtypes, shapes, datas) {
    const s = sessions[path], feeds = {};
    for (let i = 0; i < names.length; i++) {
      const A = T[dtypes[i]];
      const d = datas[i] instanceof A ? datas[i] : new A(datas[i].buffer, datas[i].byteOffset, datas[i].byteLength / A.BYTES_PER_ELEMENT);
      feeds[names[i]] = new ort.Tensor(dtypes[i], d, shapes[i]);
    }
    const t = performance.now();
    const out = await s.run(feeds);
    if (performance.now() - t > 1000) log(`계산 ${path.split(".").slice(-2, -1)[0].split("/").pop()}: ${secs(t)} s`);
    const res = [];
    for (const n of s.outputNames) res.push({ type: out[n].type, dims: out[n].dims, data: await out[n].getData() });
    return res;
  },
};

const PY = `
import sys, types, time, json, io, wave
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

def sing(feel):
    from pathlib import Path
    voice = toki.Voice(Path("/voice"), seed=1, _session=WebSession)
    notes = [toki.Note(l, p, b) for l, p, b in [("か","A4",1),("ぜ","C5",1),("が","D5",1),("ふ","C5",0.5),("く","A4",1.5)]] + [toki.Note.rest(1)]
    score = toki.Score(notes, tempo=120)
    took = []
    for _ in range(2):
        t = time.time(); song = voice.sing(score, feel=feel) if feel else voice.sing(score); took.append(round(time.time() - t, 2))
    seconds = len(song.audio) / song.sample_rate
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(song.sample_rate)
        w.writeframes((np.clip(song.audio, -1, 1) * 32767).astype("<i2").tobytes())
    report = {"first_s": took[0], "second_s": took[1], "audio_s": round(seconds, 2), "x_realtime": round(took[1] / seconds, 2),
              "graphs_s": {k: round(v, 2) for k, v in voice._engine.timing.items()}}
    return json.dumps(report), to_js(out.getvalue())
`;

self.onmessage = async (e) => {
  try {
    let t = performance.now();
    ort = await import(ORT + (backend === "webgpu" ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? threads : 1;
    let gpu = "";
    if (backend === "webgpu") {
      const a = navigator.gpu && (await navigator.gpu.requestAdapter());
      if (!a) throw new Error("WebGPU 어댑터가 없습니다");
      gpu = `, GPU ${a.info ? [a.info.vendor, a.info.architecture, a.info.description].filter(Boolean).join(" ") : "?"}${a.info && a.info.isFallbackAdapter ? " (소프트웨어)" : ""}`;
    }
    log(`계산 방식 ${backend}, 스레드 ${ort.env.wasm.numThreads}${gpu}`);
    const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
    const py = await loadPyodide({ indexURL: PYODIDE });
    await py.loadPackage(["numpy", "pyyaml", "micropip"]);
    const micropip = py.pyimport("micropip");
    const wheels = q.get("wheels");          // testing only: a folder of wheels instead of PyPI
    await py.loadPackage(["packaging"]);
    for (const w of wheels ? wheels.split(",") : ["mido", "hinase-toki==17.0"]) await micropip.install.callKwargs(w, { deps: false });
    for (const f of FILES) {
      py.FS.mkdirTree("/voice/" + f.split("/").slice(0, -1).join("/"));
      py.FS.writeFile("/voice/" + f, f.endsWith(".onnx") ? new Uint8Array(0) : await fetched(f));
    }
    py.globals.set("bridge", bridge);
    log(`Python 준비: ${secs(t)} s`);
    await py.runPythonAsync(PY);
    t = performance.now();
    const res = await py.globals.get("sing").callPromising(e.data.feel);
    const [report, wav] = res.toJs();
    log(`전체(모델 내려받기와 열기 포함): ${secs(t)} s`);
    self.postMessage({ done: report, wav }, [wav.buffer]);
  } catch (err) {
    self.postMessage({ error: String((err && err.stack) || err) });
  }
};
