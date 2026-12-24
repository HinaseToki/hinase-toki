// The hinase-toki Python engine in a worker: Pyodide runs the package unchanged, its graphs run on onnxruntime-web.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const ORT_VERSION = "1.31.1", ORT = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const REVISION = "c0afd540e9d3e5720609d307b038c6b438af99e7"; // the voice files this page was tested with
const VOICE = `https://huggingface.co/HinaseToki/toki-1.6/resolve/${REVISION}/`;
const PACKAGES = ["mido==1.3.3", "hinase-toki==17.4"]; // pinned: PY below also reaches into the package's private modules
const SMALL = [
  "toki.json", "acoustic/dictionary-ja.txt", "acoustic/dsconfig.yaml", "acoustic/toki_jaten1_acoustic.languages.json",
  "acoustic/toki_jaten1_acoustic.phonemes.json", "variance/dictionary-ja.txt", "variance/dsconfig.yaml",
  "variance/toki_jadur1x_variance.languages.json", "variance/toki_jadur1x_variance.phonemes.json",
  "tension/dictionary-ja.txt", "tension/dsconfig.yaml", "tension/toki_jaten1_variance.languages.json", "tension/toki_jaten1_variance.phonemes.json",
];
const GRAPHS = { // path -> bytes, the largest first (the order they are downloaded in)
  "acoustic/toki_jaten1_acoustic.self_ja_1.onnx": 286045502, "variance/toki_jadur1x_variance.self_ja_1.linguistic.onnx": 59973026,
  "tension/toki_jaten1_variance.self_ja_1.linguistic.onnx": 59967115, "vocoder/vocoder.onnx": 56619116,
  "variance/toki_jadur1x_variance.self_ja_1.pitch.onnx": 51228652, "variance/toki_jadur1x_variance.self_ja_1.variance.onnx": 23670870,
  "tension/toki_jaten1_variance.self_ja_1.variance.onnx": 23662736, "variance/toki_jadur1x_variance.self_ja_1.dur.onnx": 13317479,
};
const TOTAL = Object.values(GRAPHS).reduce((a, b) => a + b, 0);
const q = new URL(self.location.href).searchParams;
const device = ["cpu", "gpu"].includes(q.get("device")) ? q.get("device") : "auto"; // auto: the graphics card where a trial shows it is faster
const threads = Math.max(1, Number(q.get("threads") || 1));
// testing only: wheels from this same local server instead of PyPI (ignored anywhere but localhost)
const local = ["127.0.0.1", "localhost"].includes(self.location.hostname);
const wheels = local && q.get("wheels") ? q.get("wheels").split(",").filter((u) => { try { return new URL(u).origin === self.location.origin; } catch (e) { return false; } }) : null;
const post = (m, transfer = []) => self.postMessage(m, transfer);
const status = (text) => post({ type: "status", text });

let ort, py, scipyReady = false;
const T = { float32: Float32Array, int64: BigInt64Array, bool: Uint8Array, int32: Int32Array, float64: Float64Array };

// ---------------------------------------------------------------- the voice's files, kept in the browser after the first visit
const CACHE = "toki-1.6@" + REVISION.slice(0, 8), PART = 64e6; // big files are kept in parts: one 286 MB entry is refused in some windows
let cachePromise = null;
const openCache = () => (cachePromise ||= (async () => { try { return await caches.open(CACHE); } catch (e) { return null; } })());
const failed = (path, why) => new Error(`목소리 파일을 받지 못했습니다 (huggingface.co, ${path.split("/").pop()}): ${why}`);
async function request(path, from = 0) {
  let res;
  try { res = await fetch(VOICE + path, from ? { headers: { Range: `bytes=${from}-` } } : {}); } catch (e) { throw failed(path, e.message || e); }
  if (!res.ok) throw failed(path, `HTTP ${res.status}`);
  return res;
}
async function small(path) {
  const cache = await openCache(), url = VOICE + path;
  const hit = cache && (await cache.match(url).catch(() => null));
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const buf = await (await request(path)).arrayBuffer();
  if (cache) await cache.put(url, new Response(buf)).catch(() => {}); // kept for this visit only
  return new Uint8Array(buf);
}
async function kept(path) { // how a graph is kept: "whole" (older visits), "parts", or not at all
  const cache = await openCache(); if (!cache) return "";
  try { return (await cache.match(`${VOICE}${path}?parts`)) ? "parts" : (await cache.match(VOICE + path)) ? "whole" : ""; } catch (e) { return ""; }
}
const got = {}; let toldAt = 0;
function tell(force) { // one figure for the whole voice, at most four times a second
  const now = performance.now(); if (!force && now - toldAt < 250) return;
  toldAt = now; post({ type: "download", got: Object.values(got).reduce((a, b) => a + b, 0), total: TOTAL });
}
async function download(path, keepBytes) { // streams a graph into the cache part by part, so it is never held whole; or returns its bytes
  const cache = keepBytes ? null : await openCache(), size = GRAPHS[path];
  let n = 0; if (cache) while ((n + 1) * PART < size && (await cache.match(`${VOICE}${path}?part=${n}`))) n++; // the whole parts of a download that was cut
  const res = await request(path, n * PART), reader = res.body.getReader(); if (res.status !== 206) n = 0;
  const whole = cache ? null : new Uint8Array(size);
  let part = new Uint8Array(cache ? Math.min(PART, size) : 0), fill = 0, at = n * PART;
  const flush = async () => { await cache.put(`${VOICE}${path}?part=${n++}`, new Response(part.slice(0, fill))); fill = 0; };
  for (;;) {
    let r; try { r = await reader.read(); } catch (e) { throw failed(path, e.message || e); }
    if (r.done) break;
    if (at + r.value.length > size) throw failed(path, "파일 크기가 다릅니다");
    if (whole) whole.set(r.value, at);
    else for (let i = 0; i < r.value.length;) {
      const m = Math.min(part.length - fill, r.value.length - i);
      part.set(r.value.subarray(i, i + m), fill); fill += m; i += m;
      if (fill === part.length) await flush();
    }
    at += r.value.length; got[path] = at; tell(false);
  }
  if (at !== size) throw failed(path, "도중에 끊겼습니다");
  if (whole) return whole;
  if (fill) await flush();
  await cache.put(`${VOICE}${path}?parts`, new Response(JSON.stringify({ n, size })));
  return null;
}
const fetching = new Map(); let unkept = false;
function prefetch(path) { // resolves once the graph is in the cache (null), or to its bytes where nothing can be kept
  if (!fetching.has(path)) {
    const job = (async () => {
      if (await kept(path)) { got[path] = GRAPHS[path]; return null; }
      if (await openCache()) {
        try { return await download(path, false); } catch (e) {
          if (/목소리 파일을/.test(e.message)) throw e; // the network, not the storage
        }
      }
      if (!unkept) { unkept = true; post({ type: "unkept" }); }
      return download(path, true);
    })();
    fetching.set(path, job); job.catch(() => fetching.delete(path)); // a failed file is asked for again next time
  }
  return fetching.get(path);
}
let prefetching = null;
function prefetchAll() { // three at a time, the largest first; without a cache each graph is fetched when it is opened instead
  return (prefetching ||= (async () => {
    if (!(await openCache())) { prefetching = null; post({ type: "nocache" }); return; }
    const queue = Object.keys(GRAPHS);
    let bad = null; await Promise.all([0, 1, 2].map(async () => { while (queue.length && !bad) try { await prefetch(queue.shift()); } catch (e) { bad ||= e; } })); if (bad) throw bad; // told once the others have ended
    tell(true);
  })().catch((e) => { prefetching = null; throw e; }));
}
async function graphBytes(path) {
  const held = await prefetch(path); if (held) { fetching.delete(path); return held; }
  const cache = await openCache(), list = await cache.match(`${VOICE}${path}?parts`);
  if (!list) return new Uint8Array(await (await cache.match(VOICE + path)).arrayBuffer());
  const { n, size } = await list.json(), out = new Uint8Array(size); let at = 0;
  for (let i = 0; i < n; i++) {
    const r = await cache.match(`${VOICE}${path}?part=${i}`);
    if (!r) { await cache.delete(`${VOICE}${path}?parts`); fetching.delete(path); return graphBytes(path); } // the browser dropped a part
    const b = new Uint8Array(await r.arrayBuffer()); out.set(b, at); at += b.length;
  }
  return out;
}

// ---------------------------------------------------------------- what the graphs already answered
// The voice takes its noise as an input, so a graph run is a pure function of its feeds: the same feeds are answered from here,
// within a visit and after a reload. An edit then costs only the phrases it changed, and the sound is the same to the bit.
const MEMO = "toki-runs", MEMO_MOST = 300e6, SMALL_RUN = 100e3, HELD_MOST = 48e6;
const held = new Map(); let heldBytes = 0;
let dbPromise = null;
const ask = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const openDb = () => (dbPromise ||= (async () => {
  try {
    const r = indexedDB.open(MEMO, 1);
    r.onupgradeneeded = () => { r.result.createObjectStore("runs"); r.result.createObjectStore("used"); r.result.createObjectStore("io"); };
    return await ask(r);
  } catch (e) { return null; }
})());
async function dbGet(store, key) { try { const db = await openDb(); return db ? await ask(db.transaction(store).objectStore(store).get(key)) : undefined; } catch (e) { return undefined; } }
async function dbPut(rows) { // [[store, key, value]]; a full or blocked store only means computing again
  try { const db = await openDb(); if (!db) return; const tx = db.transaction([...new Set(rows.map((r) => r[0]))], "readwrite"); tx.onabort = tx.onerror = (e) => { e.preventDefault?.(); }; for (const [s, k, v] of rows) tx.objectStore(s).put(v, k); } catch (e) { /* computed again */ }
}
async function trimRuns() { // the runs used longest ago go first
  try {
    const db = await openDb(); if (!db) return;
    const st = db.transaction("used").objectStore("used"), [keys, vals] = await Promise.all([ask(st.getAllKeys()), ask(st.getAll())]);
    let size = vals.reduce((a, v) => a + v.size, 0); if (size <= MEMO_MOST) return;
    const tx = db.transaction(["runs", "used"], "readwrite");
    for (const i of keys.map((_, i) => i).sort((a, b) => vals[a].at - vals[b].at)) {
      if (size <= MEMO_MOST * 0.8) break;
      tx.objectStore("runs").delete(keys[i]); tx.objectStore("used").delete(keys[i]); size -= vals[i].size;
    }
  } catch (e) { /* next time */ }
}
async function runKey(where, path, names, dtypes, shapes, datas) {
  const head = new TextEncoder().encode(JSON.stringify([REVISION, ORT_VERSION, where, path, names, dtypes, shapes]));
  const all = new Uint8Array(head.length + datas.reduce((a, d) => a + d.byteLength, 0)); all.set(head); let at = head.length;
  for (const d of datas) { all.set(new Uint8Array(d.buffer, d.byteOffset, d.byteLength), at); at += d.byteLength; }
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", all))].map((b) => b.toString(16).padStart(2, "0")).join("");
}
function hold(key, outs, size) {
  if (size > SMALL_RUN || held.has(key)) return;
  held.set(key, outs); heldBytes += size;
  for (const [k, o] of held) { if (heldBytes <= HELD_MOST) break; held.delete(k); heldBytes -= o.reduce((a, x) => a + x.data.byteLength, 0); }
}

// ---------------------------------------------------------------- the two calls the Python side makes of a graph
const sessions = {};
const create = (bytes, where) => ort.InferenceSession.create(bytes, { executionProviders: where === "gpu" ? ["webgpu", "wasm"] : ["wasm"] });
async function session(path) {
  if (sessions[path]) return sessions[path];
  const bytes = await graphBytes(path), where = placeOf(path);
  post({ type: "opening", n: Object.keys(sessions).length + 1, total: Object.keys(GRAPHS).length });
  try { sessions[path] = await create(bytes, where); } catch (e) { if (where !== "gpu") throw e; place(path, "cpu"); sessions[path] = await create(bytes, "cpu"); }
  return sessions[path];
}

// ---------------------------------------------------------------- CPU or graphics card, graph by graph
// The vocoder is timed on both once per machine. A card that is slower, or answers differently, is not used; the diffusion graphs
// then prove themselves on real phrases against what the CPU would have taken.
const VOCODER = "vocoder/vocoder.onnx", PATIENCE = local && q.has("soft") ? 9e5 : 20000;
const PER_STEP = { acoustic: 0.12, pitch: 0.034, variance: 0.02 }; // CPU time of a frame and step, in vocoder frames (measured)
const kindOf = (path) => (path.startsWith("acoustic") ? "acoustic" : path.includes(".pitch.") ? "pitch" : path.includes(".variance.") ? "variance" : "");
let gpu = null, placed = null, placeKey = ""; // placed: { cpu: ms per vocoder frame on the CPU, at: { path: "gpu" | "try" | "cpu" } }
const placeOf = (path) => (placed && ["gpu", "try"].includes(placed.at[path]) ? "gpu" : "cpu");
function place(path, where) { placed.at[path] = where; dbPut([["io", placeKey, placed]]); if (path === VOCODER || kindOf(path) === "acoustic") tellDevice(); }
const tellDevice = () => post({ type: "device", device: placeOf(Object.keys(GRAPHS)[0]) });
async function findGpu() {
  if (device === "cpu" || !navigator.gpu) return null;
  try {
    const a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); if (!a) return null;
    if ((a.info?.isFallbackAdapter ?? a.isFallbackAdapter) && !(local && q.has("soft"))) return null; // software rendering: the CPU by a slower road
    return [a.info?.vendor, a.info?.architecture, a.info?.device].join("/");
  } catch (e) { return null; }
}
const within = (ms, p) => new Promise((res, rej) => { const t = setTimeout(() => rej(new Error("TOO SLOW")), ms); p.then((v) => { clearTimeout(t); res(v); }, (e) => { clearTimeout(t); rej(e); }); });
async function trial() {
  const cpuOnly = () => ({ cpu: 0, at: {} });
  if (placed || !gpu) return;
  const known = await dbGet("io", placeKey); if (known && known.at) { placed = known; tellDevice(); return; }
  placed = cpuOnly();
  try {
    const F = 96, mel = new Float32Array(F * 128), f0 = new Float32Array(F).fill(220), bytes = await graphBytes(VOCODER);
    for (let i = 0; i < mel.length; i++) mel[i] = -4 - 3 * Math.sin(i * 0.37) - (i % 128) / 40;
    const feeds = () => ({ mel: new ort.Tensor("float32", mel.slice(), [1, F, 128]), f0: new ort.Tensor("float32", f0.slice(), [1, F]) });
    const time = async (s) => { const t = performance.now(), o = await s.run(feeds()), d = await o[s.outputNames[0]].getData(); return [performance.now() - t, d.slice()]; };
    const onCpu = await create(bytes, "cpu"); await time(onCpu);
    const [cpuMs, a] = await time(onCpu);
    const onGpu = await within(PATIENCE, create(bytes, "gpu")); await within(PATIENCE, time(onGpu)); // the first run compiles the shaders
    const [gpuMs, b] = await within(PATIENCE, time(onGpu));
    let off = 0, level = 0; for (let i = 0; i < a.length; i++) { off += Math.abs(a[i] - b[i]); level += Math.abs(a[i]); }
    placed.cpu = cpuMs / F;
    const wins = off <= level * 0.02 && (device === "gpu" || gpuMs < cpuMs * 0.7);
    sessions[VOCODER] = wins ? onGpu : onCpu; (wins ? onCpu : onGpu).release().catch(() => {});
    if (wins) { for (const p of Object.keys(GRAPHS)) if (kindOf(p)) placed.at[p] = "try"; placed.at[VOCODER] = "gpu"; }
    await dbPut([["io", placeKey, placed]]); tellDevice();
  } catch (e) {
    placed = cpuOnly(); await dbPut([["io", placeKey, placed]]);
    if (/TOO SLOW/.test(e.message)) { post({ type: "restart" }); await new Promise(() => {}); } // the run cannot be called back: a new worker goes on with the CPU
    tellDevice();
  }
}
function judge(path, ms, feeds) { // a diffusion graph on the card, against the CPU's likely time for the same phrase
  if (!placed || placed.at[path] !== "try") return;
  const per = PER_STEP[kindOf(path)], f = feeds.f0 || feeds.pitch, likely = placed.cpu * f.dims[1] * Number(feeds.steps.data[0]) * per;
  const first = !tried.has(path); tried.add(path);
  if (first ? ms > likely * 3 + 3000 : ms > likely) { const s = sessions[path]; delete sessions[path]; s.release().catch(() => {}); place(path, "cpu"); } else if (!first) place(path, "gpu");
}
const tried = new Set();
const channel = new MessageChannel(), waiting = [];
channel.port1.onmessage = () => waiting.shift()();
const breathe = () => new Promise((r) => { waiting.push(r); channel.port2.postMessage(0); }); // lets the worker read its messages
let job = null; // the sing under way: { id, cancelled, focus (s), runs (graphs really run since the last phrase) }

const bridge = {
  async open(path) { // the names and shapes are remembered, so a graph whose every answer is known is never opened
    const key = `${REVISION}/${ORT_VERSION}/${path}`, known = await dbGet("io", key);
    if (known) return known;
    const s = await session(path);
    const io = { names: [...s.inputNames], meta: (s.inputMetadata || []).map((m) => ({ name: m.name, shape: (m.shape || []).map((d) => (typeof d === "number" ? d : -1)) })) };
    dbPut([["io", key, io]]);
    return io;
  },
  async run(path, names, dtypes, shapes, datas) {
    await breathe();
    if (job && job.cancelled) throw new Error("CANCELLED");
    const find = async () => { key = await runKey(placeOf(path), path, names, dtypes, shapes, datas); return held.get(key) || (await dbGet("runs", key)); };
    let key, known = await find();
    if (!known && gpu && !placed) { await trial(); if (placeOf(path) === "gpu") known = await find(); }
    if (known) { const size = known.reduce((a, o) => a + o.data.byteLength, 0); hold(key, known, size); dbPut([["used", key, { at: Date.now(), size }]]); return known; }
    let s = await session(path); const feeds = {};
    if (job) { if (job.cancelled) throw new Error("CANCELLED"); job.runs++; }
    for (let i = 0; i < names.length; i++) {
      const A = T[dtypes[i]];
      const d = datas[i] instanceof A ? datas[i] : new A(datas[i].buffer, datas[i].byteOffset, datas[i].byteLength / A.BYTES_PER_ELEMENT);
      feeds[names[i]] = new ort.Tensor(dtypes[i], d, shapes[i]);
    }
    const read = async () => { const out = await s.run(feeds), res = []; for (const n of s.outputNames) res.push({ type: out[n].type, dims: [...out[n].dims], data: (await out[n].getData()).slice() }); return res; };
    const began = performance.now(), where = placeOf(path); let res;
    try { res = await read(); if (where === "gpu" && !res.every((o) => o.type !== "float32" || o.data.every(Number.isFinite))) throw new Error("not a number"); } catch (e) {
      if (where !== "gpu") throw e; // the card gave up (memory, a lost device): this graph goes on with the CPU
      delete sessions[path]; place(path, "cpu"); s = await session(path); key = await runKey("cpu", path, names, dtypes, shapes, datas); res = await read();
    }
    if (where === "gpu") judge(path, performance.now() - began, feeds);
    const size = res.reduce((a, o) => a + o.data.byteLength, 0);
    hold(key, res, size); dbPut([["runs", key, res], ["used", key, { at: Date.now(), size }]]);
    return res;
  },
  focus: () => (job ? job.focus : 0), // where in the take (s) the listener is: the phrases from there are sung first
  segments(text) { if (job) post({ type: "segments", id: job.id, segments: JSON.parse(text) }); },
  stage(index, kind) { if (!job) return; if (kind === "plan") job.runs = 0; post({ type: "stage", id: job.id, index, kind }); },
  phrase(text, audio) { if (job) { const p = JSON.parse(text); post({ type: "phrase", id: job.id, phrase: { ...p, fresh: job.runs > 0 }, audio }, [audio.buffer]); } },
  fresh: () => !!job && job.runs > 0,
};

const PY = `
import sys, types, json, re, os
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
from hinase_toki import _hn, _render, _rough, _score, _tone, perform
from hinase_toki import plan as _plan
from hinase_toki._score_io import romaji_to_kana
from hinase_toki._text import SUNG, kana_phonemes
def _stft32(y, frames):   # the engine's sliding_window_view makes a view too big for 32-bit wasm
    pad = (_hn.NFFT - _hn.HOP) // 2
    x = np.pad(y, (pad, max(0, (frames - 1) * _hn.HOP + _hn.NFFT - pad - len(y))))
    n = min(frames, (len(x) - _hn.NFFT) // _hn.HOP + 1)
    idx = np.arange(n)[:, None] * _hn.HOP + np.arange(_hn.NFFT)[None, :]
    return np.fft.rfft(x[idx] * _hn._WIN, axis=1)
_hn._stft = _rough._stft = _tone._stft = _stft32

FT = 512 / 44100
PAD = 0.3
LANES = {"pitch": ("cents", "add"), "dynamics": ("dB", "add"), "breathiness": ("dB", "add"), "voicing": ("dB", "add"),
         "gender": ("", "add"), "velocity": ("", "scale"), "expr": ("", "add"), "roughness": ("", "add")}
_voice = None
CACHE = Path("/cache")
os.makedirs("/cache", exist_ok=True); os.makedirs("/work", exist_ok=True)

def voice():
    global _voice
    if _voice is None:
        _voice = toki.Voice(Path("/voice"), seed=1, _session=WebSession)
    return _voice

# ---- the phrases one at a time: planned and sung in turn, the ones at the listener first
class Job:
    def __init__(self, sung, takes, bend):
        self.sung, self.takes, self.bend = sung, takes, bend  # note ids in order; {first note id: seed}; the pitch lane
        self.reused, self.whispered = 0, []
_job = None
_make = _plan.make

def _make_in_turn(engine, notes, tempo, o, seed, seeds, lanes):
    """plan.make, phrase by phrase, each sung as soon as it is planned (Voice.render then finds them all in the cache:
    the song is the same sample for sample)."""
    job = _job
    if job is None: return _make(engine, notes, tempo, o, seed, seeds, lanes)
    beat = 60 / tempo
    segs, beats = _score.phrases(notes, beat, o.split, o.max_seconds)
    if not segs: raise toki.errors.ScoreError("the score has no notes to sing")
    out = _plan.Plan([], tempo, o, lanes, beats * beat)
    at, told = 0, []
    for i, (start, ns) in enumerate(segs):
        mine = [n for n in ns if n.midi is not None]
        ids = job.sung[at:at + len(mine)]; at += len(mine)
        job.whispered += [k for k, n in zip(ids, mine) if n.expr.get("voi", 0) <= -20]
        take = next((job.takes[str(k)] for k in ids if str(k) in job.takes), None)  # a note put in front keeps the phrase's take
        nxt = segs[i + 1][0] * beat if i + 1 < len(segs) else None
        pp = _plan.PhrasePlan(i, start * beat, nxt, int(take) if take is not None else seeds.get(i, seed), None)
        pp.ids = ids; pp.chosen = take is not None; out.phrases.append(pp)
        told.append({"start": pp.start, "end": pp.start + sum(n.beats for n in ns) * beat, "first": ids[0] if ids else None, "take": pp.seed})
    bridge.segments(json.dumps(told))
    left = list(range(len(segs)))
    while left:
        here = float(bridge.focus())
        i = min(left, key=lambda k: (told[k]["end"] <= here, k)); left.remove(i)
        pp = out.phrases[i]
        bridge.stage(i, "plan")
        pp._plan = _plan._voice_for(engine, pp, out).plan_phrase(segs[i][1], beat, o)
        pp._durs = list(pp._plan.durs)
        bridge.stage(i, "sing")
        f = CACHE / f"{_plan.phrase_key(engine, pp, out)}.npy"
        if f.exists():
            wav = np.load(f)
        else:
            wav = np.asarray(_plan._voice_for(engine, pp, out).voice_phrase(pp._plan, o).wav, np.float32)
            np.save(f, wav)
        if not bridge.fresh(): job.reused += 1
        part = np.zeros(len(wav), np.float32)  # as Voice.render places it, from the phrase's own start
        _render.place(part, wav, PAD, pp.next_start - pp.start + PAD if pp.next_start is not None else None)
        bridge.phrase(json.dumps(_told(pp, job)), to_js(part))
    return out
_plan.make = _make_in_turn
_voice_was = _plan._voice_for
def _voice_for(engine, p, plan):
    v = _voice_was(engine, p, plan)
    if getattr(p, "chosen", False): v.phrase = 1
    return v
_plan._voice_for = _voice_for

def _told(p, job):
    """A phrase as the editor draws it: phonemes with the note each belongs to, the pitch sung, and the voice's own line
    (without the drawn bend) where one is drawn."""
    pl, t, ph, ids, k = p._plan, p.start - PAD, [], {}, 0
    for j, n in enumerate(pl.notes):
        if n.midi is not None and k < len(p.ids): ids[j] = p.ids[k]; k += 1
    seen = {}
    for name, d, j in zip(pl.ph, pl.durs, pl.ph_note):
        nth = seen.get(j, 0); seen[j] = nth + 1
        ph.append([name, round(t, 4), round(d * FT, 4), ids.get(j), nth]); t += d * FT
    line = np.asarray(p.pitch, float)
    own = None
    if job.bend is not None:
        v, on = job.bend._lane().values(p.start - PAD + np.arange(len(line)) * FT)
        own = [round(float(x), 3) for x in (line - np.where(on, v, 0) / 100)[::2]]
    return {"index": p.index, "t0": round(p.start - PAD, 6), "ft": FT, "phonemes": ph, "pitch": [round(float(x), 2) for x in line[::2]], "own": own}

LEAD = 1.0  # beats of silence before beat 0, so a note on beat 0 keeps its consonant and breath
HOLD = {"+", "+~", "+*", "-", "ー", "〜", "~"}

def sung_lyric(lyric):
    """A lyric as the engine reads it: OpenUtau's extension marks as a held vowel, romaji as kana, R as a rest."""
    t = (lyric or "").strip()
    if t in HOLD: return "ー"
    if t in ("R", "r", "SP"): return None
    if t == "AP": return "AP"
    m = re.fullmatch("([A-Za-z]+)([っッー]*)", t)
    if m:   # la, as many MIDI files have it, is ra; the editor writes kitto as kiっ, to; a word that is no romaji stays as it is written
        kana = romaji_to_kana(re.sub("[lL]", "r", m[1])); return t if kana.isascii() else kana + m[2]
    return t

def _bent(points, places):
    """Points joined by straight lines, with one more wherever a line passes a tempo change: straight in beats is not
    straight in seconds there."""
    out = []
    for (a, v), (b, w) in zip(points, points[1:]): out += [(a, v), *((x, v + (w - v) * (x - a) / (b - a)) for x in places if a < x < b)]
    return out + list(points[-1:])

def _beat_at(tmap, t):
    """Score.time_at run backwards."""
    s, (b0, bpm) = 0.0, tmap[0]
    for b1, nxt in tmap[1:]:
        if t < s + (b1 - b0) * 60 / bpm: break
        s += (b1 - b0) * 60 / bpm; b0, bpm = b1, nxt
    return b0 + (t - s) * bpm / 60

def to_score(project, lead=True, bare=False):
    """The editor's notes (start and length in beats, any order) as the engine's score: a line of notes and rests.
    Where two notes overlap, the earlier one ends where the later starts (as OpenUtau's pen does); a note left with
    no length is not sung and is reported in dropped. bare: without expression and curves."""
    tempo = float(project["tempo"])
    order = sorted(project["notes"], key=lambda n: (float(n["start"]), n["id"]))
    spans, dropped = [], []
    for i, n in enumerate(order):
        start, size = float(n["start"]), float(n["len"])
        nxt = order[i + 1] if i + 1 < len(order) else None
        if nxt is not None and float(nxt["start"]) < start + size - 1e-9: size = float(nxt["start"]) - start
        if size < 1e-6: dropped.append(n["id"]); continue
        spans.append((start, size, n))
    notes, ids, at = ([toki.Note.rest(LEAD)], [None], 0.0) if lead else ([], [], 0.0)
    for start, size, n in spans:
        if start - at > 1e-6:
            notes.append(toki.Note.rest(round(start - at, 9))); ids.append(None)
        lyric = sung_lyric(n["lyric"])
        if lyric is None:
            notes.append(toki.Note.rest(size)); ids.append(None)
        elif lyric == "AP":
            notes.append(toki.Note.breath(size)); ids.append(None)
        else:
            expr = {} if bare else {k: float(v) for k, v in (n.get("expr") or {}).items()}
            notes.append(toki.Note(lyric, int(n["tone"]), size, phonemes=n.get("phonemes") or None, ph_len=n.get("ph_len") or None, **expr)); ids.append(n["id"])
        at = start + size
    notes.append(toki.Note.rest(1)); ids.append(None)
    more = [(float(b), float(v)) for b, v in project.get("tempos") or []]; first = LEAD if lead else 0.0   # its changes, moved with the notes
    score = toki.Score(notes, tempo=[(0.0, tempo), *((b + first, v) for b, v in more)] if more else tempo)
    lead_s = LEAD * 60 / tempo if lead else 0.0
    for lane, points in ({} if bare else project.get("curves") or {}).items():
        if points and lane in LANES:
            unit, mode = LANES[lane]
            when = [(score.time_at(b + first), v) for b, v in _bent(points, [b for b, _ in more])] if more else [(lead_s + b * 60 / tempo, v) for b, v in points]
            score.curves[lane] = toki.Curve(when, unit=unit, mode=mode)
    return score, ids, dropped, lead_s

def _first_notes(score):
    """For each phrase, the number of its first sung note (0, 1, ...)."""
    tempo, notes = score._for_engine()
    segs, _ = _score.phrases(notes, 60 / tempo)
    out, at = [], 0
    for _, ns in segs:
        out.append(at); at += sum(n.midi is not None for n in ns)
    return out

def from_score(score):
    """The score as the editor's notes and curves (beats), and what the editor cannot keep (reported, not silently lost)."""
    lost = []
    if score.tempo is None:
        score.tempo = 120.0; lost.append("템포 정보 없음(120 BPM으로 설정)")
    tmap = score.tempo_map
    tempo = float(tmap[0][1]); several = len(tmap) > 1
    read = _voice._engine.dict if _voice is not None else None
    notes, at, breaths = [], 0.0, 0
    for n in score:
        if n.lyric == "AP": breaths += 1
        elif n.midi is not None and n.lyric not in ("", "SP"):
            note = {"start": at, "len": n.beats, "tone": int(n.midi), "lyric": n.lyric}
            if n.phonemes:
                same = False
                try: same = read is not None and list(n.phonemes) == kana_phonemes(read, n.lyric)
                except ValueError: pass
                if not same: note["phonemes"] = list(n.phonemes)
            if n.ph_len: note["ph_len"] = list(n.ph_len)
            if n.expr: note["expr"] = dict(n.expr)
            notes.append(note)
        at += n.beats
    curves, other = {}, []
    for lane, c in score.curves.items():
        if lane in LANES and c.mode == LANES[lane][1] and c.unit in (LANES[lane][0], ""):
            points = _bent(c.points, [score.time_at(b) for b, _ in tmap[1:]]) if several and c.interp == "linear" else c.points
            curves[lane] = {"points": [[_beat_at(tmap, t) if several else t * tempo / 60, v] for t, v in points], "interp": c.interp}
        else: other.append(lane)
    takes = []
    if score.phrase_seeds:
        first = _first_notes(score)
        takes = [[first[i], s] for i, s in score.phrase_seeds.items() if 0 <= i < len(first)]
    sigs = sorted([int(x) for x in s] for s in score.meta.get("time_signatures") or [])
    if breaths: lost.append(f"숨 음표 {breaths}개")
    if other: lost.append("지원하지 않는 곡선 " + ", ".join(other))
    return {"tempo": tempo, "notes": notes, "curves": curves, "takes": takes, "sig": sigs[0][1:] if sigs else None, "lost": lost,
            "tempos": [[float(b), float(v)] for b, v in tmap[1:]], "sigs": sigs[1:]}

def _reading(lyric):
    """The phonemes of a lyric, or None where it cannot be sung."""
    t = sung_lyric(lyric)
    if t is None or t == "AP": return []
    try: ph = voice()._engine.kana_phonemes(t)
    except ValueError: return None
    return ph if any(x in SUNG for x in ph) else None

def check(lyrics):
    return json.dumps({t: _reading(t) for t in json.loads(lyrics)})

def sing(text):
    global _job
    project = json.loads(text)
    score, ids, dropped, lead = to_score(project)
    if not any(i is not None for i in ids):
        return json.dumps({"error": "부를 음표가 없습니다", "notes": [], "dropped": dropped}), None
    unread = [n["id"] for n in project["notes"] if not n.get("phonemes") and _reading(n["lyric"]) is None]
    if unread: return json.dumps({"error": "unread", "notes": unread, "dropped": dropped}), None
    mute = [n["id"] for n in project["notes"] if n.get("phonemes") and sung_lyric(n["lyric"]) not in (None, "AP") and not any(x in _text.VOWELS for x in n["phonemes"])]
    if mute: return json.dumps({"error": "no vowel", "notes": mute, "dropped": dropped}), None
    v = voice()
    feel = project.get("feel") or "auto"  # no name: chosen from the song (the package's own default is exact, which the editor names)
    auto = feel == "auto"
    if auto and (score.curves or any(n.expr for n in score)):  # one drawn curve must not switch the whole song's manner off
        manner, _ = perform.choose(to_score(project, bare=True)[0])
        feel = manner if manner == "plain" else f"{manner}:{perform.AUTO_STRENGTH:g}"
    options = toki.SingOptions(steps=max(4, min(int(project.get("steps") or 40), 40)), vibrato=None if project.get("vibrato", True) else False)
    _job = Job([i for i in ids if i is not None], project.get("takes") or {}, score.curves.get("pitch"))
    try:
        rules = True if project.get("whisper", True) else {"devoice": False}
        if not project.get("vibrato", True): feel = {"feel": feel, "elements": {"vibrato": 0.0}}  # the manner's vibrato too, not only the voice's own
        mine = [{k: n.expr[k] for k in ("dyn", "br", "tilt") if k in n.expr} for n in score]  # a note's own dB add to what the manner gives it; the package puts them in its place
        done = None
        if any(mine):
            done = v.perform(score._with([n.replace(**dict.fromkeys(e)) if e else n for n, e in zip(score, mine)]), feel)
            most = {"dyn": 12.0, "br": 24.0, "tilt": 12.0}
            score, feel = done.score._with([n.replace(**{k: max(-24.0, min(n.expr.get(k, 0.0) + x, most[k])) for k, x in e.items()}) if e else n for n, e in zip(done.score, mine)]), "plain"
        plan = v.plan(score, feel=feel, options=options, rules=rules)
        if done is not None: plan.performance = done
        song = v.render(plan, cache=CACHE)
        done = _job
    except toki.errors.ScoreError as e:
        m = re.search(r"note (\\d+)", str(e)); i = int(m.group(1)) if m else -1
        return json.dumps({"error": str(e), "notes": [ids[i]] if 0 <= i < len(ids) and ids[i] is not None else [], "dropped": dropped}), None
    finally:
        _job = None
    files = sorted(CACHE.glob("*"), key=lambda f: f.stat().st_mtime)  # the cache is memory here, not disk: keep it small
    for f in files[:-max(80, 2 * len(plan.phrases))]: f.unlink(missing_ok=True)
    line = plan.performance.line if getattr(plan, "performance", None) is not None else ""
    return json.dumps({"line": line, "auto": auto, "reused": done.reused, "whispered": done.whispered, "gain": float(song.gain), "sr": song.sample_rate,
                       "lead": lead, "tempo": float(project["tempo"]), "dropped": dropped}), to_js(song.audio.astype(np.float32))

import yaml
from hinase_toki import _ust, _ustx, _score_io, _text
from hinase_toki import rules as _rules
class _Yaml12(yaml.SafeLoader):   # OpenUtau writes YAML 1.2: the lyrics no, on, yes and off are words there
    yaml_implicit_resolvers = {c: [r for r in v if c in "tTfF" or not r[0].endswith(":bool")] for c, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_devoice = _rules.devoice
def _devoice_add(notes, *a, br=6.0, **k):
    """The whisper's breath with the note's own added to it; the package leaves the note only its own."""
    was = [(n.expr.get("voi"), n.expr.get("br")) for n in notes]
    out = _devoice(notes, *a, br=br, **k)
    for n, (voi, own) in zip(notes, was):
        if voi is None and own is not None and "voi" in n.expr: n.expr["br"] = min(own + br, 24.0)
    return out
_rules.devoice = _devoice_add

_syllable = _ust.syllable
def _ust_syllable(raw):
    if raw.strip() in ("+", "+~", "+*"): return "ー"
    out = _syllable(raw.strip().lstrip("-")); kana = re.match("[ぁ-ゖー]+(?=[^ぁ-ゖー\\u3099-\\u309c])", out)   # か↑, か_H: the marks of a bank's other recordings
    return kana[0] if kana else out
_ust.syllable = _ust_syllable

def _sayable(text):
    try: return text[:1] != "-" and bool(kana_phonemes(_ustx._dictionary(), sung_lyric(text) or ""))
    except ValueError: return False

def _alias(text):
    """A lyric that is a voicebank's sample name (- か, a さ, か_F4) as the syllable it means, as a .ust is read."""
    if text in HOLD or (" " not in text and _sayable(text)): return text
    if any(p in SUNG for p in _ustx._as_phonemes(text) or []): return text
    return _ust.syllable(text) or "R"

def _spelled(ph):
    """Phonemes as kana (r a N: らん), where kana say exactly these."""
    back, out, i = {("cl",): "っ"}, "", 0
    for k, v in _ustx._dictionary().items(): back.setdefault(tuple(v), k)
    while i < len(ph):
        n = next((n for n in (3, 2, 1) if tuple(ph[i:i + n]) in back), 0)
        if not n: return None
        out += back[tuple(ph[i:i + n])]; i += n
    return out if kana_phonemes(_ustx._dictionary(), out) == list(ph) else None

def _tidy_ustx(data):
    """A .ustx as the package's loader reads it right; how many notes had to go; and what the editor cannot keep."""
    raw = yaml.load(data.decode("utf-8-sig"), _Yaml12) or {}
    line, gone, lost, last, odd, known = [], 0, [], None, 0, _ustx._phoneme_set()
    parts = [(int(p.get("track_no", 0)), p) for p in raw.get("voice_parts") or []]
    sung = min((k for k, p in parts if p.get("notes")), default=0)   # the first track with notes: the one above it may hold only the backing
    other = sum(len(p.get("notes") or []) for k, p in parts if k != sung)
    if other: lost.append(f"다른 트랙의 음표 {other}개")
    raw["voice_parts"] = parts = [{**p, "track_no": 0} for k, p in parts if k == sung]
    if raw.get("wave_parts"): lost.append("오디오 트랙")
    if not raw.get("time_signatures") and raw.get("beat_per_bar"): raw["time_signatures"] = [{"bar_position": 0, "beat_per_bar": raw["beat_per_bar"], "beat_unit": raw.get("beat_unit") or 4}]   # as an older OpenUtau writes it
    curves = {str(c.get("abbr", "")).lower() for p in parts for c in p.get("curves") or [] if any(c.get("ys") or [])} - {*_ustx.LANES, "rpit"}
    if curves: lost.append("곡선 " + ", ".join(sorted(curves)).upper())
    if any(n.get("phoneme_expressions") for p in parts for n in p.get("notes") or []): lost.append("음소별 표현")
    if any(n.get("tuning") for p in parts for n in p.get("notes") or []): lost.append("음표 미세 조율")
    if any(o.get("offset") for p in parts for n in p.get("notes") or [] for o in n.get("phoneme_overrides") or []): lost.append("음소 위치")
    for part in raw.get("voice_parts") or []:
        if int(part.get("track_no", 0)) != 0: continue
        for n in part.get("notes") or []: line.append((int(part.get("position", 0)) + int(n["position"]), part, n))
    line.sort(key=lambda x: x[0])
    for i, (at, part, n) in enumerate(line):
        if i + 1 < len(line): n["duration"] = min(int(n["duration"]), line[i + 1][0] - at)
        if int(n["duration"]) <= 0: part["notes"] = [x for x in part["notes"] if x is not n]; gone += 1; continue
        text = str(n.get("lyric", "a")).strip(); m = re.fullmatch(r"([^\\[\\]]*)\\[([^\\]]*)\\]", text)
        hint = m[2].split() if m else []
        lyric = _alias((m[1].strip() if m else text) or "a")
        over = n.get("phoneme_overrides") or []; new = {int(o["index"]): str(o["phoneme"]).split("/")[-1] for o in over if o.get("phoneme")}
        odd += sum(p not in known for p in new.values()); new = {k: p for k, p in new.items() if p in known}   # another voicebank's sample names
        n["phoneme_overrides"] = [o for o in ({"index": o["index"], "offset": o.get("offset")} for o in over) if o["offset"]]
        if lyric in ("っ", "ッ") and not any(p in SUNG for p in [*hint, *new.values()]):   # a stop of its own belongs to the syllable before it, as in a .ust
            part["notes"] = [x for x in part["notes"] if x is not n]
            if last and last[0] + int(last[1]["duration"]) == at and last[1]["lyric"] not in ("AP", "R"):
                p = last[1]; p["duration"] = int(p["duration"]) + int(n["duration"])
                if any(o.get("phoneme") for o in p["phoneme_overrides"]): p["phoneme_overrides"].append({"index": 99, "phoneme": "cl"})
                elif " " in p["lyric"]: p["lyric"] += " cl"
                else: p["lyric"] = (sung_lyric(p["lyric"]) or "").rstrip("っッ") + "っ"
            continue
        spoken = None if hint else _ustx._as_phonemes(lyric)
        if spoken: lyric = _spelled(spoken) or (lyric if any(p in SUNG for p in spoken) else sung_lyric(lyric) or "R")   # n is ん
        n["lyric"] = lyric; last = (at, n)
        if not hint and not new: continue
        try: ph = hint or _ustx._as_phonemes(lyric) or kana_phonemes(_ustx._dictionary(), sung_lyric(lyric) or "")
        except ValueError: ph = []
        ph = [new.get(k, p) for k, p in enumerate(ph)] or [new[k] for k in sorted(new)]
        n["phoneme_overrides"] += [{"index": k, "phoneme": p} for k, p in enumerate(ph)]
    if odd: lost.append(f"다른 음원의 음소 {odd}개")
    return yaml.safe_dump(raw, allow_unicode=True, sort_keys=False).encode(), gone, lost

def _pairs(events):
    """One pitch's notes {start: end} from its (tick, whether it is struck): each note_off ends the strike that has sounded
    longest, and a strike that is never ended is no note (as the package after 17.0 has it)."""
    level, least, notes, i = 0, [], {}, 0
    for _, on in events: level += 1 if on else -1; least.append(level)
    levels = least[:]
    for k in range(len(least) - 2, -1, -1): least[k] = min(least[k], least[k + 1])
    while i < len(events):
        sounding = [events[i][0]] if events[i][1] and least[i] < levels[i] else []
        i += 1
        while sounding:
            at, on = events[i]; i += 1
            if on: sounding.append(at)
            else: a = sounding.pop(0); notes[a] = min(at, notes.get(a, at))
    starts = sorted(notes)
    return {a: min([notes[a], *starts[k + 1:k + 2]]) for k, a in enumerate(starts) if notes[a] > a}

def _tidy_mid(path):
    """A pitch struck again before its note_off (legato on one pitch), which the package loses or cuts to a sliver: the
    file is written anew with the first note ending there, and only when it has such notes."""
    import io, mido
    try:
        mid, found = mido.MidiFile(path), False
        for track in mid.tracks:
            at, struck, mixed = 0, {}, _score_io._mixed(track)
            for m in track:
                at += m.time; m.time = at
                if m.type in ("note_on", "note_off") and not (mixed and m.channel == 9): struck.setdefault(m.note, []).append(m)
            line = [(m.time, 1, m) for m in track]
            for note, ms in struck.items():
                events, read, on = [(m.time, m.type == "note_on" and m.velocity > 0) for m in ms], {}, None
                for at, hit in events:   # as the package reads them
                    if hit: on = at
                    elif on is not None:
                        if at > on: read.setdefault(on, at)
                        on = None
                want = _pairs(events)
                if want == read: continue
                found, gone = True, {id(m) for m in ms}
                line = [x for x in line if id(x[2]) not in gone]
                for a, b in want.items(): line += [(a, 2, mido.Message("note_on", note=note, channel=ms[0].channel, time=a)), (b, 0, mido.Message("note_off", note=note, channel=ms[0].channel, time=b))]
            line.sort(key=lambda x: x[:2]); track[:] = [x[2] for x in line]; at = 0
            for m in track: m.time, at = m.time - at, m.time
        if found: out = io.BytesIO(); mid.save(file=out); Path(path).write_bytes(out.getvalue())
    except Exception: pass   # the package says what is wrong with the file

def _midi_sigs(path, lost):
    """The time signatures of a MIDI file, [[bar, n, d], ...], which the package does not read. One that comes before the
    bar is full makes that bar a short one, so that the bar lines after it stand where the file has them."""
    import mido
    mid, sigs = mido.MidiFile(path), {}
    for track in mid.tracks:
        at = 0
        for m in track:
            at += m.time
            if m.type == "time_signature": sigs[at] = (m.numerator, m.denominator)
    if not sigs: return []
    out, at, late = [[0, *sigs.pop(0, (4, 4))]], 0, 0   # at: the tick of the last one
    for tick, sig in sorted(sigs.items()):
        if list(sig) == out[-1][1:] and (tick - at) % (mid.ticks_per_beat * 4 * sig[0] / sig[1]) < 1e-6: continue   # said again
        bar, n, d = out[-1]; long = mid.ticks_per_beat * 4 * n / d; full = int((tick - at) / long + 1e-6); left = tick - at - full * long
        if left > 1e-6 * long:
            unit = next((u for u in (1, 2, 4, 8, 16, 32) if abs(left * u / (4 * mid.ticks_per_beat) - round(left * u / (4 * mid.ticks_per_beat))) < 1e-6 and left * u / (4 * mid.ticks_per_beat) < 32.5), 0)
            short = [bar + full, round(left * unit / (4 * mid.ticks_per_beat)), unit]
            if not unit: late += 1; tick = at + (full + 1) * long
            elif full: out.append(short)
            else: out[-1] = short
            full += 1
        if out[-1][0] == bar + full: out[-1][1:] = sig
        else: out.append([bar + full, *sig])
        at = tick
    if late: lost.append(f"마디 중간의 박자 변경 {late}곳(다음 마디로 옮김)")
    return out

def _midi_lost(path):
    """The tracks of a MIDI file left out, and which one was taken (the package takes the likeliest melody)."""
    tracks = [t for t in _score_io.midi_tracks(path) if not t["drums"]]
    if len(tracks) < 2: return []
    best = max(tracks, key=lambda t: (t["score"], -t["index"]))
    return [f"다른 트랙 {len(tracks) - 1}개(" + (f"'{best['name']}'" if best["name"] else f"{best['index'] + 1}번") + " 트랙만 열었습니다)"]

def load(name, data):
    data, low, gone, lost = bytes(data.to_py()), name.lower(), 0, []
    path = "/work/in.toki.yaml" if low.endswith((".yaml", ".yml")) else "/work/" + re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if low.endswith(".ustx"): data, gone, lost = _tidy_ustx(data)
    elif low.endswith(".txt"):
        data = data.removeprefix(b"\\xef\\xbb\\xbf"); enc = _score_io.text_encoding([data.decode("latin-1")])
        if enc: data = data.decode(enc).encode()
    Path(path).write_bytes(data)
    if low.endswith((".mid", ".midi")): _tidy_mid(path)
    out = from_score(toki.Score.load(path))
    if low.endswith((".mid", ".midi")): sigs = _midi_sigs(path, out["lost"]); out["sig"], out["sigs"] = sigs[0][1:] if sigs else None, sigs[1:]; lost = _midi_lost(path)
    if low.endswith(".ust") and re.search(rb"^(VBR|PBS|PBY|Piches|PitchBend)=[ \\t]*[^\\s]", data, re.M): lost = ["피치·비브라토 조정"]
    out["lost"] += lost
    if gone: out["lost"].append(f"시작 위치가 겹친 음표 {gone}개 제외")
    return json.dumps(out)

def save(text, ext):
    project = json.loads(text)
    score, ids, dropped, _ = to_score(project, lead=False)
    lost = []
    rests = sum(sung_lyric(n["lyric"]) is None for n in project["notes"])
    if rests: lost.append(f"쉼표(R) 음표 {rests}개")
    if project.get("sig"): score.meta["time_signatures"] = [[0, *project["sig"]], *(project.get("sigs") or [])]
    takes = project.get("takes") or {}
    if takes:
        sung = [i for i in ids if i is not None]
        first = [*_first_notes(score), len(sung)]
        for i in range(len(first) - 1):
            take = next((takes[str(k)] for k in sung[first[i]:first[i + 1]] if str(k) in takes), None)
            if take is not None: score.phrase_seeds[i] = int(take)
    if ext == "ustx":
        if any(set(n.expr) - {"vib", "vib_rate", "vib_delay", "vib_in", "vib_out"} for n in score): lost.append("음표 표현(비브라토 제외)")
        if any(n.ph_len for n in score): lost.append("음소 길이")
        if set(score.curves) & {"expr", "roughness"}: lost.append("억양·거칠기 곡선")
        if takes: lost.append("다르게 부르기 설정")
    path = "/work/out." + ext
    if ext == "ustx":
        at, whole = 0.0, []
        for n in score: a = round(at * 480); at += n.beats; whole.append(n.replace(beats=(round(at * 480) - a) / 480))
        score = score._with(whole)
        if any("가" <= c <= "힣" for n in score for c in n.lyric): score = score._with([n.replace(lyric=_text.hangul_to_kana(n.lyric)) for n in score]); lost.append("한글 가사(가나로 저장)")   # OpenUtau's dictionary is kana
        read = _ustx._dictionary(); score = score._with([n.replace(lyric=" ".join(n.phonemes)) if n.phonemes and n.lyric in read and len(n.phonemes) != len(read[n.lyric]) else n for n in score])   # an override can rename a phoneme, not add or take one away
    score.save(path)
    if ext == "ustx" and (score.curves or any({"vib_in", "vib_out"} & set(n.expr) for n in score)):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for part in raw["voice_parts"]:
            for c in part["curves"]: c["ys"] = [round(y) for y in c["ys"]]
            for out, n in zip(part["notes"], [n for n in score if n.midi is not None and n.lyric not in ("", "AP")]):   # the package writes every fade as 10 %
                v = out["vibrato"]; a = out["position"] / 480; long = (score.time_at(a + out["duration"] / 480) - score.time_at(a) if project.get("tempos") else out["duration"] / 480 * 60 / float(project["tempo"])) * v["length"] / 100
                for k in ("in", "out"):
                    if long and f"vib_{k}" in n.expr: v[k] = round(min(100, 100 * n.expr[f"vib_{k}"] / long), 1)
        Path(path).write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return json.dumps({"dropped": dropped, "lost": lost}), to_js(Path(path).read_bytes())

def align(notes_json, tempo, rec):
    """Where the backing lines up with the song: hinase_toki.song.band.align_score (needs scipy, loaded on first use)."""
    from hinase_toki.song import band
    notes = [(float(a), float(d), int(p)) for a, d, p in json.loads(notes_json)]
    y = np.frombuffer(rec.to_py(), dtype=np.float32).copy()
    got = band.align_score(notes * -(-30 // max(1, len(notes))), y, float(tempo))  # it wants 12 held notes: a short song's few are counted more than once
    if got["confidence"]:  # its frames are 186 ms long and hear a note before it is struck: set to the attacks near by
        win, last, rise = np.hanning(2048).astype(np.float32), None, []
        for i in range(0, len(y) - 2048, 441):
            mag = np.log1p(100 * np.abs(np.fft.rfft(y[i:i + 2048] * win)))
            rise.append(0.0 if last is None else float(np.maximum(mag - last, 0).sum())); last = mag
        t = np.arange(len(rise)) * 0.01 + 0.035  # an attack shows as it enters a frame
        at = np.array([a for a, _, _ in notes]) + got["offset"]
        step = 15 / float(tempo); near = np.arange(-min(0.1, step), min(0.16, step) + 1e-4, 0.005)  # no further than a sixteenth note, or the next beat of the drums is taken
        got["offset"] = round(got["offset"] + float(near[int(np.argmax([np.interp(at + d, t, rise, 0, 0).mean() for d in near]))]), 3)
    return json.dumps(got)

def info():
    v = voice()
    return json.dumps({"name": v.info.name, "license": v.info.license, "phonemes": sorted(k for k in v._engine.ids if k not in ("<PAD>", "SP", "AP"))})
`;

async function boot() {
  const step = async (what, host, f) => { try { return await f(); } catch (e) { throw new Error(`${what}을(를) 받지 못했습니다 (${host}): ${String(e.message || e).trim().split("\n").pop()}`); } };
  const python = step("Python", "cdn.jsdelivr.net", () => import(PYODIDE + "pyodide.mjs")); python.catch(() => {});
  gpu = await findGpu(); placeKey = `place/${REVISION}/${ORT_VERSION}/${gpu}/${threads}/${device}`;
  ort = await step("계산 라이브러리", "cdn.jsdelivr.net", () => import(ORT + (gpu ? "ort.jspi.min.mjs" : "ort.wasm.min.mjs"))); // the first holds both devices
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads : 1;
  const { loadPyodide } = await python;
  py = await step("Python", "cdn.jsdelivr.net", () => loadPyodide({ indexURL: PYODIDE, packages: ["numpy", "pyyaml", "micropip", "packaging"] }));
  const micropip = py.pyimport("micropip");
  await step("노래 엔진", "pypi.org", async () => { for (const w of wheels && wheels.length ? wheels : PACKAGES) await micropip.install.callKwargs(w, { deps: false }); });
  py.globals.set("bridge", bridge);
  await py.runPythonAsync(PY);
  post({ type: "ready", threads: ort.env.wasm.numThreads });
}
async function adoptOldCache() { // what Toki 1.5 left here: its variance and vocoder graphs are 1.6's to the byte, the rest is let go
  try {
    for (const k of await caches.keys()) {
      if (!/^toki-1\.\d/.test(k) || k === CACHE) continue;
      const old = await caches.open(k), now = await caches.open(CACHE);
      for (const req of await old.keys()) {
        const path = req.url.split("/resolve/")[1]?.split("/").slice(1).join("/");
        if (path && /^(variance|vocoder)\//.test(path) && !(await now.match(VOICE + path))) await now.put(VOICE + path, await old.match(req));
      }
      await caches.delete(k);
    }
  } catch (e) { /* the cache is a convenience: a failure only means downloading again */ }
}
async function bootVoice() { // the voice's small files, fetched while Python starts; the graphs come with the first sing
  await adoptOldCache();
  const have = await Promise.all(Object.keys(GRAPHS).map(kept));
  post({ type: "cached", cached: have.every(Boolean), total: TOTAL });
  const files = Promise.all(SMALL.map(small)); files.catch(() => {});
  try { await ready; } catch (e) { return false; } // the engine failed: that is reported once, as fatal
  const bytes = await files;
  const write = (f, b) => { py.FS.mkdirTree("/voice/" + f.split("/").slice(0, -1).join("/")); py.FS.writeFile("/voice/" + f, b); };
  SMALL.forEach((f, i) => write(f, bytes[i]));
  for (const f of Object.keys(GRAPHS)) write(f, new Uint8Array(0)); // the engine looks for them by name; WebSession opens the real ones
  post({ type: "voice", info: JSON.parse(py.globals.get("info")()) });
  trimRuns();
  return true;
}

const plain = (err) => String((err && err.message) || err).trim().split("\n").pop().replace(/^(pyodide\.ffi\.)?JsException:\s*/, "").replace(/^(Error|[\w.]*(ScoreError|LyricError|ValueError)):\s*/, "");
const ready = boot().catch((err) => { post({ type: "fatal", text: plain(err) }); throw err; });
ready.catch(() => {});
const voiceReady = bootVoice().catch((err) => { if (py) post({ type: "voicefail", text: plain(err) }); throw err; });
voiceReady.catch(() => {}); // a failed voice is reported above and again by the next sing

let turn = Promise.resolve(); // singing and aligning share the voice: one at a time. The rest may run while a graph computes.
const inTurn = (f) => { const p = turn.then(f); turn = p.catch(() => {}); return p; };
const call = (name, ...args) => py.globals.get(name).callPromising(...args);

const COMMANDS = {
  async sing(m) {
    if (!(await voiceReady)) throw new Error("엔진을 시작하지 못했습니다");
    return inTurn(async () => {
      if (dropped.delete(m.id)) return { cancelled: true };
      const mine = (job = { id: m.id, cancelled: false, focus: m.focus || 0, runs: 0 });
      mine.stopped = new Promise((r) => { mine.stop = r; });
      try {
        await Promise.race([prefetchAll(), mine.stopped]); if (mine.cancelled) return { cancelled: true };
        const res = (await call("sing", JSON.stringify(m.project))).toJs(), report = JSON.parse(res[0]);
        return report.error ? { error: report.error, notes: report.notes, dropped: report.dropped } : { report, audio: res[1] };
      } catch (e) { if (mine.cancelled) return { cancelled: true }; throw e; } finally { job = null; }
    });
  },
  align: (m) => inTurn(async () => {
    if (!scipyReady) { status("분석 도구 다운로드 중"); await py.loadPackage(["scipy"]); scipyReady = true; }
    return { result: JSON.parse(await call("align", JSON.stringify(m.notes), m.tempo, m.rec)) };
  }),
  async check(m) { await voiceReady; return { result: JSON.parse(await call("check", JSON.stringify(m.lyrics))) }; },
  async load(m) { return { project: JSON.parse(await call("load", m.name, m.bytes)) }; },
  async save(m) { const res = (await call("save", JSON.stringify(m.project), m.ext)).toJs(); return { bytes: res[1], ...JSON.parse(res[0]) }; },
};
const dropped = new Set(); // sings cancelled before their turn
self.onmessage = async ({ data: m }) => {
  if (m.cmd === "prefetch") return void prefetchAll().catch((e) => post({ type: "downloadfail", text: plain(e) }));
  if (m.cmd === "cancel") { if (job && job.id === m.id) { job.cancelled = true; job.stop(); } else dropped.add(m.id); return; }
  if (m.cmd === "focus") { if (job) job.focus = m.at; return; }
  try {
    await ready;
    const r = await COMMANDS[m.cmd](m);
    post({ type: "result", id: m.id, ...r }, r.audio ? [r.audio.buffer] : []);
  } catch (err) {
    post({ type: "result", id: m.id, error: plain(err), detail: String((err && err.message) || err) });
  }
};
