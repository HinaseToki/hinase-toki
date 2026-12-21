// Toki Studio: a piano-roll editor laid out like OpenUtau, singing with the hinase-toki engine in a worker.
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ---------------------------------------------------------------- icons (drawn here, not taken from any other program)
const svg = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;
const ICON = {
  play: svg('<path d="M8 5.5v13l10.5-6.5z" class="fill"/>'), pause: svg('<path d="M8 5h3v14H8zM13 5h3v14h-3z" class="fill"/>'),
  stop: svg('<path d="M7 7h10v10H7z" class="fill"/>'), start: svg('<path d="M6.5 5.5v13"/><path d="M18 5.5v13L9 12z" class="fill"/>'),
  select: svg('<path d="M6 3.5l11.5 9.2-5.2.6 3 6.2-2.4 1.1-3-6.3L6 18z"/>'), pen: svg('<path d="M4 20l1.2-4.6L16.6 4l3.4 3.4L8.6 18.8zM14.5 6.1l3.4 3.4"/>'),
  eraser: svg('<path d="M9 19.5h11M4.5 14.8l9.6-9.6 5.2 5.2-8.9 8.9H8.2z"/><path d="M9.2 10.1l5.2 5.2"/>'), knife: svg('<path d="M4 20L20 4c1.4 3.6.3 7.1-3.2 9.4L10 18z"/>'),
  open: svg('<path d="M3.5 7.5V18a1.5 1.5 0 0 0 1.5 1.5h14a1.5 1.5 0 0 0 1.5-1.5V9.5A1.5 1.5 0 0 0 19 8h-7l-2-2.5H5A1.5 1.5 0 0 0 3.5 7z"/><path d="M12 11v5.5M9.5 14l2.5 2.5 2.5-2.5"/>'),
  sing: svg('<path d="M9 18V6l11-2v12"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>'),
};
document.querySelectorAll("[data-icon]").forEach((b) => b.insertAdjacentHTML("afterbegin", ICON[b.dataset.icon]));

// ---------------------------------------------------------------- geometry and state
const KEYS = 64, RULER = 22, TOP = 127, BOTTOM = 0; // every MIDI tone, C-1 (0) .. G9 (127)
let KEY_H = 18; // row height: Alt+wheel zooms it
const STEP = 0.125; // beats between two samples of an expression curve
const LANES = [
  { id: "pitch", abbr: "PITD", name: "피치 편차 (cent)", min: -200, max: 200 },
  { id: "dynamics", abbr: "DYN", name: "세기 (dB)", min: -12, max: 12 },
  { id: "breathiness", abbr: "BREC", name: "숨소리 (dB)", min: -12, max: 12 },
  { id: "voicing", abbr: "VOIC", name: "유성음 (dB)", min: -12, max: 6 },
  { id: "gender", abbr: "GENC", name: "성별 (-1..1)", min: -1, max: 1 },
];
const EXAMPLE = [["か", 69, 1], ["ぜ", 72, 1], ["が", 74, 1], ["ふ", 72, 0.5], ["く", 69, 1.5]];
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const toneName = (t) => NAMES[((t % 12) + 12) % 12] + (Math.floor(t / 12) - 1);

let proj = { tempo: 120, notes: [], curves: {}, feel: "" };
let nextId = 1, ppb = 80, tool = "pen", lane = "pitch", playhead = 0, lastTone = 69;
let selected = new Set(), badNotes = new Set(), undo = [], redo = [], clipboard = [];
let sung = null; // the last take: { buffer, pcm, phrases, line, lead (s before beat 0), tempo }
let version = 0; // counts edits, so a take sung from an older version is not taken as current
let dirty = true, busy = false, pending = null; // pending: "play" or "render", done when the engine can
let engineReady = false, engineFailed = "", voiceReady = false, voiceFailed = "";
let hoverTone = null, hoverExpr = null, drag = null, exprDrag = null, editing = null;

const snapStep = () => Number($("snap").value);
const snap = (b) => Math.round(b / snapStep()) * snapStep();
const songBeats = () => Math.max(64, Math.ceil((Math.max(0, ...proj.notes.map((n) => n.start + n.len)) + 16) / 4) * 4);
const secs = (beats) => (beats * 60) / proj.tempo;
const noteAt = (beat, tone) => proj.notes.find((n) => n.tone === tone && beat >= n.start && beat < n.start + n.len);
const byTime = () => [...proj.notes].sort((a, b) => a.start - b.start || a.id - b.id);
const takeT = (beat) => sung.lead + (beat * 60) / sung.tempo; // song beat -> seconds into the take
const takeB = (t) => ((t - sung.lead) * sung.tempo) / 60;
const position = (b) => `${Math.floor(b / 4) + 1}마디 ${+((b % 4) + 1).toFixed(2)}박`;

function progress(f) { // null hides the bar, a number in 0..1 fills it, true runs it without an end
  const bar = $("progress"); bar.hidden = f === null; bar.classList.toggle("busy", f === true);
  if (typeof f === "number") bar.firstElementChild.style.width = Math.round(f * 100) + "%";
}
function feelText(line) {
  if (!line) return "";
  const m = /^feel: (\w+)(?: at ([\d.]+))?/.exec(line), names = { plain: "목소리 그대로", close: "가깝게", lead: "리드", rock: "록", bright: "밝게", sweet: "달콤하게", clear: "맑게", husky: "허스키", shout: "외치듯" };
  if (!m) return line;
  const how = /carries its own expression/.test(line) ? "악보에 적힌 표현대로" : /chosen from the song/.test(line) ? "곡에 맞춰 자동 선택" : "직접 고름";
  return `창법: ${names[m[1]] || m[1]}${m[2] ? " " + m[2] : ""} · ${how}`;
}
function status(text, bad = false) { const s = $("statusText"); s.textContent = text; s.title = text; s.classList.toggle("bad", bad); }

// ---------------------------------------------------------------- project, undo, saving
const isObj = (x) => x && typeof x === "object" && !Array.isArray(x);
function cleanProject(raw) { // a project from storage or a file, with anything unusable dropped
  const out = { tempo: 120, notes: [], curves: {}, feel: "" };
  if (!isObj(raw)) return out;
  if (isObj(raw.backing) && typeof raw.backing.name === "string") {
    const b = raw.backing;
    out.backing = { name: b.name.slice(0, 200), offset: Number.isFinite(b.offset) ? Math.max(-600, Math.min(600, b.offset)) : 0,
      gain: Number.isFinite(b.gain) ? Math.max(0, Math.min(1.5, b.gain)) : 0.8, muted: b.muted === true };
  }
  if (Number.isFinite(raw.tempo) && raw.tempo > 0) out.tempo = Math.min(1000, Math.max(10, raw.tempo));
  if (typeof raw.feel === "string") out.feel = raw.feel;
  const seen = new Set();
  for (const n of Array.isArray(raw.notes) ? raw.notes : []) {
    if (!isObj(n) || !Number.isFinite(n.start) || !Number.isFinite(n.len) || n.len <= 0 || n.start < 0) continue;
    if (!Number.isInteger(n.tone) || n.tone < 0 || n.tone > 127 || typeof n.lyric !== "string") continue;
    const id = Number.isInteger(n.id) && n.id > 0 && !seen.has(n.id) ? n.id : 0;
    const note = { id, start: n.start, len: n.len, tone: n.tone, lyric: n.lyric.replace(/\s+/g, "") || "あ" };
    if (Array.isArray(n.phonemes) && n.phonemes.length && n.phonemes.every((p) => typeof p === "string")) note.phonemes = n.phonemes;
    if (id) seen.add(id);
    out.notes.push(note);
  }
  let top = Math.max(0, ...seen);
  for (const n of out.notes) if (!n.id) n.id = ++top;
  if (isObj(raw.curves)) for (const [k, map] of Object.entries(raw.curves)) {
    if (!LANES.some((l) => l.id === k) || !isObj(map)) continue;
    const clean = {};
    for (const [i, v] of Object.entries(map)) if (Number.isInteger(+i) && +i >= 0 && Number.isFinite(v)) clean[+i] = v;
    out.curves[k] = clean;
  }
  return out;
}
function snapshot() { return JSON.stringify({ tempo: proj.tempo, notes: proj.notes, curves: proj.curves, feel: proj.feel, backing: proj.backing }); }
function restore(text) {
  const before = proj.tempo;
  proj = cleanProject(JSON.parse(text));
  if (playing && proj.tempo !== before) pause();
  selected = new Set([...selected].filter((id) => proj.notes.some((n) => n.id === id)));
  $("feel").value = proj.feel; syncBacking(); changed();
}
function remember(before = snapshot()) {
  undo.push(before); redo = [];
  let size = undo.reduce((s, u) => s + u.length, 0);
  while (undo.length > 100 || (undo.length > 1 && size > 20e6)) size -= undo.shift().length; // at most 100 steps, about 40 MB
}
let saveTimer = 0, otherTab = false;
window.addEventListener("storage", (e) => {
  if (e.key !== "toki-studio" || otherTab) return;
  otherTab = true; clearTimeout(saveTimer); saveTimer = 0;
  status("다른 탭에서 같은 작업을 저장했습니다. 이 탭은 다시 고칠 때까지 저장하지 않습니다 (고치면 이 탭 내용이 저장됩니다).", true);
});
function saveNow() {
  clearTimeout(saveTimer); saveTimer = 0;
  if (otherTab) return;
  try { localStorage.setItem("toki-studio", JSON.stringify({ ...proj, nextId })); } catch (e) { /* storage full or blocked */ }
}
let autoTimer = 0;
function scheduleAuto() { // like OpenUtau's pre-render: when editing pauses, the changed phrases are sung ahead
  clearTimeout(autoTimer);
  if (!autoRender()) return;
  autoTimer = setTimeout(() => { if (drag || exprDrag || editing !== null || $("dlg").open || playing) return scheduleAuto(); render("auto"); }, 1200);
}
function autoRender() { return readEngineConfig().auto; }
function saveSoon() { if (!saveTimer) saveTimer = setTimeout(saveNow, 400); }
function changed() {
  version++; dirty = true; badNotes = new Set();
  if (otherTab) { otherTab = false; status("이 탭에서 고친 내용으로 다시 자동 저장합니다 (다른 탭의 저장 내용은 덮어씁니다).", true); }
  else if (!busy) status("바뀐 곳이 있습니다. 재생하면 바뀐 구절만 다시 부릅니다.");
  scheduleAuto();
  if (!saveTimer) saveTimer = setTimeout(saveNow, 400);
  $("emptyHint").hidden = proj.notes.length > 0;
  layout(); draw();
}
const FULL_STEPS = 40; // toki-1.5's recommended acoustic steps (toki.json): exports always use it
function readEngineConfig() {
  const d = { backend: "wasm", threads: Math.min(navigator.hardwareConcurrency || 4, 8), preview: 20, auto: true };
  try {
    const c = JSON.parse(localStorage.getItem("toki-engine") || "{}");
    if (isObj(c)) {
      if (c.backend === "wasm" || c.backend === "webgpu") d.backend = c.backend;
      if (Number.isInteger(c.threads) && c.threads >= 1 && c.threads <= 16) d.threads = c.threads;
      if ([10, 20, 40].includes(c.preview)) d.preview = c.preview;
      if (typeof c.auto === "boolean") d.auto = c.auto;
    }
  } catch (e) { /* bad or blocked storage: defaults */ }
  return d;
}

// ---------------------------------------------------------------- engine worker
let worker = null, calls = new Map(), callId = 0, engineLabel = "";
const canSing = typeof WebAssembly.Suspending === "function";
function failCalls(text) { for (const f of calls.values()) f({ type: "result", error: text }); calls.clear(); }
function engineProblem() {
  if (!canSing) return "이 브라우저에서는 엔진을 쓸 수 없습니다. 최신 Chrome이나 Edge에서 열어 주세요. 작업은 파일 > 작업 파일 저장(.json)으로 지킬 수 있습니다.";
  if (engineFailed) return `엔진을 시작하지 못했습니다: ${engineFailed} 인터넷 연결을 확인하고 도구 > 엔진 다시 시작을 눌러 주세요.`;
  return "";
}
function startEngine() {
  if (!canSing) { $("engineState").textContent = "이 브라우저에서는 부를 수 없습니다"; status(engineProblem(), true); return; }
  const cfg = readEngineConfig();
  const wheels = new URLSearchParams(location.search).get("wheels"); // honoured by the worker only on localhost
  if (worker) { worker.terminate(); failCalls("엔진을 다시 시작했습니다. 다시 눌러 주세요."); }
  if (playing) pause();
  engineReady = false; engineFailed = ""; voiceReady = false; voiceFailed = ""; busy = false; pending = null; sung = null; dirty = true;
  $("render").disabled = false; progress(true); $("engineState").textContent = "엔진 준비 중";
  worker = new Worker(`engine.mjs?backend=${cfg.backend}&threads=${cfg.threads}${wheels ? "&wheels=" + encodeURIComponent(wheels) : ""}`, { type: "module" });
  const me = worker;
  worker.onmessage = (e) => {
    if (me !== worker) return; // a message from an engine that was replaced
    const m = e.data;
    if (m.type === "status") { $("engineState").textContent = m.text; if (busy) status(m.text); }
    else if (m.type === "progress") { status(`부르는 중: 구절 ${m.done}/${m.total}`); progress(m.done / m.total); }
    else if (m.type === "ready") {
      engineReady = true;
      engineLabel = m.backend === "webgpu" ? "WebGPU" : `CPU ${m.threads}스레드`;
      $("engineState").textContent = `엔진 준비됨 · ${engineLabel}`;
    } else if (m.type === "voice") {
      voiceReady = true; if (!busy) progress(null);
      engineLabel = `${m.info.name} · ${engineLabel}`; $("engineState").textContent = engineLabel;
      if (!busy && /^엔진/.test($("statusText").textContent)) status("준비됐습니다. 재생(Space)을 누르면 부릅니다. 처음 부를 때 목소리 모델 약 470 MB를 받습니다.");
      if (pending && !busy) { const p = pending; pending = null; p === "play" ? play(true) : render(); }
      else scheduleAuto();
    } else if (m.type === "voicefail") {
      if (engineFailed) return; // the engine itself failed: that message stands
      voiceFailed = m.text; pending = null; progress(null); $("engineState").textContent = "목소리를 받지 못했습니다";
      status(`${m.text} 파일 열기와 저장은 됩니다. 부르려면 연결을 확인하고 도구 > 엔진 다시 시작을 눌러 주세요.`, true);
    } else if (m.type === "fatal") {
      engineFailed = m.text; pending = null; progress(null); $("engineState").textContent = "엔진을 시작하지 못했습니다";
      status(engineProblem(), true);
    } else if (m.type === "result") { const f = calls.get(m.id); calls.delete(m.id); if (f) f(m); }
  };
  worker.onerror = (e) => {
    if (me !== worker) return;
    engineFailed = e.message || "알 수 없는 오류"; pending = null; progress(null);
    $("engineState").textContent = "엔진 오류"; failCalls(engineFailed); status(engineProblem(), true);
  };
}
function call(msg, transfer = []) {
  if (!worker) return Promise.resolve({ type: "result", error: engineProblem() });
  return new Promise((resolve) => { const id = ++callId; calls.set(id, resolve); worker.postMessage({ ...msg, id }, transfer); });
}
function engineProject(steps = FULL_STEPS) {
  const curves = {};
  for (const [id, map] of Object.entries(proj.curves)) {
    const idx = Object.keys(map).map(Number).sort((a, b) => a - b), pts = [];
    idx.forEach((i, k) => { // each sample holds over its cell [i, i+1) * STEP; a drawn stretch rises from and returns to 0
      if (k === 0 || idx[k - 1] !== i - 1) pts.push([i * STEP - 0.01, 0]);
      pts.push([i * STEP, map[i]], [(i + 1) * STEP - 0.001, map[i]]);
      if (k === idx.length - 1 || idx[k + 1] !== i + 1) pts.push([(i + 1) * STEP, 0]);
    });
    if (pts.length) curves[id] = pts.filter(([b]) => b >= 0);
  }
  return { tempo: proj.tempo, notes: proj.notes, curves, feel: proj.feel, steps };
}

// ---------------------------------------------------------------- audio
let ctx = null, gain = null, bgain = null, source = null, bsource = null, playing = false, startedAt = 0, startedT = 0, raf = 0;
let clock = { lead: 0, tempo: 120 }; // how the playing audio's seconds map to beats
function audio() {
  if (!ctx) { ctx = new AudioContext(); gain = ctx.createGain(); gain.connect(ctx.destination); bgain = ctx.createGain(); bgain.connect(ctx.destination); setGain(); }
  if (ctx.state === "suspended") ctx.resume();
  return ctx;
}
const muted = () => $("mute").getAttribute("aria-pressed") === "true";
function setGain() {
  if (gain) gain.gain.value = muted() ? 0 : Number($("volume").value);
  if (bgain) bgain.gain.value = proj.backing && !proj.backing.muted ? proj.backing.gain : 0;
}
function beep(tone) {
  const c = audio(), o = c.createOscillator(), g = c.createGain();
  o.type = "triangle"; o.frequency.value = 440 * 2 ** ((tone - 69) / 12);
  g.gain.setValueAtTime(0.12, c.currentTime); g.gain.exponentialRampToValueAtTime(0.001, c.currentTime + 0.25);
  o.connect(g).connect(c.destination); o.start(); o.stop(c.currentTime + 0.26);
}
async function render(intent = "render") {
  if (intent === "play") pending = "play"; // pause(), Stop, Home, New and Open clear it: the play is cancellable until it starts
  if (busy) { if (intent !== "auto") status(intent === "play" ? "부르는 중입니다. 다 부르면 바로 재생합니다." : "이미 부르는 중입니다. 끝나면 알려 드립니다."); return false; }
  if (intent === "auto" && (!engineReady || !voiceReady || engineFailed || voiceFailed || !proj.notes.length || !dirty)) return false;
  const problem = engineProblem();
  if (problem) { status(problem, true); return false; }
  if (voiceFailed) { status(`목소리를 받지 못해 부를 수 없습니다: ${voiceFailed}`, true); return false; }
  if (!proj.notes.length) { status("음표가 없습니다. 펜(2)으로 음표를 그려 주세요."); return false; }
  if (!engineReady || !voiceReady) {
    if (intent === "export") { status("엔진이 아직 준비 중입니다. 준비되면 다시 내보내 주세요."); return false; }
    if (intent !== "play") pending = "render"; status(intent === "play" ? "엔진이 준비되는 대로 부르고 재생합니다." : "엔진이 준비되는 대로 부릅니다."); return false;
  }
  const sent = version;
  clearTimeout(autoTimer);
  busy = true; status(intent === "auto" ? "미리 부르는 중: 준비" : "부르는 중: 준비"); progress(true); $("render").disabled = true;
  const t = performance.now(), me = worker;
  const steps = intent === "export" ? FULL_STEPS : readEngineConfig().preview;
  const m = await call({ cmd: "sing", project: engineProject(steps) });
  if (me !== worker) return false; // the engine was restarted meanwhile: startEngine has reset everything
  busy = false; $("render").disabled = false; progress(null);
  if (engineLabel && voiceReady) $("engineState").textContent = engineLabel;
  if (m.error) {
    pending = null;
    badNotes = new Set([...(m.note ? [m.note] : []), ...(m.dropped || [])]);
    const lyric = m.note && proj.notes.find((n) => n.id === m.note);
    status(lyric ? `"${lyric.lyric}"(빨간 음표)를 읽을 수 없습니다. 히라가나, 가타카나, 한글 발음이나 로마자로 적어 주세요.` : `부르지 못했습니다: ${m.error}`, true);
    if (lyric) reveal(lyric);
    draw(); return false;
  }
  if (playing) pause();
  const c = audio(), buffer = c.createBuffer(1, m.audio.length, m.report.sr);
  buffer.copyToChannel(m.audio, 0);
  sung = { buffer, pcm: m.audio, phrases: m.report.phrases, line: m.report.line, lead: m.report.lead, tempo: m.report.tempo, steps };
  dirty = version !== sent; // edited while it sang: this take is already out of date
  badNotes = new Set(m.report.dropped || []);
  $("feelLine").textContent = feelText(m.report.line); $("feelLine").title = m.report.line;
  const took = `${buffer.duration.toFixed(1)}초 분량, ${((performance.now() - t) / 1000).toFixed(1)}초 걸림` + (m.report.reused ? `, 구절 ${m.report.reused}개는 다시 쓰기` : "") + (steps < FULL_STEPS ? ", 미리듣기 품질" : "");
  if (dirty) status(`불렀지만(${took}) 그동안 바뀐 곳이 있습니다. 재생하면 바뀐 구절만 다시 부릅니다.`);
  else if (badNotes.size) status(`불렀습니다(${took}). 다른 음표와 같은 박에서 시작하는 음표 ${badNotes.size}개(빨간색)는 부르지 않았습니다.`, true);
  else status(`불렀습니다: ${took}`);
  draw();
  const after = pending; pending = null;
  if (after === "play") {
    if (dirty) setTimeout(() => render("play"), 0); // edited while it sang: sing the changed phrases, then play
    else startPlayback();
  } else if (after === "render" && dirty) setTimeout(() => render(), 0);
  else if (dirty) scheduleAuto();
  return true;
}
async function play(resume = false) {
  if (playing && !resume) return pause();
  audio();
  if (!proj.notes.length && backing) return startPlayback(); // only a backing: play it
  if (busy) { pending = "play"; status("부르는 중입니다. 다 부르면 바로 재생합니다."); return; }
  if (dirty || !sung) { await render("play"); return; }
  startPlayback();
}
function startPlayback() {
  const c = audio(), T = c.currentTime + 0.05, from0 = playhead;
  clock = sung && proj.notes.length ? { lead: sung.lead, tempo: sung.tempo } : { lead: 0, tempo: proj.tempo };
  const from = clock.lead + (playhead * 60) / clock.tempo;
  const vocal = sung && proj.notes.length && from < sung.buffer.duration - 0.02;
  const back = backing && proj.backing ? proj.backing.offset + (playhead * 60) / clock.tempo : null; // seconds into the backing
  const backPlays = back !== null && back < backing.buffer.duration - 0.02;
  if (!vocal && !backPlays) { status("재생 위치가 노래 끝보다 뒤에 있습니다. 처음으로(Home)를 누르거나 눈금자를 눌러 위치를 옮기세요."); return; }
  let left = 0;
  const ended = () => { if (--left <= 0 && playing) { playing = false; source = bsource = null; playhead = from0; setPlayIcon(false); draw(); } };
  if (vocal) { const s0 = c.createBufferSource(); s0.buffer = sung.buffer; s0.connect(gain); s0.onended = () => { if (s0 === source) ended(); }; source = s0; left++; s0.start(T, Math.max(0, from)); }
  if (backPlays) { const b0 = c.createBufferSource(); b0.buffer = backing.buffer; b0.connect(bgain); b0.onended = () => { if (b0 === bsource) ended(); }; bsource = b0; left++; b0.start(T + Math.max(0, -back), Math.max(0, back)); }
  playing = true; startedAt = T; startedT = Math.max(0, from); if (from < 0) startedT = from;
  setPlayIcon(true);
  if (!raf) raf = requestAnimationFrame(tick);
}
function setPlayIcon(on) { $("play").innerHTML = on ? ICON.pause : ICON.play; $("play").setAttribute("aria-label", on ? "일시정지" : "재생"); }
function pause() {
  if (pending === "play") pending = null;
  if (!playing) return;
  playing = false;
  for (const x of [source, bsource]) if (x) { try { x.stop(); } catch (e) { /* ended */ } }
  source = bsource = null; setPlayIcon(false); draw();
}
function resume() { dirty && proj.notes.length ? render("play") : startPlayback(); }
function toStart() { const was = playing; pause(); playhead = 0; $("rollWrap").scrollLeft = 0; draw(); if (was) resume(); }
function stop() { pause(); playhead = 0; $("rollWrap").scrollLeft = 0; draw(); }
function tick() {
  raf = 0;
  if (!playing) return;
  playhead = Math.max(0, ((startedT + Math.max(0, ctx.currentTime - startedAt) - clock.lead) * clock.tempo) / 60);
  const wrap = $("rollWrap"), x = playhead * ppb - wrap.scrollLeft;
  if (x > wrap.clientWidth - KEYS - 40 || x < 0) wrap.scrollLeft = Math.max(0, playhead * ppb - 80);
  draw(); raf = requestAnimationFrame(tick);
}
function seek(beat) { const was = playing; pause(); playhead = Math.max(0, beat); draw(); if (was) resume(); }

// ---------------------------------------------------------------- drawing
function fit(canvas) {
  const r = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
  const g = canvas.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
function layout() {
  const wrap = $("rollWrap"), roll = $("roll");
  roll.style.width = wrap.clientWidth + "px"; roll.style.height = wrap.clientHeight + "px";
  $("spacer").style.width = KEYS + songBeats() * ppb + "px";
  $("spacer").style.height = RULER + (TOP - BOTTOM + 1) * KEY_H + "px";
}
const xOf = (beat) => KEYS + beat * ppb - $("rollWrap").scrollLeft;
const yOf = (tone) => RULER + (TOP - tone) * KEY_H - $("rollWrap").scrollTop;
const isBlack = (tone) => [1, 3, 6, 8, 10].includes(((tone % 12) + 12) % 12);

function drawGrid(g, w, top, bottom) { // beat and bar lines shared by the three time-aligned canvases
  const first = Math.floor($("rollWrap").scrollLeft / ppb), last = Math.ceil(($("rollWrap").scrollLeft + w) / ppb);
  const sub = ppb >= 60 ? snapStep() : ppb >= 24 ? 1 : 4;
  for (let b = Math.floor(first / sub) * sub; b <= last; b += sub) {
    const x = Math.round(xOf(b)) + 0.5; if (x < KEYS) continue;
    const bar = Math.abs(b / 4 - Math.round(b / 4)) < 1e-6, beat = Math.abs(b - Math.round(b)) < 1e-6;
    g.strokeStyle = bar ? css("--bar") : css("--line2"); g.globalAlpha = bar || beat ? 1 : 0.45;
    g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke();
  }
  g.globalAlpha = 1;
}
function drawRoll() {
  const [g, w, h] = fit($("roll")), wrap = $("rollWrap");
  g.clearRect(0, 0, w, h); g.textBaseline = "middle";
  for (let tone = TOP; tone >= BOTTOM; tone--) { // rows
    const y = yOf(tone); if (y + KEY_H < RULER || y > h) continue;
    g.fillStyle = tone === hoverTone ? css("--hover-row") : isBlack(tone) ? css("--black-row") : css("--white-row");
    g.fillRect(KEYS, y, w - KEYS, KEY_H);
    if (tone % 12 === 0 || tone % 12 === 5) { g.strokeStyle = css("--line2"); g.beginPath(); g.moveTo(KEYS, y + KEY_H + 0.5); g.lineTo(w, y + KEY_H + 0.5); g.stroke(); }
  }
  drawGrid(g, w, RULER, h);
  if (backing && proj.backing && $("showBacking").checked) { // the backing's loudness along the bottom of the roll, to line beats up by eye
    const band = Math.min(56, (h - RULER) / 3), base = h - 2, tempo = sung && !dirty ? sung.tempo : proj.tempo;
    g.fillStyle = css("--wave"); g.globalAlpha = 0.5; g.beginPath(); g.moveTo(KEYS, base);
    for (let x = KEYS; x <= w; x += 2) {
      const t0 = proj.backing.offset + (((x - KEYS + wrap.scrollLeft) / ppb) * 60) / tempo, t1 = t0 + ((2 / ppb) * 60) / tempo;
      g.lineTo(x, base - peakAt(t0, t1) * band);
    }
    g.lineTo(w, base); g.closePath(); g.fill(); g.globalAlpha = 1;
  }
  g.font = `500 ${Math.min(13, Math.max(10, KEY_H - 6))}px system-ui, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif`;
  for (const n of proj.notes) { // notes
    const x = xOf(n.start), y = yOf(n.tone), nw = n.len * ppb;
    if (x + nw < KEYS || x > w || y + KEY_H < RULER || y > h) continue;
    const sel = selected.has(n.id), bad = badNotes.has(n.id);
    g.fillStyle = bad ? css("--bad") : sel ? css("--noteSel") : css("--note");
    g.beginPath(); g.roundRect(x + 0.5, y + 1.5, Math.max(3, nw - 1.5), KEY_H - 3, 4); g.fill();
    g.lineWidth = sel || bad ? 2 : 1;
    g.strokeStyle = bad ? css("--text") : sel ? css("--noteSelEdge") : css("--noteEdge"); g.stroke(); g.lineWidth = 1;
    if (bad) { g.strokeStyle = "#fff"; g.setLineDash([3, 3]); g.strokeRect(x + 3, y + 4, Math.max(1, nw - 6), KEY_H - 8); g.setLineDash([]); }
    if (nw > 14) { g.fillStyle = "#ffffff66"; g.fillRect(x + nw - 4, y + 5, 1.5, KEY_H - 10); } // the edge that lengthens
    g.save(); g.beginPath(); g.rect(Math.max(x, KEYS), y, nw - 6, KEY_H); g.clip();
    g.fillStyle = bad ? "#fff" : sel ? css("--noteSelText") : css("--noteText"); g.fillText(n.lyric, x + 6, y + KEY_H / 2 + 0.5); g.restore();
  }
  if ($("showPitch").checked && sung && !dirty) { // the pitch the engine sang
    g.strokeStyle = css("--pitch"); g.lineWidth = 1.6; g.lineJoin = "round"; g.beginPath();
    for (const p of sung.phrases) {
      const skip = Math.round(0.28 / (p.ft * 2)); let pen = false;
      for (let i = skip; i < p.pitch.length - skip; i++) {
        const x = xOf(takeB(p.t0 + i * 2 * p.ft)), y = RULER + (TOP - p.pitch[i] + 0.5) * KEY_H - wrap.scrollTop;
        if (x < KEYS - 4 || x > w + 4) { pen = false; continue; }
        if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
      }
    }
    g.stroke(); g.lineWidth = 1;
  }
  if (drag && drag.kind === "marquee") {
    g.fillStyle = css("--accent"); g.globalAlpha = 0.12; g.fillRect(drag.x0, drag.y0, drag.x1 - drag.x0, drag.y1 - drag.y0); g.globalAlpha = 1;
    g.strokeStyle = css("--accent2"); g.setLineDash([4, 3]); g.strokeRect(drag.x0 + 0.5, drag.y0 + 0.5, drag.x1 - drag.x0, drag.y1 - drag.y0); g.setLineDash([]);
  }
  g.fillStyle = css("--panel"); g.fillRect(0, 0, w, RULER); // ruler: bars numbered, beats ticked
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(0, RULER + 0.5); g.lineTo(w, RULER + 0.5); g.stroke();
  g.font = "11px system-ui, sans-serif"; g.fillStyle = css("--muted");
  const every = ppb * 4 >= 50 ? 1 : ppb * 4 >= 25 ? 2 : 4;
  for (let b = Math.floor(wrap.scrollLeft / ppb); b * ppb < wrap.scrollLeft + w; b++) {
    const x = Math.round(xOf(b)) + 0.5; if (x < KEYS) continue;
    const bar = b % 4 === 0;
    if (!bar && ppb < 24) continue;
    g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(x, bar ? 3 : RULER - 6); g.lineTo(x, RULER); g.stroke();
    if (bar && (b / 4) % every === 0) g.fillText(String(b / 4 + 1), x + 4, RULER / 2 - 1);
  }
  g.font = "10px system-ui, sans-serif";
  for (let tone = TOP; tone >= BOTTOM; tone--) { // keyboard
    const y = yOf(tone); if (y + KEY_H < RULER || y > h) continue;
    const black = isBlack(tone);
    g.fillStyle = tone === hoverTone ? css("--accent") : black ? css("--key-black") : css("--key-white");
    g.fillRect(0, y, KEYS, KEY_H);
    g.strokeStyle = css("--key-edge"); g.beginPath(); g.moveTo(0, y + KEY_H + 0.5); g.lineTo(KEYS, y + KEY_H + 0.5); g.stroke();
    if ((tone % 12 === 0 || tone === hoverTone) && KEY_H >= 11) { g.fillStyle = tone === hoverTone ? "#fff" : css("--key-label"); g.fillText(toneName(tone), KEYS - 30, y + KEY_H / 2); }
  }
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(KEYS - 0.5, RULER); g.lineTo(KEYS - 0.5, h); g.stroke();
  g.fillStyle = css("--panel"); g.fillRect(0, 0, KEYS, RULER);
  const px = Math.round(xOf(playhead)) + 0.5; // playhead, with its handle on the ruler
  if (px >= KEYS) {
    g.strokeStyle = css("--playhead"); g.beginPath(); g.moveTo(px, RULER); g.lineTo(px, h); g.stroke();
    g.fillStyle = css("--playhead"); g.beginPath(); g.moveTo(px - 6, RULER - 9); g.lineTo(px + 6, RULER - 9); g.lineTo(px, RULER); g.closePath(); g.fill();
  }
}
function drawPhonemes() {
  if (!$("showPhonemes").checked) return;
  const [g, w, h] = fit($("phonemes"));
  g.clearRect(0, 0, w, h); g.textBaseline = "middle";
  drawGrid(g, w, 0, h);
  g.font = "11px ui-monospace, Menlo, Consolas, monospace";
  if (!sung || dirty) {
    g.fillStyle = css("--muted"); g.font = "11px system-ui, sans-serif";
    g.fillText(sung ? "음표가 바뀌었습니다. 다시 부르면 음소가 갱신됩니다." : "부르고 나면 엔진이 정한 음소와 길이가 여기에 보입니다.", KEYS + 8, h / 2);
  } else {
    for (const p of sung.phrases) for (const [name, t, d] of p.phonemes) {
      if (name === "SP") continue;
      const x = xOf(takeB(t)), pw = ((d * sung.tempo) / 60) * ppb;
      if (x + pw < KEYS || x > w) continue;
      const vowel = /^[aiueoN]$/.test(name), breath = name === "AP";
      g.fillStyle = breath ? css("--ph-breath") : vowel ? css("--ph-vowel") : css("--ph-cons");
      g.beginPath(); g.roundRect(x + 0.5, 4, Math.max(1, pw - 1), h - 8, 3); g.fill();
      g.fillStyle = breath ? css("--muted") : css("--text");
      if (pw > 10 && x + 3 > KEYS) { g.save(); g.beginPath(); g.rect(x, 0, pw - 2, h); g.clip(); g.fillText(breath ? "숨" : name, x + 4, h / 2 + 0.5); g.restore(); }
    }
  }
  g.fillStyle = css("--panel"); g.fillRect(0, 0, KEYS, h);
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(KEYS - 0.5, 0); g.lineTo(KEYS - 0.5, h); g.stroke();
  g.fillStyle = css("--muted"); g.font = "11px system-ui, sans-serif"; g.fillText("음소", 10, h / 2);
}
const EXPR_PAD = 8;
const exprY = (v, h, L) => EXPR_PAD + (1 - (v - L.min) / (L.max - L.min)) * (h - 2 * EXPR_PAD);
function drawExpr() {
  if (!$("showExpr").checked) return;
  const [g, w, h] = fit($("expr")), L = LANES.find((l) => l.id === lane), map = proj.curves[lane] || {};
  const off = $("rollWrap").scrollLeft, x0 = (b) => b * ppb - off, yv = (v) => exprY(v, h, L);
  g.clearRect(0, 0, w, h);
  g.save(); g.translate(-KEYS, 0); drawGrid(g, w + KEYS, 0, h); g.restore();
  g.strokeStyle = css("--bar"); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(0, Math.round(yv(0)) + 0.5); g.lineTo(w, Math.round(yv(0)) + 0.5); g.stroke(); g.setLineDash([]);
  const a = Math.max(0, Math.floor(off / ppb / STEP)), b = Math.ceil((off + w) / ppb / STEP);
  g.fillStyle = css("--accent"); g.globalAlpha = 0.35; // each sample holds over its cell, filled from zero, with its line on top
  for (let i = a; i <= b; i++) if (map[i] !== undefined) {
    const y = yv(map[i]), z = yv(0); g.fillRect(x0(i * STEP), Math.min(y, z), STEP * ppb + 0.5, Math.max(1, Math.abs(y - z)));
  }
  g.globalAlpha = 1; g.strokeStyle = css("--accent2"); g.lineWidth = 1.6; g.beginPath();
  let pen = false;
  for (let i = a; i <= b; i++) {
    if (map[i] === undefined) { pen = false; continue; }
    const y = yv(map[i]);
    if (pen) g.lineTo(x0(i * STEP), y); else { g.moveTo(x0(i * STEP), y); pen = true; }
    g.lineTo(x0((i + 1) * STEP), y);
  }
  g.stroke(); g.lineWidth = 1;
  g.font = "10px system-ui, sans-serif"; g.fillStyle = css("--muted"); g.textBaseline = "middle"; g.textAlign = "right";
  g.fillText(String(L.max), w - 6, yv(L.max)); g.fillText("0", w - 6, yv(0) - 7); g.fillText(String(L.min), w - 6, yv(L.min));
  g.textAlign = "left"; g.textBaseline = "top"; g.font = "11px system-ui, sans-serif";
  g.fillText(`${L.name} · 드래그: 그리기 · 오른쪽 드래그: 지우기`, 8, 6);
  if (hoverExpr) {
    const v = map[hoverExpr.i];
    g.fillStyle = css("--text");
    g.fillText(`${position(hoverExpr.i * STEP)} · ${v === undefined ? "곡선 없음" : String(+v.toFixed(2))}`, Math.max(4, Math.min(w - 170, x0(hoverExpr.i * STEP) + 8)), h - 18);
  }
  const px = Math.round(x0(playhead)) + 0.5; g.strokeStyle = css("--playhead"); g.beginPath(); g.moveTo(px, 0); g.lineTo(px, h); g.stroke();
}
function drawOverview() { // the track lanes: one part per track, like the arrangement view of a DAW
  const [g, w, h] = fit($("overview")), total = songBeats(), wrap = $("rollWrap"), sx = (b) => (b / total) * w;
  if (w < 2) return;
  const split = $("trackHead").offsetHeight; // the backing lane lines up with its header
  g.clearRect(0, 0, w, h); g.fillStyle = css("--white-row"); g.fillRect(0, 0, w, h);
  g.font = "10px system-ui, sans-serif"; g.textBaseline = "middle"; g.fillStyle = css("--panel"); g.fillRect(0, 0, w, 16);
  const barStep = Math.max(1, Math.ceil(total / 4 / (w / 48)));
  for (let bar = 0; bar * 4 < total; bar += barStep) {
    const x = Math.round(sx(bar * 4)) + 0.5;
    g.strokeStyle = css("--line2"); g.beginPath(); g.moveTo(x, 16); g.lineTo(x, h); g.stroke();
    g.fillStyle = css("--muted"); g.fillText(String(bar + 1), x + 3, 8);
  }
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(0, 16.5); g.lineTo(w, 16.5); g.moveTo(0, split + 0.5); g.lineTo(w, split + 0.5); g.stroke();
  // the vocal part
  const end = Math.max(4, ...proj.notes.map((n) => n.start + n.len)), pw = Math.max(40, sx(Math.ceil(end / 4) * 4)), top = 19, bottom = split - 3;
  g.fillStyle = css("--part"); g.beginPath(); g.roundRect(1, top, pw - 2, bottom - top, 5); g.fill();
  g.strokeStyle = css("--note"); g.stroke();
  g.fillStyle = css("--note"); g.beginPath(); g.roundRect(1, top, pw - 2, 13, [5, 5, 0, 0]); g.fill();
  g.fillStyle = "#fff"; g.font = "600 10px system-ui, sans-serif"; g.fillText("Toki", 7, top + 7);
  const tones = proj.notes.map((n) => n.tone), lo = Math.min(60, ...tones) - 2, hi = Math.max(72, ...tones) + 2;
  g.fillStyle = css("--text");
  for (const n of proj.notes) g.fillRect(sx(n.start), top + 16 + (1 - (n.tone - lo) / (hi - lo)) * (bottom - top - 20), Math.max(1.5, sx(n.len)), 2);
  // the backing part: its waveform where it sounds against the song's beats
  if (backing && proj.backing) {
    const tempo = proj.tempo, x0 = sx((-proj.backing.offset * tempo) / 60), x1 = sx(((backing.buffer.duration - proj.backing.offset) * tempo) / 60);
    const bt = split + 3, bb = h - 3, mid = (bt + 13 + bb) / 2, half = (bb - bt - 15) / 2;
    g.fillStyle = css("--wavePart"); g.beginPath(); g.roundRect(x0, bt, Math.max(4, x1 - x0), bb - bt, 5); g.fill();
    g.strokeStyle = css("--wave"); g.stroke();
    g.fillStyle = css("--wave"); g.beginPath(); g.roundRect(x0, bt, Math.max(4, x1 - x0), 13, [5, 5, 0, 0]); g.fill();
    g.fillStyle = "#fff"; g.font = "600 10px system-ui, sans-serif"; g.save(); g.beginPath(); g.rect(x0, bt, Math.max(0, x1 - x0), 13); g.clip(); g.fillText(proj.backing.name, x0 + 6, bt + 7); g.restore();
    g.fillStyle = css("--wave");
    for (let x = Math.max(0, Math.floor(x0)); x < Math.min(w, x1); x++) {
      const t0 = proj.backing.offset + ((x / w) * total * 60) / tempo, t1 = t0 + ((total / w) * 60) / tempo, p = peakAt(t0, t1);
      g.fillRect(x, mid - p * half, 1, Math.max(1, 2 * p * half));
    }
  } else {
    g.fillStyle = css("--muted"); g.font = "11px system-ui, sans-serif"; g.fillText("반주를 불러오면 여기에 파형이 보입니다. 좌우로 끌어 위치를 맞춥니다.", 8, (split + h) / 2);
  }
  g.strokeStyle = css("--accent2"); g.globalAlpha = 0.9; g.strokeRect(sx(wrap.scrollLeft / ppb) + 0.5, 17.5, sx((wrap.clientWidth - KEYS) / ppb), h - 18); g.globalAlpha = 1;
  g.strokeStyle = css("--playhead"); g.beginPath(); g.moveTo(Math.round(sx(playhead)) + 0.5, 0); g.lineTo(Math.round(sx(playhead)) + 0.5, h); g.stroke();
}
function draw() {
  drawRoll(); drawPhonemes(); drawExpr(); drawOverview();
  const hint = $("emptyHint"), wrap = $("rollWrap");
  if (!hint.hidden) { hint.style.left = wrap.scrollLeft + KEYS + (wrap.clientWidth - KEYS) / 2 + "px"; hint.style.top = wrap.scrollTop + RULER + (wrap.clientHeight - RULER) / 2 + "px"; }
  const s = secs(playhead), mm = Math.floor(s / 60), ss = (s % 60).toFixed(3).padStart(6, "0");
  $("clock").textContent = `${String(mm).padStart(2, "0")}:${ss}`;
  $("bpm").textContent = `${+proj.tempo.toFixed(2)} BPM`;
}

// ---------------------------------------------------------------- note edits shared by mouse and keyboard
function addNote(start, tone, len, lyric = "あ") { const n = { id: nextId++, start, len, tone, lyric }; proj.notes.push(n); return n; }
function removeNotes(ids) { proj.notes = proj.notes.filter((n) => !ids.has(n.id)); ids.forEach((i) => selected.delete(i)); }
function trimAround(ids) { // the voice sings one note at a time: a note that runs into these ends where they start
  const mine = proj.notes.filter((n) => ids.has(n.id));
  const gone = new Set();
  for (const n of mine) for (const m of proj.notes) {
    if (ids.has(m.id) || gone.has(m.id)) continue;
    if (m.start < n.start - 1e-9 && m.start + m.len > n.start + 1e-9) m.len = n.start - m.start;
    else if (Math.abs(m.start - n.start) < 1e-9) gone.add(m.id); // starting on the same beat: the new note replaces it
  }
  if (gone.size) removeNotes(gone);
  return gone.size;
}
function shiftDelta(notes, db, dt) { // one delta for the whole group, so a chord or phrase keeps its shape at the edges
  if (!notes.length) return [0, 0];
  const minStart = Math.min(...notes.map((n) => n.start)), lo = Math.min(...notes.map((n) => n.tone)), hi = Math.max(...notes.map((n) => n.tone));
  const t = dt > 0 ? Math.max(0, Math.min(dt, TOP - hi)) : Math.min(0, Math.max(dt, BOTTOM - lo)); // never the other way
  return [Math.max(db, -minStart), t];
}
function announce(n) {
  if (!n) return;
  status(`선택: "${n.lyric}" · ${toneName(n.tone)} · ${position(n.start)} · 길이 ${+n.len.toFixed(3)}박` + (selected.size > 1 ? ` (외 ${selected.size - 1}개)` : ""));
}
function reveal(n) { // scroll so the note is in view
  const wrap = $("rollWrap"), x = n.start * ppb, y = (TOP - n.tone) * KEY_H;
  if (x < wrap.scrollLeft || x > wrap.scrollLeft + wrap.clientWidth - KEYS - 40) wrap.scrollLeft = Math.max(0, x - 80);
  if (y < wrap.scrollTop || y > wrap.scrollTop + wrap.clientHeight - RULER - 2 * KEY_H) wrap.scrollTop = Math.max(0, y - wrap.clientHeight / 2);
}

// ---------------------------------------------------------------- piano roll: pointer
function at(e) {
  const r = $("roll").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, wrap = $("rollWrap");
  return { x, y, beat: (x - KEYS + wrap.scrollLeft) / ppb, tone: TOP - Math.floor((y - RULER + wrap.scrollTop) / KEY_H) };
}
const edgeZone = (n) => Math.min(7, (n.len * ppb) / 3);
$("roll").addEventListener("contextmenu", (e) => e.preventDefault());
const touches = new Map();
function touchMid() { const v = [...touches.values()]; return { x: v.reduce((s, q) => s + q.x, 0) / v.length, y: v.reduce((s, q) => s + q.y, 0) / v.length }; }
$("roll").addEventListener("pointerdown", (e) => {
  $("rollWrap").focus({ preventScroll: true }); closeLyric(true);
  const p = at(e), wrap = $("rollWrap");
  $("roll").setPointerCapture(e.pointerId);
  if (e.pointerType === "touch") {
    touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (touches.size >= 2 || (tool === "select" && p.y >= RULER && p.x >= KEYS && !noteAt(p.beat, p.tone))) {
      if (drag && drag.kind === "new") { removeNotes(new Set([drag.note.id])); undo.pop(); changed(); } // a second finger: the stroke was a pan
      else if (drag && drag.did && undo.length) restore(undo.pop());
      const m = touchMid(); drag = { kind: "pan", x: m.x, y: m.y, sl: wrap.scrollLeft, st: wrap.scrollTop, touch: true }; return;
    }
  }
  if (e.button === 1) { e.preventDefault(); drag = { kind: "pan", x: e.clientX, y: e.clientY, sl: wrap.scrollLeft, st: wrap.scrollTop }; return; }
  if (p.y < RULER) { if (p.x >= KEYS) { drag = { kind: "scrub", was: playing }; pause(); playhead = Math.max(0, snap(p.beat)); draw(); } return; }
  if (p.x < KEYS) { beep(p.tone); return; }
  if (p.tone > TOP || p.tone < BOTTOM) return;
  const hit = noteAt(p.beat, p.tone);
  if (e.button === 2) { // right button: delete with the pen and the eraser (OpenUtau's pen-plus), nothing else
    if (tool === "pen" || tool === "eraser") { drag = { kind: "erase", did: false }; if (hit) { remember(); drag.did = true; removeNotes(new Set([hit.id])); changed(); } }
    return;
  }
  if (tool === "eraser") { drag = { kind: "erase", did: false }; if (hit) { remember(); drag.did = true; removeNotes(new Set([hit.id])); changed(); } return; }
  if (tool === "knife") {
    const cut = snap(p.beat);
    if (hit && cut > hit.start + 1e-6 && cut < hit.start + hit.len - 1e-6) {
      remember(); addNote(cut, hit.tone, hit.start + hit.len - cut, "ー"); hit.len = cut - hit.start; changed();
    }
    return;
  }
  if (hit) {
    if (e.ctrlKey || e.metaKey || e.shiftKey) { selected.has(hit.id) ? selected.delete(hit.id) : selected.add(hit.id); announce(hit); draw(); return; }
    if (!selected.has(hit.id)) selected = new Set([hit.id]);
    const right = (hit.start + hit.len - p.beat) * ppb < edgeZone(hit), left = !right && (p.beat - hit.start) * ppb < edgeZone(hit) && hit.len * ppb > 16;
    drag = { kind: right ? "resize" : left ? "resizeStart" : "move", beat: p.beat, tone: p.tone, did: false, copy: e.altKey && !right && !left,
      was: proj.notes.filter((n) => selected.has(n.id)).map((n) => ({ ...n })), heardDt: 0 };
    lastTone = hit.tone; beep(hit.tone); announce(hit); draw(); return;
  }
  if (tool === "pen" && !(e.ctrlKey || e.metaKey)) {
    remember();
    const n = addNote(Math.max(0, Math.floor(p.beat / snapStep()) * snapStep()), p.tone, snapStep());
    selected = new Set([n.id]); lastTone = p.tone; drag = { kind: "new", note: n, did: true }; beep(p.tone); changed(); return;
  }
  if (!(e.ctrlKey || e.metaKey || e.shiftKey)) selected = new Set();
  drag = { kind: "marquee", x0: p.x, y0: p.y, x1: p.x, y1: p.y, base: new Set(selected) }; draw();
});
$("roll").addEventListener("pointermove", (e) => {
  const p = at(e);
  if (!drag) {
    const tone = p.y >= RULER && p.tone <= TOP && p.tone >= BOTTOM ? p.tone : null;
    if (tone !== hoverTone) { hoverTone = tone; draw(); }
    const hit = p.x >= KEYS && p.y >= RULER ? noteAt(p.beat, p.tone) : null;
    const edge = hit && ((hit.start + hit.len - p.beat) * ppb < edgeZone(hit) || ((p.beat - hit.start) * ppb < edgeZone(hit) && hit.len * ppb > 16));
    $("roll").style.cursor = p.y < RULER && p.x >= KEYS ? "col-resize" : edge ? "ew-resize" : hit ? "move" : tool === "pen" ? "crosshair" : "default";
    return;
  }
  if (drag.kind === "pan") {
    let x = e.clientX, y = e.clientY;
    if (drag.touch) { if (!touches.has(e.pointerId)) return; touches.set(e.pointerId, { x, y }); ({ x, y } = touchMid()); }
    const wrap = $("rollWrap"); wrap.scrollLeft = drag.sl - (x - drag.x); wrap.scrollTop = drag.st - (y - drag.y);
  } else if (drag.kind === "scrub") {
    if (p.x >= KEYS) { playhead = Math.max(0, snap(p.beat)); draw(); }
  } else if (drag.kind === "erase") {
    const hit = noteAt(p.beat, p.tone);
    if (hit) { if (!drag.did) { remember(); drag.did = true; } removeNotes(new Set([hit.id])); changed(); }
  } else if (drag.kind === "new") {
    const n = drag.note, tone = Math.min(TOP, Math.max(BOTTOM, p.tone));
    n.len = Math.max(snapStep(), Math.ceil((p.beat - n.start) / snapStep() - 1e-6) * snapStep());
    if (tone !== n.tone) { n.tone = tone; lastTone = tone; beep(tone); }
    changed();
  } else if (drag.kind === "move" || drag.kind === "resize" || drag.kind === "resizeStart") {
    const db0 = snap(p.beat - drag.beat), dt0 = drag.kind === "move" ? p.tone - drag.tone : 0;
    if (!drag.did && (db0 !== 0 || dt0 !== 0)) {
      remember(); drag.did = true;
      if (drag.copy) { // Alt+drag: the originals stay, copies move
        const ids = new Set();
        for (const o of drag.was) { const c = addNote(o.start, o.tone, o.len, o.lyric); if (o.phonemes) c.phonemes = o.phonemes; ids.add(c.id); o.id = c.id; }
        selected = ids;
      }
    }
    if (!drag.did) return;
    const [db, dt] = drag.kind === "move" ? shiftDelta(drag.was, db0, dt0) : [db0, 0];
    for (const o of drag.was) {
      const n = proj.notes.find((x) => x.id === o.id); if (!n) continue;
      if (drag.kind === "move") { n.start = o.start + db; n.tone = o.tone + dt; }
      else if (drag.kind === "resize") n.len = Math.max(snapStep(), o.len + db);
      else { const s = Math.min(Math.max(0, o.start + db), o.start + o.len - snapStep()); n.len = o.start + o.len - s; n.start = s; }
    }
    if (drag.kind === "move" && dt !== drag.heardDt) { drag.heardDt = dt; beep(drag.was[0].tone + dt); }
    changed();
  } else if (drag.kind === "marquee") {
    drag.x1 = p.x; drag.y1 = p.y;
    const r = $("roll").getBoundingClientRect();
    const a = at({ clientX: Math.min(drag.x0, drag.x1) + r.left, clientY: Math.min(drag.y0, drag.y1) + r.top });
    const b = at({ clientX: Math.max(drag.x0, drag.x1) + r.left, clientY: Math.max(drag.y0, drag.y1) + r.top });
    selected = new Set(drag.base);
    for (const n of proj.notes) if (n.start < b.beat && n.start + n.len > a.beat && n.tone <= a.tone && n.tone >= b.tone) selected.add(n.id);
    draw();
  }
});
function endDrag(e) {
  if (e && e.pointerType === "touch") {
    touches.delete(e.pointerId);
    if (drag && drag.touch) { if (touches.size) { const m = touchMid(); Object.assign(drag, { x: m.x, y: m.y, sl: $("rollWrap").scrollLeft, st: $("rollWrap").scrollTop }); return; } drag = null; return; }
  }
  if (!drag) return;
  const d = drag; drag = null;
  if (d.kind === "scrub" && d.was) resume();
  if (d.kind === "new") { const gone = trimAround(new Set([d.note.id])); changed(); if (gone) status(`같은 박에서 시작하던 음표 ${gone}개를 새 음표로 바꿨습니다. 되돌리기는 Ctrl+Z입니다.`); }
  if (d.kind === "marquee" && selected.size) announce(byTime().find((n) => selected.has(n.id)));
  draw();
}
$("roll").addEventListener("pointerup", endDrag);
$("roll").addEventListener("pointercancel", endDrag);
$("roll").addEventListener("lostpointercapture", endDrag);
$("roll").addEventListener("pointerleave", () => { if (hoverTone !== null) { hoverTone = null; draw(); } });
$("roll").addEventListener("dblclick", (e) => { const p = at(e), hit = p.x >= KEYS && p.y >= RULER && noteAt(p.beat, p.tone); if (hit) editLyric(hit); });
$("rollWrap").addEventListener("scroll", () => { placeLyric(); draw(); });
$("rollWrap").addEventListener("wheel", (e) => {
  const wrap = $("rollWrap");
  if (e.altKey) { // vertical zoom around the pointer
    e.preventDefault();
    const y = e.clientY - wrap.getBoundingClientRect().top - RULER, tone = (y + wrap.scrollTop) / KEY_H;
    KEY_H = Math.min(32, Math.max(10, Math.round(KEY_H * (e.deltaY < 0 ? 1.15 : 1 / 1.15))));
    layout(); wrap.scrollTop = Math.max(0, tone * KEY_H - y); placeLyric(); draw(); return;
  }
  if (!(e.ctrlKey || e.metaKey)) return;
  e.preventDefault();
  const x = e.clientX - wrap.getBoundingClientRect().left - KEYS, beat = (x + wrap.scrollLeft) / ppb;
  ppb = Math.min(320, Math.max(12, ppb * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
  layout(); wrap.scrollLeft = Math.max(0, beat * ppb - x); placeLyric(); draw();
}, { passive: false });

// lyrics on a note: double click or Enter, Tab to the next note
function placeLyric() {
  if (editing === null) return;
  const n = proj.notes.find((x) => x.id === editing), box = $("lyricBox"), wrap = $("rollWrap");
  if (!n) return closeLyric(false);
  const left = Math.max(KEYS + n.start * ppb, wrap.scrollLeft + KEYS), top = RULER + (TOP - n.tone) * KEY_H - 1;
  box.style.left = left + "px"; box.style.top = Math.max(top, wrap.scrollTop + RULER) + "px";
  box.style.width = Math.max(60, KEYS + (n.start + n.len) * ppb - left) + "px"; box.style.height = Math.max(20, KEY_H + 2) + "px";
}
function editLyric(n) {
  closeLyric(true);
  editing = n.id; selected = new Set([n.id]); reveal(n);
  const box = $("lyricBox"); box.value = n.lyric; box.hidden = false; placeLyric(); box.focus(); box.select(); draw();
}
function setLyric(n, text) {
  const t = text.replace(/\s+/g, "");
  if (!t || t === n.lyric) return false;
  n.lyric = t; delete n.phonemes; // a new lyric is read again: phonemes kept from a file no longer apply
  return true;
}
function closeLyric(keep) {
  if (editing === null) return;
  const n = proj.notes.find((x) => x.id === editing), text = $("lyricBox").value;
  editing = null; $("lyricBox").hidden = true;
  if (keep && n && text.trim() && text.replace(/\s+/g, "") !== n.lyric) { remember(); setLyric(n, text); changed(); }
}
$("lyricBox").addEventListener("keydown", (e) => {
  e.stopPropagation();
  if (e.isComposing) return;
  if (e.key === "Enter") { e.preventDefault(); closeLyric(true); $("rollWrap").focus(); }
  else if (e.key === "Escape") { closeLyric(false); $("rollWrap").focus(); draw(); }
  else if (e.key === "Tab") {
    e.preventDefault();
    const order = byTime(), i = order.findIndex((n) => n.id === editing), next = order[i + (e.shiftKey ? -1 : 1)];
    closeLyric(true); if (next) editLyric(next); else $("rollWrap").focus();
  }
});
$("lyricBox").addEventListener("blur", () => closeLyric(true));

// ---------------------------------------------------------------- expression panel
function exprAt(e) {
  const r = $("expr").getBoundingClientRect(), L = LANES.find((l) => l.id === lane);
  const i = Math.floor((e.clientX - r.left + $("rollWrap").scrollLeft) / ppb / STEP); // the cell under the pointer
  const f = 1 - (e.clientY - r.top - EXPR_PAD) / (r.height - 2 * EXPR_PAD);
  return { i, v: Math.min(L.max, Math.max(L.min, L.min + f * (L.max - L.min))) };
}
function exprPaint(p, erase) {
  if (erase && !proj.curves[lane]) return;
  const map = (proj.curves[lane] ||= {}), from = exprDrag.last || p, step = p.i >= from.i ? 1 : -1;
  for (let i = from.i; ; i += step) {
    const k = p.i === from.i ? 1 : (i - from.i) / (p.i - from.i);
    if (i >= 0) { if (erase) delete map[i]; else map[i] = +(from.v + (p.v - from.v) * k).toFixed(3); }
    if (i === p.i) break;
  }
  exprDrag.last = p; draw();
}
function endExpr() {
  if (!exprDrag) return;
  const before = exprDrag.before; exprDrag = null;
  for (const [k, m] of Object.entries(proj.curves)) if (!Object.keys(m).length) delete proj.curves[k];
  if (snapshot() !== before) { remember(before); changed(); } else draw(); // one undo step per stroke, none if nothing changed
}
$("expr").addEventListener("contextmenu", (e) => e.preventDefault());
$("expr").addEventListener("pointerdown", (e) => { $("expr").setPointerCapture(e.pointerId); exprDrag = { erase: e.button === 2, last: null, before: snapshot() }; exprPaint(exprAt(e), exprDrag.erase); });
$("expr").addEventListener("pointermove", (e) => { hoverExpr = exprAt(e); if (exprDrag) exprPaint(hoverExpr, exprDrag.erase); else drawExpr(); });
$("expr").addEventListener("pointerup", endExpr);
$("expr").addEventListener("pointercancel", endExpr);
$("expr").addEventListener("lostpointercapture", endExpr);
$("expr").addEventListener("pointerleave", () => { hoverExpr = null; drawExpr(); });
let laneDrag = null;
$("overview").addEventListener("pointerdown", (e) => {
  const r = $("overview").getBoundingClientRect(), beat = ((e.clientX - r.left) / r.width) * songBeats();
  if (backing && proj.backing && e.clientY - r.top > $("trackHead").offsetHeight) { // the backing lane: drag to move the backing
    $("overview").setPointerCapture(e.pointerId);
    laneDrag = { x: e.clientX, offset: proj.backing.offset, before: snapshot(), was: playing }; pause(); return;
  }
  $("rollWrap").scrollLeft = Math.max(0, beat * ppb - ($("rollWrap").clientWidth - KEYS) / 2);
});
$("overview").addEventListener("pointermove", (e) => {
  const r = $("overview").getBoundingClientRect();
  $("overview").style.cursor = backing && e.clientY - r.top > $("trackHead").offsetHeight ? "ew-resize" : "pointer";
  if (!laneDrag) return;
  const beats = ((e.clientX - laneDrag.x) / r.width) * songBeats(), step = e.shiftKey ? 0.001 : 0.01;
  setOffset(Math.round((laneDrag.offset - (beats * 60) / proj.tempo) / step) * step, false);
});
function endLaneDrag() {
  if (!laneDrag) return;
  const d = laneDrag; laneDrag = null;
  if (snapshot() !== d.before) { remember(d.before); saveSoon(); status(`반주 시작: ${proj.backing.offset.toFixed(3)}초. 되돌리기는 Ctrl+Z입니다.`); }
  if (d.was) startPlayback();
}
$("overview").addEventListener("pointerup", endLaneDrag);
$("overview").addEventListener("pointercancel", endLaneDrag);

// ---------------------------------------------------------------- commands
function setTool(t) { tool = t; document.querySelectorAll(".tool").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tool === t))); }
function doUndo() { if (drag || exprDrag || !undo.length) return; redo.push(snapshot()); restore(undo.pop()); }
function doRedo() { if (drag || exprDrag || !redo.length) return; undo.push(snapshot()); restore(redo.pop()); }
function deleteSelected() { if (!selected.size) return; remember(); removeNotes(new Set(selected)); changed(); status("지웠습니다. 되돌리기는 Ctrl+Z입니다."); }
function selectAll() { selected = new Set(proj.notes.map((n) => n.id)); status(`음표 ${selected.size}개를 골랐습니다.`); draw(); }
function selectedNotes() { return proj.notes.filter((n) => selected.has(n.id)); }
function transpose(d) {
  const ns = selectedNotes(); if (!ns.length) return status("옮길 음표를 먼저 고르세요.");
  const [, dt] = shiftDelta(ns, 0, d); if (!dt) return status("더 옮기면 건반 범위를 벗어납니다.");
  remember(); ns.forEach((n) => { n.tone += dt; }); lastTone = ns[0].tone; beep(ns[0].tone); changed(); announce(ns[0]);
}
function nudge(d) {
  const ns = selectedNotes(); if (!ns.length) return;
  const [db] = shiftDelta(ns, d, 0); if (!db) return;
  remember(); ns.forEach((n) => { n.start += db; }); changed(); announce(ns[0]);
}
function resizeSelected(d) {
  const ns = selectedNotes(); if (!ns.length) return;
  remember(); ns.forEach((n) => { n.len = Math.max(snapStep(), n.len + d); }); changed(); announce(ns[0]);
}
function selectNeighbour(dir) { // keyboard: the note before or after the selection, in time
  const order = byTime(); if (!order.length) return status("음표가 없습니다. N으로 재생 위치에 음표를 넣을 수 있습니다.");
  const cur = order.findIndex((n) => selected.has(n.id));
  const next = cur < 0 ? order.find((n) => n.start + n.len > playhead) || order[0] : order[Math.min(order.length - 1, Math.max(0, cur + dir))];
  selected = new Set([next.id]); lastTone = next.tone; reveal(next); announce(next); draw();
}
function insertNote() { // keyboard: a note at the playhead on the last used pitch, in the first free place (never over a note)
  let start = Math.max(0, Math.round(playhead / snapStep()) * snapStep()), m;
  while ((m = proj.notes.find((x) => x.start <= start + 1e-9 && x.start + x.len > start + 1e-9))) start = m.start + m.len;
  const next = Math.min(Infinity, ...proj.notes.filter((x) => x.start > start + 1e-9).map((x) => x.start));
  const len = Math.max(snapStep(), Math.min(1, next - start));
  remember(); const n = addNote(start, lastTone, len); selected = new Set([n.id]);
  playhead = start + n.len; changed(); reveal(n); announce(n);
}
function copy() { const ns = byTime().filter((n) => selected.has(n.id)); if (ns.length) { clipboard = ns.map((n) => ({ ...n, start: n.start - ns[0].start })); status(`음표 ${ns.length}개를 복사했습니다.`); } }
function cut() { if (!selected.size) return; copy(); remember(); removeNotes(new Set(selected)); changed(); }
function paste() {
  if (!clipboard.length) return status("붙여넣을 음표가 없습니다. 먼저 복사(Ctrl+C)하세요.");
  remember(); selected = new Set();
  for (const c of clipboard) { const n = addNote(snap(playhead) + c.start, c.tone, c.len, c.lyric); if (c.phonemes) n.phonemes = c.phonemes; selected.add(n.id); }
  trimAround(selected); changed();
}
function quantize() {
  const ns = proj.notes.filter((n) => !selected.size || selected.has(n.id)); if (!ns.length) return;
  remember(); ns.forEach((n) => { n.start = snap(n.start); n.len = Math.max(snapStep(), snap(n.len)); }); changed();
}
function fixOverlap() {
  const before = snapshot(), order = byTime(), gone = new Set();
  order.forEach((n, i) => {
    const next = order.slice(i + 1).find((m) => !gone.has(m.id)); if (!next) return;
    if (Math.abs(next.start - n.start) < 1e-9) gone.add(n.id); // two notes on one beat: the later-drawn one stays
    else if (n.start + n.len > next.start) n.len = next.start - n.start;
  });
  if (gone.size) removeNotes(gone);
  if (snapshot() === before) return status("겹친 음표가 없습니다.");
  remember(before); changed(); status(`겹친 음표를 고쳤습니다${gone.size ? ` (같은 박의 음표 ${gone.size}개 삭제)` : ""}.`);
}
function clearCurve() { if (proj.curves[lane] && Object.keys(proj.curves[lane]).length) { remember(); delete proj.curves[lane]; changed(); } }
function newProject(example) {
  remember(); pause(); proj = { tempo: 120, notes: [], curves: {}, feel: "" }; $("feel").value = ""; backing = null; syncBacking();
  selected = new Set(); playhead = 0; $("trackName").textContent = "Track1";
  if (example) { let b = 0; for (const [l, t, len] of EXAMPLE) { addNote(b, t, len, l); b += len; } }
  changed(); saveNow(); $("rollWrap").scrollLeft = 0;
  status(example ? "예제를 불러왔습니다. 재생(Space)을 눌러 들어 보세요." : "새 프로젝트입니다. 되돌리기(Ctrl+Z)로 이전 작업으로 돌아갈 수 있습니다.");
}
function splitLyrics(text) {
  const body = text.replace(/\s+$/, ""); // a trailing newline from a paste does not switch to one-per-line
  if (body.includes("\n")) return body.split("\n").map((l) => l.replace(/\s+/g, "")); // one lyric per line; an empty line keeps the old
  const t = body.trim(); if (!t) return [];
  if (/\s/.test(t)) return t.split(/\s+/);
  const out = [], V = /[aiueoAIUEO]/, cons = (c) => /[A-Za-z]/.test(c) && !V.test(c);
  for (let i = 0; i < t.length; i++) { // written together: one note per kana or hangul syllable, a romaji syllable per note
    const ch = t[i], next = t[i + 1] || "", last = out[out.length - 1];
    if (last !== undefined && /[ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ]/.test(ch)) { out[out.length - 1] += ch; continue; }
    if (!/[A-Za-z]/.test(ch)) { out.push(ch); continue; }
    if (cons(ch) && ch.toLowerCase() === next.toLowerCase() && ch.toLowerCase() !== "n" && last !== undefined) { out[out.length - 1] += "っ"; continue; } // tt -> っ on the note before
    const open = last !== undefined && /[A-Za-z]$/.test(last) && !V.test(last.slice(-1)) && !(last.toLowerCase() === "n" && !V.test(ch) && ch.toLowerCase() !== "y");
    if (open) out[out.length - 1] += ch; else out.push(ch);
  }
  return out;
}

// ---------------------------------------------------------------- dialogs
let opener = null, fieldId = 0;
function dialog(title, body, onOk, okText = "확인", info = false) {
  opener = byPointer ? null : document.activeElement; // opened with the mouse: the keys go back to the roll afterwards
  $("dlgTitle").textContent = title; $("dlgBody").replaceChildren(...(Array.isArray(body) ? body : [body]));
  $("dlgOk").textContent = info ? "닫기" : okText; $("dlgCancel").hidden = info;
  $("dlg").onclose = () => {
    if ($("dlg").returnValue === "ok" && onOk) onOk();
    const back = opener && opener.isConnected && opener !== document.body ? opener : $("rollWrap");
    opener = null; back.focus();
  };
  $("dlg").returnValue = ""; $("dlg").showModal();
}
$("dlgCancel").onclick = () => $("dlg").close("cancel");
function el(tag, props = {}, ...kids) { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; }
function field(label, input) { if (!input.id) input.id = "field" + ++fieldId; return el("p", {}, el("label", { htmlFor: input.id, textContent: label + " " }), input); }
function lyricsDialog() {
  const target = byTime().filter((n) => !selected.size || selected.has(n.id));
  if (!target.length) return status("가사를 넣을 음표가 없습니다.");
  const start = target.map((n) => n.lyric).join("\n");
  const area = el("textarea", { value: start, id: "lyricsArea" }), count = el("p", { className: "muted", id: "lyricsCount" });
  area.setAttribute("aria-describedby", "lyricsHelp lyricsCount");
  const show = () => { count.textContent = `가사 ${splitLyrics(area.value).filter(Boolean).length}개 / 음표 ${target.length}개`; };
  area.addEventListener("input", show); show();
  dialog(`가사 편집 (${selected.size ? "고른" : "모든"} 음표 ${target.length}개)`, [
    el("p", { className: "muted", id: "lyricsHelp", textContent: "한 줄에 음표 하나씩입니다. 한 줄로 쓰면 띄어쓰기 단위로, 띄어 쓰지 않으면 한 글자씩 들어갑니다. 히라가나, 가타카나, 한글 발음, 로마자, 늘이기(+ 또는 ー)를 쓸 수 있습니다." }),
    el("label", { htmlFor: "lyricsArea", className: "sr", textContent: "가사" }), area, count], () => {
    if (area.value === start) return;
    const parts = target.length === 1 ? [area.value.replace(/\s+/g, "")] : splitLyrics(area.value); if (!parts.length || !parts[0] && parts.length === 1) return;
    remember(); let n = 0;
    target.forEach((note, i) => { if (parts[i] && setLyric(note, parts[i])) n++; });
    changed(); status(`가사 ${n}개를 바꿨습니다.`);
  });
  setTimeout(() => area.focus(), 0);
}
function tempoDialog() {
  const input = el("input", { type: "number", min: 30, max: 300, step: 0.01, value: proj.tempo });
  dialog("템포", field("BPM (30–300)", input), () => {
    const v = Number(input.value);
    if (!(v >= 30 && v <= 300)) return status("템포는 30에서 300 사이로 적어 주세요.", true);
    if (v === proj.tempo) return;
    remember(); if (playing) pause(); proj.tempo = v; changed();
  });
  setTimeout(() => input.select(), 0);
}
function settingsDialog() {
  const cfg = readEngineConfig();
  const backend = el("select", {}, el("option", { value: "wasm", textContent: "CPU (WebAssembly)" }), el("option", { value: "webgpu", textContent: "WebGPU (그래픽 카드)" }));
  backend.value = cfg.backend;
  const threads = el("input", { type: "number", min: 1, max: 16, value: cfg.threads });
  const preview = el("select", {}, el("option", { value: "10", textContent: "빠름 (10단계, 약 2배 빠름)" }), el("option", { value: "20", textContent: "보통 (20단계, 약 1.5배 빠름)" }), el("option", { value: "40", textContent: "최고 (40단계, 내보내기와 같음)" }));
  preview.value = String(cfg.preview);
  const auto = el("input", { type: "checkbox", checked: cfg.auto, id: "autoRender" });
  dialog("설정", [
    el("h3", { textContent: "속도" }), field("미리듣기 품질", preview),
    el("p", {}, auto, el("label", { htmlFor: "autoRender", textContent: " 고치는 동안 바뀐 구절을 미리 부르기" })),
    el("p", { className: "muted", textContent: "미리듣기 품질은 재생과 부르기에만 씁니다. 음높이와 박자는 품질과 관계없이 같고, 오디오 내보내기는 언제나 최고 품질로 다시 부릅니다." }),
    el("h3", { textContent: "엔진" }), field("계산 방식", backend), field("CPU 스레드", threads),
    el("p", { className: "muted", textContent: `이 브라우저: 코어 ${navigator.hardwareConcurrency}, 스레드 사용 ${self.crossOriginIsolated ? "가능" : "불가"}, WebGPU ${"gpu" in navigator ? "있음" : "없음"}. 계산 방식이나 스레드를 바꾸면 엔진을 다시 시작합니다${busy ? " (지금 부르는 중인 것은 멈춥니다)" : ""}.` })],
  () => {
    const t = Math.round(Number(threads.value)), next = { backend: backend.value, threads: t >= 1 && t <= 16 ? t : cfg.threads, preview: Number(preview.value), auto: auto.checked };
    try { localStorage.setItem("toki-engine", JSON.stringify(next)); } catch (e) { /* storage blocked: defaults next time */ }
    if (next.backend !== cfg.backend || next.threads !== cfg.threads) startEngine();
    else { if (next.preview !== cfg.preview) dirty = true; status(`설정을 바꿨습니다: 미리듣기 ${next.preview}단계, 미리 부르기 ${next.auto ? "켬" : "끔"}.`); if (next.auto) scheduleAuto(); else clearTimeout(autoTimer); }
  });
}
function singerDialog() {
  dialog("가수", el("dl", {}, el("dt", { textContent: "이름" }), el("dd", { textContent: "Hinase Toki (toki-1.5)" }), el("dt", { textContent: "종류" }), el("dd", { textContent: "DiffSinger (ONNX), 일본어" }),
    el("dt", { textContent: "가사" }), el("dd", { textContent: "히라가나, 가타카나, 한글 발음 표기, 로마자" }), el("dt", { textContent: "라이선스" }), el("dd", { textContent: "CC BY-NC-SA 4.0 · 비상업, \"Hinase Toki\" 표기" })), null, "닫기", true);
}
function help() {
  const rows = [["1 2 3 4", "선택 / 펜 / 지우개 / 칼 (피아노롤에서)"], ["더블클릭, Enter", "가사 입력 (Tab: 다음 음표). 여러 개를 골랐으면 가사 편집"], ["Space", "재생 / 일시정지 (바뀐 구절만 다시 부름)"],
    ["← →", "이전 / 다음 음표 고르기"], ["N 또는 Insert", "재생 위치에 음표 넣기"], ["↑ ↓ / Ctrl+↑ ↓", "반음 / 옥타브 이동"], ["Ctrl+← →", "스냅 단위로 이동"], ["Shift+← →", "길이 줄이기 / 늘이기"],
    ["Delete", "선택한 음표 삭제"], ["Ctrl+A C X V Z Y", "모두 선택, 복사, 잘라내기, 붙여넣기, 되돌리기, 다시 하기"], ["Ctrl+Alt+N", "새로 만들기"],
    ["Ctrl+L", "가사 편집"], ["Ctrl+휠 / Alt+휠", "가로 / 세로 확대"], ["가운데 버튼 드래그", "화면 옮기기"], ["Alt+드래그", "음표 복제"], ["Shift/Ctrl+클릭", "선택에 더하기"],
    ["I O L B", "피치 / 음소 / 표현 / 반주 파형 보기"], ["반주 줄의 파형 끌기", "반주 위치 옮기기 (Shift: 1 ms 단위)"], ["오른쪽 클릭 (펜, 지우개)", "음표 삭제. 표현 패널에서는 곡선 지우기"]];
  dialog("단축키", el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])), null, "닫기", true);
}

// ---------------------------------------------------------------- files
function download(name, bytes, type) {
  const a = el("a", { href: URL.createObjectURL(new Blob([bytes], { type })), download: name }); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
async function exportWav() {
  if (busy) return status("부르는 중입니다. 끝난 뒤에 내보내 주세요.");
  if (dirty || !sung || sung.steps < FULL_STEPS) { status("내보내기는 최고 품질로 부릅니다."); const ok = await render("export"); if (!ok) return; if (dirty) return status("내보내기 전에 노래가 바뀌었습니다. 다시 내보내 주세요."); }
  const sr = sung.buffer.sampleRate, pcm = sung.pcm.subarray(Math.min(sung.pcm.length, Math.round(sung.lead * sr))); // beat 0 at the file's start
  const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const text = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  text(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); text(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, pcm[i])) * 32767), true);
  download("toki.wav", buf, "audio/wav");
  status("toki.wav를 내보냈습니다 (최고 품질, 원래 음량, 1마디 1박부터).");
}
async function exportProject(ext) {
  if (ext === "json") { download("toki.toki.json", JSON.stringify({ format: "toki-studio", ...proj }, null, 1), "application/json"); return status("작업 파일(.json)을 저장했습니다. 이 파일은 엔진 없이도 다시 열 수 있습니다."); }
  const problem = engineProblem(); if (problem) return status(problem, true);
  status("저장하는 중"); progress(true);
  const m = await call({ cmd: "save", project: engineProject(), ext });
  progress(busy ? true : null);
  if (m.error) return status(`저장하지 못했습니다: ${m.error}`, true);
  download("toki." + ext, m.bytes, "application/octet-stream");
  if (m.dropped && m.dropped.length) { badNotes = new Set(m.dropped); draw(); status(`toki.${ext}를 저장했지만, 다른 음표와 같은 박에서 시작하는 음표 ${m.dropped.length}개(빨간색)는 빠졌습니다. 모두 지키려면 작업 파일(.json)로 저장하세요.`, true); }
  else status(`toki.${ext}를 저장했습니다.` + (proj.feel ? ` 창법(${proj.feel})은 이 형식에 담기지 않습니다. 창법까지 지키려면 작업 파일(.json)로도 저장하세요.` : ""));
}
function loadProject(p, name) {
  remember(); pause();
  const keep = proj.backing;
  proj = cleanProject({ ...p, notes: (p.notes || []).map((n) => ({ ...n, id: 0 })), curves: {} });
  if (!proj.backing && keep) proj.backing = keep; // a score file has no backing: the one loaded stays
  else if (proj.backing && (!keep || keep.name !== proj.backing.name)) { backing = null; setTimeout(restoreBacking, 0); }
  for (const n of proj.notes) n.id = nextId++;
  for (const [id, pts] of Object.entries(p.curves || {})) {
    if (!LANES.some((l) => l.id === id)) continue;
    const src = Array.isArray(pts) ? { points: pts, interp: "linear" } : pts;
    if (isObj(src) && Array.isArray(src.points)) {
      const P = src.points.filter((q) => Array.isArray(q) && Number.isFinite(q[0]) && Number.isFinite(q[1])).sort((x, y) => x[0] - y[0]);
      if (!P.length) continue;
      const map = (proj.curves[id] = {}), end = Math.max(P[P.length - 1][0], ...proj.notes.map((n) => n.start + n.len));
      for (let i = Math.max(0, Math.floor(P[0][0] / STEP)); i * STEP <= end; i++) {
        const b = i * STEP; let k = 0;
        while (k < P.length - 1 && P[k + 1][0] <= b) k++;
        const [b0, v0] = P[k], [b1, v1] = P[Math.min(k + 1, P.length - 1)];
        const f = b1 > b0 ? Math.min(1, Math.max(0, (b - b0) / (b1 - b0))) : 0;
        map[i] = +(src.interp === "step" ? v0 : src.interp === "smooth" ? v0 + (v1 - v0) * (0.5 - 0.5 * Math.cos(Math.PI * f)) : v0 + (v1 - v0) * f).toFixed(3);
      }
      continue;
    }
    else if (isObj(pts)) proj.curves[id] = cleanProject({ curves: { [id]: pts } }).curves[id] || {};
  }
  $("feel").value = proj.feel;
  selected = new Set(); playhead = 0; sung = null; changed(); $("rollWrap").scrollLeft = 0;
  const first = byTime()[0]; if (first) $("rollWrap").scrollTop = Math.max(0, (TOP - first.tone - 8) * KEY_H);
  $("trackName").textContent = name.replace(/\.[^.]+$/, "").replace(/\.toki$/, "");
}
const OPENABLE = /\.(ustx|ust|mid|midi|ya?ml|txt|json)$/i;
async function openFile(f) { // the engine reads score files with its own loaders; a file chosen early waits for it
  if (!f) return;
  if (AUDIO.test(f.name) || (f.type || "").startsWith("audio/")) return loadBacking(f);
  if (!OPENABLE.test(f.name)) return status(`열 수 없는 파일입니다: ${f.name} (ustx, ust, mid, toki.yaml, txt, 작업 파일 json만 열 수 있습니다)`, true);
  if (/\.json$/i.test(f.name)) {
    try {
      const p = JSON.parse(await f.text());
      if (!isObj(p) || !Array.isArray(p.notes)) throw new Error("토키 스튜디오 작업 파일이 아닙니다");
      loadProject(p, f.name); return status(`열었습니다: ${f.name} (음표 ${proj.notes.length}개)`);
    } catch (e) { return status(`열지 못했습니다: ${f.name} (${e.message})`, true); }
  }
  const problem = engineProblem(); if (problem) return status(problem, true);
  status(engineReady ? `여는 중: ${f.name}` : `엔진 준비가 끝나면 엽니다: ${f.name}`); progress(true);
  const bytes = new Uint8Array(await f.arrayBuffer()), m = await call({ cmd: "load", name: f.name, bytes }, [bytes.buffer]);
  progress(busy || (!voiceReady && !voiceFailed && !engineFailed) ? true : null);
  if (m.error) return status(`열지 못했습니다: ${f.name} (${m.error})`, true);
  if (!m.project.notes.length) return status(`${f.name}에서 부를 음표를 찾지 못했습니다.`, true);
  loadProject(m.project, f.name);
  const lost = [...(m.project.lost || [])];
  if (Math.abs(proj.tempo - m.project.tempo) > 1e-9) lost.push(`템포 ${+m.project.tempo.toFixed(2)} BPM은 ${proj.tempo} BPM으로 바꿨습니다`);
  status(`열었습니다: ${f.name} (음표 ${proj.notes.length}개, ${+proj.tempo.toFixed(2)} BPM)` + (lost.length ? `. ${lost.join(". ")}.` : ". 되돌리기(Ctrl+Z)로 이전 상태로 돌아갈 수 있습니다."), lost.length > 0);
}
$("file").addEventListener("change", () => { const f = $("file").files[0]; $("file").value = ""; openFile(f); });
$("open").onclick = () => $("file").click();
let dragDepth = 0; // a file dragged over the window: the whole editor is the drop target
window.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { e.preventDefault(); dragDepth++; document.body.classList.add("dropping"); } });
window.addEventListener("dragover", (e) => { if ([...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
window.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping"); for (const f of e.dataTransfer.files) openFile(f); });

// ---------------------------------------------------------------- the backing track
let backing = null; // { buffer: AudioBuffer, peaks: Float32Array (loudest sample per 10 ms) }
const AUDIO = /\.(wav|mp3|ogg|oga|opus|flac|m4a|aac|webm)$/i;
function idb() {
  return new Promise((res, rej) => { const r = indexedDB.open("toki-studio", 1); r.onupgradeneeded = () => r.result.createObjectStore("files"); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
}
async function idbDo(mode, f) { const db = await idb(); return new Promise((res, rej) => { const tx = db.transaction("files", mode), q = f(tx.objectStore("files")); tx.oncomplete = () => res(q && q.result); tx.onerror = () => rej(tx.error); }); }
function peakAt(t0, t1) { // the loudest 10 ms block between two times of the backing (0..1)
  if (!backing) return 0;
  const p = backing.peaks, a = Math.max(0, Math.floor(t0 * 100)), b = Math.min(p.length, Math.max(a + 1, Math.ceil(t1 * 100)));
  let m = 0; for (let i = a; i < b; i++) if (p[i] > m) m = p[i];
  return Math.min(1, m);
}
function peaksOf(buffer) {
  const n = Math.ceil(buffer.duration * 100), out = new Float32Array(n), step = buffer.sampleRate / 100, chans = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) chans.push(buffer.getChannelData(c));
  let top = 1e-9;
  for (let i = 0; i < n; i++) {
    let m = 0; const a = Math.floor(i * step), b = Math.min(chans[0].length, Math.floor((i + 1) * step));
    for (const d of chans) for (let j = a; j < b; j += 4) { const v = Math.abs(d[j]); if (v > m) m = v; }
    out[i] = m; if (m > top) top = m;
  }
  for (let i = 0; i < n; i++) out[i] /= top; // drawn against its own loudest moment
  return out;
}
function syncBacking() { // the header follows the project's backing settings
  const b = proj.backing, has = !!(b && backing);
  $("backName").textContent = b ? `${b.name}${backing ? ` · ${backing.buffer.duration.toFixed(1)}초` : " · 파일을 다시 불러오세요"}` : "없음 · 오디오 파일을 불러오세요";
  $("backName").title = b ? b.name : "";
  $("backOffset").disabled = $("backAlign").disabled = !has;
  if (b) { $("backOffset").value = b.offset.toFixed(3); $("backVolume").value = b.gain; $("backMute").setAttribute("aria-pressed", String(b.muted)); }
  setGain();
}
function setOffset(v, undoable = true) {
  if (!proj.backing || !Number.isFinite(v)) return;
  const was = playing;
  if (undoable) { if (Math.abs(v - proj.backing.offset) < 1e-9) return; remember(); }
  if (was && undoable) pause();
  proj.backing.offset = Math.max(-600, Math.min(600, +v.toFixed(3)));
  syncBacking(); draw(); if (undoable) { saveSoon(); if (was) startPlayback(); }
}
async function loadBacking(file, keepOffset = false) {
  status(`반주를 읽는 중: ${file.name}`); progress(true);
  try {
    const bytes = await file.arrayBuffer();
    const buffer = await audio().decodeAudioData(bytes.slice(0));
    pause(); backing = { buffer, peaks: peaksOf(buffer) };
    if (!keepOffset) { remember(); proj.backing = { name: file.name, offset: 0, gain: proj.backing ? proj.backing.gain : 0.8, muted: false }; }
    try { await idbDo("readwrite", (st) => st.put({ name: file.name, type: file.type, bytes }, "backing")); } catch (e) { /* kept for this visit only */ }
    syncBacking(); saveSoon(); draw(); progress(null);
    if (!keepOffset) status(`반주를 불러왔습니다: ${file.name} (${buffer.duration.toFixed(1)}초). ${proj.notes.length >= 12 ? "자동 맞춤을 누르면 노래와 맞는 위치를 찾습니다." : "반주 줄의 파형을 좌우로 끌거나 시작 초를 적어 위치를 맞추세요."}`);
    return true;
  } catch (e) {
    progress(null); status(`반주를 읽지 못했습니다: ${file.name} (이 브라우저가 이 형식을 풀지 못합니다. wav나 mp3로 바꿔 보세요)`, true); return false;
  }
}
async function restoreBacking() { // after a reload: the file kept in this browser, if it is the one the project names
  if (!proj.backing) return syncBacking();
  try {
    const f = await idbDo("readonly", (st) => st.get("backing"));
    if (f && f.name === proj.backing.name) { await loadBacking(new File([f.bytes], f.name, { type: f.type }), true); return; }
  } catch (e) { /* no stored file */ }
  syncBacking(); draw();
}
function removeBacking() {
  if (!proj.backing) return;
  remember(); pause(); delete proj.backing; backing = null; syncBacking(); saveSoon(); draw();
  idbDo("readwrite", (st) => st.delete("backing")).catch(() => {});
  status("반주를 뺐습니다. 되돌리기(Ctrl+Z)는 위치만 되살립니다. 파일은 다시 불러오세요.");
}
async function resampled(buffer, rate) { // the backing as one channel at the engine's rate
  const off = new OfflineAudioContext(1, Math.ceil(buffer.duration * rate), rate), src = off.createBufferSource();
  src.buffer = buffer; src.connect(off.destination); src.start();
  return (await off.startRendering()).getChannelData(0);
}
async function alignBacking() {
  if (!backing || !proj.backing) return;
  const problem = engineProblem(); if (problem) return status(problem, true);
  if (proj.notes.length < 12) return status("자동 맞춤에는 음표가 12개 이상 있어야 합니다. 반주 줄의 파형을 끌거나 시작 초를 적어 맞추세요.");
  status("자동 맞춤: 반주를 분석하는 중 (처음에는 분석 도구를 받습니다)"); progress(true); $("backAlign").disabled = true;
  const rec = await resampled(backing.buffer, 44100), spb = 60 / proj.tempo;
  const notes = byTime().map((n) => [n.start * spb, n.len * spb, n.tone]);
  const m = await call({ cmd: "align", notes, tempo: proj.tempo, rec }, [rec.buffer]);
  progress(busy ? true : null); $("backAlign").disabled = !backing;
  if (m.error) return status(`자동 맞춤을 하지 못했습니다: ${m.error}`, true);
  const r = m.result;
  if (!r.confidence) return status("반주에서 노래와 맞는 곳을 찾지 못했습니다. 반주 줄의 파형을 끌거나 시작 초를 적어 맞추세요.", true);
  setOffset(r.offset);
  status(r.confidence >= 4 ? `자동 맞춤: 노래의 1마디 1박을 반주 ${r.offset.toFixed(2)}초에 맞췄습니다.` : `자동 맞춤: 반주 ${r.offset.toFixed(2)}초가 가장 그럴듯하지만 확실하지 않습니다(신뢰도 ${r.confidence}). 들어 보고 파형을 끌어 조정하세요.`, r.confidence < 4);
}
async function exportMix() {
  if (!backing || !proj.backing) return exportWav();
  if (busy) return status("부르는 중입니다. 끝난 뒤에 내보내 주세요.");
  if (proj.notes.length && (dirty || !sung || sung.steps < FULL_STEPS)) { status("내보내기는 최고 품질로 부릅니다."); const ok = await render("export"); if (!ok) return; if (dirty) return status("내보내기 전에 노래가 바뀌었습니다. 다시 내보내 주세요."); }
  const sr = 44100, b = proj.backing, vocal = proj.notes.length && sung ? sung.pcm.subarray(Math.min(sung.pcm.length, Math.round(sung.lead * sr))) : new Float32Array(0);
  const start = Math.min(0, -b.offset), len = Math.ceil(Math.max(vocal.length / sr, backing.buffer.duration - b.offset) * sr - start * sr); // the mix starts where the earlier of the two does
  const off = new OfflineAudioContext(2, Math.max(1, len), sr);
  if (vocal.length && !muted()) {
    const vb = off.createBuffer(1, vocal.length, sr); vb.copyToChannel(vocal, 0);
    const s0 = off.createBufferSource(), g0 = off.createGain(); s0.buffer = vb; g0.gain.value = Number($("volume").value); s0.connect(g0).connect(off.destination); s0.start(-start);
  }
  if (!b.muted) {
    const s1 = off.createBufferSource(), g1 = off.createGain(); s1.buffer = backing.buffer; g1.gain.value = b.gain; s1.connect(g1).connect(off.destination);
    s1.start(Math.max(0, -b.offset - start), Math.max(0, b.offset + start));
  }
  status("믹스를 만드는 중"); progress(true);
  const out = await off.startRendering(); progress(null);
  const L = out.getChannelData(0), R = out.getChannelData(1); let peak = 0;
  for (let i = 0; i < L.length; i++) peak = Math.max(peak, Math.abs(L[i]), Math.abs(R[i]));
  const k = peak > 0.99 ? 0.99 / peak : 1, buf = new ArrayBuffer(44 + L.length * 4), v = new DataView(buf);
  const text = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  text(0, "RIFF"); v.setUint32(4, 36 + L.length * 4, true); text(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, L.length * 4, true);
  for (let i = 0, o = 44; i < L.length; i++, o += 4) { v.setInt16(o, Math.round(L[i] * k * 32767), true); v.setInt16(o + 2, Math.round(R[i] * k * 32767), true); }
  download("toki_mix.wav", buf, "audio/wav");
  status(`toki_mix.wav를 내보냈습니다 (보컬 + 반주, 지금의 볼륨과 음소거대로${k < 1 ? `, 넘치지 않게 ${(20 * Math.log10(k)).toFixed(1)} dB 낮춤` : ""}${start < 0 ? `, 반주가 먼저 시작해 노래는 ${(-start).toFixed(2)}초부터` : ""}).`);
}
$("backOpen").onclick = () => $("backFile").click();
$("backFile").addEventListener("change", () => { const f = $("backFile").files[0]; $("backFile").value = ""; if (f) loadBacking(f); });
$("backAlign").onclick = alignBacking;
$("backOffset").addEventListener("change", () => setOffset(Number($("backOffset").value)));
$("backVolume").oninput = () => { if (proj.backing) { proj.backing.gain = Number($("backVolume").value); setGain(); saveSoon(); } };
$("backMute").onclick = () => { if (!proj.backing) return; proj.backing.muted = !proj.backing.muted; syncBacking(); saveSoon(); };
$("showBacking").onchange = draw;

// ---------------------------------------------------------------- menus, toolbar, keys
const MENUS = [
  ["파일", [["새로 만들기", "Ctrl+Alt+N", () => newProject(false)], ["예제 불러오기", "", () => newProject(true)], ["불러오기… (ustx, ust, mid, toki.yaml, txt, json)", "Ctrl+O", () => $("file").click()], null,
    ["프로젝트 저장 (.toki.yaml)", "Ctrl+S", () => exportProject("toki.yaml")], ["작업 파일 저장 (.json, 엔진 없이)", "", () => exportProject("json")], ["오디오 내보내기 (보컬, .wav)", "", exportWav], ["믹스 내보내기 (보컬 + 반주, .wav)", "", exportMix], ["OpenUtau 프로젝트로 내보내기 (.ustx)", "", () => exportProject("ustx")]]],
  ["편집", [["되돌리기", "Ctrl+Z", doUndo], ["다시 하기", "Ctrl+Y", doRedo], null, ["잘라내기", "Ctrl+X", cut], ["복사", "Ctrl+C", copy], ["붙여넣기", "Ctrl+V", paste], ["삭제", "Delete", deleteSelected], ["모두 선택", "Ctrl+A", selectAll], null, ["재생 위치에 음표 넣기", "N", insertNote], ["가사 편집…", "Ctrl+L", lyricsDialog]]],
  ["일괄 편집", [["그리드에 맞추기", "", quantize], ["겹친 음표 고치기", "", fixOverlap], ["한 옥타브 위로", "Ctrl+↑", () => transpose(12)], ["한 옥타브 아래로", "Ctrl+↓", () => transpose(-12)], null, ["이 표현 곡선 지우기", "", clearCurve]]],
  ["프로젝트", [["템포…", "", tempoDialog], ["다시 부르기", "", () => render()], null, ["반주 불러오기…", "", () => $("backFile").click()], ["반주 자동 맞춤", "", alignBacking], ["반주 빼기", "", removeBacking]]],
  ["도구", [["가수…", "", singerDialog], ["설정…", "", settingsDialog], ["엔진 다시 시작", "", startEngine]]],
  ["도움말", [["단축키", "", help], ["OpenUtau용으로 굽는 방법 (toki bake)", "", () => window.open("https://github.com/HinaseToki/hinase-toki#openutau", "_blank", "noopener")]]],
];
function buildMenus() {
  const bar = $("menubar"), heads = [], lists = [];
  const items = (ul) => [...ul.querySelectorAll("button[role=menuitem]")];
  const close = (focusHead) => lists.forEach((u, i) => { if (!u.hidden) { u.hidden = true; heads[i].setAttribute("aria-expanded", "false"); if (focusHead) heads[i].focus(); } });
  const open = (i, focus) => {
    close(false); const u = lists[i]; u.hidden = false; heads[i].setAttribute("aria-expanded", "true");
    heads.forEach((h, j) => { h.tabIndex = j === i ? 0 : -1; });
    if (focus) items(u)[focus === "last" ? items(u).length - 1 : 0].focus();
  };
  MENUS.forEach(([title, list], i) => {
    const ul = el("ul", { hidden: true }), head = el("button", { textContent: title, type: "button", id: "menu" + i });
    ul.setAttribute("role", "menu"); ul.setAttribute("aria-labelledby", head.id);
    head.setAttribute("role", "menuitem"); head.setAttribute("aria-haspopup", "menu"); head.setAttribute("aria-expanded", "false"); head.tabIndex = i === 0 ? 0 : -1;
    for (const it of list) {
      if (!it) { const r = el("li", { className: "rule" }); r.setAttribute("role", "separator"); ul.append(r); continue; }
      const b = el("button", { type: "button", tabIndex: -1 }, it[0], el("kbd", { textContent: it[1] }));
      b.setAttribute("role", "menuitem"); if (it[1]) b.setAttribute("aria-keyshortcuts", it[1].replace("Ctrl", "Control").replace("↑", "ArrowUp").replace("↓", "ArrowDown").replace("←", "ArrowLeft").replace("→", "ArrowRight"));
      b.onclick = () => { close(false); $("rollWrap").focus(); it[2](); };
      const li = el("li", {}, b); li.setAttribute("role", "none"); ul.append(li);
    }
    head.onclick = (e) => { e.stopPropagation(); ul.hidden ? open(i, false) : close(false); };
    head.onmouseenter = () => { if (lists.some((u) => !u.hidden) && ul.hidden) open(i, false); };
    head.onkeydown = (e) => {
      if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") { e.preventDefault(); open(i, "first"); }
      else if (e.key === "ArrowUp") { e.preventDefault(); open(i, "last"); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault(); const j = (i + (e.key === "ArrowRight" ? 1 : heads.length - 1)) % heads.length;
        heads.forEach((h, k) => { h.tabIndex = k === j ? 0 : -1; }); heads[j].focus();
      } else if (e.key === "Escape") close(false);
    };
    ul.onkeydown = (e) => {
      const all = items(ul), k = all.indexOf(document.activeElement);
      if (e.key === "ArrowDown") { e.preventDefault(); all[(k + 1) % all.length].focus(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); all[(k - 1 + all.length) % all.length].focus(); }
      else if (e.key === "Home") { e.preventDefault(); all[0].focus(); }
      else if (e.key === "End") { e.preventDefault(); all[all.length - 1].focus(); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); open((i + (e.key === "ArrowRight" ? 1 : heads.length - 1)) % heads.length, "first"); }
      else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); }
      else if (e.key === "Tab") close(false);
    };
    heads.push(head); lists.push(ul);
    const wrap = el("div", {}, head, ul); wrap.setAttribute("role", "none"); bar.append(wrap);
  });
  bar.setAttribute("role", "menubar"); bar.setAttribute("aria-label", "메뉴");
  document.addEventListener("click", () => close(false));
  return () => lists.some((u) => !u.hidden);
}
function buildLanes() {
  const tabs = [];
  LANES.forEach((L, i) => {
    const b = el("button", { textContent: L.abbr, type: "button", id: "lane-" + L.id }); b.setAttribute("role", "tab");
    b.setAttribute("aria-label", `${L.abbr} ${L.name}`); b.title = L.name; b.setAttribute("aria-controls", "expr");
    const pick = () => { lane = L.id; tabs.forEach((x) => { x.setAttribute("aria-selected", String(x === b)); x.tabIndex = x === b ? 0 : -1; }); $("expr").setAttribute("aria-labelledby", b.id); draw(); };
    b.onclick = pick;
    b.onkeydown = (e) => {
      const d = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : e.key === "ArrowUp" || e.key === "ArrowLeft" ? -1 : 0;
      if (d) { e.preventDefault(); const t = tabs[(i + d + tabs.length) % tabs.length]; t.click(); t.focus(); }
    };
    b.setAttribute("aria-selected", String(L.id === lane)); b.tabIndex = L.id === lane ? 0 : -1; tabs.push(b); $("exprSel").append(b);
  });
  $("expr").setAttribute("aria-labelledby", "lane-" + lane);
}
function toggle(id) { $(id).checked = !$(id).checked; $(id).dispatchEvent(new Event("change")); }
const menuOpen = buildMenus();
const EDITOR = new Set(["rollWrap", "roll", "expr", "overview", "phonemes"]);
document.addEventListener("keydown", (e) => {
  if ($("dlg").open || e.isComposing) return;
  const t = e.target, mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
  const typing = t.matches("textarea, [contenteditable], input:not([type=checkbox]):not([type=range]):not([type=radio]):not([type=button])");
  if (typing || (t.tagName === "SELECT" && !mod)) return; // typing belongs to the field
  const inEditor = t === document.body || EDITOR.has(t.id); // plain keys act only in the editor, never on a focused control
  const run = (f) => { e.preventDefault(); f(); };
  if (mod && e.altKey && k === "n") return run(() => newProject(false));
  if (mod && !e.altKey) {
    if (k === "z") return run(e.shiftKey ? doRedo : doUndo);
    if (k === "y") return run(doRedo);
    if (k === "s") return run(() => exportProject("toki.yaml"));
    if (k === "o") return run(() => $("file").click());
    if (!inEditor) return;
    if (k === "a") return run(selectAll);
    if (k === "c") return run(copy);
    if (k === "x") return run(cut);
    if (k === "v") return run(paste);
    if (k === "l") return run(lyricsDialog);
    if (e.key === "ArrowUp") return run(() => transpose(12));
    if (e.key === "ArrowDown") return run(() => transpose(-12));
    if (e.key === "ArrowLeft") return run(() => nudge(-snapStep()));
    if (e.key === "ArrowRight") return run(() => nudge(snapStep()));
    return;
  }
  if (!inEditor || menuOpen()) return;
  if (e.key === " ") run(() => play());
  else if (e.key === "Delete" || e.key === "Backspace") run(deleteSelected);
  else if (e.key === "ArrowUp") run(() => transpose(1));
  else if (e.key === "ArrowDown") run(() => transpose(-1));
  else if (e.key === "ArrowLeft") run(() => (e.shiftKey ? resizeSelected(-snapStep()) : selectNeighbour(-1)));
  else if (e.key === "ArrowRight") run(() => (e.shiftKey ? resizeSelected(snapStep()) : selectNeighbour(1)));
  else if (e.key === "Home") run(toStart);
  else if (e.key === "Insert" || (k === "n" && !e.altKey)) run(insertNote);
  else if (e.key === "Enter") { const ns = selectedNotes(); if (ns.length > 1) run(lyricsDialog); else if (ns.length) run(() => editLyric(ns[0])); }
  else if (e.key === "Escape") { if (selected.size) { selected = new Set(); status("선택을 풀었습니다."); draw(); } }
  else if (e.altKey) return;
  else if (["1", "2", "3", "4"].includes(e.key)) run(() => { setTool(["select", "pen", "eraser", "knife"][e.key - 1]); status(`도구: ${["선택", "펜", "지우개", "칼"][e.key - 1]}`); });
  else if (k === "i") run(() => toggle("showPitch"));
  else if (k === "o") run(() => toggle("showPhonemes"));
  else if (k === "l") run(() => toggle("showExpr"));
  else if (k === "b") run(() => toggle("showBacking"));
});
document.querySelectorAll(".tool").forEach((b) => { b.onclick = () => setTool(b.dataset.tool); });
$("play").onclick = () => play(); $("stop").onclick = stop; $("render").onclick = () => render(); $("toStart").onclick = toStart;
$("bpm").onclick = tempoDialog; $("singer").onclick = singerDialog; $("lyricsBtn").onclick = lyricsDialog;
$("timesig").onclick = () => status("박자는 4/4로 고정입니다.");
$("mute").onclick = () => { $("mute").setAttribute("aria-pressed", String(!muted())); setGain(); };
$("volume").oninput = setGain;
for (const bar of ["topbar", "tools", "trackHead", "exprSel"]) // a mouse click on a control hands the keys back to the roll (the click still reaches it)
  $(bar).addEventListener("pointerup", (e) => { if (e.pointerType === "mouse" && e.target.closest("button, label, input[type=checkbox], input[type=range]")) $("rollWrap").focus({ preventScroll: true }); });
let byPointer = false;
document.addEventListener("pointerdown", () => { byPointer = true; }, true);
document.addEventListener("keydown", () => { byPointer = false; }, true);
$("feel").onchange = () => { remember(); proj.feel = $("feel").value; changed(); };
$("snap").onchange = () => { draw(); $("rollWrap").focus(); };
$("showPitch").onchange = draw;
$("showPhonemes").onchange = () => { document.body.classList.toggle("noPhonemes", !$("showPhonemes").checked); layout(); draw(); };
$("showExpr").onchange = () => { document.body.classList.toggle("noExpr", !$("showExpr").checked); layout(); draw(); };
new ResizeObserver(() => { layout(); placeLyric(); draw(); }).observe($("rollWrap"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
(function watchScale() { matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener("change", () => { draw(); watchScale(); }, { once: true }); })();
window.addEventListener("beforeunload", saveNow);
document.addEventListener("visibilitychange", () => { if (document.hidden) saveNow(); });

// ---------------------------------------------------------------- start
buildLanes(); setTool("pen");
let fresh = true;
try {
  const raw = localStorage.getItem("toki-studio");
  if (raw) {
    const saved = JSON.parse(raw);
    proj = cleanProject(saved); fresh = false;
    nextId = Number.isInteger(saved.nextId) && saved.nextId > 0 ? saved.nextId : 1;
  }
} catch (e) { proj = cleanProject(null); }
if (fresh) { let b = 0; for (const [l, t, len] of EXAMPLE) { addNote(b, t, len, l); b += len; } }
nextId = Math.max(nextId, ...proj.notes.map((n) => n.id + 1));
$("feel").value = proj.feel; $("emptyHint").hidden = proj.notes.length > 0;
try { layout(); const top = Math.max(...proj.notes.map((n) => n.tone), 72); $("rollWrap").scrollTop = (TOP - top - 6) * KEY_H; draw(); }
catch (e) { proj = cleanProject(null); layout(); draw(); status("저장된 작업을 읽지 못해 빈 프로젝트로 시작합니다.", true); }
status("엔진을 준비하고 있습니다. 그동안 음표를 고칠 수 있습니다.");
startEngine();
restoreBacking();
