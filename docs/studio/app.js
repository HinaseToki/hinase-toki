// Toki Studio: a piano-roll editor laid out like OpenUtau, singing with the hinase-toki engine in a worker.
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ---------------------------------------------------------------- geometry and state
const KEYS = 64, RULER = 22, KEY_H = 18, TOP = 96, BOTTOM = 36; // tones shown: C2 (36) .. C7 (96)
const STEP = 0.125; // beats between two samples of an expression curve
const LANES = [
  { id: "pitch", abbr: "PITD", name: "피치 편차 (cent)", min: -200, max: 200 },
  { id: "dynamics", abbr: "DYN", name: "세기 (dB)", min: -12, max: 12 },
  { id: "breathiness", abbr: "BREC", name: "숨소리 (dB)", min: -12, max: 12 },
  { id: "voicing", abbr: "VOIC", name: "유성음 (dB)", min: -12, max: 6 },
  { id: "gender", abbr: "GENC", name: "성별 (-1..1)", min: -1, max: 1 },
];
const EXAMPLE = [["か", 69, 1], ["ぜ", 72, 1], ["が", 74, 1], ["ふ", 72, 0.5], ["く", 69, 1.5]];

let proj = { tempo: 120, notes: [], curves: {}, feel: "" };
let nextId = 1, ppb = 80, tool = "pen", lane = "pitch", playhead = 0;
let selected = new Set(), badNote = null, undo = [], redo = [], clipboard = [];
let sung = null; // { buffer, phrases, line } of the last take
let dirty = true, busy = false, engineReady = false, wantPlay = false;

const snapStep = () => Number($("snap").value);
const snap = (b) => Math.round(b / snapStep()) * snapStep();
const songBeats = () => Math.max(64, Math.ceil((Math.max(0, ...proj.notes.map((n) => n.start + n.len)) + 16) / 4) * 4);
const secs = (beats) => (beats * 60) / proj.tempo;
const beatsOf = (s) => (s * proj.tempo) / 60;
const noteAt = (beat, tone) => proj.notes.find((n) => n.tone === tone && beat >= n.start && beat < n.start + n.len);
const byTime = () => [...proj.notes].sort((a, b) => a.start - b.start);

function status(text, bad = false) { $("statusText").textContent = text; $("statusText").classList.toggle("bad", bad); }
function snapshot() { return JSON.stringify({ tempo: proj.tempo, notes: proj.notes, curves: proj.curves }); }
function restore(text) { Object.assign(proj, JSON.parse(text)); selected = new Set(); changed(false); }
function remember() { undo.push(snapshot()); if (undo.length > 100) undo.shift(); redo = []; }
function changed(keepUndo = true) {
  dirty = true; badNote = null;
  if (!busy) status("바뀐 곳이 있습니다. 재생하면 바뀐 구절만 다시 부릅니다.");
  try { localStorage.setItem("toki-studio", JSON.stringify({ ...proj, nextId })); } catch (e) { /* private mode */ }
  layout(); draw();
}

// ---------------------------------------------------------------- engine worker
let worker = null, calls = new Map(), callId = 0, engineLabel = "";
function startEngine() {
  const cfg = JSON.parse(localStorage.getItem("toki-engine") || "{}");
  const backend = cfg.backend || "wasm", threads = cfg.threads || Math.min(navigator.hardwareConcurrency || 4, 8);
  const wheels = new URLSearchParams(location.search).get("wheels");
  if (typeof WebAssembly.Suspending !== "function") {
    $("engineState").textContent = "이 브라우저에서는 부를 수 없습니다 (최신 Chrome/Edge 필요)";
    return;
  }
  if (worker) worker.terminate();
  engineReady = false; sung = null; dirty = true;
  worker = new Worker(`engine.mjs?backend=${backend}&threads=${threads}${wheels ? "&wheels=" + encodeURIComponent(wheels) : ""}`, { type: "module" });
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "status") { $("engineState").textContent = m.text; if (busy) status(m.text); }
    else if (m.type === "progress") status(`부르는 중: 구절 ${m.done}/${m.total}`);
    else if (m.type === "ready") {
      engineReady = true;
      engineLabel = `${m.info.name} · ${m.backend === "webgpu" ? "WebGPU" : "CPU " + m.threads + "스레드"}`;
      $("engineState").textContent = engineLabel;
      if (!busy) status("준비됐습니다. 재생(Space)을 누르면 부릅니다. 처음에는 목소리 약 470 MB를 받습니다.");
    } else if (m.type === "fatal") { $("engineState").textContent = "엔진을 시작하지 못했습니다"; status(m.text, true); }
    else if (m.type === "result") { const f = calls.get(m.id); calls.delete(m.id); if (f) f(m); }
  };
  worker.onerror = (e) => { $("engineState").textContent = "엔진 오류"; status(e.message || "엔진 오류", true); };
}
function call(msg, transfer = []) {
  return new Promise((resolve) => { const id = ++callId; calls.set(id, resolve); worker.postMessage({ ...msg, id }, transfer); });
}
function engineProject() {
  const curves = {};
  for (const [id, map] of Object.entries(proj.curves)) {
    const idx = Object.keys(map).map(Number).sort((a, b) => a - b), pts = [];
    idx.forEach((i, k) => {
      if (k === 0 || idx[k - 1] !== i - 1) pts.push([(i - 1) * STEP, 0]); // a drawn stretch starts from nothing
      pts.push([i * STEP, map[i]]);
      if (k === idx.length - 1 || idx[k + 1] !== i + 1) pts.push([(i + 1) * STEP, 0]); // and returns to it
    });
    if (pts.length) curves[id] = pts.filter(([b]) => b >= 0);
  }
  return { tempo: proj.tempo, notes: proj.notes, curves, feel: proj.feel };
}

// ---------------------------------------------------------------- audio
let ctx = null, gain = null, source = null, playing = false, startedAt = 0, startedBeat = 0;
function audio() {
  if (!ctx) { ctx = new AudioContext(); gain = ctx.createGain(); gain.connect(ctx.destination); setGain(); }
  if (ctx.state === "suspended") ctx.resume();
  return ctx;
}
function setGain() { if (gain) gain.gain.value = $("mute").getAttribute("aria-pressed") === "true" ? 0 : Number($("volume").value); }
function beep(tone) {
  const c = audio(), o = c.createOscillator(), g = c.createGain();
  o.type = "triangle"; o.frequency.value = 440 * 2 ** ((tone - 69) / 12);
  g.gain.setValueAtTime(0.12, c.currentTime); g.gain.exponentialRampToValueAtTime(0.001, c.currentTime + 0.25);
  o.connect(g).connect(c.destination); o.start(); o.stop(c.currentTime + 0.26);
}
async function render() {
  if (busy) return false;
  if (!engineReady) { status("엔진이 아직 준비 중입니다. 잠시 뒤에 다시 눌러 주세요."); return false; }
  if (!proj.notes.length) { status("음표가 없습니다. 펜(2)으로 음표를 그려 주세요."); return false; }
  busy = true; status("부르는 중: 준비");
  const t = performance.now();
  const m = await call({ cmd: "sing", project: engineProject() });
  busy = false; $("engineState").textContent = engineLabel;
  if (m.error) {
    badNote = m.note || null;
    status(badNote ? `가사를 읽을 수 없는 음표가 있습니다(빨간색). 가나나 한글 발음으로 적어 주세요. (${m.error})` : `부르지 못했습니다: ${m.error}`, true);
    draw(); return false;
  }
  const c = audio(), buffer = c.createBuffer(1, m.audio.length, m.report.sr);
  buffer.copyToChannel(m.audio, 0);
  sung = { buffer, phrases: m.report.phrases, line: m.report.line, pcm: m.audio };
  dirty = false;
  $("feelLine").textContent = m.report.line;
  status(`불렀습니다: ${buffer.duration.toFixed(1)}초 분량, ${((performance.now() - t) / 1000).toFixed(1)}초 걸림` + (m.report.reused ? `, 구절 ${m.report.reused}개는 다시 쓰기` : ""));
  draw(); return true;
}
async function play() {
  if (playing) return pause();
  audio();
  if (dirty || !sung) { wantPlay = true; const ok = await render(); if (!ok || !wantPlay) return; }
  const from = Math.min(secs(playhead), sung.buffer.duration - 0.01);
  source = ctx.createBufferSource(); source.buffer = sung.buffer; source.connect(gain);
  source.onended = () => { if (playing && source && ctx.currentTime - startedAt >= sung.buffer.duration - secs(startedBeat) - 0.05) stop(); };
  source.start(0, Math.max(0, from));
  playing = true; startedAt = ctx.currentTime; startedBeat = beatsOf(Math.max(0, from));
  $("play").textContent = "⏸"; tick();
}
function pause() {
  wantPlay = false;
  if (!playing) return;
  playing = false; try { source.stop(); } catch (e) { /* ended */ }
  $("play").textContent = "▶"; draw();
}
function stop() { pause(); playhead = 0; $("rollWrap").scrollLeft = 0; draw(); }
function tick() {
  if (!playing) return;
  playhead = startedBeat + beatsOf(ctx.currentTime - startedAt);
  const wrap = $("rollWrap"), x = playhead * ppb - wrap.scrollLeft;
  if (x > wrap.clientWidth - KEYS - 40 || x < 0) wrap.scrollLeft = Math.max(0, playhead * ppb - 80);
  draw(); requestAnimationFrame(tick);
}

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
  const first = Math.floor(($("rollWrap").scrollLeft) / ppb), last = Math.ceil(($("rollWrap").scrollLeft + w) / ppb);
  const sub = ppb >= 60 ? snapStep() : ppb >= 24 ? 1 : 4;
  for (let b = first; b <= last; b += sub) {
    const x = Math.round(xOf(b)) + 0.5; if (x < KEYS) continue;
    const bar = Math.abs(b / 4 - Math.round(b / 4)) < 1e-6, beat = Math.abs(b - Math.round(b)) < 1e-6;
    g.strokeStyle = bar ? css("--line") : css("--line2"); g.globalAlpha = bar ? 1 : beat ? 0.9 : 0.5;
    g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke();
  }
  g.globalAlpha = 1;
}
function drawRoll() {
  const [g, w, h] = fit($("roll")), wrap = $("rollWrap");
  g.clearRect(0, 0, w, h); g.font = "12px system-ui, sans-serif"; g.textBaseline = "middle";
  for (let tone = TOP; tone >= BOTTOM; tone--) { // rows
    const y = yOf(tone); if (y + KEY_H < RULER || y > h) continue;
    g.fillStyle = isBlack(tone) ? css("--black-row") : css("--white-row"); g.fillRect(KEYS, y, w - KEYS, KEY_H);
    if (tone % 12 === 0 || tone % 12 === 5) { g.strokeStyle = css("--line2"); g.beginPath(); g.moveTo(KEYS, y + KEY_H + 0.5); g.lineTo(w, y + KEY_H + 0.5); g.stroke(); }
  }
  drawGrid(g, w, RULER, h);
  for (const n of proj.notes) { // notes
    const x = xOf(n.start), y = yOf(n.tone), nw = n.len * ppb;
    if (x + nw < KEYS || x > w || y + KEY_H < RULER || y > h) continue;
    g.fillStyle = n.id === badNote ? css("--bad") : selected.has(n.id) ? css("--noteSel") : css("--note");
    g.beginPath(); g.roundRect(x + 0.5, y + 1, Math.max(3, nw - 1), KEY_H - 2, 3); g.fill();
    g.save(); g.beginPath(); g.rect(Math.max(x, KEYS), y, nw - 2, KEY_H); g.clip();
    g.fillStyle = "#fff"; g.fillText(n.lyric, x + 5, y + KEY_H / 2 + 0.5); g.restore();
  }
  if ($("showPitch").checked && sung && !dirty) { // the pitch the engine sang
    g.strokeStyle = css("--pitch"); g.lineWidth = 1.5; g.beginPath();
    for (const p of sung.phrases) {
      const skip = Math.round(0.28 / (p.ft * 2)); let pen = false;
      for (let i = skip; i < p.pitch.length - skip; i++) {
        const x = xOf(beatsOf(p.t0 + i * 2 * p.ft)), y = RULER + (TOP - p.pitch[i] + 0.5) * KEY_H - wrap.scrollTop;
        if (x < KEYS - 4 || x > w + 4) { pen = false; continue; }
        if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
      }
    }
    g.stroke(); g.lineWidth = 1;
  }
  if (drag && drag.kind === "marquee") { g.strokeStyle = css("--accent2"); g.setLineDash([4, 3]); g.strokeRect(drag.x0 + 0.5, drag.y0 + 0.5, drag.x1 - drag.x0, drag.y1 - drag.y0); g.setLineDash([]); }
  g.fillStyle = css("--panel"); g.fillRect(0, 0, w, RULER); // ruler
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(0, RULER + 0.5); g.lineTo(w, RULER + 0.5); g.stroke();
  g.fillStyle = css("--muted"); g.font = "11px system-ui, sans-serif";
  const every = ppb * 4 >= 50 ? 1 : ppb * 4 >= 25 ? 2 : 4;
  for (let bar = Math.floor(wrap.scrollLeft / ppb / 4); bar * 4 * ppb < wrap.scrollLeft + w; bar++) {
    const x = xOf(bar * 4); if (x < KEYS || bar % every) continue;
    g.fillText(String(bar + 1), x + 4, RULER / 2); g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(x + 0.5, 4); g.lineTo(x + 0.5, RULER); g.stroke();
  }
  for (let tone = TOP; tone >= BOTTOM; tone--) { // keyboard
    const y = yOf(tone); if (y + KEY_H < RULER || y > h) continue;
    g.fillStyle = isBlack(tone) ? "#2b2d31" : "#f3f4f6"; g.fillRect(0, y, KEYS, KEY_H);
    g.strokeStyle = "#9aa0a8"; g.strokeRect(0.5, y + 0.5, KEYS - 1, KEY_H);
    if (tone % 12 === 0) { g.fillStyle = "#3a3f47"; g.fillText("C" + (tone / 12 - 1), KEYS - 26, y + KEY_H / 2); }
  }
  g.fillStyle = css("--panel"); g.fillRect(0, 0, KEYS, RULER);
  const px = Math.round(xOf(playhead)) + 0.5; // playhead
  if (px >= KEYS) { g.strokeStyle = css("--accent2"); g.beginPath(); g.moveTo(px, 0); g.lineTo(px, h); g.stroke(); }
}
function drawPhonemes() {
  if (!$("showPhonemes").checked) return;
  const [g, w, h] = fit($("phonemes"));
  g.clearRect(0, 0, w, h); g.font = "11px ui-monospace, Menlo, Consolas, monospace"; g.textBaseline = "middle";
  g.fillStyle = css("--muted"); g.fillText("음소", 8, h / 2);
  if (!sung || dirty) { g.fillText(sung ? "다시 부르면 음소가 갱신됩니다" : "부르고 나면 음소와 길이가 여기에 보입니다", KEYS + 8, h / 2); return; }
  for (const p of sung.phrases) for (const [name, t, d] of p.phonemes) {
    if (name === "SP") continue;
    const x = xOf(beatsOf(t)), pw = beatsOf(d) * ppb; if (x + pw < KEYS || x > w) continue;
    g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(Math.round(x) + 0.5, 3); g.lineTo(Math.round(x) + 0.5, h - 3); g.stroke();
    g.fillStyle = name === "AP" ? css("--muted") : css("--text");
    if (pw > 9 && x + 3 > KEYS) g.fillText(name === "AP" ? "숨" : name, x + 3, h / 2);
  }
  g.fillStyle = css("--panel"); g.fillRect(0, 0, KEYS, h); g.fillStyle = css("--muted"); g.fillText("음소", 8, h / 2);
}
function drawExpr() {
  if (!$("showExpr").checked) return;
  const [g, w, h] = fit($("expr")), L = LANES.find((l) => l.id === lane), map = proj.curves[lane] || {};
  const off = $("rollWrap").scrollLeft, x0 = (b) => b * ppb - off, yv = (v) => 6 + (1 - (v - L.min) / (L.max - L.min)) * (h - 12);
  g.clearRect(0, 0, w, h);
  g.save(); g.translate(-KEYS, 0); drawGrid(g, w + KEYS, 0, h); g.restore();
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(0, Math.round(yv(0)) + 0.5); g.lineTo(w, Math.round(yv(0)) + 0.5); g.stroke();
  g.fillStyle = css("--accent"); g.globalAlpha = 0.55;
  const a = Math.floor(off / ppb / STEP), b = Math.ceil((off + w) / ppb / STEP);
  for (let i = a; i <= b; i++) if (map[i] !== undefined) {
    const y = yv(map[i]), z = yv(0); g.fillRect(x0(i * STEP), Math.min(y, z), Math.max(1, STEP * ppb), Math.max(1, Math.abs(y - z)));
  }
  g.globalAlpha = 1; g.fillStyle = css("--muted"); g.font = "11px system-ui, sans-serif"; g.textBaseline = "top";
  g.fillText(`${L.name}  ·  드래그로 그리기, 오른쪽 드래그로 지우기`, 8, 5);
  const px = Math.round(x0(playhead)) + 0.5; g.strokeStyle = css("--accent2"); g.beginPath(); g.moveTo(px, 0); g.lineTo(px, h); g.stroke();
}
function drawOverview() {
  const [g, w, h] = fit($("overview")), total = songBeats(), wrap = $("rollWrap");
  g.clearRect(0, 0, w, h); g.fillStyle = css("--white-row"); g.fillRect(0, 0, w, h);
  const end = Math.max(4, ...proj.notes.map((n) => n.start + n.len));
  g.fillStyle = css("--accent"); g.globalAlpha = 0.22; g.beginPath(); g.roundRect(0, 8, (end / total) * w, h - 16, 4); g.fill(); g.globalAlpha = 1;
  const tones = proj.notes.map((n) => n.tone), lo = Math.min(60, ...tones) - 2, hi = Math.max(72, ...tones) + 2;
  g.fillStyle = css("--text");
  for (const n of proj.notes) g.fillRect((n.start / total) * w, 12 + (1 - (n.tone - lo) / (hi - lo)) * (h - 28), Math.max(1.5, (n.len / total) * w), 3);
  g.strokeStyle = css("--muted"); g.strokeRect((wrap.scrollLeft / ppb / total) * w + 0.5, 2.5, ((wrap.clientWidth - KEYS) / ppb / total) * w, h - 5);
  g.strokeStyle = css("--accent2"); g.beginPath(); g.moveTo((playhead / total) * w, 0); g.lineTo((playhead / total) * w, h); g.stroke();
}
function draw() {
  drawRoll(); drawPhonemes(); drawExpr(); drawOverview();
  const s = secs(playhead), mm = Math.floor(s / 60), ss = (s % 60).toFixed(3).padStart(6, "0");
  $("clock").textContent = `${String(mm).padStart(2, "0")}:${ss}`;
  $("bpm").textContent = `${+proj.tempo.toFixed(2)} BPM`;
}

// ---------------------------------------------------------------- piano roll editing
let drag = null;
function at(e) {
  const r = $("roll").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, wrap = $("rollWrap");
  return { x, y, beat: (x - KEYS + wrap.scrollLeft) / ppb, tone: TOP - Math.floor((y - RULER + wrap.scrollTop) / KEY_H) };
}
function addNote(start, tone, len, lyric = "あ") { const n = { id: nextId++, start, len, tone, lyric }; proj.notes.push(n); return n; }
function removeNotes(ids) { proj.notes = proj.notes.filter((n) => !ids.has(n.id)); ids.forEach((i) => selected.delete(i)); }

$("roll").addEventListener("contextmenu", (e) => e.preventDefault());
$("roll").addEventListener("pointerdown", (e) => {
  $("rollWrap").focus({ preventScroll: true }); closeLyric(true);
  const p = at(e);
  if (p.y < RULER) { if (p.x >= KEYS) { const was = playing; pause(); playhead = Math.max(0, snap(p.beat)); draw(); if (was) play(); } return; }
  if (p.x < KEYS) { beep(p.tone); return; }
  if (p.tone > TOP || p.tone < BOTTOM) return;
  $("roll").setPointerCapture(e.pointerId);
  const hit = noteAt(p.beat, p.tone);
  if (e.button === 2 || tool === "eraser") {
    drag = { kind: "erase", did: false };
    if (hit) { remember(); drag.did = true; removeNotes(new Set([hit.id])); changed(); }
    return;
  }
  if (tool === "knife") {
    const cut = snap(p.beat);
    if (hit && cut > hit.start + 1e-6 && cut < hit.start + hit.len - 1e-6) {
      remember(); addNote(cut, hit.tone, hit.start + hit.len - cut, "ー"); hit.len = cut - hit.start; changed();
    }
    return;
  }
  if (hit) {
    if (e.ctrlKey || e.metaKey) { selected.has(hit.id) ? selected.delete(hit.id) : selected.add(hit.id); draw(); return; }
    if (!selected.has(hit.id)) selected = new Set([hit.id]);
    const edge = (hit.start + hit.len - p.beat) * ppb < 7;
    drag = { kind: edge ? "resize" : "move", beat: p.beat, tone: p.tone, did: false, was: proj.notes.filter((n) => selected.has(n.id)).map((n) => ({ ...n })), heard: p.tone };
    beep(hit.tone); draw(); return;
  }
  if (tool === "pen") {
    remember();
    const n = addNote(Math.max(0, Math.floor(p.beat / snapStep()) * snapStep()), p.tone, snapStep());
    selected = new Set([n.id]); drag = { kind: "new", note: n, did: true }; beep(p.tone); changed(); return;
  }
  if (!(e.ctrlKey || e.metaKey)) selected = new Set();
  drag = { kind: "marquee", x0: p.x, y0: p.y, x1: p.x, y1: p.y, base: new Set(selected) }; draw();
});
$("roll").addEventListener("pointermove", (e) => {
  const p = at(e);
  if (!drag) {
    const hit = p.x >= KEYS && p.y >= RULER ? noteAt(p.beat, p.tone) : null;
    $("roll").style.cursor = hit && (hit.start + hit.len - p.beat) * ppb < 7 ? "ew-resize" : tool === "pen" ? "crosshair" : "default";
    return;
  }
  if (drag.kind === "erase") {
    const hit = noteAt(p.beat, p.tone);
    if (hit) { if (!drag.did) { remember(); drag.did = true; } removeNotes(new Set([hit.id])); changed(); }
  } else if (drag.kind === "new") {
    drag.note.len = Math.max(snapStep(), snap(p.beat - drag.note.start)); changed();
  } else if (drag.kind === "move" || drag.kind === "resize") {
    const db = snap(p.beat - drag.beat), dt = drag.kind === "move" ? p.tone - drag.tone : 0;
    if (!drag.did && (db !== 0 || dt !== 0)) { remember(); drag.did = true; }
    if (!drag.did) return;
    for (const o of drag.was) {
      const n = proj.notes.find((x) => x.id === o.id); if (!n) continue;
      if (drag.kind === "move") { n.start = Math.max(0, o.start + db); n.tone = Math.min(TOP, Math.max(BOTTOM, o.tone + dt)); }
      else n.len = Math.max(snapStep(), o.len + db);
    }
    if (drag.kind === "move" && p.tone !== drag.heard) { drag.heard = p.tone; beep(drag.was[0].tone + dt); }
    changed();
  } else if (drag.kind === "marquee") {
    drag.x1 = p.x; drag.y1 = p.y;
    const a = at({ clientX: Math.min(drag.x0, drag.x1) + $("roll").getBoundingClientRect().left, clientY: Math.min(drag.y0, drag.y1) + $("roll").getBoundingClientRect().top });
    const b = at({ clientX: Math.max(drag.x0, drag.x1) + $("roll").getBoundingClientRect().left, clientY: Math.max(drag.y0, drag.y1) + $("roll").getBoundingClientRect().top });
    selected = new Set(drag.base);
    for (const n of proj.notes) if (n.start < b.beat && n.start + n.len > a.beat && n.tone <= a.tone && n.tone >= b.tone) selected.add(n.id);
    draw();
  }
});
$("roll").addEventListener("pointerup", () => { drag = null; draw(); });
$("roll").addEventListener("dblclick", (e) => { const p = at(e), hit = p.x >= KEYS && p.y >= RULER && noteAt(p.beat, p.tone); if (hit) editLyric(hit); });
$("rollWrap").addEventListener("scroll", () => { placeLyric(); draw(); });
$("rollWrap").addEventListener("wheel", (e) => {
  if (!(e.ctrlKey || e.metaKey)) return;
  e.preventDefault();
  const wrap = $("rollWrap"), x = e.clientX - wrap.getBoundingClientRect().left - KEYS, beat = (x + wrap.scrollLeft) / ppb;
  ppb = Math.min(320, Math.max(12, ppb * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
  layout(); wrap.scrollLeft = Math.max(0, beat * ppb - x); draw();
}, { passive: false });

// lyrics on a note: double click or Enter, Tab to the next note
let editing = null;
function placeLyric() {
  if (!editing) return;
  const n = proj.notes.find((x) => x.id === editing), box = $("lyricBox"), wrap = $("rollWrap");
  if (!n) return closeLyric(false);
  box.style.left = KEYS + n.start * ppb + "px"; box.style.top = RULER + (TOP - n.tone) * KEY_H - 1 + "px";
  box.style.width = Math.max(60, n.len * ppb) + "px";
}
function editLyric(n) {
  closeLyric(true);
  editing = n.id; selected = new Set([n.id]);
  const box = $("lyricBox"); box.value = n.lyric; box.hidden = false; placeLyric(); box.focus(); box.select(); draw();
}
function closeLyric(keep) {
  if (!editing) return;
  const n = proj.notes.find((x) => x.id === editing), text = $("lyricBox").value.trim();
  editing = null; $("lyricBox").hidden = true;
  if (keep && n && text && text !== n.lyric) { remember(); n.lyric = text; changed(); }
}
$("lyricBox").addEventListener("keydown", (e) => {
  e.stopPropagation();
  if (e.key === "Enter") { closeLyric(true); $("rollWrap").focus(); }
  else if (e.key === "Escape") { closeLyric(false); $("rollWrap").focus(); draw(); }
  else if (e.key === "Tab") {
    e.preventDefault();
    const order = byTime(), i = order.findIndex((n) => n.id === editing), next = order[i + (e.shiftKey ? -1 : 1)];
    closeLyric(true); if (next) editLyric(next); else $("rollWrap").focus();
  }
});
$("lyricBox").addEventListener("blur", () => closeLyric(true));

// ---------------------------------------------------------------- expression panel
let exprDrag = null;
function exprAt(e) {
  const r = $("expr").getBoundingClientRect(), L = LANES.find((l) => l.id === lane);
  const i = Math.round((e.clientX - r.left + $("rollWrap").scrollLeft) / ppb / STEP);
  const f = 1 - (e.clientY - r.top - 6) / (r.height - 12);
  return { i, v: Math.min(L.max, Math.max(L.min, L.min + f * (L.max - L.min))) };
}
function exprPaint(p, erase) {
  const map = (proj.curves[lane] ||= {}), from = exprDrag.last || p, step = p.i >= from.i ? 1 : -1;
  for (let i = from.i; ; i += step) {
    const k = p.i === from.i ? 1 : (i - from.i) / (p.i - from.i);
    if (i >= 0) { if (erase) delete map[i]; else map[i] = +(from.v + (p.v - from.v) * k).toFixed(3); }
    if (i === p.i) break;
  }
  exprDrag.last = p; changed();
}
$("expr").addEventListener("contextmenu", (e) => e.preventDefault());
$("expr").addEventListener("pointerdown", (e) => { $("expr").setPointerCapture(e.pointerId); remember(); exprDrag = { erase: e.button === 2, last: null }; exprPaint(exprAt(e), exprDrag.erase); });
$("expr").addEventListener("pointermove", (e) => { if (exprDrag) exprPaint(exprAt(e), exprDrag.erase); });
$("expr").addEventListener("pointerup", () => { exprDrag = null; });
$("overview").addEventListener("pointerdown", (e) => {
  const r = $("overview").getBoundingClientRect(), beat = ((e.clientX - r.left) / r.width) * songBeats();
  $("rollWrap").scrollLeft = Math.max(0, beat * ppb - ($("rollWrap").clientWidth - KEYS) / 2);
});

// ---------------------------------------------------------------- commands
function setTool(t) { tool = t; document.querySelectorAll(".tool").forEach((b) => b.setAttribute("aria-pressed", b.dataset.tool === t)); }
function doUndo() { if (!undo.length) return; redo.push(snapshot()); restore(undo.pop()); }
function doRedo() { if (!redo.length) return; undo.push(snapshot()); restore(redo.pop()); }
function deleteSelected() { if (!selected.size) return; remember(); removeNotes(new Set(selected)); changed(); }
function selectAll() { selected = new Set(proj.notes.map((n) => n.id)); draw(); }
function transpose(d) {
  const ns = proj.notes.filter((n) => selected.has(n.id)); if (!ns.length) return;
  remember(); ns.forEach((n) => { n.tone = Math.min(TOP, Math.max(BOTTOM, n.tone + d)); }); beep(ns[0].tone); changed();
}
function nudge(d) { const ns = proj.notes.filter((n) => selected.has(n.id)); if (!ns.length) return; remember(); ns.forEach((n) => { n.start = Math.max(0, n.start + d); }); changed(); }
function copy() { const ns = byTime().filter((n) => selected.has(n.id)); if (ns.length) clipboard = ns.map((n) => ({ ...n, start: n.start - ns[0].start })); }
function paste() {
  if (!clipboard.length) return;
  remember(); selected = new Set();
  for (const c of clipboard) selected.add(addNote(snap(playhead) + c.start, c.tone, c.len, c.lyric).id);
  changed();
}
function quantize() { const ns = proj.notes.filter((n) => !selected.size || selected.has(n.id)); if (!ns.length) return; remember(); ns.forEach((n) => { n.start = snap(n.start); n.len = Math.max(snapStep(), snap(n.len)); }); changed(); }
function fixOverlap() {
  remember(); const order = byTime();
  order.forEach((n, i) => { const next = order[i + 1]; if (next && n.start + n.len > next.start) n.len = Math.max(0.0625, next.start - n.start); });
  changed();
}
function clearCurve() { if (proj.curves[lane]) { remember(); delete proj.curves[lane]; changed(); } }
function newProject(example) {
  remember(); proj.notes = []; proj.curves = {}; selected = new Set(); playhead = 0;
  if (example) { let b = 0; for (const [l, t, len] of EXAMPLE) { addNote(b, t, len, l); b += len; } }
  changed(); $("rollWrap").scrollLeft = 0;
}
function splitLyrics(text) {
  text = text.trim(); if (!text) return [];
  if (/\s/.test(text)) return text.split(/\s+/);
  const out = [];
  for (const ch of text) { if (/[ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ]/.test(ch) && out.length) out[out.length - 1] += ch; else out.push(ch); }
  return out;
}
function dialog(title, body, onOk, okText = "확인") {
  $("dlgTitle").textContent = title; $("dlgBody").replaceChildren(...(Array.isArray(body) ? body : [body])); $("dlgOk").textContent = okText;
  $("dlg").onclose = () => { if ($("dlg").returnValue === "ok" && onOk) onOk(); $("rollWrap").focus(); };
  $("dlg").returnValue = ""; $("dlg").showModal();
}
function el(tag, props = {}, ...kids) { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; }
function lyricsDialog() {
  const target = byTime().filter((n) => !selected.size || selected.has(n.id));
  if (!target.length) return status("가사를 넣을 음표가 없습니다.");
  const area = el("textarea", { value: target.map((n) => n.lyric).join(" ") }), count = el("p", { className: "muted" });
  const show = () => { count.textContent = `가사 ${splitLyrics(area.value).length}개 / 음표 ${target.length}개`; };
  area.addEventListener("input", show); show();
  dialog("가사 편집", [el("p", { className: "muted", textContent: "가나나 한글 발음으로 적습니다. 띄어 쓰면 띄어쓰기 단위로, 붙여 쓰면 한 글자씩 음표에 들어갑니다." }), area, count], () => {
    const parts = splitLyrics(area.value); if (!parts.length) return;
    remember(); target.forEach((n, i) => { if (parts[i]) n.lyric = parts[i]; }); changed();
  });
  setTimeout(() => area.focus(), 0);
}
function tempoDialog() {
  const input = el("input", { type: "number", min: 30, max: 300, step: 0.01, value: proj.tempo });
  dialog("템포", el("p", {}, "BPM ", input), () => { const v = Number(input.value); if (v >= 30 && v <= 300) { remember(); proj.tempo = v; changed(); } });
  setTimeout(() => input.select(), 0);
}
function settingsDialog() {
  const cfg = JSON.parse(localStorage.getItem("toki-engine") || "{}");
  const backend = el("select", {}, el("option", { value: "wasm", textContent: "CPU (WebAssembly)" }), el("option", { value: "webgpu", textContent: "WebGPU (그래픽 카드)" }));
  backend.value = cfg.backend || "wasm";
  const threads = el("input", { type: "number", min: 1, max: 16, value: cfg.threads || Math.min(navigator.hardwareConcurrency || 4, 8) });
  dialog("설정: 렌더링", [el("p", {}, "계산 방식 ", backend), el("p", {}, "CPU 스레드 ", threads),
    el("p", { className: "muted", textContent: `이 브라우저: 코어 ${navigator.hardwareConcurrency}, 스레드 사용 ${self.crossOriginIsolated ? "가능" : "불가"}, WebGPU ${"gpu" in navigator ? "있음" : "없음"}. 바꾸면 엔진을 다시 시작합니다.` })],
  () => { localStorage.setItem("toki-engine", JSON.stringify({ backend: backend.value, threads: Number(threads.value) || 1 })); startEngine(); });
}
function singerDialog() {
  dialog("가수", el("dl", {}, el("dt", { textContent: "이름" }), el("dd", { textContent: "Hinase Toki (toki-1.5)" }), el("dt", { textContent: "종류" }), el("dd", { textContent: "DiffSinger (ONNX), 일본어" }),
    el("dt", { textContent: "가사" }), el("dd", { textContent: "히라가나, 가타카나, 한글 발음 표기" }), el("dt", { textContent: "라이선스" }), el("dd", { textContent: "CC BY-NC-SA 4.0 · 비상업, \"Hinase Toki\" 표기" })), null, "닫기");
}
function help() {
  const rows = [["1 2 3 4", "선택 / 펜 / 지우개 / 칼"], ["더블클릭, Enter", "가사 입력 (Tab: 다음 음표)"], ["Space", "재생 / 일시정지 (바뀐 구절만 다시 부름)"],
    ["↑ ↓ / Ctrl+↑ ↓", "반음 / 옥타브 이동"], ["Ctrl+← →", "스냅 단위로 이동"], ["Delete", "선택한 음표 삭제"], ["Ctrl+A C V Z Y", "모두 선택, 복사, 붙여넣기, 되돌리기, 다시 하기"],
    ["Ctrl+L", "가사 편집"], ["Ctrl+휠", "가로 확대"], ["I O L", "피치 / 음소 / 표현 보기"], ["오른쪽 클릭", "음표 삭제, 표현 곡선 지우기"]];
  dialog("단축키", el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])), null, "닫기");
}
function download(name, bytes, type) {
  const a = el("a", { href: URL.createObjectURL(new Blob([bytes], { type })), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
async function exportWav() {
  if (dirty || !sung) { const ok = await render(); if (!ok) return; }
  const pcm = sung.pcm, sr = sung.buffer.sampleRate, buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const text = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  text(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); text(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 32767, true);
  download("toki.wav", buf, "audio/wav");
}
async function exportProject(ext) {
  if (!engineReady) return status("엔진이 준비된 뒤에 저장할 수 있습니다.");
  const m = await call({ cmd: "save", project: engineProject(), ext });
  if (m.error) return status(`저장하지 못했습니다: ${m.error}`, true);
  download("toki." + ext, m.bytes, "application/octet-stream");
}
$("file").addEventListener("change", async () => {
  const f = $("file").files[0]; $("file").value = ""; if (!f) return;
  if (!engineReady) return status("엔진이 준비된 뒤에 파일을 열 수 있습니다.");
  status(`여는 중: ${f.name}`);
  const bytes = new Uint8Array(await f.arrayBuffer()), m = await call({ cmd: "load", name: f.name, bytes }, [bytes.buffer]);
  if (m.error) return status(`열지 못했습니다: ${m.error}`, true);
  remember(); proj.tempo = m.project.tempo; proj.notes = m.project.notes.map((n) => ({ ...n, id: nextId++ })); proj.curves = {};
  for (const [id, pts] of Object.entries(m.project.curves || {})) { const map = (proj.curves[id] = {}); for (const [b, v] of pts) map[Math.round(b / STEP)] = v; }
  selected = new Set(); playhead = 0; changed(); $("rollWrap").scrollLeft = 0;
  const first = byTime()[0]; if (first) $("rollWrap").scrollTop = Math.max(0, (TOP - first.tone - 8) * KEY_H);
  status(`열었습니다: ${f.name} (음표 ${proj.notes.length}개)`);
});

// ---------------------------------------------------------------- menus, toolbar, keys
const MENUS = [
  ["파일", [["새로 만들기", "Ctrl+Alt+N", () => newProject(false)], ["예제 불러오기", "", () => newProject(true)], ["열기… (ustx, ust, mid, toki.yaml, txt)", "Ctrl+O", () => $("file").click()], null,
    ["프로젝트 저장 (.toki.yaml)", "Ctrl+S", () => exportProject("toki.yaml")], ["오디오 내보내기 (.wav)", "", exportWav], ["OpenUtau 프로젝트로 내보내기 (.ustx)", "", () => exportProject("ustx")]]],
  ["편집", [["되돌리기", "Ctrl+Z", doUndo], ["다시 하기", "Ctrl+Y", doRedo], null, ["복사", "Ctrl+C", copy], ["붙여넣기", "Ctrl+V", paste], ["삭제", "Delete", deleteSelected], ["모두 선택", "Ctrl+A", selectAll], null, ["가사 편집…", "Ctrl+L", lyricsDialog]]],
  ["일괄 편집", [["그리드에 맞추기", "", quantize], ["겹친 음표 고치기", "", fixOverlap], ["한 옥타브 위로", "Ctrl+↑", () => transpose(12)], ["한 옥타브 아래로", "Ctrl+↓", () => transpose(-12)], null, ["이 표현 곡선 지우기", "", clearCurve]]],
  ["프로젝트", [["템포…", "", tempoDialog], ["다시 부르기", "", render]]],
  ["도구", [["가수…", "", singerDialog], ["설정…", "", settingsDialog]]],
  ["도움말", [["단축키", "", help], ["OpenUtau용으로 굽는 방법 (toki bake)", "", () => window.open("https://github.com/HinaseToki/hinase-toki#openutau", "_blank", "noopener")]]],
];
function buildMenus() {
  const bar = $("menubar"), closeAll = () => bar.querySelectorAll("ul").forEach((u) => { u.hidden = true; u.previousSibling.setAttribute("aria-expanded", "false"); });
  for (const [title, items] of MENUS) {
    const list = el("ul", { hidden: true }), head = el("button", { textContent: title, type: "button" }); head.setAttribute("aria-expanded", "false"); head.setAttribute("aria-haspopup", "true");
    for (const it of items) {
      if (!it) { list.append(el("li", { className: "rule" })); continue; }
      const b = el("button", { type: "button" }, it[0], el("kbd", { textContent: it[1] }));
      b.onclick = () => { closeAll(); it[2](); }; list.append(el("li", {}, b));
    }
    head.onclick = (e) => { e.stopPropagation(); const open = list.hidden; closeAll(); list.hidden = !open; head.setAttribute("aria-expanded", String(open)); };
    head.onmouseenter = () => { if (bar.querySelector("ul:not([hidden])") && list.hidden) head.click(); };
    bar.append(el("div", {}, head, list));
  }
  document.addEventListener("click", closeAll);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeAll(); });
}
function buildLanes() {
  for (const L of LANES) {
    const b = el("button", { textContent: L.abbr, title: L.name, type: "button" }); b.setAttribute("role", "tab");
    b.onclick = () => { lane = L.id; $("exprSel").querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", x === b)); draw(); };
    b.setAttribute("aria-selected", L.id === lane); $("exprSel").append(b);
  }
}
function toggle(id) { $(id).checked = !$(id).checked; $(id).dispatchEvent(new Event("change")); }
document.addEventListener("keydown", (e) => {
  if ($("dlg").open || e.target.matches("input[type=text], input[type=number], textarea, select")) return;
  const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
  const run = (f) => { e.preventDefault(); f(); };
  if (e.key === " ") run(play);
  else if (mod && k === "z") run(e.shiftKey ? doRedo : doUndo);
  else if (mod && k === "y") run(doRedo);
  else if (mod && k === "a") run(selectAll);
  else if (mod && k === "c") run(copy);
  else if (mod && k === "v") run(paste);
  else if (mod && k === "l") run(lyricsDialog);
  else if (mod && k === "s") run(() => exportProject("toki.yaml"));
  else if (mod && k === "o") run(() => $("file").click());
  else if (e.key === "Delete" || e.key === "Backspace") run(deleteSelected);
  else if (e.key === "ArrowUp") run(() => transpose(mod ? 12 : 1));
  else if (e.key === "ArrowDown") run(() => transpose(mod ? -12 : -1));
  else if (mod && e.key === "ArrowLeft") run(() => nudge(-snapStep()));
  else if (mod && e.key === "ArrowRight") run(() => nudge(snapStep()));
  else if (e.key === "Home") run(() => { const was = playing; pause(); playhead = 0; $("rollWrap").scrollLeft = 0; draw(); if (was) play(); });
  else if (e.key === "Enter") { const n = proj.notes.find((x) => selected.has(x.id)); if (n) run(() => editLyric(n)); }
  else if (e.key === "Escape") { selected = new Set(); draw(); }
  else if (!mod && ["1", "2", "3", "4"].includes(e.key)) run(() => setTool(["select", "pen", "eraser", "knife"][e.key - 1]));
  else if (!mod && k === "i") toggle("showPitch");
  else if (!mod && k === "o") toggle("showPhonemes");
  else if (!mod && k === "l") toggle("showExpr");
});
document.querySelectorAll(".tool").forEach((b) => { b.onclick = () => setTool(b.dataset.tool); });
$("play").onclick = play; $("stop").onclick = stop; $("render").onclick = render; $("toStart").onclick = () => { pause(); playhead = 0; $("rollWrap").scrollLeft = 0; draw(); };
$("bpm").onclick = tempoDialog; $("singer").onclick = singerDialog; $("lyricsBtn").onclick = lyricsDialog;
$("timesig").onclick = () => status("박자는 4/4로 고정입니다.");
$("mute").onclick = () => { const b = $("mute"); b.setAttribute("aria-pressed", b.getAttribute("aria-pressed") !== "true"); setGain(); };
$("volume").oninput = setGain;
$("feel").onchange = () => { proj.feel = $("feel").value; changed(); };
$("snap").onchange = draw; $("showPitch").onchange = draw;
$("showPhonemes").onchange = () => { document.body.classList.toggle("noPhonemes", !$("showPhonemes").checked); layout(); draw(); };
$("showExpr").onchange = () => { document.body.classList.toggle("noExpr", !$("showExpr").checked); layout(); draw(); };
new ResizeObserver(() => { layout(); draw(); }).observe($("rollWrap"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
window.addEventListener("beforeunload", () => { try { localStorage.setItem("toki-studio", JSON.stringify({ ...proj, nextId })); } catch (e) { /* ignore */ } });

// ---------------------------------------------------------------- start
buildMenus(); buildLanes(); setTool("pen");
try {
  const saved = JSON.parse(localStorage.getItem("toki-studio") || "null");
  if (saved && Array.isArray(saved.notes)) { proj = { tempo: saved.tempo || 120, notes: saved.notes, curves: saved.curves || {}, feel: saved.feel || "" }; nextId = saved.nextId || Math.max(0, ...saved.notes.map((n) => n.id)) + 1; }
} catch (e) { /* start fresh */ }
if (!proj.notes.length) { let b = 0; for (const [l, t, len] of EXAMPLE) { addNote(b, t, len, l); b += len; } }
$("feel").value = proj.feel;
layout(); $("rollWrap").scrollTop = (TOP - 78) * KEY_H; draw();
status("엔진을 준비하고 있습니다. 그동안 음표를 고칠 수 있습니다.");
startEngine();
