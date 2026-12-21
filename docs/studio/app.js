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
    if (m.type === "status") { $("engineState").textContent = m.text; if (busy) status(m.text); else if (!engineReady) progress(true); }
    else if (m.type === "progress") { status(`부르는 중: 구절 ${m.done}/${m.total}`); progress(m.done / m.total); }
    else if (m.type === "ready") {
      engineReady = true; if (!busy) progress(null);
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
  busy = true; status("부르는 중: 준비"); progress(true);
  const t = performance.now();
  const m = await call({ cmd: "sing", project: engineProject() });
  busy = false; $("engineState").textContent = engineLabel; progress(null);
  if (m.error) {
    badNote = m.note || null;
    status(badNote ? `가사를 읽을 수 없는 음표가 있습니다(빨간색). 가나나 한글 발음으로 적어 주세요. (${m.error})` : `부르지 못했습니다: ${m.error}`, true);
    draw(); return false;
  }
  const c = audio(), buffer = c.createBuffer(1, m.audio.length, m.report.sr);
  buffer.copyToChannel(m.audio, 0);
  sung = { buffer, phrases: m.report.phrases, line: m.report.line, pcm: m.audio };
  dirty = false;
  $("feelLine").textContent = feelText(m.report.line); $("feelLine").title = m.report.line;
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
  $("play").innerHTML = ICON.pause; $("play").setAttribute("aria-label", "일시정지"); tick();
}
function pause() {
  wantPlay = false;
  if (!playing) return;
  playing = false; try { source.stop(); } catch (e) { /* ended */ }
  $("play").innerHTML = ICON.play; $("play").setAttribute("aria-label", "재생"); draw();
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

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const toneName = (t) => NAMES[((t % 12) + 12) % 12] + (Math.floor(t / 12) - 1);
let hoverTone = null, hoverExpr = null;

function drawGrid(g, w, top, bottom) { // beat and bar lines shared by the three time-aligned canvases
  const first = Math.floor(($("rollWrap").scrollLeft) / ppb), last = Math.ceil(($("rollWrap").scrollLeft + w) / ppb);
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
  g.font = "500 12px system-ui, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif";
  for (const n of proj.notes) { // notes
    const x = xOf(n.start), y = yOf(n.tone), nw = n.len * ppb;
    if (x + nw < KEYS || x > w || y + KEY_H < RULER || y > h) continue;
    const sel = selected.has(n.id), bad = n.id === badNote;
    g.fillStyle = bad ? css("--bad") : sel ? css("--noteSel") : css("--note");
    g.beginPath(); g.roundRect(x + 0.5, y + 1.5, Math.max(3, nw - 1.5), KEY_H - 3, 4); g.fill();
    g.strokeStyle = bad ? css("--bad") : sel ? css("--noteSelEdge") : css("--noteEdge"); g.stroke();
    if (nw > 14) { g.fillStyle = "#ffffff55"; g.fillRect(x + nw - 4, y + 5, 1.5, KEY_H - 10); } // the edge that lengthens
    g.save(); g.beginPath(); g.rect(Math.max(x, KEYS), y, nw - 6, KEY_H); g.clip();
    g.fillStyle = sel ? css("--noteSelText") : css("--noteText"); g.fillText(n.lyric, x + 6, y + KEY_H / 2 + 0.5); g.restore();
  }
  if (!proj.notes.length) {
    g.fillStyle = css("--muted"); g.font = "14px system-ui, sans-serif"; g.textAlign = "center";
    g.fillText("펜(2)으로 드래그해서 음표를 그리고, 더블클릭해 가사를 적으세요. 파일 메뉴에서 MIDI·UST·USTX도 열 수 있습니다.", KEYS + (w - KEYS) / 2, RULER + (h - RULER) / 2);
    g.textAlign = "left";
  }
  if ($("showPitch").checked && sung && !dirty) { // the pitch the engine sang
    g.strokeStyle = css("--pitch"); g.lineWidth = 1.6; g.lineJoin = "round"; g.beginPath();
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
    g.fillStyle = tone === hoverTone ? css("--accent2") : black ? css("--key-black") : css("--key-white");
    g.fillRect(0, y, KEYS, KEY_H);
    g.strokeStyle = css("--key-edge"); g.beginPath(); g.moveTo(0, y + KEY_H + 0.5); g.lineTo(KEYS, y + KEY_H + 0.5); g.stroke();
    if (tone % 12 === 0 || tone === hoverTone) { g.fillStyle = tone === hoverTone ? "#fff" : css("--key-label"); g.fillText(toneName(tone), KEYS - 30, y + KEY_H / 2); }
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
  g.save(); g.translate(0, 0); drawGrid(g, w, 0, h); g.restore();
  g.font = "11px ui-monospace, Menlo, Consolas, monospace";
  if (!sung || dirty) {
    g.fillStyle = css("--muted"); g.font = "11px system-ui, sans-serif";
    g.fillText(sung ? "음표가 바뀌었습니다. 다시 부르면 음소가 갱신됩니다." : "부르고 나면 엔진이 정한 음소와 길이가 여기에 보입니다.", KEYS + 8, h / 2);
  } else {
    let k = 0;
    for (const p of sung.phrases) for (const [name, t, d] of p.phonemes) {
      if (name === "SP") continue;
      const x = xOf(beatsOf(t)), pw = beatsOf(d) * ppb; k++;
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
function drawExpr() {
  if (!$("showExpr").checked) return;
  const [g, w, h] = fit($("expr")), L = LANES.find((l) => l.id === lane), map = proj.curves[lane] || {};
  const off = $("rollWrap").scrollLeft, x0 = (b) => b * ppb - off, yv = (v) => 8 + (1 - (v - L.min) / (L.max - L.min)) * (h - 16);
  g.clearRect(0, 0, w, h);
  g.save(); g.translate(-KEYS, 0); drawGrid(g, w + KEYS, 0, h); g.restore();
  g.strokeStyle = css("--bar"); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(0, Math.round(yv(0)) + 0.5); g.lineTo(w, Math.round(yv(0)) + 0.5); g.stroke(); g.setLineDash([]);
  const a = Math.max(0, Math.floor(off / ppb / STEP)), b = Math.ceil((off + w) / ppb / STEP);
  g.fillStyle = css("--accent"); g.globalAlpha = 0.35; // the drawn curve, filled from zero, with its line on top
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
    g.fillStyle = css("--text"); g.textAlign = "left";
    g.fillText(`${(hoverExpr.i * STEP / 4 + 1).toFixed(2)}마디 · ${v === undefined ? "곡선 없음" : (+v.toFixed(2)) + ""}`, Math.min(w - 150, x0(hoverExpr.i * STEP) + 8), h - 18);
  }
  const px = Math.round(x0(playhead)) + 0.5; g.strokeStyle = css("--playhead"); g.beginPath(); g.moveTo(px, 0); g.lineTo(px, h); g.stroke();
}
function drawOverview() { // the track lane: one part holding the whole song, like a part in a DAW's arrangement view
  const [g, w, h] = fit($("overview")), total = songBeats(), wrap = $("rollWrap"), sx = (b) => (b / total) * w;
  g.clearRect(0, 0, w, h); g.fillStyle = css("--white-row"); g.fillRect(0, 0, w, h);
  g.font = "10px system-ui, sans-serif"; g.textBaseline = "middle"; g.fillStyle = css("--panel"); g.fillRect(0, 0, w, 16);
  const barStep = Math.max(1, Math.ceil(total / 4 / (w / 48)));
  for (let bar = 0; bar * 4 < total; bar += barStep) {
    const x = Math.round(sx(bar * 4)) + 0.5;
    g.strokeStyle = css("--line2"); g.beginPath(); g.moveTo(x, 16); g.lineTo(x, h); g.stroke();
    g.fillStyle = css("--muted"); g.fillText(String(bar + 1), x + 3, 8);
  }
  g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(0, 16.5); g.lineTo(w, 16.5); g.stroke();
  const end = Math.max(4, ...proj.notes.map((n) => n.start + n.len)), pw = Math.max(40, sx(Math.ceil(end / 4) * 4));
  g.fillStyle = css("--part"); g.beginPath(); g.roundRect(1, 21, pw - 2, h - 25, 5); g.fill();
  g.strokeStyle = css("--note"); g.stroke();
  g.fillStyle = css("--note"); g.beginPath(); g.roundRect(1, 21, pw - 2, 15, [5, 5, 0, 0]); g.fill();
  g.fillStyle = "#fff"; g.font = "600 10px system-ui, sans-serif"; g.fillText("Toki", 7, 29);
  const tones = proj.notes.map((n) => n.tone), lo = Math.min(60, ...tones) - 2, hi = Math.max(72, ...tones) + 2;
  g.fillStyle = css("--text");
  for (const n of proj.notes) g.fillRect(sx(n.start), 40 + (1 - (n.tone - lo) / (hi - lo)) * (h - 50), Math.max(1.5, sx(n.len)), 2.5);
  g.strokeStyle = css("--accent2"); g.globalAlpha = 0.9; g.strokeRect(sx(wrap.scrollLeft / ppb) + 0.5, 17.5, sx((wrap.clientWidth - KEYS) / ppb), h - 18); g.globalAlpha = 1;
  g.strokeStyle = css("--playhead"); g.beginPath(); g.moveTo(Math.round(sx(playhead)) + 0.5, 0); g.lineTo(Math.round(sx(playhead)) + 0.5, h); g.stroke();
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
    const tone = p.y >= RULER && p.tone <= TOP && p.tone >= BOTTOM ? p.tone : null;
    if (tone !== hoverTone) { hoverTone = tone; draw(); }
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
$("roll").addEventListener("pointerleave", () => { if (hoverTone !== null) { hoverTone = null; draw(); } });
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
$("expr").addEventListener("pointermove", (e) => { hoverExpr = exprAt(e); if (exprDrag) exprPaint(hoverExpr, exprDrag.erase); else drawExpr(); });
$("expr").addEventListener("pointerleave", () => { hoverExpr = null; drawExpr(); });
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
const OPENABLE = /\.(ustx|ust|mid|midi|ya?ml|txt)$/i;
async function openFile(f) { // the engine reads the file with its own loaders; a file chosen early waits for it
  if (!f) return;
  if (!OPENABLE.test(f.name)) return status(`열 수 없는 파일입니다: ${f.name} (ustx, ust, mid, toki.yaml, txt만 열 수 있습니다)`, true);
  if (!worker) return status("이 브라우저에서는 엔진을 쓸 수 없어 파일을 열 수 없습니다. 최신 Chrome이나 Edge에서 열어 주세요.", true);
  status(engineReady ? `여는 중: ${f.name}` : `엔진 준비가 끝나면 엽니다: ${f.name}`); progress(true);
  const bytes = new Uint8Array(await f.arrayBuffer()), m = await call({ cmd: "load", name: f.name, bytes }, [bytes.buffer]);
  progress(null);
  if (m.error) return status(`열지 못했습니다: ${f.name} (${m.error})`, true);
  if (!m.project.notes.length) return status(`${f.name}에서 부를 음표를 찾지 못했습니다.`, true);
  remember(); pause(); proj.tempo = m.project.tempo; proj.notes = m.project.notes.map((n) => ({ ...n, id: nextId++ })); proj.curves = {};
  for (const [id, pts] of Object.entries(m.project.curves || {})) { const map = (proj.curves[id] = {}); for (const [b, v] of pts) map[Math.round(b / STEP)] = v; }
  selected = new Set(); playhead = 0; sung = null; changed(); $("rollWrap").scrollLeft = 0;
  const first = byTime()[0]; if (first) $("rollWrap").scrollTop = Math.max(0, (TOP - first.tone - 8) * KEY_H);
  $("trackName").textContent = f.name.replace(/\.[^.]+$/, "");
  status(`열었습니다: ${f.name} (음표 ${proj.notes.length}개, ${+proj.tempo.toFixed(2)} BPM). 되돌리기(Ctrl+Z)로 이전 상태로 돌아갈 수 있습니다.`);
}
$("file").addEventListener("change", () => { const f = $("file").files[0]; $("file").value = ""; openFile(f); });
$("open").onclick = () => $("file").click();
let dragDepth = 0; // a file dragged over the window: the whole editor is the drop target
window.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { e.preventDefault(); dragDepth++; document.body.classList.add("dropping"); } });
window.addEventListener("dragover", (e) => { if ([...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
window.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping"); openFile(e.dataTransfer.files[0]); });

// ---------------------------------------------------------------- menus, toolbar, keys
const MENUS = [
  ["파일", [["새로 만들기", "Ctrl+Alt+N", () => newProject(false)], ["예제 불러오기", "", () => newProject(true)], ["불러오기… (ustx, ust, mid, toki.yaml, txt)", "Ctrl+O", () => $("file").click()], null,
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
