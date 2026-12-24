// Toki Studio: a piano-roll editor laid out like OpenUtau, singing with the hinase-toki engine in a worker.
const $ = (id) => document.getElementById(id);
const colours = new Map(); // read once per theme: getComputedStyle on every shape is what made drawing slow
const css = (name) => { let c = colours.get(name); if (c === undefined) colours.set(name, (c = getComputedStyle(document.documentElement).getPropertyValue(name).trim())); return c; };

// ---------------------------------------------------------------- icons (drawn here, not taken from any other program)
const svg = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;
const ICON = {
  play: svg('<path d="M8 5.5v13l10.5-6.5z" class="fill"/>'), pause: svg('<path d="M8 5h3v14H8zM13 5h3v14h-3z" class="fill"/>'),
  wait: svg('<path d="M12 4a8 8 0 1 0 8 8" class="spin"/>'),
  stop: svg('<path d="M7 7h10v10H7z" class="fill"/>'), start: svg('<path d="M6.5 5.5v13"/><path d="M18 5.5v13L9 12z" class="fill"/>'),
  select: svg('<path d="M6 3.5l11.5 9.2-5.2.6 3 6.2-2.4 1.1-3-6.3L6 18z"/>'), pen: svg('<path d="M4 20l1.2-4.6L16.6 4l3.4 3.4L8.6 18.8zM14.5 6.1l3.4 3.4"/>'),
  eraser: svg('<path d="M9 19.5h11M4.5 14.8l9.6-9.6 5.2 5.2-8.9 8.9H8.2z"/><path d="M9.2 10.1l5.2 5.2"/>'), knife: svg('<path d="M4 20L20 4c1.4 3.6.3 7.1-3.2 9.4L10 18z"/>'),
  bend: svg('<path d="M3 15c3 0 3-7 6-7s3 9 6 9 3-6 6-6"/>'),
  open: svg('<path d="M3.5 7.5V18a1.5 1.5 0 0 0 1.5 1.5h14a1.5 1.5 0 0 0 1.5-1.5V9.5A1.5 1.5 0 0 0 19 8h-7l-2-2.5H5A1.5 1.5 0 0 0 3.5 7z"/><path d="M12 11v5.5M9.5 14l2.5 2.5 2.5-2.5"/>'),
  sing: svg('<path d="M9 18V6l11-2v12"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>'),
  save: svg('<path d="M12 4v10M8 10.5l4 4 4-4M5 19.5h14"/>'), loop: svg('<path d="M17 3.5l3 3-3 3M4 11.5v-2a3 3 0 0 1 3-3h13M7 20.5l-3-3 3-3M20 12.5v2a3 3 0 0 1-3 3H4"/>'),
  undo: svg('<path d="M8.5 5L4 9.5 8.5 14"/><path d="M4.5 9.5H14a5.5 5.5 0 0 1 0 11h-3"/>'), redo: svg('<path d="M15.5 5L20 9.5 15.5 14"/><path d="M19.5 9.5H10a5.5 5.5 0 0 0 0 11h3"/>'),
  take: svg('<path d="M20 12a8 8 0 1 1-2.6-5.9M20 3.5v4h-4"/>'),
};
document.querySelectorAll("[data-icon]").forEach((b) => b.insertAdjacentHTML("afterbegin", ICON[b.dataset.icon]));

// ---------------------------------------------------------------- geometry and state
const KEYS = 72, RULER = 24, TOP = 127, BOTTOM = 0; // every MIDI tone, C-1 (0) .. G9 (127)
const STEP = 1 / 32; // beats between two samples of an expression curve; joined by straight lines, neutral where nothing is drawn
const LANES = [ // neutral: what the lane does where nothing is drawn; kept: this voice does not follow it, so it is shown only where a file brought one
  { id: "pitch", abbr: "PITD", short: "피치", name: "피치 편차", unit: "cent", min: -1200, max: 1200, neutral: 0, digits: 0, low: "낮게", high: "높게" },
  { id: "dynamics", abbr: "DYN", short: "세기", name: "세기", unit: "dB", min: -12, max: 12, neutral: 0, digits: 1, low: "약하게", high: "세게" },
  { id: "breathiness", abbr: "BREC", short: "숨", name: "숨소리", unit: "dB", min: -12, max: 12, neutral: 0, digits: 1, low: "적게", high: "많이" },
  { id: "voicing", abbr: "VOIC", short: "유성", name: "유성음", unit: "dB", min: -12, max: 6, neutral: 0, digits: 1, low: "속삭임", high: "또렷하게" },
  { id: "tension", abbr: "TENC", short: "긴장", name: "긴장", unit: "", min: -5, max: 5, neutral: 0, digits: 1, low: "힘 빼기", high: "힘 주기" },
  { id: "gender", abbr: "GENC", short: "성별", name: "성별", unit: "", min: -1, max: 1, neutral: 0, digits: 2, low: "굵게", high: "가늘게", kept: true },
  { id: "velocity", abbr: "VELC", short: "자음", name: "자음 속도", unit: "배", min: 0.5, max: 2, neutral: 1, digits: 2, log: true, low: "길게", high: "짧게", kept: true },
  { id: "expr", abbr: "EXPR", short: "억양", name: "억양", unit: "", min: -1, max: 0, neutral: 0, digits: 2, low: "평평하게", high: "그대로" },
  { id: "roughness", abbr: "ROUGH", short: "거침", name: "거칠기", unit: "", min: 0, max: 1, neutral: 0, digits: 2, low: "맑게", high: "거칠게" },
];
const LANE = Object.fromEntries(LANES.map((l) => [l.id, l]));
const ROUGH_TYPES = [["breathy", "숨소리"], ["hoarse", "허스키"], ["fry", "프라이"], ["growl", "그로울"], ["shout", "샤우트"], ["scream", "스크림"]];
const PROPS = [ // what one note can carry; empty: as the voice and the manner decide
  { k: "vib", name: "비브라토 크기", unit: "반음", min: 0, max: 2, step: 0.05, main: true, tip: "0: 비브라토 없음" },
  { k: "vib_rate", name: "비브라토 속도", unit: "Hz", min: 2, max: 12, step: 0.1, main: true, tip: "보통 5–6 Hz" },
  { k: "vib_delay", name: "비브라토 시작", unit: "초 뒤", min: 0, max: 10, step: 0.05, main: true },
  { k: "cents", name: "음정 보정", unit: "cent", min: -200, max: 200, step: 1, main: true, tip: "100 cent = 반음" },
  { k: "dyn", name: "세기", unit: "dB", min: -24, max: 12, step: 0.5, main: true },
  { k: "br", name: "숨소리", unit: "dB", min: -24, max: 24, step: 0.5, main: true },
  { k: "scoop", name: "올려 부르기", unit: "반음", min: 0, max: 6, step: 0.1, main: true },
  { k: "fall", name: "내려 끝내기", unit: "반음", min: 0, max: 12, step: 0.1, main: true },
  { k: "port", name: "음 연결 시간", unit: "초", min: 0, max: 1, step: 0.01 },
  { k: "vib_in", name: "비브라토 페이드 인", unit: "초", min: 0.01, max: 10, step: 0.05 },
  { k: "vib_out", name: "비브라토 페이드 아웃", unit: "초", min: 0.01, max: 10, step: 0.05 },
  { k: "flat", name: "음정 고정", unit: "0–1", min: 0, max: 1, step: 0.05 },
  { k: "expr", name: "억양", unit: "기본 1", min: 0, max: 1, step: 0.05 },
  { k: "voi", name: "유성음", unit: "dB", min: -60, max: 24, step: 0.5, tip: "−30: 속삭임, 0: 자동 속삭임 끔" },
  { k: "gen", name: "성별", unit: "−1–1", min: -1, max: 1, step: 0.05, kept: true },
  { k: "vel", name: "자음 속도", unit: "배", min: 0.25, max: 4, step: 0.05, kept: true },
  { k: "rough", name: "거칠기", unit: "0–1", min: 0, max: 1, step: 0.05 },
  { k: "tilt", name: "밝기", unit: "dB", min: -12, max: 12, step: 0.5 },
  { k: "ten", name: "긴장", unit: "", min: -10, max: 10, step: 0.5, tip: "−: 힘을 뺀 소리, +: 힘을 준 소리" },
  { k: "art", name: "첫 자음 강조", unit: "0–1", min: 0, max: 1, step: 0.05 },
];
const PROP = Object.fromEntries(PROPS.map((p) => [p.k, p]));
const OTHER_EXPR = { high: [-1000, 1000], center: [0, 100], vs: [0, 1], fit: [0, 1], rough_type: [1, 6] }; // kept from files, not in the dialog (rough_type has its own field)
const EXAMPLE = [["か", 69, 1], ["ぜ", 72, 1], ["が", 74, 1], ["ふ", 72, 0.5], ["く", 69, 1.5]];
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FEELS = { exact: "정확하게", plain: "기본", close: "가깝게", lead: "리드", rock: "록", bright: "밝게", sweet: "달콤하게", clear: "맑게", husky: "허스키", shout: "외치듯" };
const toneName = (t) => NAMES[((t % 12) + 12) % 12] + (Math.floor(t / 12) - 1);
function toneOf(text) { // "C#5", "db4" or a MIDI number; null when it is neither
  const m = /^([a-g])([#b♯♭]?)(-?\d)$/i.exec(text.trim()); if (/^\d+$/.test(text.trim())) return Math.min(127, Number(text));
  if (!m) return null;
  const t = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 }[m[1].toLowerCase()] + (/[#♯]/.test(m[2]) ? 1 : m[2] ? -1 : 0) + (Number(m[3]) + 1) * 12;
  return t >= BOTTOM && t <= TOP ? t : null;
}

const DEAD = { exact: ["vibrato", "whisper", "flat", "expr"] }; // what changes nothing one can hear in a manner (measured), said or left out there: exact sings straight and voices every vowel
const dead = (k) => (DEAD[proj.feel] || []).includes(k);

let KEY_H = 18, ppb = 80; // row height and beat width
const DEFAULT_FEEL = "exact"; // as the package sings where nobody names a manner
const emptyProject = () => ({ tempo: 120, sig: [4, 4], title: "", notes: [], curves: {}, feel: DEFAULT_FEEL, takes: {}, whisper: true, vibrato: true });
let proj = emptyProject();
let nextId = 1, tool = "pen", lane = "pitch", playhead = 0, lastTone = 69, editedAt = 0;
let selected = new Set(), badNotes = new Set(), undo = [], redo = [], clipboard = null;
let version = 0, curvesVersion = 0, notesVersion = 0; // count edits; notesVersion stands still while only the pitch curve changes
let hoverTone = null, hoverAt = null, hoverExpr = null, drag = null, exprDrag = null, phDrag = null, laneDrag = null, editing = null;
const dragging = () => !!(drag && drag.did) || !!exprDrag || !!phDrag || !!laneDrag || !!sliding;

// the grid: divisions of a beat, so a triplet is exact (n/3), not a rounded decimal
const snapDiv = () => Number($("snap").value); // 0: off
const gridStep = () => (snapDiv() ? 1 / snapDiv() : 0.25);
const tick = (b) => Math.round(b * 480) / 480;
const snapBy = (d, free = false) => (free || !snapDiv() ? tick(d) : Math.round(d * snapDiv()) / snapDiv()); // a distance
const snap = (b, free = false) => { if (free || !snapDiv()) return tick(b); const m = metreAt(b), x = m.at + snapBy(b - m.at); return m.end - b < Math.abs(x - b) ? m.end : Math.min(m.end, x); }; // a place: the grid begins anew where the metre changes
const minLen = () => (snapDiv() ? gridStep() : STEP);
// time: one tempo and metre from the start, and after it only where they change: tempos [[beat, BPM], ...], sigs [[bar, n, d], ...]
const rowsOf = new WeakMap(); // what a list of changes comes to, worked out once: a list is replaced, never written into
function rowsFor(list, head, make) { let r = rowsOf.get(list); if (!r || r.head !== head) { r = make(); r.head = head; rowsOf.set(list, r); } return r; }
const rowAt = (rows, x, k) => { let a = 0, b = rows.length - 1; while (a < b) { const m = (a + b + 1) >> 1; if (rows[m][k] <= x) a = m; else b = m - 1; } return rows[a]; };
const paces = (p) => rowsFor(p.tempos, p.tempo, () => { const out = [[0, 0, p.tempo]]; for (const [b, v] of p.tempos) { const [b0, s0, v0] = out[out.length - 1]; out.push([b, s0 + ((b - b0) * 60) / v0, v]); } return out; }); // [beat, its second, BPM from there]
const secs = (b, p = proj) => { if (!p.tempos) return (b * 60) / p.tempo; const [b0, s0, v] = rowAt(paces(p), b, 0); return s0 + ((b - b0) * 60) / v; }; // beat -> second; p: the project, or a take with the tempo it was sung at
const beatsAt = (s, p = proj) => { if (!p.tempos) return (s * p.tempo) / 60; const [b0, s0, v] = rowAt(paces(p), s, 1); return b0 + ((s - s0) * v) / 60; }; // and back
const lasts = (b, d) => (proj.tempos ? secs(b + d) - secs(b) : secs(d)); // the seconds d beats take from beat b on
const tempoAt = (b, p = proj) => (p.tempos ? rowAt(paces(p), b + 1e-6, 0)[2] : p.tempo);
const apart = (a, b, p = proj) => (p.tempos ? ((secs(b, p) - secs(a, p)) * p.tempo) / 60 : b - a); // from a to b in beats of the first tempo, which the engine parts phrases by
const metreRow = (bar, at, n, d) => ({ bar, at, n, d, len: (n * 4) / d, unit: 4 / d, end: Infinity });
const metres = () => { // the stretches of one metre: first bar (from 0) and beat, the beats of a bar and of a unit
  const s = proj.sig; if (!proj.sigs) return [metreRow(0, 0, s[0], s[1])];
  return rowsFor(proj.sigs, s.join(), () => { const out = [metreRow(0, 0, s[0], s[1])]; for (const [bar, n, d] of proj.sigs) { const m = out[out.length - 1]; m.end = m.at + (bar - m.bar) * m.len; out.push(metreRow(bar, m.end, n, d)); } return out; });
};
const metreAt = (b) => { const M = metres(); return M.length > 1 ? rowAt(M, b + 1e-6, "at") : M[0]; };
const barBeats = (b = 0) => metreAt(b).len;
const beatUnit = (b = 0) => metreAt(b).unit;
const barNo = (b) => { const m = metreAt(b); return m.bar + Math.floor((b - m.at) / m.len + 1e-6); }; // the bar a beat is in, from 0
const barStart = (i) => { const M = metres(), m = M.length > 1 ? rowAt(M, i, "bar") : M[0]; return m.at + (i - m.bar) * m.len; };
const barAfter = (b, near = 1e-6) => { const m = metreAt(b); return m.at + Math.ceil((b - m.at) / m.len - near) * m.len; }; // the first bar line from here on
let factsAt = -1, facts = null;
function song() { // what several drawings need of all the notes, worked out once per edit
  if (factsAt === version && facts) return facts;
  let end = 0, lo = Infinity, hi = -Infinity;
  for (const n of proj.notes) { if (n.start + n.len > end) end = n.start + n.len; if (n.tone < lo) lo = n.tone; if (n.tone > hi) hi = n.tone; }
  factsAt = version; return (facts = { end, lo, hi, beats: Math.max(64, Math.ceil((end + 16) / 4) * 4) });
}
const songBeats = () => song().beats;
const noteAt = (beat, tone) => { for (let i = proj.notes.length - 1; i >= 0; i--) { const n = proj.notes[i]; if (n.tone === tone && beat >= n.start && beat < n.start + n.len) return n; } return null; };
const byTime = () => [...proj.notes].sort((a, b) => a.start - b.start || a.id - b.id);
const byId = (id) => proj.notes.find((n) => n.id === id);
const position = (b) => { const bar = barNo(b); return `${bar + 1}마디 ${+((b - barStart(bar)) / beatUnit(b) + 1).toFixed(2)}박`; };

function progress(f) { // null hides the bar, a number in 0..1 fills it, true runs it without an end
  const bar = $("progress"); bar.hidden = f === null; bar.classList.toggle("busy", f === true);
  if (typeof f === "number") bar.firstElementChild.style.width = Math.round(f * 100) + "%";
}
function autoFeel(line) { const m = /^feel: (\w+)/.exec(line || ""); return m ? FEELS[m[1]] || m[1] : ""; } // the manner the engine chose for the song
function status(text, bad = false) { const s = $("statusText"); if (s.textContent !== text) { s.textContent = text; s.title = text; } s.classList.toggle("bad", bad); s.classList.remove("above"); }
const touchy = matchMedia("(pointer: coarse)").matches; // fingers: what is said about the mouse and the keys does not apply
let bannerKind = "";
function alertUser(kind, text, action = null, detail = "") { // what needs an answer stays in view until it is dealt with
  bannerKind = kind; $("bannerText").textContent = text; $("banner").hidden = false;
  $("bannerMore").hidden = !detail; $("bannerDetail").textContent = detail; $("bannerMore").open = false;
  const b = $("bannerAct"); b.hidden = !action; if (action) { b.textContent = action[0]; b.onclick = () => { clearAlert(kind); action[1](); }; }
  status(text, true); $("statusText").classList.add("above"); fitRoll(); // told once, not at both ends of the window
}
function clearAlert(kind) { if (!$("banner").hidden && (!kind || kind === bannerKind)) { if ($("statusText").textContent === $("bannerText").textContent) status(""); if ($("banner").contains(document.activeElement)) $("rollWrap").focus({ preventScroll: true }); $("banner").hidden = true; bannerKind = ""; fitRoll(); } }
$("bannerClose").onclick = () => { clearAlert(); $("rollWrap").focus(); };

// ---------------------------------------------------------------- project, undo, saving
const isObj = (x) => x && typeof x === "object" && !Array.isArray(x);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function cleanNote(n, id) {
  if (!isObj(n) || !Number.isFinite(n.start) || !Number.isFinite(n.len) || n.len <= 0 || n.start < 0 || n.start > 1e5 || n.len > 1e4) return null;
  if (!Number.isInteger(n.tone) || n.tone < BOTTOM || n.tone > TOP || typeof n.lyric !== "string") return null;
  const note = { id, start: n.start, len: n.len, tone: n.tone, lyric: n.lyric.replace(/\s+/g, "") || "あ" };
  if (Array.isArray(n.phonemes) && n.phonemes.length && n.phonemes.every((p) => typeof p === "string" && p)) note.phonemes = [...n.phonemes];
  if (Array.isArray(n.ph_len) && n.ph_len.some(Number.isFinite)) note.ph_len = n.ph_len.map((x) => (Number.isFinite(x) ? clamp(x, 0.005, 5) : null));
  if (isObj(n.expr)) {
    const e = {};
    for (const [k, v] of Object.entries(n.expr)) { const r = PROP[k] ? [PROP[k].min, PROP[k].max] : OTHER_EXPR[k]; if (r && Number.isFinite(v)) e[k] = clamp(v, r[0], r[1]); }
    if (Object.keys(e).length) note.expr = e;
  }
  return note;
}
function cleanProject(raw) { // a project from storage or a file, with anything unusable dropped
  const out = emptyProject();
  if (!isObj(raw)) return out;
  if (isObj(raw.backing) && typeof raw.backing.name === "string") {
    const b = raw.backing;
    out.backing = { name: b.name.slice(0, 200), offset: Number.isFinite(b.offset) ? clamp(b.offset, -600, 600) : 0, gain: Number.isFinite(b.gain) ? clamp(b.gain, 0, 1.5) : 0.8, muted: b.muted === true };
    if (typeof b.id === "string") out.backing.id = b.id.slice(0, 300);
  }
  if (Number.isFinite(raw.tempo) && raw.tempo > 0) out.tempo = clamp(raw.tempo, 10, 1000);
  if (Array.isArray(raw.sig) && Number.isInteger(raw.sig[0]) && raw.sig[0] >= 1 && raw.sig[0] <= 32 && [1, 2, 4, 8, 16, 32].includes(raw.sig[1])) out.sig = [raw.sig[0], raw.sig[1]];
  const changes = (list, key, ok) => { const m = new Map(); for (const x of Array.isArray(list) ? list : []) if (Array.isArray(x) && ok(x)) m.set(key(x[0]), x.slice(1)); return [...m].sort((a, b) => a[0] - b[0]); }; // two in one place: the later one
  const tempos = changes(raw.tempos, tick, ([b, v]) => Number.isFinite(b) && tick(b) > 0 && b <= 1e5 && Number.isFinite(v) && v > 0).map(([b, [v]]) => [b, clamp(v, 10, 1000)]); if (tempos.length) out.tempos = tempos;
  const sigs = changes(raw.sigs, Number, ([b, n, d]) => Number.isInteger(b) && b > 0 && b <= 1e5 && Number.isInteger(n) && n >= 1 && n <= 32 && [1, 2, 4, 8, 16, 32].includes(d)).map(([b, [n, d]]) => [b, n, d]); if (sigs.length) out.sigs = sigs;
  if (typeof raw.feel === "string" && (raw.feel === "" || FEELS[raw.feel])) out.feel = raw.feel;
  if (typeof raw.title === "string") out.title = raw.title.slice(0, 120);
  if (raw.whisper === false) out.whisper = false;
  if (raw.vibrato === false) out.vibrato = false;
  const seen = new Set();
  for (const n of Array.isArray(raw.notes) ? raw.notes : []) {
    const id = isObj(n) && Number.isInteger(n.id) && n.id > 0 && !seen.has(n.id) ? n.id : 0, note = cleanNote(n, id); if (!note) continue;
    if (id) seen.add(id); out.notes.push(note);
  }
  let top = 0; for (const id of seen) top = Math.max(top, id);
  for (const n of out.notes) if (!n.id) n.id = ++top;
  if (isObj(raw.takes)) for (const [id, seed] of Object.entries(raw.takes)) if (seen.has(+id) && Number.isInteger(seed) && seed >= 0 && seed < 2 ** 31) out.takes[id] = seed;
  if (isObj(raw.curves)) for (const [k, map] of Object.entries(raw.curves)) {
    const L = LANE[k]; if (!L || !isObj(map)) continue;
    const clean = {};
    for (const [i, v] of Object.entries(map)) {
      if (!Number.isInteger(+i) || +i < 0 || +i > 32e5 || !Number.isFinite(v)) continue;
      if (raw.v === 2) clean[+i] = clamp(v, L.min, L.max);
      else for (let j = 0; j < 4; j++) clean[4 * +i + j] = clamp(v, L.min, L.max); // before version 2: one value per eighth of a beat
    }
    if (Object.keys(clean).length) out.curves[k] = clean;
  }
  if (typeof raw.feel !== "string" && out.notes.length) { // a file names no manner: one that is shaped by hand is sung as it is written (the package's own rule)
    const own = out.notes.filter((n) => n.expr).length;
    if (Object.keys(out.curves).length || own >= Math.max(1, 0.2 * out.notes.length)) out.feel = "";
  }
  return out;
}
let curvesKept = -1, curvesText = "{}";
const curvesNow = () => { if (curvesKept !== curvesVersion) { curvesText = JSON.stringify(proj.curves); curvesKept = curvesVersion; } return curvesText; };
const stored = () => ({ v: 2, ...proj, nextId });
let whereKept = {}; // of this song: { handle: the file it was saved to, tracks: the file it came from where that holds more }; undo brings back the song's own
const mixer = new Map(); let songNo = 0; // the backing's level and mute, kept while it is away; which song this is, so a take of another is not drawn over it
function snapshot() { // one undo step: the notes, and the curves' text shared by every step that did not touch them
  const { curves, backing: b, ...head } = proj;
  return { head: JSON.stringify({ ...head, backing: b && { name: b.name, id: b.id, offset: b.offset } }), curves: curvesNow(), whereKept };
}
const same = (a, b) => a.head === b.head && a.curves === b.curves;
function restore(s) {
  const before = proj, raw = JSON.parse(s.head); whereKept = s.whereKept;
  proj = cleanProject({ v: 2, ...raw }); proj.curves = JSON.parse(s.curves); curvesVersion++; curvesText = s.curves; curvesKept = curvesVersion;
  if (before.backing) keepMixer(before.backing); if (proj.backing) Object.assign(proj.backing, mixer.get(tapeId(proj.backing))); // the mixer is not part of undo
  if (playing) pause();
  selected = new Set([...selected].filter((id) => byId(id)));
  syncHeader(); changed(); restoreBacking();
}
const keepMixer = (b) => { mixer.set(tapeId(b), { gain: b.gain, muted: b.muted }); };
let redoWas = [];
function remember(before = snapshot()) {
  undo.push(before); redoWas = redo; redo = [];
  let size = 0; const counted = new Set();
  for (let i = undo.length - 1; i >= 0; i--) {
    size += undo[i].head.length; if (!counted.has(undo[i].curves)) { counted.add(undo[i].curves); size += undo[i].curves.length; }
    if (size > 20e6 || undo.length - i > 200) { undo.splice(0, i + 1); break; } // at most 200 steps, about 40 MB
  }
  syncUndo();
}
function forget() { redo = redoWas; const s = undo.pop(); syncUndo(); return s; } // the last step came to nothing: it leaves no trace
function syncUndo() {
  const at = document.activeElement; $("undoBtn").disabled = !undo.length; $("redoBtn").disabled = !redo.length;
  if (at && at.disabled) (at === $("undoBtn") && redo.length ? $("redoBtn") : $("rollWrap")).focus({ preventScroll: true }); // the keys never fall to the page
}
let saveTimer = 0, saveBy = 0, otherTab = false, unsaved = false, dirty = false; // dirty: this tab has something the storage has not
window.addEventListener("storage", (e) => {
  if (e.key !== "toki-studio" || otherTab) return;
  otherTab = true; clearTimeout(saveTimer); saveTimer = 0;
  status("다른 탭에서 작업이 저장되었습니다. 이 탭의 자동 저장을 멈춥니다.", true);
});
function saveNow() {
  clearTimeout(saveTimer); saveTimer = 0; saveBy = 0;
  if (otherTab || !dirty) return;
  try { localStorage.setItem("toki-studio", JSON.stringify(stored())); dirty = false; if (unsaved) { unsaved = false; clearAlert("save"); } } catch (e) {
    if (!unsaved) alertUser("save", "브라우저 저장 공간이 부족해 자동 저장하지 못했습니다. 창을 닫기 전에 파일로 저장하세요.", ["작업 파일로 저장", () => exportProject("json")]);
    unsaved = true;
  }
}
function takeOver() { // this tab saves again: what the other tab saved is set aside first
  otherTab = false;
  try {
    const other = localStorage.getItem("toki-studio"); if (!other || other === JSON.stringify(stored())) return; localStorage.setItem("toki-studio-prev", other);
    alertUser("tab", "다른 탭에서 저장한 작업을 이 탭의 내용으로 덮어씁니다.", ["다른 탭의 작업 열기", previousProject]);
  } catch (e) { /* storage blocked */ }
}
function saveSoon() { // when editing pauses, at the latest after five seconds, never in the middle of a drag
  dirty = true; if (otherTab) takeOver();
  const now = performance.now(); if (!saveBy) saveBy = now + 5000;
  clearTimeout(saveTimer); saveTimer = setTimeout(() => (dragging() && performance.now() < saveBy + 25000 ? saveSoon() : saveNow()), Math.max(0, Math.min(800, saveBy - now)));
}
function keepPrevious() { // one step back from New, Example and Open, also after the page was closed
  if (!proj.notes.length || isExample()) return;
  try { localStorage.setItem("toki-studio-prev", JSON.stringify(stored())); } catch (e) { /* undo still has it for this visit */ }
}
const isExample = () => { let b = 0; const e = emptyProject(); return proj.notes.length === EXAMPLE.length && !Object.keys(proj.curves).length && !Object.keys(proj.takes).length && !proj.backing && !proj.tempos && !proj.sigs && ["tempo", "title", "feel", "whisper", "vibrato"].every((k) => proj[k] === e[k]) && proj.sig.join() === e.sig.join()
  && proj.notes.every((n, i) => { const at = b; b += EXAMPLE[i][2]; return n.start === at && n.lyric === EXAMPLE[i][0] && n.tone === EXAMPLE[i][1] && n.len === EXAMPLE[i][2] && !n.expr && !n.phonemes && !n.ph_len; }); };
function changed(what = "all") { // what: "pitch" when only the pitch curve changed, "curves" when another curve did, "all" otherwise
  version++; if (what !== "pitch") notesVersion++; if (what === "pitch" || what === "curves") curvesVersion++;
  badNotes = new Set();
  saveSoon();
  if (dragging()) return draw();
  if (bannerKind === "sing") clearAlert("sing");
  syncLoop(); $("emptyHint").hidden = proj.notes.length > 0; drawCoach();
  layout(); draw(); syncRender(); scheduleAuto(); checkSoon(); voiceAhead();
}
const FULL_STEPS = 40; // toki-1.6's recommended acoustic steps (toki.json): exports always use it
let unsavedConfig = null; // chosen in this visit where the browser keeps nothing
function readEngineConfig() {
  if (unsavedConfig) return { ...unsavedConfig };
  const d = { device: "auto", threads: Math.min(navigator.hardwareConcurrency || 4, 8), preview: 10, auto: true };
  try {
    const c = JSON.parse(localStorage.getItem("toki-engine") || "{}");
    if (isObj(c)) {
      if (["auto", "cpu", "gpu"].includes(c.device)) d.device = c.device; else delete c.preview; // from before the faster preview: its default moves along
      if (Number.isInteger(c.threads) && c.threads >= 1 && c.threads <= 16) d.threads = c.threads;
      if ([10, 20, 40].includes(c.preview)) d.preview = c.preview;
      if (typeof c.auto === "boolean") d.auto = c.auto;
    }
  } catch (e) { /* bad or blocked storage: defaults */ }
  return d;
}

// ---------------------------------------------------------------- engine worker
let worker = null, calls = new Map(), callId = 0, device = "cpu", readings = new Map(), phonemeNames = null;
let engineReady = false, engineFailed = "", voiceReady = false, voiceFailed = "";
let haveVoice = false, downloading = false, VOICE_MB = 574; // the eight graphs, fetched once, after the user first asks to hear something
let voiceUp = null, voiceUpDone = null; // resolves true when the engine can sing, false when it cannot
let up = null, upDone = null; // the same for reading and writing files, which needs no voice
const canSing = typeof WebAssembly === "object" && typeof WebAssembly.Suspending === "function";
function failCalls(text) { for (const f of calls.values()) f({ type: "result", error: text }); calls.clear(); }
const NO_BROWSER = "이 브라우저는 재생을 지원하지 않습니다. PC의 최신 Chrome이나 Edge에서 여세요.";
async function copyAddress() { try { await navigator.clipboard.writeText(location.href); status("주소를 복사했습니다."); } catch (e) { status(location.href); } }
function engineAlert() { // true when there is a problem, which is then shown with a way out
  if (!canSing) { alertUser("engine", NO_BROWSER, ["주소 복사", copyAddress]); return true; }
  if (engineFailed) { alertUser("engine", "엔진을 시작하지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요.", ["다시 시도", startEngine], engineFailed); return true; }
  if (voiceFailed) { alertUser("engine", "음성 데이터를 받지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요.", ["다시 시도", startEngine], voiceFailed); return true; }
  return false;
}
let engineTries = 0;
let mySet = ""; // this very version as the service worker keeps it: an engine started again after an update is still the one this page knows
function keepPage() { // for a visit without a connection
  const sw = navigator.serviceWorker?.controller; if (!sw) return; const c = new MessageChannel(); c.port1.onmessage = ({ data: r }) => { c.port1.close(); if (r && r.v === new URL(import.meta.url).searchParams.get("v")) mySet = r.set; }; sw.postMessage({ type: "keep" }, [c.port2]);
}
navigator.serviceWorker?.addEventListener("controllerchange", () => { if (engineReady) keepPage(); }); // an older worker did not keep it
function engineText(text, title = "") { const s = $("engineState"); s.textContent = text; s.title = title; }
function startEngine() {
  if (!voiceUpDone) voiceUp = new Promise((r) => { voiceUpDone = (ok) => { voiceUpDone = null; r(ok); }; }); // what already waits goes on waiting through a restart
  if (!canSing) { engineText("재생 미지원 브라우저"); progress(null); voiceUpDone?.(false); engineAlert(); return; }
  if (!upDone) up = new Promise((r) => { upDone = (ok) => { upDone = null; r(ok); }; });
  const fetching = downloading; if (/^(합성 중|내보내는 중|엔진 준비 중|음성 데이터 (받는|여는) 중|다음 구절을 합성)/.test($("statusText").textContent)) status(""); // what the engine before this one was doing
  const cfg = readEngineConfig(), kept = new URL(import.meta.url).searchParams.get("kept") || mySet, wheels = new URLSearchParams(location.search).get("wheels"); // honoured by the worker only on localhost
  if (worker) { worker.terminate(); failCalls("엔진을 다시 시작했습니다."); }
  if (playing) pause();
  engineReady = voiceReady = downloading = false; engineFailed = voiceFailed = ""; busy = false; job = null; again = null; sayBusy(); setPending(null); sung = null; clearAlert("engine");
  progress(true); engineText("엔진 준비 중…"); syncRender();
  worker = new Worker(`engine.mjs?v=21&device=${cfg.device}&threads=${cfg.threads}${kept ? "&kept=" + kept : ""}${wheels ? "&wheels=" + encodeURIComponent(wheels) : ""}`, { type: "module" });
  const me = worker;
  worker.onmessage = (e) => { if (me === worker) (HEAR[e.data.type] || (() => {}))(e.data); }; // not from an engine that was replaced
  worker.onerror = (e) => { if (me === worker) { e.preventDefault(); const why = e.message || "알 수 없는 오류"; HEAR.fatal({ text: why }); failCalls(engineFailed || why); } };
  if (fetching) fetchVoice(!asked); // the download ended with the engine before: it goes on where it was
}
const HEAR = {
  status(m) { if (busy) status(m.text); else engineText(m.text); },
  ready(m) {
    engineReady = true; upDone?.(true); keepPage(); // this page works
    if (m.threads === 1 && readEngineConfig().threads > 1) status("CPU 스레드를 하나만 쓸 수 있어 합성이 느립니다. 새로고침하거나 시크릿 창이 아닌 창에서 여세요.");
  },
  device(m) { device = m.device; }, // where most of the singing is worked out, after the trial
  restart() { // the graphics card hung in its trial: the engine starts over without it, and what was asked for goes on
    const j = job, p = pending; startEngine(); if (p) setPending(p); else if (j && j.intent !== "export" && !j.cancelled) again = j.intent; if (j && j.intent === "export") j.redo = true;
  },
  cached(m) { haveVoice = m.cached; if (m.total) VOICE_MB = Math.round(m.total / 1e6); },
  voice(m) {
    voiceReady = true; engineTries = 0; phonemeNames = new Set(m.info.phonemes || []); if (!busy && !downloading) progress(null);
    engineText(""); voiceUpDone?.(true);
    checkSoon();
    if (again) { const a = again; again = null; render(a); } else if (pending === "play") render("play"); else scheduleAuto();
  },
  voicefail(m) { if (!engineFailed) failed("voice", m.text, "음성 데이터 없음"); },
  fatal(m) { failed("engine", m.text, "엔진 오류"); },
  download(m) {
    downloading = m.got < m.total; if (!downloading) { haveVoice = true; if (job) job.began = performance.now(); }
    const mb = (x) => Math.round(x / 1e6); share = downloading ? m.got / m.total : 0; if (pending && !playing) $("playText").textContent = waitText(); progress(engineFailed || voiceFailed ? null : downloading ? m.got / m.total : busy || !voiceReady ? true : null);
    const text = downloading ? `음성 데이터 받는 중 ${mb(m.got)} / ${mb(m.total)} MB${once}${timeLeft(m)}` : "";
    if (busy ? job.intent !== "auto" : asked && !engineFailed && !voiceFailed) status(text || (busy ? "음성 데이터 여는 중…" : "음성 데이터를 받았습니다.")); else if (!engineFailed && !voiceFailed) engineText(text || (busy ? "합성 중" : "")); // unasked, it stays out of the way of what the editor says
    if (!downloading && !busy) scheduleAuto();
  },
  downloadfail(m) { downloading = false; if (busy || engineFailed || voiceFailed) return; progress(null); engineText(""); if (asked) voiceProblem(m.text, "play"); else noAhead = true; }, // while singing, the sing itself reports it
  unkept() { once = ""; const text = "브라우저 저장 공간이 부족하거나 막혀 있어 음성 데이터를 보관하지 못합니다. 다음에 열 때 다시 받습니다."; if ($("banner").hidden) alertUser("voice", text); else status(text); },
  nocache() { noAhead = true; downloading = false; if (!busy && voiceReady) progress(null); }, // nothing can be fetched ahead: each file comes when it is first needed
  opening(m) { if (busy && !downloading && job.intent !== "auto") status(`음성 데이터 여는 중 ${m.n}/${m.total}`); },
  segments(m) { if (job && m.id === job.id) { job.take.segments = m.segments; mark(job.take); job.state = m.segments.map(() => 0); drawRoll(); } },
  stage(m) {
    if (!job || m.id !== job.id) return;
    job.state[m.index] = 1; const n = job.state.length, k = job.state.filter((s) => s === 2).length + 1;
    if (m.kind === "plan") job.began = performance.now(); if (downloading) return drawRoll(); // the lengths and the pitch are worked out while the rest of the voice comes: the bar and the text stay the download's
    if (m.kind === "plan") { if (job.intent === "auto") engineText(`합성 중 ${k}/${n}`); else status(`${job.intent === "export" ? "내보내는 중 (최고 음질)" : "합성 중"} ${k}/${n}`); progress((k - 1) / n); }
    else progress((k - 0.7) / n);
    drawRoll();
  },
  phrase(m) {
    if (!job || m.id !== job.id) return;
    const t = job.take, i = m.phrase.index; job.state[i] = 2;
    if (m.phrase.fresh) { job.spent += performance.now() - job.began; job.made += m.audio.length / 44100; }
    t.phrases[i] = m.phrase; t.audio[i] = bufferOf(m.audio, 44100); for (let k = 0, p = t.peak; k < m.audio.length; k++) { const a = Math.abs(m.audio[k]); if (a > p) t.peak = p = a; }
    if (playing) feed(); else maybeStart();
    draw();
  },
  result(m) { const f = calls.get(m.id); calls.delete(m.id); if (f) f(m); },
};
function failed(kind, text, label) {
  if (kind === "engine" && text.includes("받지 못했습니다")) navigator.serviceWorker?.controller?.postMessage({ type: "doubt" }); // what is kept of the libraries may be damaged: the next start asks the network first
  if (engineTries++ === 0 && navigator.onLine !== false) { engineText("다시 연결하는 중…"); const me = worker; setTimeout(() => { if (me === worker) { const p = pending, a = again; startEngine(); if (p) setPending(p); again = a; } }, 2000); return; } // once by itself: most are a passing network fault
  if (kind === "engine") engineFailed = text; else voiceFailed = text;
  setPending(null); again = null; progress(null); engineText(label); voiceUpDone?.(false); if (kind === "engine") upDone?.(false); engineAlert(); syncRender();
}
function voiceProblem(text, intent) { alertUser("sing", "음성 데이터를 받는 중 연결이 끊겼습니다. 다시 시도하면 이어서 받습니다.", ["다시 시도", () => (intent === "export" ? exportWav() : render(intent))], text); }
function call(msg, transfer = []) {
  if (!worker) return Promise.resolve({ type: "result", error: NO_BROWSER });
  return new Promise((resolve) => { const id = ++callId; calls.set(id, resolve); worker.postMessage({ ...msg, id }, transfer); });
}
let share = 0, pace = null; // how much of the voice is here; when and where its download was first looked at
const waitText = () => (downloading && share ? `받는 중 ${Math.floor(share * 100)}%` : "준비 중");
function timeLeft(m) { // once the pace can be told
  const now = performance.now(); if (!downloading) { pace = null; return ""; } if (!pace || m.got < pace.got) pace = { at: now, got: m.got };
  const took = now - pace.at, min = took > 4000 && m.got > pace.got ? ((m.total - m.got) * took) / (m.got - pace.got) / 60000 : 0; return !min ? "" : min < 1 ? ", 1분 미만 남음" : `, 약 ${Math.ceil(min)}분 남음`;
}
// ---- a page that died while it sang, from too little memory above all: the next visit says so, and does not walk into the same again by itself
let died = false; // until something is asked for
const SINGING = "toki-singing", singer = String(Math.random()).slice(2);
function sayBusy() { // while the voice works, a mark stands in the storage; a page that is closed or put away takes it with it
  try { if (busy && !document.hidden) localStorage.setItem(SINGING, singer); else if (localStorage.getItem(SINGING) === singer) localStorage.removeItem(SINGING); } catch (e) { /* storage blocked */ }
  if (busy && !letGo && navigator.locks) { const over = new Promise((r) => { letGo = r; }); navigator.locks.request(SINGING, { mode: "shared" }, () => over).catch(() => {}); } else if (!busy && letGo) { letGo(); letGo = null; }
}
let letGo = null; // ends the lock that another tab can see: a tab that still sings has not died
async function afterDeath() {
  try { if (!localStorage.getItem(SINGING)) return; const l = navigator.locks ? await navigator.locks.query() : { held: [] }; if (l.held.some((x) => x.name === SINGING)) return; localStorage.removeItem(SINGING); } catch (e) { return; }
  died = true; alertUser("died", "합성하던 중에 페이지가 꺼졌습니다. 메모리가 부족했을 수 있으니 다른 탭과 앱을 닫고 재생하세요. 작업은 저장되어 있습니다.");
}
window.addEventListener("pagehide", () => { try { if (localStorage.getItem(SINGING) === singer) localStorage.removeItem(SINGING); } catch (e) { /* storage blocked */ } });
let once = " (처음 한 번)"; // not said where the browser cannot keep the voice
let asked = false, noAhead = false; // whether the user has asked to hear something; whether fetching ahead of that has failed
function voiceAhead() { // someone who writes a song will want to hear it: the voice comes while they write
  if (haveVoice || downloading || noAhead || !canSing || !proj.notes.length || isExample() || navigator.connection?.saveData || navigator.connection?.type === "cellular") return; fetchVoice(true);
}
function fetchVoice(ahead = false) { // the download overlaps the engine's own start
  if (!ahead) { asked = true; if (died) { died = false; clearAlert("died"); } }
  if (haveVoice || downloading || !worker || engineFailed || voiceFailed) return;
  downloading = true; worker.postMessage({ cmd: "prefetch" });
  if (navigator.userAgentData && navigator.storage?.persist) navigator.storage.persist().catch(() => {}); // Chromium grants it silently; elsewhere it would ask
}

// ---- what is sent, and whether a take still says what the project says
function curvePoints(map, L) { // the samples as points: neutral just before and after each drawn stretch
  const idx = Object.keys(map).map(Number).sort((a, b) => a - b), pts = [];
  for (let k = 0; k < idx.length; k++) {
    const i = idx[k], first = k === 0 || idx[k - 1] !== i - 1, last = k === idx.length - 1 || idx[k + 1] !== i + 1;
    if (first && i > 0 && !(k > 0 && idx[k - 1] === i - 2)) pts.push([(i - 1) * STEP, L.neutral]);
    if (first || last || map[i - 1] !== map[i] || map[i + 1] !== map[i]) pts.push([i * STEP, map[i]]);
    if (last) pts.push([(i + 1) * STEP, L.neutral]);
  }
  return pts;
}
function engineProject(steps = FULL_STEPS, withPitch = true) {
  const curves = {};
  for (const L of LANES) { const map = proj.curves[L.id]; if (!map || (L.id === "pitch" && !withPitch)) continue; const pts = curvePoints(map, L); if (pts.length) curves[L.id] = pts; }
  return { tempo: proj.tempo, tempos: proj.tempos, sig: proj.sig, sigs: proj.sigs, notes: proj.notes, curves, feel: proj.feel, takes: proj.takes, whisper: proj.whisper, vibrato: proj.vibrato, steps };
}
const keyCache = { full: "", fullAt: -1, notes: "", notesAt: -1 };
function keyNow() { if (keyCache.fullAt !== version) { const p = engineProject(0); delete p.sig; delete p.sigs; keyCache.full = JSON.stringify(p); keyCache.fullAt = version; } return keyCache.full; }
function notesKey() { if (keyCache.notesAt !== notesVersion) { const p = engineProject(0, false); delete p.sig; delete p.sigs; keyCache.notes = JSON.stringify(p); keyCache.notesAt = notesVersion; } return keyCache.notes; }
function current(t) { // the take is of the project as it stands (also after an undo back to it)
  if (!t) return false; if (t.seen !== version) { if (dragging()) return false; t.seen = version; t.ok = t.key === keyNow(); } return t.ok;
}
function sameNotes(t) { // everything but the pitch curve is as it was sung: its pitch line still holds, with the curve added
  if (!t) return false; if (t.seenNotes !== notesVersion) { if (drag && drag.did && drag.kind !== "bend") return false; t.seenNotes = notesVersion; t.okNotes = t.key2 === notesKey(); } return t.okNotes;
}
// ---- each phrase of a take on its own: an edit makes only the phrases around it out of date
let srcAt = -1, srcNow = null;
const source = () => { if (srcAt !== version) { srcNow = JSON.parse(keyNow()); srcAt = version; } return srcNow; };
function lineAt(P, b, neutral) { // the value at a beat of points joined by straight lines
  if (!P || !P.length || b <= P[0][0] || b >= P[P.length - 1][0]) return neutral;
  let k = 0; while (P[k + 1][0] < b) k++; const [b0, v0] = P[k], [b1, v1] = P[k + 1]; return b1 > b0 ? v0 + ((v1 - v0) * (b - b0)) / (b1 - b0) : v1;
}
function partKey(src, a, b) { // all that bears on what is sung between two beats, with the notes near enough to join it
  const notes = src.notes.filter((n) => apart(b, n.start, src) < 1 && apart(n.start + n.len, a, src) < 1).sort((x, y) => x.start - y.start), seed = notes.filter((n) => n.start > a - 0.01 && n.start < b).map((n) => src.takes[n.id]).find((x) => x) || 0;
  const curves = Object.entries(src.curves).filter(([k]) => k !== "pitch").map(([k, P]) => [k, +lineAt(P, a, LANE[k].neutral).toFixed(4), +lineAt(P, b, LANE[k].neutral).toFixed(4), P.filter((p) => p[0] > a && p[0] < b)]).filter((c) => c[1] !== LANE[c[0]].neutral || c[2] !== LANE[c[0]].neutral || c[3].length);
  const lo = Math.min(a, ...notes.map((n) => n.start)), hi = Math.max(b, ...notes.map((n) => n.start + n.len)), tempo = src.tempos ? [src.tempo, tempoAt(lo, src), src.tempos.filter(([x]) => x > lo + 1e-6 && x < hi - 1e-6)] : src.tempo; // the changes among them, not those elsewhere
  return JSON.stringify([tempo, src.feel, src.whisper, src.vibrato, seed, notes.map((n) => [n.start, n.len, n.tone, n.lyric, n.phonemes, n.ph_len, n.expr]), curves]);
}
const takeBeat = (t, s) => beatsAt(s - t.lead, t); // a second of a take -> the beat it was sung for
const spanOf = (t, s) => [takeBeat(t, s.start), takeBeat(t, s.end)];
function mark(t) { t.marks = t.segments.map((s) => partKey(t.src, ...spanOf(t, s))); t.oksAt = -1; }
function holds(t, i) { // phrase i of the take still says what the score says there
  if (!t || !t.marks || t.marks[i] === undefined) return false;
  if (dragging() && !(drag && drag.kind === "bend")) { // under a drag: as before it, but for the phrases near what moves
    const [a, b] = spanOf(t, t.segments[i]), moving = laneDrag || exprDrag ? [] : drag && drag.note ? [drag.note] : phDrag ? [phDrag.note] : selectedNotes();
    return !!(t.oks && t.oks[i]) && !moving.some((n) => apart(b, n.start) < 1 && apart(n.start + n.len, a) < 1);
  }
  if (t.oksAt !== notesVersion) { const src = source(); t.oks = t.marks.map((m, k) => m === partKey(src, ...spanOf(t, t.segments[k]))); t.oksAt = notesVersion; }
  return t.oks[i];
}
const timing = () => JSON.stringify([proj.tempo, proj.tempos, proj.notes.map((n) => [n.id, n.start, n.len])]); // where phrases are parted depends on this alone
const previewSteps = () => readEngineConfig().preview;
const fresh = () => current(sung) && sung.steps >= previewSteps();

// ---- lyrics the voice cannot read, known before singing
let checkTimer = 0;
const readingOf = (n) => (n.phonemes ? n.phonemes : readings.get(n.lyric)); // undefined: not known yet; null: cannot be sung
const unread = (n) => !n.phonemes && readings.get(n.lyric) === null;
function checkSoon() { clearTimeout(checkTimer); if (voiceReady) checkTimer = setTimeout(checkLyrics, 250); }
async function checkLyrics(extra = []) {
  if (!voiceReady) return;
  const ask = [...new Set([...proj.notes.map((n) => n.lyric), ...extra])].filter((t) => t && !readings.has(t)); if (!ask.length) return;
  const m = await call({ cmd: "check", lyrics: ask }); if (m.error || !m.result) return;
  if (readings.size > 5000) readings.clear();
  for (const [t, r] of Object.entries(m.result)) readings.set(t, r);
  placeLyric(); draw();
}
const WHY_UNREAD = (t) => (/^[っッ]+$/.test(t) ? `"${t}"는 단독으로 부를 수 없습니다. 앞 음표에 붙여 적으세요 (예: かっ).` : HAS_KANJI.test(t) ? `한자는 읽을 수 없습니다 (${t}). 가나나 한글로 바꾸거나 ${t}(읽는 법)처럼 괄호를 붙이세요.` : `읽을 수 없는 가사입니다 (${t}). 가나, 한글 발음, 로마자로 적으세요.`);

// ---------------------------------------------------------------- singing
let sung = null; // the last whole take: { key, steps, lead, tempo, segments, phrases, buffer, pcm, line, auto, whispered }
let job = null, busy = false, again = null; // job: the sing under way { id, intent, take, state per phrase, ... }; again: what to do once it has stopped
let pending = null; // "play": armed, starts as soon as the phrase at the playhead is sung
let autoTimer = 0, autoFailed = "";
function setPending(p) {
  pending = p; const b = $("play");
  if (!playing) { b.classList.toggle("armed", !!p); $("playIcon").innerHTML = p ? ICON.wait : ICON.play; $("playText").textContent = p ? waitText() : "재생"; }
  drawCoach();
}
function syncRender() {
  const b = $("render"), stale = proj.notes.length > 0 && !fresh();
  b.classList.toggle("stale", stale && !busy); $("renderText").textContent = !busy ? "합성" : exporting ? "내보내기 중지" : "합성 중지"; document.body.classList.toggle("singing", busy && !!job && job.intent !== "auto");
  b.title = busy ? $("renderText").textContent : "바뀐 구절 합성 (Ctrl+Enter)";
  $("export").lastElementChild.textContent = exporting ? "내보내는 중" : "내보내기"; $("export").setAttribute("aria-busy", String(exporting > 0)); drawCoach();
  $("backAlign").disabled = !(proj.backing && backing);
}
let exporting = 0;
async function whileExporting(f) { exporting++; syncRender(); try { return await f(); } finally { exporting--; syncRender(); } } // the button that was pressed tells of it
function scheduleAuto() { // like OpenUtau's pre-render: when editing pauses, the changed phrases are sung ahead
  clearTimeout(autoTimer);
  if (!readEngineConfig().auto || died) return;
  autoTimer = setTimeout(() => {
    if (dragging() || editing !== null || $("dlg").open || $("welcome").open || playing) return scheduleAuto();
    if (busy && job.intent !== "export" && !job.cancelled && job.key !== keyNow()) return cancelJob(pending === "play" ? "play" : job.intent === "render" ? "render" : "auto"); // it sings what no longer stands; the phrases already done are kept
    render("auto");
  }, 600);
}
function cancelJob(then = null) { if (!job) return; again = then; if (!job.cancelled) { job.cancelled = true; worker.postMessage({ cmd: "cancel", id: job.id }); } }
function focusSing() { if (job) worker.postMessage({ cmd: "focus", at: job.take.lead + secs(startAt()) }); }
function noNotes() { status("음표가 없습니다. 먼저 음표를 그리거나 가사로 만드세요."); const h = $("emptyHint"); h.classList.add("point"); setTimeout(() => h.classList.remove("point"), 1500); } // and where to begin lights up
async function render(intent = "render") {
  if (intent === "play") setPending("play"); // pause(), Stop, New and Open clear it: the play is cancellable until it starts
  const quiet = intent === "auto";
  if (!proj.notes.length) { setPending(null); if (!quiet) noNotes(); return; }
  if (quiet) {
    if (!voiceReady || !haveVoice || busy || fresh() || autoFailed === keyNow()) return;
    if (proj.notes.some(unread)) return; // it would only fail: the red notes already say why
  }
  if (engineFailed || voiceFailed || !canSing) { setPending(null); engineAlert(); return; }
  const bad = byTime().filter(unread);
  if (bad.length) { setPending(null); return cannotRead(bad); }
  if (!quiet) fetchVoice();
  if (busy) {
    if (job.cancelled) { again = intent; return; }
    if (job.intent === "export") { status("내보내는 중입니다."); if (intent === "play") maybeStart(); return; }
    if (job.key !== keyNow()) return cancelJob(intent);
    if (job.intent === "auto") { job.intent = intent; engineText(""); syncRender(); } // the same song is already under way
    if (intent === "play") { focusSing(); maybeStart(); }
    return;
  }
  if (!voiceReady) { if (intent !== "play") again = intent; if (!downloading) status("엔진 준비 중…"); return; }
  await sing(intent);
}
function cannotRead(bad, scroll = true) {
  badNotes = new Set(bad.map((n) => n.id)); if (scroll) reveal(bad[0]);
  alertUser("sing", WHY_UNREAD(bad[0].lyric) + (bad.length > 1 ? ` (빨간 음표 ${bad.length}개)` : ""), bad.length > 1 && HAS_KANJI.test(bad[0].lyric) ? ["한자 읽는 법 적기", () => { selected = new Set(); lyricsDialog(); }] : ["가사 고치기", () => { const n = byId(bad[0].id); if (n) editLyric(n); }]); draw();
}
async function sing(intent) { // resolves to the whole take, or null
  clearTimeout(autoTimer);
  const steps = intent === "export" ? FULL_STEPS : previewSteps(), project = engineProject(steps), key = keyNow(), me = worker, began = performance.now();
  const take = { key, key2: notesKey(), steps, lead: 60 / proj.tempo, tempo: proj.tempo, tempos: proj.tempos, segments: [], phrases: [], audio: [], peak: 0, buffer: null, whispered: new Set(), src: JSON.parse(key), when: timing(), no: songNo };
  busy = true; sayBusy(); let done; const mine = (job = { id: callId + 1, key, intent, take, state: [], spent: 0, made: 0, began, cancelled: false });
  mine.ended = new Promise((r) => { done = r; });
  if (intent === "auto") engineText("합성 중"); else if (!downloading) status(intent === "export" ? "내보내는 중 (최고 음질)" : "합성 중");
  progress(true); syncRender();
  const m = await call({ cmd: "sing", project, focus: take.lead + secs(startAt()) });
  if (me !== worker) { // the engine was restarted meanwhile: startEngine has reset everything
    done(); if (mine.redo) return fullTake(take.no);
    if (mine.intent === "export") alertUser("file", "엔진이 다시 시작되어 내보내기가 중단되었습니다.", ["다시 내보내기", exportWav]); else if (mine.intent === "render" && again !== "render") status("엔진이 다시 시작되어 합성이 중단되었습니다.");
    return null;
  }
  busy = false; job = null; sayBusy(); progress(null); engineText(""); intent = mine.intent;
  const next = again === "play" && pending !== "play" ? "auto" : again; again = null; let ok = null;
  if (m.cancelled) { if (!next && intent !== "auto") status(mine.quietStop || "합성을 중지했습니다."); else if (next === "auto" && intent !== "auto" && /^(합성 중|음성 데이터 여는 중|다음 구절을 합성)/.test($("statusText").textContent)) status(""); }
  else if (m.error) singFailed(m, intent, key);
  else {
    const r = m.report; haveVoice = true; autoFailed = "";
    Object.assign(take, { buffer: bufferOf(m.audio, r.sr), pcm: m.audio, line: r.line, auto: r.auto, whispered: new Set(r.whispered), dropped: r.dropped, lead: r.lead, audio: [] });
    sung = ok = take; clearAlert("sing");
    syncFeel();
    badNotes = new Set((r.dropped || []).filter((id) => byId(id)));
    const took = (performance.now() - began) / 1000;
    if (badNotes.size) status(`시작 위치가 겹친 음표 ${badNotes.size}개(빨간색)를 제외하고 합성했습니다.`, true);
    else if (intent !== "auto") status(`합성 완료 (${took < 10 ? took.toFixed(1) : took.toFixed(0)}초)`);
  }
  done(); syncRender(); draw();
  if (next) { setTimeout(() => render(next), 0); return ok; }
  if (pending === "play") { if (fresh() || (ok && current(ok))) maybeStart(); else if (ok) setTimeout(() => render("play"), 0); } // edited while it sang: sing the changed phrases, then play
  else if (!fresh()) scheduleAuto();
  return ok;
}
function singFailed(m, intent, key) {
  autoFailed = key; if (intent !== "auto" || pending) setPending(null);
  const bad = byTime().filter((n) => (m.notes || []).includes(n.id));
  if (m.error === "unread" || (bad.length && bad.some((n) => !n.phonemes))) {
    for (const n of bad) if (!n.phonemes) readings.set(n.lyric, null);
    if (intent === "auto") { badNotes = new Set(bad.map((n) => n.id)); status(WHY_UNREAD(bad[0].lyric), true); } else cannotRead(bad);
  } else if (/목소리 파일을/.test(m.error)) voiceProblem(m.error, intent === "auto" ? "render" : intent);
  else if (bad.length) { badNotes = new Set(bad.map((n) => n.id)); if (intent !== "auto") reveal(bad[0]); alertUser("sing", `"${bad[0].lyric}"의 음소를 읽을 수 없습니다. 빨간 음표의 음소를 확인하세요.`, null, m.error); }
  else if (/memory|out of bounds|allocation/i.test(m.error + m.detail)) alertUser("sing", "메모리가 부족합니다. 다른 탭을 닫고 엔진을 다시 시작하세요.", ["엔진 다시 시작", startEngine], m.detail || m.error);
  else if (intent === "auto") status("합성하지 못했습니다. 재생을 누르면 다시 시도합니다.", true);
  else alertUser("sing", "합성하지 못했습니다.", ["다시 시도", () => (intent === "export" ? exportWav() : render(intent))], m.detail || m.error);
}
async function fullTake(no = songNo) { // the song at full quality, as it stands now; edits made meanwhile do not disturb it
  if (!proj.notes.length) { noNotes(); return null; }
  if (current(sung) && sung.steps >= FULL_STEPS) return sung;
  if (engineAlert()) return null;
  const bad = byTime().filter(unread); if (bad.length) { cannotRead(bad); return null; }
  fetchVoice();
  if (!voiceReady) { status("엔진 준비 중…"); if (!(await voiceUp)) return null; }
  const stop = stops; while (busy) { if (job.intent === "export" && !job.cancelled) { status("이미 내보내는 중입니다."); return null; } const j = job; cancelJob(null); j.quietStop = "내보내는 중 (최고 음질)"; await j.ended; }
  if (stop !== stops) { status("합성을 중지했습니다."); return null; } // stopped again while it waited
  if (no !== songNo) { status("다른 곡을 열어 내보내기를 중단했습니다."); return null; }
  return sing("export");
}

// ---------------------------------------------------------------- audio
let ctx = null, gain = null, bgain = null, playing = false, startedAt = 0, startedT = 0, raf = 0;
let nodes = [], playTake = null, fed = new Set(), playFrom = 0, playEnd = Infinity, playLoop = null, stalled = false, follow = true;
let clock = { lead: 0, tempo: 120 }; // how the playing audio's seconds map to beats
const loop = { on: false, a: 0, b: 0 }; // the ruler's loop region, in beats
const bufferOf = (pcm, sr) => { const b = new AudioBuffer({ length: Math.max(1, pcm.length), numberOfChannels: 1, sampleRate: sr }); b.copyToChannel(pcm, 0); return b; };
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
const PAD = 0.3; // silence around each phrase's own audio (s)
function frontier(t, from) { // the take is sung from here up to this time (s) without a gap
  if (t.buffer) return Infinity;
  if (!t.segments.length) return from;
  for (let i = 0; i < t.segments.length; i++) if (t.segments[i].end > from && !t.audio[i]) return t.segments[i].start - PAD;
  return Infinity;
}
function takeToPlay() { return current(sung) && sung.steps >= previewSteps() ? sung : job && current(job.take) ? job.take : current(sung) ? sung : null; }
function maybeStart() { // an armed play begins as soon as what it needs is sung
  if (pending !== "play" || playing) return;
  const t = takeToPlay(); if (!t) return;
  const from = t.lead + secs(startAt()), f = frontier(t, from); if (f - from < 0.35) return;
  if (stalled && f !== Infinity && job && job.made) { // after running dry once, wait until the rest will keep ahead
    let left = 0; t.segments.forEach((s, i) => { if (s.end > from && !t.audio[i]) left += s.end - s.start; });
    if (((left * job.spent) / 1000 / job.made) > (f - from) * 0.9) return;
  }
  startPlayback(playSpan, !stalled);
}
let playSpan = null; // { a, b } in beats: play just this once
let playFloor = 0; // the playhead waits here while the consonant before it sounds
let rewind = false; // play was pressed at the end: it begins at the start, but the playhead stays, where the next note goes, until the sound does
const startAt = () => (rewind ? 0 : playhead);
function play() {
  if (playing) return pause();
  if (pending === "play") { setPending(null); status("재생을 취소했습니다."); return; }
  audio(); follow = true; stalled = rewind = false; playSpan = null; playFrom = playhead;
  if (!proj.notes.length) { if (backing && proj.backing) return startPlayback(null, true); noNotes(); return; }
  const tail = backing && proj.backing ? beatsAt(backing.buffer.duration - proj.backing.offset) : 0;
  if (!loop.on && !proj.notes.some(unread) && playhead >= Math.max(song().end, tail) - NEAR) rewind = true; // at the end, as after writing notes one by one: from the start again; it goes back to the end afterwards, where the next note goes
  startOrSing();
}
function intoLoop() { if (loop.on && loop.b - loop.a > 1e-3 && (playhead < loop.a - 1e-6 || playhead >= loop.b - 1e-6)) playhead = playFrom = loop.a; }
const pastWords = () => { if (/^재생(을 취소했습니다\.| 위치: )/.test($("statusText").textContent)) status(busy && !downloading && /^(play|render)$/.test(job.intent) ? "합성 중" : ""); }; // what they say has passed
function startOrSing() { if (!playSpan) intoLoop(); if (fresh() || (!proj.notes.length && backing && proj.backing)) /* the backing alone */ startPlayback(playSpan, true); else render("play"); pastWords(); } // last: by then it is known whether the sing under way is for this play
function playRange(a, b) { // the selection, a phrase or the last edit, once
  const back = playSpan && (playing || pending === "play") ? playFrom : playhead; // where the playhead goes back to: not into the preview before this one
  if (playing) pause(); audio(); follow = true; stalled = rewind = false; playFrom = back; playhead = Math.max(0, a); playSpan = { a: playhead, b }; draw(); startOrSing();
}
function stopNodes() { for (const n of nodes) { try { n.stop(); } catch (e) { /* ended */ } n.disconnect(); } nodes = []; }
function node(buffer, dest, when, offset, dur) {
  const n = ctx.createBufferSource(); n.buffer = buffer; n.connect(dest); if (dur === undefined) n.start(when, offset); else n.start(when, offset, dur); nodes.push(n); return n;
}
function slice(t0, t1, buffer) { // exactly this stretch of a buffer, silent where it has none, to loop without a drift
  const sr = buffer.sampleRate, len = Math.max(1, Math.round((t1 - t0) * sr)), at = Math.round(t0 * sr), out = new AudioBuffer({ length: len, numberOfChannels: buffer.numberOfChannels, sampleRate: sr });
  for (let c = 0; c < buffer.numberOfChannels; c++) { const d = buffer.getChannelData(c).subarray(clamp(at, 0, buffer.length), clamp(at + len, 0, buffer.length)); if (d.length) out.copyToChannel(d, c, Math.max(0, -at)); }
  return out;
}
function onset(t, from, beat = playhead) { // a stretch that begins with a note begins with its consonant
  if (t) for (const p of t.phrases) if (p) { const q = p.phonemes.find(([, , , id, nth]) => id && nth === 0 && byId(id) && Math.abs(byId(id).start - beat) < NEAR); if (q) return clamp(q[1], 0, from); }
  return from;
}
function startPlayback(span = null, first = true) {
  const c = audio(); stopNodes(); setPending(null); if (rewind) { rewind = false; playFrom = playhead; playhead = 0; }
  const t = (playTake = proj.notes.length ? takeToPlay() : null), T = c.currentTime + 0.06; fed = new Set();
  clock = t ? { lead: t.lead, tempo: t.tempo, tempos: t.tempos } : { lead: 0, tempo: proj.tempo, tempos: proj.tempos };
  if (!span) intoLoop();
  const looped = !span && loop.on && loop.b - loop.a > 1e-3 && playhead < loop.b - 1e-6 ? loop : null;
  const at = (b) => clock.lead + secs(b, clock), back = backing && proj.backing ? proj.backing.offset - clock.lead : null; // take seconds + back = seconds into the backing
  let from = playhead < 1e-6 && !looped && t && t.segments.length ? clamp(t.segments[0].start, 0, clock.lead) : onset(t, at(playhead)); playFloor = looped ? looped.a : playhead;
  const vocalEnd = t ? (t.buffer ? t.buffer.duration : t.segments.length ? t.segments[t.segments.length - 1].end + 1 : from + 1) : 0, backEnd = back !== null ? backing.buffer.duration - back : 0;
  playEnd = span ? at(span.b) : looped ? at(looped.b) : Math.max(vocalEnd, backEnd); playLoop = null;
  if (from >= playEnd - 0.02) { status("재생 위치가 노래 끝을 지났습니다."); return; }
  if (looped && (!t || t.buffer)) {
    const a = at(looped.a), b = at(looped.b), pre = Math.min(a - onset(t, a, looped.a), (b - a) / 2); playLoop = { a, b }; playEnd = Infinity; from = Math.max(from, a - pre); // pre: the consonant of the note the loop begins with. It sounds before every time round, over the loop's last moment
    const lead = Math.max(0, a - from);
    for (const [buf, dest, shift] of [[t && t.buffer, gain, 0], [back !== null && backing.buffer, bgain, back]]) if (buf) {
      const n = ctx.createBufferSource(), voice = dest === gain; n.buffer = slice(a + shift, b + shift, buf); n.loop = true; n.connect(dest); nodes.push(n);
      if (voice && pre > 0) { const d = n.buffer.getChannelData(0), s = slice(a - pre, a, buf).getChannelData(0), o = d.length - s.length; for (let i = 0; i < s.length; i++) { const f = Math.min(1, i / 220); d[o + i] = d[o + i] * (1 - f) + s[i] * f; } }
      if (voice && lead) n.start(T, b - a - lead); else n.start(T + lead, clamp(from - a, 0, b - a));
    }
  } else {
    if (t && t.buffer && from < t.buffer.duration - 0.02) node(t.buffer, gain, T, Math.max(0, from), playEnd - from);
    if (back !== null && from + back < backing.buffer.duration - 0.02 && playEnd > -back) node(backing.buffer, bgain, T + Math.max(0, -(from + back)), Math.max(0, from + back), playEnd - Math.max(from, -back));
  }
  playing = true; startedAt = T; startedT = from; if (first) stalled = false;
  if (t && !t.buffer) feed();
  if (t) coachStep(2); $("play").classList.remove("armed"); $("playIcon").innerHTML = ICON.pause; $("playText").textContent = "일시정지";
  if (!raf) raf = requestAnimationFrame(tickPlay);
}
function feed() { // the phrases of a take still being sung go to the output as they come, in order
  const t = playTake; if (!t || (t.buffer && !t.audio.length)) return;
  const now = Math.max(startedT, startedT + ctx.currentTime - startedAt), level = Math.min(1, 0.98 / Math.max(t.peak, 1e-6));
  for (let i = 0; i < t.segments.length; i++) {
    const s = t.segments[i]; if (s.end + PAD < now) continue;
    if (!t.audio[i]) { if (s.end <= now + 1e-6) continue; break; } // what comes after a gap waits for the gap
    if (fed.has(i)) continue; fed.add(i);
    const a = t.phrases[i].t0, buf = t.audio[i], start = Math.max(a, now + (now > startedT ? 0.02 : 0)); if (start - a >= buf.duration || start >= playEnd) continue;
    const g = ctx.createGain(); g.gain.value = level; g.connect(gain); node(buf, g, startedAt + (start - startedT), start - a, Math.min(buf.duration - (start - a), playEnd - start));
  }
}
function takeNow() { // where playback is, in seconds of the take
  const t = startedT + Math.max(0, ctx.currentTime - startedAt); if (!playLoop) return t;
  const len = playLoop.b - playLoop.a; return playLoop.a + ((t - playLoop.a) % len);
}
function halt() { playing = false; stopNodes(); playTake = null; setPending(pending); }
function pause() { // also calls off a play that is waiting
  playSpan = null; rewind = false; if (/^재생 위치: /.test($("statusText").textContent)) status(""); if (pending === "play") setPending(null);
  if (!playing) return;
  halt(); draw(); if (!fresh()) scheduleAuto();
}
setInterval(() => { if (document.hidden && playing) { cancelAnimationFrame(raf); tickPlay(); } }, 250); // a tab in the background is given no frames
function tickPlay() {
  raf = 0; if (!playing) return;
  const t = takeNow(); playhead = Math.max(playFloor, takeBeat(clock, t));
  if (playTake && !playTake.buffer) {
    const f = frontier(playTake, t);
    if (t >= f - 0.03 && f < playEnd) { // caught up with the singing: go on by itself once there is enough
      playhead = Math.min(playhead, Math.max(playFloor, takeBeat(clock, f))); // seen late, it still goes on from the gap
      halt(); if (busy && (!job.cancelled || again)) { stalled = true; setPending("play"); focusSing(); status("다음 구절을 합성하는 중입니다."); } draw(); return;
    }
  }
  if (t >= playEnd) {
    halt(); if (loop.on && !playSpan) { playhead = loop.a; startOrSing(); return; } // a loop over a take that was not whole yet
    playhead = playFrom; playSpan = null; draw(); if (!fresh()) scheduleAuto(); return;
  }
  if (follow) { // the roll glides along once the playhead passes three quarters of it
    const wrap = $("rollWrap"), w = wrap.clientWidth - KEYS - beside(), x = playhead * ppb - wrap.scrollLeft;
    if (x < 0) scrollX(Math.max(0, playhead * ppb - 80)); else if (x > w * 0.75) scrollX(calm.matches ? playhead * ppb - 80 : playhead * ppb - w * 0.75);
  }
  draw(); raf = requestAnimationFrame(tickPlay);
}
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let selfX = -1; // where the playhead's own gliding last put the view
function scrollX(x) { const w = $("rollWrap"); if (Math.abs(w.scrollLeft - x) < 0.5) return; w.scrollLeft = x; selfX = w.scrollLeft; }
function seek(beat) { const was = playing || pending === "play"; pause(); playhead = Math.max(0, beat); draw(); if (was) { playFrom = playhead; follow = true; stalled = false; startOrSing(); } else focusSing(); }
function toStart() { $("rollWrap").scrollLeft = 0; seek(0); }
function stop() { pause(); playhead = 0; $("rollWrap").scrollLeft = 0; draw(); }

// ---------------------------------------------------------------- drawing
let SL = 0, ST = 0, VW = 0, VH = 0; // the roll's scroll and size, read once per drawing
const FONT = "system-ui, 'Apple SD Gothic Neo', 'Malgun Gothic', 'Hiragino Sans', sans-serif";
function readView() { const w = $("rollWrap"); SL = w.scrollLeft; ST = w.scrollTop; VW = w.clientWidth; VH = w.clientHeight; }
function fit(canvas) {
  const r = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight, pw = Math.round(w * r), ph = Math.round(h * r);
  if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
  const g = canvas.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
const px = (id, prop, v) => { const s = $(id).style; if (s[prop] !== v + "px") s[prop] = v + "px"; };
function covered() { // how much of the roll the panel lies over, on a phone
  const p = $("panel"); if (p.hidden || !narrow.matches) return 0; return Math.max(0, $("rollWrap").getBoundingClientRect().bottom - p.getBoundingClientRect().top);
}
const LYING = "(pointer: coarse) and (max-height: 560px) and (min-width: 561px)"; // a phone on its side: the panel stands beside the notes, not under them
const narrow = matchMedia(`(max-width: 760px) and (not (${LYING}))`), middle = matchMedia(`(min-width: 761px) and (max-width: 999px), ${LYING}`);
const beside = () => (middle.matches && !$("panel").hidden ? $("panel").offsetWidth : 0); // how much of the roll the panel covers from the right
function layout() {
  const wrap = $("rollWrap"), w = wrap.clientWidth, h = wrap.clientHeight;
  px("roll", "width", w); px("roll", "height", h);
  px("spacer", "width", KEYS + songBeats() * ppb + beside()); px("spacer", "height", RULER + (TOP - BOTTOM + 1) * KEY_H + covered());
}
function fitRoll() { requestAnimationFrame(() => { layout(); placeLyric(); draw(); }); }
const xOf = (beat) => KEYS + beat * ppb - SL;
const yOf = (tone) => RULER + (TOP - tone) * KEY_H - ST;
const isBlack = (tone) => [1, 3, 6, 8, 10].includes(((tone % 12) + 12) % 12);
const line = (g, x0, y0, x1, y1) => { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); };

function drawGrid(g, w, top, bottom) { // beat and bar lines shared by the three time-aligned canvases
  const b0 = SL / ppb, b1 = (SL + w) / ppb;
  for (const m of metres()) {
    if (m.end < b0 || m.at > b1) continue;
    const rows = [[gridStep(), "--line2", 0.55, 7], [m.unit, "--line2", 1, 7], [m.len, "--bar", 1, 5]]; // the finest first, so a bar line lies on top
    for (const [step, colour, alpha, least] of rows) {
      let s = step; while (s * ppb < least) s *= 2;
      if (s !== step && step !== m.len) continue; // too close together to tell apart
      g.strokeStyle = css(colour); g.globalAlpha = alpha; g.beginPath();
      for (let i = Math.max(0, Math.floor((b0 - m.at) / s)), b; (b = m.at + i * s) <= b1 && b < m.end - 1e-6; i++) { const x = Math.round(xOf(b)) + 0.5; if (x >= KEYS) { g.moveTo(x, top); g.lineTo(x, bottom); } }
      g.stroke();
    }
  }
  g.globalAlpha = 1;
}
const inView = (t, a, b) => takeBeat(t, b) * ppb >= SL - 40 && takeBeat(t, a) * ppb <= SL + VW;
function shownPhrases() { // the phrases to draw: those just sung over those of the take before, [phrase, take, still true]
  const out = [], live = job && job.take, now = live ? live.segments.map((s, i) => live.phrases[i] && spanOf(live, s)).filter(Boolean) : [];
  if (!proj.notes.length) return out;
  const mine = (t) => t.no === songNo || sameNotes(t); // not the lines of a song that was here before
  if (sung && sung !== live && mine(sung)) {
    for (const [i, p] of sung.phrases.entries()) {
      const a = takeBeat(sung, p.t0 + PAD), b = takeBeat(sung, p.t0 + p.pitch.length * 2 * p.ft - PAD);
      if (!now.some(([x, y]) => x < b - 0.05 && y > a + 0.05)) out.push([p, sung, holds(sung, i)]);
    }
  }
  if (live && mine(live)) for (const [i, p] of live.phrases.entries()) if (p) out.push([p, live, holds(live, i)]);
  return out;
}
function valueAt(id, beat) { // a curve's value between its samples
  const map = proj.curves[id], L = LANE[id]; if (!map) return L.neutral;
  const x = beat / STEP, i = Math.floor(x), a = map[i] ?? L.neutral, b = map[i + 1] ?? L.neutral; return a + (b - a) * (x - i);
}
function pitchAt(beat) { // [the pitch that will be sung (MIDI), the voice's own without the drawn curve, still true], or null in a rest
  for (const [p, t, ok] of shownPhrases()) {
    const i = Math.round((t.lead + secs(beat, t) - p.t0) / (2 * p.ft)), skip = Math.round((PAD - 0.02) / (p.ft * 2));
    if (i < skip || i >= p.pitch.length - skip) continue;
    const own = (p.own || p.pitch)[i]; return [own + valueAt("pitch", beat) / 100, own, ok];
  }
  return null;
}
function drawPitch(g, w) {
  g.lineJoin = "round"; g.lineWidth = 1.8; g.strokeStyle = css("--pitch");
  for (const [p, t, ok] of shownPhrases()) {
    if (!inView(t, p.t0, p.t0 + p.pitch.length * 2 * p.ft)) continue;
    const skip = Math.round((PAD - 0.02) / (p.ft * 2)), src = p.own || p.pitch, beats = (2 * p.ft * t.tempo) / 60, b0 = takeBeat(t, p.t0), beat = t.tempos ? (i) => takeBeat(t, p.t0 + i * 2 * p.ft) : (i) => b0 + i * beats, near = (x) => (t.lead + secs(x / ppb, t) - p.t0) / (2 * p.ft);
    const i0 = Math.max(skip, Math.floor(near(SL)) - 1), i1 = Math.min(src.length - skip, Math.ceil(near(SL + w)) + 1);
    g.globalAlpha = ok ? 1 : 0.35; g.beginPath(); // with the curve as it stands: a stroke shows at once, before it is sung
    for (let i = i0; i < i1; i++) { const b = beat(i), x = xOf(b), y = RULER + (TOP - src[i] - valueAt("pitch", b) / 100 + 0.5) * KEY_H - ST; if (i === i0) g.moveTo(x, y); else g.lineTo(x, y); }
    g.stroke();
  }
  g.globalAlpha = 1; g.lineWidth = 1;
}
function label(g, text, x, y, w, h) { // a small readout beside the pointer, kept inside the view
  g.font = `600 11px ${FONT}`; const tw = g.measureText(text).width + 12, tx = clamp(x, KEYS + 2, Math.max(KEYS + 2, w - tw - 4)), ty = clamp(y, RULER + 12, h - 12);
  g.fillStyle = css("--panel"); g.strokeStyle = css("--bar"); g.beginPath(); g.roundRect(tx, ty - 10, tw, 20, 3); g.fill(); g.stroke();
  g.fillStyle = css("--text"); g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(text, tx + 6, ty + 0.5);
}
function drawRoll() {
  readView();
  const [g, w, h] = fit($("roll"));
  g.clearRect(0, 0, w, h); g.textBaseline = "middle"; g.textAlign = "left";
  const first = Math.min(TOP, TOP - Math.floor(ST / KEY_H)), last = Math.max(BOTTOM, TOP - Math.ceil((ST + h) / KEY_H));
  for (let tone = first; tone >= last; tone--) { // rows
    const y = yOf(tone);
    g.fillStyle = tone === hoverTone ? css("--hover-row") : isBlack(tone) ? css("--black-row") : css("--white-row"); g.fillRect(KEYS, y, w - KEYS, KEY_H);
    if (tone % 12 === 0 || tone % 12 === 5) { g.strokeStyle = css(tone % 12 === 0 ? "--bar" : "--line2"); g.globalAlpha = tone % 12 === 0 ? 0.7 : 1; line(g, KEYS, y + KEY_H + 0.5, w, y + KEY_H + 0.5); g.globalAlpha = 1; }
  }
  drawGrid(g, w, RULER, h);
  if (loop.b > loop.a) { g.fillStyle = css("--playhead"); g.globalAlpha = loop.on ? 0.09 : 0.04; g.fillRect(Math.max(KEYS, xOf(loop.a)), RULER, xOf(loop.b) - Math.max(KEYS, xOf(loop.a)), h); g.globalAlpha = 1; }
  if (backing && proj.backing && $("showBacking").checked) { // the backing's loudness along the bottom of the roll, to line beats up by eye
    const band = Math.min(56, (h - RULER) / 3), base = h - 2, spb = 60 / proj.tempo;
    g.fillStyle = css("--wave"); g.globalAlpha = 0.5; g.beginPath(); g.moveTo(KEYS, base);
    for (let x = KEYS; x <= w; x += 2) { const b = (x - KEYS + SL) / ppb, t0 = proj.backing.offset + (proj.tempos ? secs(b) : b * spb); g.lineTo(x, base - peakAt(t0, t0 + (proj.tempos ? lasts(b, 2 / ppb) : (2 / ppb) * spb)) * band); }
    g.lineTo(w, base); g.closePath(); g.fill(); g.globalAlpha = 1;
  }
  // notes, in three passes: the bars, the pitch line over them, the lyrics on top of both
  const seen = [], whispered = sung && sameNotes(sung) ? sung.whispered : new Set();
  for (const n of proj.notes) { const x = xOf(n.start), y = yOf(n.tone), nw = n.len * ppb; if (x + nw >= KEYS && x <= w && y + KEY_H >= RULER && y <= h) seen.push([n, x, y, nw]); }
  if (drag && drag.did && drag.was && drag.kind === "move" && !drag.copy) { g.strokeStyle = css("--muted"); g.setLineDash([3, 3]); for (const o of drag.was) g.strokeRect(xOf(o.start) + 0.5, yOf(o.tone) + 2, Math.max(3, o.len * ppb - 1.5), KEY_H - 4); g.setLineDash([]); }
  for (const pass of [false, true]) for (const [n, x, y, nw] of seen) { // the selected ones above the rest
    const sel = selected.has(n.id); if (sel !== pass) continue;
    const bad = badNotes.has(n.id) || unread(n), dying = hoverAt && !drag && tool === "eraser" && noteAt(hoverAt.beat, hoverAt.tone) === n;
    g.fillStyle = bad || dying ? css("--bad") : sel ? css("--noteSel") : css("--note"); g.globalAlpha = dying && !bad ? 0.6 : 1;
    g.beginPath(); g.roundRect(x + 0.5, y + 1.5, Math.max(3, nw - 1.5), KEY_H - 3, Math.min(2, nw / 3)); g.fill();
    g.lineWidth = sel || bad ? 2 : 1; g.strokeStyle = bad ? css("--text") : sel ? css("--noteSelEdge") : css("--noteEdge"); g.stroke(); g.lineWidth = 1; g.globalAlpha = 1;
    if (whispered.has(n.id) && nw > 6) { g.save(); g.beginPath(); g.rect(Math.max(x + 1, KEYS), y + 2, nw - 3, KEY_H - 4); g.clip(); g.strokeStyle = "#ffffff55"; g.beginPath(); for (let i = x - KEY_H; i < x + nw; i += 6) { g.moveTo(i, y + KEY_H); g.lineTo(i + KEY_H, y); } g.stroke(); g.restore(); } // the engine whispers it
    if (n.expr || n.ph_len) { g.fillStyle = css(selected.has(n.id) ? "--noteSelText" : "--noteText"); g.globalAlpha = 0.8; g.beginPath(); g.moveTo(x + 1.5, y + 2.5); g.lineTo(x + 7, y + 2.5); g.lineTo(x + 1.5, y + 8); g.fill(); g.globalAlpha = 1; } // it carries settings of its own
    if (nw > 14) { g.fillStyle = "#ffffff66"; g.fillRect(x + nw - 4, y + 5, 1.5, KEY_H - 10); } // the edge that lengthens
  }
  if ($("showPitch").checked) { g.save(); g.beginPath(); g.rect(KEYS, RULER, w, h); g.clip(); drawPitch(g, w); g.restore(); }
  g.font = `500 ${clamp(KEY_H - 6, 10, 14)}px ${FONT}`; g.lineJoin = "round"; g.textBaseline = "middle";
  for (const [n, x, y, nw] of seen) {
    if (nw < 9) continue;
    const sel = selected.has(n.id), bad = badNotes.has(n.id) || unread(n), text = n.phonemes ? `${n.lyric} [${n.phonemes.join(" ")}]` : n.lyric;
    g.save(); g.beginPath(); g.rect(Math.max(x + 1, KEYS), y, nw - 4, KEY_H); g.clip();
    g.lineWidth = 3; g.strokeStyle = bad ? css("--bad") : sel ? css("--noteSel") : css("--note"); g.strokeText(text, x + 6, y + KEY_H / 2 + 0.5); // a halo, so the pitch line never crosses a letter
    g.fillStyle = bad ? "#fff" : sel ? css("--noteSelText") : css("--noteText"); g.fillText(text, x + 6, y + KEY_H / 2 + 0.5); g.restore();
  }
  g.lineWidth = 1; drawVib(g);
  if (hoverAt && !drag && tool === "knife") { const n = noteAt(hoverAt.beat, hoverAt.tone), c = snap(hoverAt.beat, hoverAt.free); if (n && c > n.start + 1e-6 && c < n.start + n.len - 1e-6) { g.strokeStyle = css("--text"); g.lineWidth = 2; line(g, xOf(c), yOf(n.tone) - 3, xOf(c), yOf(n.tone) + KEY_H + 3); g.lineWidth = 1; } }
  if (drag && drag.kind === "marquee") {
    const x = xOf(Math.min(drag.b0, drag.b1)), y = RULER + Math.min(drag.y0, drag.y1) - ST, mw = Math.abs(drag.b1 - drag.b0) * ppb, mh = Math.abs(drag.y1 - drag.y0);
    g.fillStyle = css("--accent"); g.globalAlpha = 0.14; g.fillRect(x, y, mw, mh); g.globalAlpha = 1; g.strokeStyle = css("--accent2"); g.setLineDash([4, 3]); g.strokeRect(x + 0.5, y + 0.5, mw, mh); g.setLineDash([]);
  }
  const at = Math.round(xOf(playhead)) + 0.5;
  if (at >= KEYS && at <= w) { g.strokeStyle = css("--playhead"); g.lineWidth = 1.5; line(g, at, RULER, at, h); g.lineWidth = 1; }
  if (drag && drag.at && drag.did && /^(new|move|resize)/.test(drag.kind)) { // what the drag is doing, in numbers
    const n = drag.note || drag.was[0].n; label(g, `${toneName(n.tone)}  ${position(n.start)}  길이 ${+(n.len / beatUnit(n.start)).toFixed(3)}${drag.was && drag.was.length > 1 ? `  (${drag.was.length}개)` : ""}`, drag.at.x + 14, drag.at.y - 18, w, h);
  } else if (hoverAt && (tool === "bend" || (drag && drag.kind === "bend"))) {
    const q = pitchAt(hoverAt.beat); if (q) { const t = Math.round(q[0]), c = Math.round((q[0] - t) * 100); label(g, `${toneName(t)} ${c >= 0 ? "+" : "−"}${Math.abs(c)} cent${q[2] ? "" : " (수정 전)"}`, hoverAt.x + 14, hoverAt.y - 18, w, h); }
  }
  if (drag && drag.kind === "vib" ? drag.did : hoverAt && !drag) { const B = vibBox(), key = B && (drag ? drag.key : vibAt(hoverAt)); if (key) label(g, vibText(B, key), hoverAt.x + 14, hoverAt.y - 18, w, h); }
  drawRuler(g, w); drawKeys(g, h, first, last);
}
let flags = []; // the changes as the ruler shows them: { kind, beat, bar, text, at: its line, x, w: 0 where there is no room }
function placeFlags(g, w) {
  if (!proj.tempos && !proj.sigs) return []; const out = [], all = [];
  if (proj.tempos) for (const [b, , v] of paces(proj)) all.push({ kind: "tempo", beat: b, text: `${+v.toFixed(2)} BPM` });
  if (proj.sigs) for (const m of metres()) all.push({ kind: "sig", beat: m.at, bar: m.bar, text: `${m.n}/${m.d}` });
  all.sort((a, b) => a.beat - b.beat || (a.kind < b.kind ? -1 : 1)); let last = -Infinity;
  for (const f of all) {
    f.at = Math.round(xOf(f.beat)) + 0.5; if (f.at > w) break; const no = barNo(f.beat), own = Math.abs(barStart(no) - f.beat) < 1e-6 ? g.measureText(String(no + 1)).width + 10 : 4; // after the bar's own number
    f.x = f.at + own; f.w = g.measureText(f.text).width + 8; const twin = out[out.length - 1]; if (twin && twin.beat === f.beat && twin.w) f.x = last + 2;
    if (f.x < last + 2) f.w = 0; else last = f.x + f.w; if (f.at >= KEYS || f.x + f.w > KEYS) out.push(f);
  }
  return out;
}
function drawRuler(g, w) { // bars numbered, beats ticked, the loop, and under them how far the singing is
  g.fillStyle = css("--panel"); g.fillRect(0, 0, w, RULER); g.strokeStyle = css("--line"); line(g, 0, RULER + 0.5, w, RULER + 0.5);
  if (loop.b > loop.a) { g.fillStyle = css("--playhead"); g.globalAlpha = loop.on ? 0.55 : 0.22; const x = Math.max(KEYS, xOf(loop.a)); g.fillRect(x, 0, Math.max(0, xOf(loop.b) - x), 6); g.globalAlpha = 1; }
  g.font = `11px ${FONT}`; flags = placeFlags(g, w); const clear = (x, text) => !flags.length || !flags.some((f) => f.x < x + g.measureText(text).width + 3 && f.x + f.w > x - 3), num = (text, x) => { if (clear(x, text)) g.fillText(text, x, RULER / 2 + 1); }; // a number gives way to a change
  g.fillStyle = css("--muted"); g.strokeStyle = css("--bar"); g.textBaseline = "middle";
  for (const { bar: b0, at: from, end, len: bar, unit } of metres()) {
    if (end * ppb < SL || from * ppb > SL + w) continue; let every = 1; while (every * bar * ppb < 46) every *= 2;
    for (let i = Math.max(0, Math.floor((SL / ppb - from) / bar)), b; (b = from + i * bar) * ppb < SL + w && b < end - 1e-6; i++) {
      const x = Math.round(xOf(b)) + 0.5, no = b0 + i + 1;
      if (i % every === 0 && x >= KEYS) { line(g, x, 4, x, RULER); num(String(no), x + 5); }
      if (unit * ppb >= 14) for (let k = 1; k * unit < bar - 1e-6; k++) { const bx = Math.round(xOf(b + k * unit)) + 0.5; if (bx < KEYS) continue; line(g, bx, RULER - 6, bx, RULER); if (unit * ppb >= 64) num(`${no}.${k + 1}`, bx + 4); }
    }
  }
  for (const f of flags) { // tempo and metre where they change
    g.strokeStyle = css("--accent2"); line(g, f.at, 7, f.at, RULER); if (!f.w) continue;
    g.fillStyle = css("--panel2"); g.strokeStyle = css("--bar"); g.beginPath(); g.roundRect(f.x, 5.5, f.w, 14, 3); g.fill(); g.stroke(); g.fillStyle = css("--text"); g.fillText(f.text, f.x + 4, RULER / 2 + 1);
  }
  if (job && job.take.segments.length) job.take.segments.forEach((s, i) => {
    const b = (t) => takeBeat(job.take, t), x0 = Math.max(KEYS, xOf(Math.max(0, b(s.start)))), x1 = xOf(b(s.end)); if (x1 < KEYS || x0 > w) return;
    g.fillStyle = css(["--bar", "--pitch", "--accent2"][job.state[i]]); g.fillRect(x0, RULER - 3, Math.max(2, x1 - x0 - 2), 3);
  });
  const x = Math.round(xOf(playhead)) + 0.5; if (x >= KEYS && x <= w) { g.fillStyle = css("--playhead"); g.beginPath(); g.moveTo(x - 6, RULER - 10); g.lineTo(x + 6, RULER - 10); g.lineTo(x, RULER); g.closePath(); g.fill(); }
}
function drawKeys(g, h, first, last) {
  g.save(); g.beginPath(); g.rect(0, RULER, KEYS, h); g.clip(); g.font = `10px ${FONT}`; const bw = Math.round(KEYS * 0.62);
  g.fillStyle = css("--key-white"); g.fillRect(0, RULER, KEYS, h);
  for (let tone = first; tone >= last; tone--) {
    const y = yOf(tone), black = isBlack(tone), hot = tone === hoverTone;
    if (hot && !black) { g.fillStyle = css("--accent"); g.fillRect(0, y, KEYS, KEY_H); }
    if (black) { g.strokeStyle = css("--key-edge"); line(g, bw, Math.round(y + KEY_H / 2) + 0.5, KEYS, Math.round(y + KEY_H / 2) + 0.5); g.fillStyle = hot ? css("--accent") : css("--key-black"); g.fillRect(0, y, bw, KEY_H); }
    else if (tone % 12 === 0 || tone % 12 === 5) { g.strokeStyle = css("--key-edge"); line(g, 0, Math.round(y + KEY_H) + 0.5, KEYS, Math.round(y + KEY_H) + 0.5); }
    if ((tone % 12 === 0 || hot) && KEY_H >= 10) { g.fillStyle = hot && !black ? "#fff" : css("--key-label"); g.textAlign = "right"; g.fillText(toneName(tone), KEYS - 5, y + KEY_H / 2 + 0.5); g.textAlign = "left"; }
  }
  g.restore(); g.strokeStyle = css("--line"); line(g, KEYS - 0.5, RULER, KEYS - 0.5, h); g.fillStyle = css("--panel"); g.fillRect(0, 0, KEYS, RULER);
}
const VOWEL = /^(a|i|u|e|o|N|wa|ya|yo|yu|wi|we|wo|ye|cl)$/;
function drawPhonemes() {
  if (!$("showPhonemes").checked) return;
  const [g, w, h] = fit($("phonemes")), list = shownPhrases();
  g.clearRect(0, 0, w, h); g.textBaseline = "middle"; g.textAlign = "left"; drawGrid(g, w, 0, h);
  if (!list.length) { g.fillStyle = css("--muted"); g.font = `11px ${FONT}`; g.fillText("합성 후 표시됩니다", KEYS + 8, h / 2); }
  g.font = "11px ui-monospace, Menlo, Consolas, monospace";
  for (const [p, t, ok] of list) for (const [name, at, d, id, nth] of p.phonemes) {
    if (name === "SP" || !inView(t, at, at + d)) continue;
    const wide = (s) => (t.tempos ? takeBeat(t, at + d) - takeBeat(t, at + d - s) : (s * t.tempo) / 60) * ppb; let x = xOf(takeBeat(t, at)), pw = wide(d); // s seconds before its end
    if (phDrag && phDrag.id === id && phDrag.nth === nth) { const nw = wide(phDrag.sec); x += pw - nw; pw = nw; }
    const vowel = VOWEL.test(name), breath = name === "AP", n = id && (phDrag && phDrag.id === id ? phDrag.note : null), mine = n && phDrag.nth === nth;
    g.globalAlpha = ok ? 1 : 0.4; g.fillStyle = mine ? css("--noteSel") : breath ? css("--ph-breath") : vowel ? css("--ph-vowel") : css("--ph-cons");
    g.beginPath(); g.roundRect(x + 0.5, 4, Math.max(1, pw - 1), h - 8, Math.min(3, pw / 3)); g.fill();
    g.fillStyle = mine ? css("--noteSelText") : breath ? css("--muted") : css("--text");
    if (pw > 9 && x + pw > KEYS) { g.save(); g.beginPath(); g.rect(Math.max(x, KEYS), 0, pw - 1, h); g.clip(); g.fillText(breath ? "숨" : name, x + 3, h / 2 + 0.5); g.restore(); }
  }
  g.globalAlpha = 1; g.fillStyle = css("--panel"); g.fillRect(0, 0, KEYS, h); g.strokeStyle = css("--line"); line(g, KEYS - 0.5, 0, KEYS - 0.5, h);
  g.fillStyle = css("--muted"); g.font = `11px ${FONT}`; g.fillText("음소", 10, h / 2);
  if (phDrag) { g.fillStyle = css("--text"); g.fillText(`${Math.round(phDrag.sec * 1000)} ms`, 10, h / 2); g.fillStyle = css("--panel"); }
}
const EXPR_PAD = 9;
let pitchRange = 200, rangeAt = -1;
function laneRange() { // the pitch lane shows ±200 cent until something drawn needs more
  const L = LANE[lane]; if (lane !== "pitch") return [L.min, L.max];
  if (!exprDrag && rangeAt !== curvesVersion) { let m = 0; const map = proj.curves.pitch || {}; for (const i in map) { const a = Math.abs(map[i]); if (a > m) m = a; } rangeAt = curvesVersion; pitchRange = Math.max(pitchChosen, [200, 400, 800, 1200].find((r) => r >= m - 0.5) || 1200); }
  return [-pitchRange, pitchRange];
}
let pitchChosen = 200;
const toUnit = (v, L, a, b) => (L.log ? (Math.log(v) - Math.log(a)) / (Math.log(b) - Math.log(a)) : (v - a) / (b - a)); // 0 at the bottom, 1 at the top
const fromUnit = (f, L, a, b) => (L.log ? Math.exp(Math.log(a) + f * (Math.log(b) - Math.log(a))) : a + f * (b - a));
function drawExpr() {
  if (!$("showExpr").checked) return;
  for (const L of LANES) if (L.kept) { const b = $("lane-" + L.id), off = lane !== L.id && !proj.curves[L.id]; if (b && b.hidden !== off) b.hidden = off; }
  const [g, w, h] = fit($("expr")), L = LANE[lane], map = proj.curves[lane] || {}, [lo, hi] = laneRange();
  const x0 = (b) => b * ppb - SL, yv = (v) => EXPR_PAD + (1 - clamp(toUnit(v, L, lo, hi), 0, 1)) * (h - 2 * EXPR_PAD), zero = yv(L.neutral);
  g.clearRect(0, 0, w, h); g.save(); g.translate(-KEYS, 0); drawGrid(g, w + KEYS, 0, h); g.restore();
  g.strokeStyle = css("--bar"); g.setLineDash([3, 3]); line(g, 0, Math.round(zero) + 0.5, w, Math.round(zero) + 0.5); g.setLineDash([]);
  if (selected.size) { g.fillStyle = css("--noteSel"); g.globalAlpha = 0.1; for (const n of proj.notes) if (selected.has(n.id)) g.fillRect(x0(n.start), 0, n.len * ppb, h); g.globalAlpha = 1; }
  const a = Math.max(0, Math.floor(SL / ppb / STEP) - 1), b = Math.ceil((SL + w) / ppb / STEP) + 1; let any = false;
  const path = () => { g.beginPath(); let pen = false; for (let i = a; i <= b; i++) { // each drawn stretch, with its way out of and back to neutral
    const v = map[i]; if (v === undefined) { if (pen) { g.lineTo(x0(i * STEP), zero); pen = false; } continue; }
    if (!pen) { g.moveTo(x0(Math.max(0, i - 1) * STEP), i ? zero : yv(v)); pen = any = true; } g.lineTo(x0(i * STEP), yv(v)); } if (pen) g.lineTo(x0(b * STEP), zero); };
  path(); g.fillStyle = css("--accent"); g.globalAlpha = 0.35; g.fill(); g.globalAlpha = 1; g.strokeStyle = css("--accent2"); g.lineWidth = 1.7; g.lineJoin = "round"; g.stroke(); g.lineWidth = 1;
  g.font = `10px ${FONT}`; g.fillStyle = css("--muted"); g.textBaseline = "middle"; g.textAlign = "right";
  const num = (v) => (v > 0 && L.neutral === 0 ? "+" : "") + String(v).replace("-", "−");
  g.fillText(`${L.high} ${num(hi)}`, w - 6, yv(hi) + 1); if (zero > yv(hi) + 14 && zero < yv(lo) - 14) g.fillText(num(L.neutral), w - 6, zero - 7); g.fillText(`${L.low} ${num(lo)}`, w - 6, yv(lo) - 1);
  g.textAlign = "left"; g.font = `11px ${FONT}`; g.fillText(`${L.name}${L.unit ? ` (${L.unit})` : ""}${dead(L.id) ? `: 창법이 '${FEELS[proj.feel]}'일 때는 효과가 없습니다` : ""}`, 8, 12);
  if (hoverExpr) {
    const v = map[hoverExpr.i], at = x0(hoverExpr.i * STEP), text = `${position(hoverExpr.i * STEP)}  ${exprDrag && !exprDrag.erase ? "" : v === undefined ? "기본 " : ""}${num(+((v ?? L.neutral).toFixed(L.digits)))}${L.unit ? " " + L.unit : ""}`;
    g.strokeStyle = css("--muted"); g.globalAlpha = 0.5; line(g, Math.round(at) + 0.5, 0, Math.round(at) + 0.5, h); g.globalAlpha = 1;
    g.fillStyle = css("--accent2"); g.beginPath(); g.arc(at, yv(v ?? L.neutral), 3, 0, 7); g.fill();
    g.font = `600 11px ${FONT}`; const tw = g.measureText(text).width + 12, tx = clamp(at + 10, 4, Math.max(4, w - tw - 60)); g.fillStyle = css("--panel"); g.strokeStyle = css("--bar"); g.beginPath(); g.roundRect(tx, h - 26, tw, 20, 3); g.fill(); g.stroke(); g.fillStyle = css("--text"); g.fillText(text, tx + 6, h - 15.5);
  }
  const x = Math.round(x0(playhead)) + 0.5; g.strokeStyle = css("--playhead"); line(g, x, 0, x, h);
}
let strip = null; // the overview without its playhead and view box, redrawn only when what it shows changed
function drawOverview() { // the track lanes: one part per track, like the arrangement view of a DAW
  const canvas = $("overview"), total = songBeats(), key = [version, total, canvas.clientWidth, canvas.clientHeight, devicePixelRatio, colours.get("--bg") || css("--bg"), backing && backing.id, proj.backing && proj.backing.offset, proj.tempo, proj.title].join();
  const [g, w, h] = fit(canvas), sx = (b) => (b / total) * w; if (w < 2) return;
  if (!strip || strip.key !== key) { const c = document.createElement("canvas"); c.width = canvas.width; c.height = canvas.height; const o = c.getContext("2d"); o.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0); paintOverview(o, w, h, total, sx); strip = { key, canvas: c }; }
  g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, canvas.width, canvas.height); g.drawImage(strip.canvas, 0, 0); g.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  const vx = sx(SL / ppb), vw = Math.max(6, sx((VW - KEYS) / ppb)); g.fillStyle = css("--accent2"); g.globalAlpha = 0.08; g.fillRect(vx, 17, vw, h - 18); g.globalAlpha = 0.9; g.strokeStyle = css("--accent2"); g.strokeRect(vx + 0.5, 17.5, vw - 1, h - 19); g.globalAlpha = 1;
  const x = Math.round(sx(playhead)) + 0.5; g.strokeStyle = css("--playhead"); line(g, x, 0, x, h);
}
const backHeight = () => ($("backHead").hidden ? 0 : $("backHead").offsetHeight);
function paintOverview(g, w, h, total, sx) {
  const split = h - backHeight();
  g.fillStyle = css("--white-row"); g.fillRect(0, 0, w, h); g.font = `10px ${FONT}`; g.textBaseline = "middle"; g.fillStyle = css("--panel"); g.fillRect(0, 0, w, 16);
  let room = -Infinity; for (const m of metres()) { let every = 1; while (sx(every * m.len) < 44) every *= 2;
  for (let i = 0, b; (b = m.at + i * m.len) < total && b < m.end - 1e-6; i += every) { const x = Math.round(sx(b)) + 0.5; if (x < room) continue; room = x + 30; g.strokeStyle = css("--line2"); line(g, x, 16, x, h); g.fillStyle = css("--muted"); g.fillText(String(m.bar + i + 1), x + 3, 8); } }
  g.strokeStyle = css("--line"); line(g, 0, 16.5, w, 16.5); if (split < h) line(g, 0, split + 0.5, w, split + 0.5);
  const { end, lo: l, hi: u } = song(), pw = Math.max(40, sx(barAfter(Math.max(4, end), 0))), top = 19, bottom = split - 3; // the vocal part
  g.fillStyle = css("--part"); g.beginPath(); g.roundRect(1, top, pw - 2, bottom - top, 2); g.fill(); g.strokeStyle = css("--note"); g.stroke();
  g.fillStyle = css("--note"); g.beginPath(); g.roundRect(1, top, pw - 2, 13, [2, 2, 0, 0]); g.fill(); g.fillStyle = "#fff"; g.font = `600 10px ${FONT}`; g.save(); g.beginPath(); g.rect(1, top, pw - 4, 13); g.clip(); g.fillText(proj.title || "토키", 7, top + 7); g.restore();
  const lo = Math.min(60, l) - 2, hi = Math.max(72, u) + 2; g.fillStyle = css("--text");
  for (const n of proj.notes) g.fillRect(sx(n.start), top + 16 + (1 - (n.tone - lo) / (hi - lo)) * (bottom - top - 20), Math.max(1.5, sx(n.len) - 0.5), 2);
  if (!backHeight()) return;
  if (!backing || !proj.backing) { g.fillStyle = css("--muted"); g.font = `11px ${FONT}`; g.fillText("반주 파일이 없습니다", 8, (split + h) / 2); return; }
  const x0 = sx(beatsAt(-proj.backing.offset)), x1 = sx(beatsAt(backing.buffer.duration - proj.backing.offset)), bt = split + 3, bb = h - 3, mid = (bt + 13 + bb) / 2, half = (bb - bt - 15) / 2;
  g.fillStyle = css("--wavePart"); g.beginPath(); g.roundRect(x0, bt, Math.max(4, x1 - x0), bb - bt, 2); g.fill(); g.strokeStyle = css("--wave"); g.stroke();
  g.fillStyle = css("--waveName"); g.beginPath(); g.roundRect(x0, bt, Math.max(4, x1 - x0), 13, [2, 2, 0, 0]); g.fill();
  g.fillStyle = "#fff"; g.font = `600 10px ${FONT}`; g.save(); g.beginPath(); g.rect(x0, bt, Math.max(0, x1 - x0), 13); g.clip(); g.fillText(proj.backing.name, Math.max(4, x0 + 6), bt + 7); g.restore();
  g.fillStyle = css("--wave");
  for (let x = Math.max(0, Math.floor(x0)); x < Math.min(w, x1); x++) { const b = (x / w) * total, t0 = proj.backing.offset + secs(b), p = peakAt(t0, t0 + lasts(b, total / w)); g.fillRect(x, mid - p * half, 1, Math.max(1, 2 * p * half)); }
}
const setText = (id, t) => { const e = $(id); if (e.textContent !== t) e.textContent = t; };
function draw() {
  syncPanel(); drawRoll(); drawPhonemes(); drawExpr(); drawOverview();
  const hint = $("emptyHint"), aside = beside(), below = covered(), rim = narrow.matches ? 8 : 16; px("coach", "right", aside + rim); px("coach", "bottom", below + rim); // clear of the panel
  if (!hint.hidden) { const w = VW - KEYS - aside; px("emptyHint", "left", SL + KEYS + w / 2); px("emptyHint", "top", ST + RULER + (VH - below - RULER) / 2); px("emptyHint", "maxWidth", w - 16); setText("hintText", (tool === "pen" ? "" : "그리기를 고른 뒤 ") + COACH[0]); }
  const s = secs(playhead), mm = Math.floor(s / 60);
  setText("clock", `${String(mm).padStart(2, "0")}:${(s % 60).toFixed(3).padStart(6, "0")}`); const m = metreAt(playhead); setText("bpm", `${+tempoAt(playhead).toFixed(2)} BPM`); setText("timesig", `${m.n}/${m.d}`); // where the playhead is
}

// ---------------------------------------------------------------- note edits shared by mouse and keyboard
const NEAR = 1e-6; // beats: closer than this is the same place
const plain = () => (/[가-힣]/.test(proj.notes[proj.notes.length - 1]?.lyric || "") ? "아" : "あ"); // a new note says "a" in the letters the song is written in
function addNote(start, tone, len, lyric = plain(), from = null) {
  const n = { id: nextId++, start, len, tone, lyric };
  if (from) { if (from.phonemes) n.phonemes = [...from.phonemes]; if (from.ph_len) n.ph_len = [...from.ph_len]; if (from.expr) n.expr = { ...from.expr }; }
  proj.notes.push(n); return n;
}
function removeNotes(ids) {
  for (const id of ids) if (proj.takes[id]) { // the chosen take goes on to the next note that stays in the phrase
    const was = byId(id); let end = was ? was.start + was.len : 0;
    if (was) for (const n of byTime()) { if (n === was || n.start < was.start - NEAR) continue; if (apart(end, n.start) >= 1 - NEAR) break; if (!ids.has(n.id)) { proj.takes[n.id] ??= proj.takes[id]; break; } end = Math.max(end, n.start + n.len); }
  }
  proj.notes = proj.notes.filter((n) => !ids.has(n.id)); ids.forEach((i) => { selected.delete(i); delete proj.takes[i]; });
}
let shortened = [], lastDrawn = 0; // the notes the last trim cut short; the note drawn last with the pen, while it is still the one selected
function trimAround(ids) { // the voice sings one note at a time: a note that runs into these ends where they start
  const mine = proj.notes.filter((n) => ids.has(n.id)), gone = new Set(); shortened = [];
  for (const n of mine) for (const m of proj.notes) {
    if (ids.has(m.id) || gone.has(m.id)) continue;
    if (Math.abs(m.start - n.start) < NEAR) gone.add(m.id); // starting on the same beat: the new note replaces it
    else if (m.start < n.start && m.start + m.len > n.start + NEAR) { m.len = n.start - m.start; shortened.push(m); }
  }
  if (gone.size) removeNotes(gone);
  return gone.size;
}
function shiftDelta(notes, db, dt) { // one delta for the whole group, so a chord or phrase keeps its shape at the edges
  if (!notes.length) return [0, 0];
  let first = Infinity, lo = Infinity, hi = -Infinity; for (const n of notes) { first = Math.min(first, n.start); lo = Math.min(lo, n.tone); hi = Math.max(hi, n.tone); }
  const t = dt > 0 ? Math.max(0, Math.min(dt, TOP - hi)) : Math.min(0, Math.max(dt, BOTTOM - lo)); // never the other way
  return [Math.max(db, -first), t];
}
let blocked = false; // the last move left a curve behind, as something was drawn where it would have gone
const REPLACED = (k) => (k ? ` 그 자리에 있던 음표 ${k}개를 대신합니다.` : "");
const BLOCKED = () => (blocked ? " 옮길 자리에 곡선이 있어 표현 곡선은 그대로 두었습니다." : "");
const staying = () => proj.notes.filter((n) => !selected.has(n.id));
const under = (notes, i) => notes.some((n) => i * STEP >= n.start - NEAR && i * STEP < n.start + n.len - NEAR);
function drawnOver(map, spans, rest) { // [sample, value, over a note]: what is drawn over these notes, and the same line on over the rests beside them, up to a note that stays
  const from = new Map(); for (const [a, b] of spans) for (let i = Math.ceil(a / STEP - NEAR); i * STEP < b - NEAR; i++) if (map[i] !== undefined) from.set(i, true);
  for (const k of [...from.keys()]) for (const d of [1, -1]) { const run = []; let i = k + d; while (map[i] !== undefined && !from.has(i) && !under(rest, i)) { run.push(i); i += d; } const shared = map[i] !== undefined && !from.has(i); for (const j of run) from.set(j, shared ? null : false); } // null: it runs on to a note that stays, whose consonant sounds there: it stays too
  return [...from].map(([i, over]) => [i, map[i], over]);
}
function layCurve(map, pts, rest) { // false where a note that stays has its own curve; what lay over rests fills only free places
  if (pts.some(([i, , over]) => over && map[i] !== undefined && under(rest, i))) return false;
  for (const [i, v, over] of pts) if (i >= 0 && (over || (map[i] === undefined && !under(rest, i)))) map[i] = v; return true;
}
function closeGaps(map, from, shift = 0) { // a line that ran on through the place they left still does: from what is now before it to what is after; not where both are the moved line itself
  const laid = new Set(shift ? from.map(([i]) => i + shift) : []);
  const gone = from.map(([i]) => i).filter((i) => map[i] === undefined).sort((x, y) => x - y);
  for (let k = 0, e; k < gone.length; k = e + 1) { e = k; while (gone[e + 1] === gone[e] + 1) e++; const a = gone[k] - 1, b = gone[e] + 1, r = map[b], l = a < 0 ? r : map[a]; if (l !== undefined && r !== undefined && !(laid.has(b) && (a < 0 || laid.has(a)))) for (let i = a + 1; i < b; i++) map[i] = +(l + ((r - l) * (i - a)) / (b - a)).toFixed(3); }
}
function moveCurves(spans, db, copy = false) { // what is drawn over notes goes along with them, unless a note where they land has a curve; spans: [start, end] before the move
  const shift = Math.round(db / STEP); blocked = false; if (!shift) return false;
  let moved = false; const rest = staying();
  for (const map of Object.values(proj.curves)) {
    const from = drawnOver(map, spans, rest); if (!from.length) continue;
    if (!copy) for (const [i, , over] of from) if (over !== null) delete map[i];
    if (layCurve(map, from.map(([i, v, over]) => [i + shift, v, over]), rest)) { moved = true; if (!copy) closeGaps(map, from, shift); } else { blocked = true; for (const [i, v] of from) map[i] = v; }
  }
  if (moved) curvesVersion++;
  return moved;
}
const spansOf = (notes) => notes.map((n) => [n.start, n.start + n.len]);
function announce(n) {
  if (!n) return;
  status(`"${n.lyric}" ${toneName(n.tone)}, ${position(n.start)}, 길이 ${+(n.len / beatUnit(n.start)).toFixed(3)}박` + (selected.size > 1 ? ` 외 ${selected.size - 1}개` : ""));
}
function reveal(n) { // scroll so the note is in view
  const wrap = $("rollWrap"), x = n.start * ppb, y = (TOP - n.tone) * KEY_H, h = wrap.clientHeight - covered();
  if (x < wrap.scrollLeft || x > wrap.scrollLeft + wrap.clientWidth - beside() - KEYS - 40) wrap.scrollLeft = Math.max(0, x - 80);
  if (y < wrap.scrollTop || y > wrap.scrollTop + h - RULER - 2 * KEY_H) wrap.scrollTop = Math.max(0, y - h / 2);
}
const edited = (beat) => { editedAt = Math.max(0, beat); };

// ---------------------------------------------------------------- piano roll: pointer
function at(e) {
  const r = $("roll").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, wrap = $("rollWrap");
  return { x, y, beat: (x - KEYS + wrap.scrollLeft) / ppb, tone: TOP - Math.floor((y - RULER + wrap.scrollTop) / KEY_H), fine: TOP + 0.5 - (y - RULER + wrap.scrollTop) / KEY_H, down: y - RULER + wrap.scrollTop, free: e.shiftKey, line: e.altKey };
}
const edgeZone = (n, touch) => Math.min(touch ? 16 : 7, (n.len * ppb) / 3);
const atEdge = (n, beat, touch) => ((n.start + n.len - beat) * ppb < edgeZone(n, touch) ? "resize" : (beat - n.start) * ppb < edgeZone(n, touch) && n.len * ppb > 16 ? "resizeStart" : "move");
$("roll").addEventListener("contextmenu", (e) => { e.preventDefault(); if (e.pointerType === "touch" || tool !== "select" || drag) return; const p = at(e), hit = p.x >= KEYS && p.y >= RULER && !vibAt(p) && noteAt(p.beat, p.tone); if (hit) noteMenu(hit, e.clientX, e.clientY); });
$("rollWrap").addEventListener("contextmenu", (e) => { if (e.target !== $("rollWrap")) return; e.preventDefault(); const n = byTime().find((x) => selected.has(x.id)), r = $("roll").getBoundingClientRect(); if (n) { reveal(n); readView(); noteMenu(n, r.left + Math.max(KEYS, xOf(n.start)), r.top + yOf(n.tone) + KEY_H, true); } }); // the menu key
const touches = new Map();
function syncKeys() { // the on-screen keyboard takes half a phone: the bars give way to it, and what is written on stays in sight
  const v = window.visualViewport; if (!touchy || !v) return; if (touches.size || drag) return void setTimeout(syncKeys, 120); // never under a finger
  const tall = v.height * v.scale /* the same however far the page itself is zoomed */, on = innerHeight - tall > 140, set = (k, x) => document.body.style.setProperty(k, x + "px"); if (on) { set("--keysH", tall); set("--keysTop", v.scale > 1.05 ? 0 : v.offsetTop); }
  if (on !== document.body.classList.contains("keys")) document.body.classList.toggle("keys", on); else if (!on) return;
  requestAnimationFrame(() => { layout(); const n = byId(editing) || (covered() && byTime().find((x) => selected.has(x.id))); if (n) reveal(n); placeLyric(); draw(); });
}
if (window.visualViewport) for (const t of ["resize", "scroll"]) visualViewport.addEventListener(t, syncKeys);
function touchView() { const v = [...touches.values()], x = v.reduce((s, q) => s + q.x, 0) / v.length, y = v.reduce((s, q) => s + q.y, 0) / v.length; return { x, y, w: v.length > 1 ? Math.abs(v[0].x - v[1].x) : 0, h: v.length > 1 ? Math.abs(v[0].y - v[1].y) : 0 }; }
function abandonDrag() { // a second finger, or Escape: what the drag did so far is taken back
  const d = drag; drag = null; clearTimeout(holdTimer); if (d && d.kind === "loop") { Object.assign(loop, d.was); syncLoop(); } if (d && d.before) restore(d.before); else if (d && d.did && undo.length) { const kept = redoWas, s = undo.pop(); restore(s); redo = kept; syncUndo(); }
}
let holdTimer = 0, lastMove = null, pressed = null, vibHot = null; // pressed: where the drag began
function eraseAt(p) { const hit = noteAt(p.beat, p.tone); if (!hit) return; if (!drag.did) { remember(); drag.did = true; } edited(hit.start); removeNotes(new Set([hit.id])); changed(); }
function beginNote(p) {
  remember();
  const div = snapDiv(), o = metreAt(p.beat).at, start = Math.max(0, p.free || !div ? tick(p.beat) : o + Math.floor((p.beat - o) * div + NEAR) / div), n = addNote(start, p.tone, gridStep());
  selected = new Set([n.id]); lastTone = p.tone; edited(start); drag = { kind: "new", note: n, did: true, at: p }; beep(p.tone); changed();
}
function beginMarquee(p, e) { if (!(e.ctrlKey || e.metaKey || e.shiftKey)) selected = new Set(); drag = { kind: "marquee", b0: p.beat, y0: p.down, b1: p.beat, y1: p.down, base: new Set(selected) }; draw(); }
function splitAt(hit, cut) {
  if (!hit || !(cut > hit.start + NEAR && cut < hit.start + hit.len - NEAR)) return false;
  remember(); const n = addNote(cut, hit.tone, hit.start + hit.len - cut, "ー"); if (hit.expr) { n.expr = { ...hit.expr }; delete n.expr.scoop; if (n.expr.vib_delay) n.expr.vib_delay = +Math.max(0, n.expr.vib_delay - lasts(hit.start, cut - hit.start)).toFixed(3); /* what was waited is over */ delete hit.expr.fall; if (!Object.keys(n.expr).length) delete n.expr; if (!Object.keys(hit.expr).length) delete hit.expr; } hit.len = cut - hit.start; edited(hit.start); changed(); return true;
}
$("roll").addEventListener("pointerdown", (e) => {
  const wasEditing = editing !== null; // before the focus moves: that alone closes the box
  $("rollWrap").focus({ preventScroll: true }); closeLyric(true);
  const p = at(e), wrap = $("rollWrap"), touch = e.pointerType === "touch";
  try { $("roll").setPointerCapture(e.pointerId); } catch (err) { /* a synthetic event */ }
  lastMove = pressed = e;
  if (touch) {
    touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (touches.size >= 2) { abandonDrag(); const m = touchView(); drag = { kind: "pinch", ...m, sl: wrap.scrollLeft, st: wrap.scrollTop, ppb, row: KEY_H }; return; }
  } else if (drag) return;
  if (e.button === 1) { e.preventDefault(); drag = { kind: "pan", x: e.clientX, y: e.clientY, sl: wrap.scrollLeft, st: wrap.scrollTop }; return; }
  if (p.y < RULER) {
    if (p.x < KEYS) return;
    if (e.shiftKey || e.button === 2) { drag = { kind: "loop", from: snap(Math.max(0, p.beat), false), was: { ...loop } }; return; } // Shift+drag on the ruler: the stretch to repeat
    drag = { kind: "scrub", was: playing || pending === "play" }; pause(); playhead = Math.max(0, snap(p.beat)); draw(); return;
  }
  if (p.x < KEYS) { beep(p.tone); return; }
  if (p.tone > TOP || p.tone < BOTTOM) return;
  const hit = noteAt(p.beat, p.tone), grip = vibAt(p, touch); if (grip) return beginVib(p, grip, e);
  if (tool === "bend" && !(e.ctrlKey || e.metaKey)) return beginBend(p, e.button === 2);
  if (e.button === 2) { // right button: delete with the pen and the eraser (OpenUtau's pen-plus), nothing else
    if (tool === "pen" || tool === "eraser") { drag = { kind: "erase", did: false, last: p }; eraseAt(p); } return;
  }
  if (tool === "eraser") { drag = { kind: "erase", did: false, last: p }; return eraseAt(p); }
  if (tool === "knife") {
    splitAt(hit, snap(p.beat, p.free)); return;
  }
  if (hit) {
    lastDrawn = 0;
    if (e.shiftKey && selected.size) return selectTo(hit);
    if (e.ctrlKey || e.metaKey || e.shiftKey) { selected.has(hit.id) ? selected.delete(hit.id) : selected.add(hit.id); anchor = head = hit.id; announce(hit); draw(); return; }
    const alone = selected.size === 1 && selected.has(hit.id), others = touch && tool === "select" && !alone && selected.size ? new Set(selected) : null;
    if (!selected.has(hit.id)) selected = new Set([hit.id]);
    anchor = head = hit.id; const kind = atEdge(hit, p.beat, touch), beside = e.altKey && kind !== "move" && proj.notes.find((n) => Math.abs(kind === "resize" ? n.start - hit.start - hit.len : n.start + n.len - hit.start) < NEAR); if (beside) selected = new Set([hit.id]);
    const notes = selectedNotes().sort((a, b) => (a === hit ? -1 : b === hit ? 1 : 0)); // the one under the pointer first
    drag = { kind, beat: p.beat, tone: p.tone, x: p.x, y: p.y, did: false, again: touch && alone ? hit : null, copy: e.altKey && kind === "move", was: notes.map((n) => ({ n, start: n.start, len: n.len, tone: n.tone })), heard: 0, joint: beside ? { n: beside, start: beside.start, len: beside.len } : null };
    if (others) holdTimer = setTimeout(() => { // held still with the selection tool, a note joins those picked, or leaves them when it is let go
      if (!drag || drag.did || !drag.was) return; navigator.vibrate?.(12); drag.leave = others.has(hit.id); drag.held = true; selected = others.add(hit.id); anchor = head = hit.id; drag.was = selectedNotes().sort((a, b) => (a === hit ? -1 : b === hit ? 1 : 0)).map((n) => ({ n, start: n.start, len: n.len, tone: n.tone })); announce(hit); draw(); }, 380);
    lastTone = hit.tone; beep(hit.tone); announce(hit); draw(); return;
  }
  if (touch) { // a tap draws or clears, a drag moves the view, holding still first draws a long note or a selection
    drag = { kind: "tap", away: wasEditing, x: e.clientX, y: e.clientY, p, sl: wrap.scrollLeft, st: wrap.scrollTop };
    holdTimer = setTimeout(() => { if (!drag || drag.kind !== "tap") return; navigator.vibrate?.(12); tool === "pen" ? beginNote(p) : beginMarquee(p, e); }, 380); return;
  }
  if (wasEditing) { selected = new Set(); return draw(); } // a click beside the lyric box only closes it
  if (tool === "pen" && !(e.ctrlKey || e.metaKey)) {
    if (selected.size && !(selected.size === 1 && selected.has(lastDrawn))) { drag = { kind: "newWait", p }; return; } // a click lets go of the selection, a drag draws
    return beginNote(p);
  }
  beginMarquee(p, e);
});
function jointBy(p) { // how far the edge between two notes goes: neither gets shorter than the grid, or than it was
  const { was: [o], joint: J, kind } = drag, least = (len) => Math.min(p.free ? STEP / 2 : minLen(), len), [a, b] = kind === "resize" ? [o.len, J.len] : [J.len, o.len]; return clamp(snap(p.beat - drag.beat, p.free), least(a) - a, b - least(b));
}
function dragMove(e) { // also called while the view scrolls under a pointer held at its edge
  const p = at(e), wrap = $("rollWrap"); hoverAt = p;
  if (drag.kind === "pinch") {
    if (!touches.has(e.pointerId)) return; touches.set(e.pointerId, { x: e.clientX, y: e.clientY }); if (touches.size < 2) return;
    const m = touchView(), left = wrap.getBoundingClientRect().left + KEYS, beat = (drag.x - left + drag.sl) / drag.ppb;
    const top = wrap.getBoundingClientRect().top + RULER, row = (drag.y - top + drag.st) / drag.row;
    if (drag.w > 40) ppb = clamp(drag.ppb * (m.w / drag.w), ppbMin(), PPB[1]); if (drag.h > 40) KEY_H = clamp(drag.row * (m.h / drag.h), ROW[0], ROW[1]); layout();
    wrap.scrollLeft = beat * ppb - (m.x - left); wrap.scrollTop = row * KEY_H - (m.y - top); draw();
  } else if (drag.kind === "newWait") {
    if (Math.hypot(p.x - drag.p.x, p.y - drag.p.y) > 4) beginNote(drag.p);
  } else if (drag.kind === "tap") {
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 8) { clearTimeout(holdTimer); drag.kind = "pan"; }
  } else if (drag.kind === "pan") {
    if (touches.size && !touches.has(e.pointerId)) return;
    wrap.scrollLeft = drag.sl - (e.clientX - drag.x); wrap.scrollTop = drag.st - (e.clientY - drag.y);
  } else if (drag.kind === "scrub") { playhead = Math.max(0, snap(p.beat, p.free)); draw(); }
  else if (drag.kind === "loop") { const b = Math.max(0, snap(p.beat, false)); loop.a = Math.min(b, drag.from); loop.b = Math.max(b, drag.from); loop.on = loop.b > loop.a; syncLoop(); draw(); }
  else if (drag.kind === "erase") { // all the way from the last point: a quick sweep skips nothing
    const q = drag.last, k = Math.max(1, Math.ceil(Math.hypot(p.x - q.x, p.y - q.y) / 4)); drag.last = p;
    for (let i = 1; i <= k; i++) eraseAt({ beat: q.beat + ((p.beat - q.beat) * i) / k, tone: Math.ceil(q.fine + ((p.fine - q.fine) * i) / k - 0.5 - NEAR) });
  }
  else if (drag.kind === "bend") bendTo(p);
  else if (drag.kind === "vib") vibTo(p);
  else if (drag.kind === "new") {
    const n = drag.note, tone = clamp(p.tone, BOTTOM, TOP), g = gridStep(); drag.at = p;
    const len = p.free || !snapDiv() ? Math.max(STEP, tick(p.beat - n.start)) : Math.max(g, Math.ceil((p.beat - n.start) * snapDiv() - NEAR) / snapDiv());
    if (tone === n.tone && len === n.len) return draw();
    n.len = len; if (tone !== n.tone) { n.tone = lastTone = hoverTone = tone; beep(tone); }
    changed();
  } else if (drag.kind === "marquee") {
    drag.b1 = Math.max(0, p.beat); drag.y1 = p.down;
    const b0 = Math.min(drag.b0, drag.b1), b1 = Math.max(drag.b0, drag.b1), hi = TOP - Math.floor(Math.min(drag.y0, drag.y1) / KEY_H), lo = TOP - Math.floor(Math.max(drag.y0, drag.y1) / KEY_H);
    selected = new Set(drag.base); for (const n of proj.notes) if (n.start < b1 && n.start + n.len > b0 && n.tone <= hi && n.tone >= lo) selected.add(n.id);
    draw();
  } else if (drag.was) {
    const move = drag.kind === "move", J = drag.joint, db0 = J ? jointBy(p) : snapBy(p.beat - drag.beat, p.free), dt0 = move ? p.tone - drag.tone : 0; drag.at = p;
    if (!drag.did) {
      if ((db0 === 0 && dt0 === 0) || Math.hypot(p.x - drag.x, p.y - drag.y) < 3) return;
      remember(); drag.did = true;
      if (drag.copy) { for (const o of drag.was) o.n = addNote(o.start, o.tone, o.len, o.n.lyric, o.n); selected = new Set(drag.was.map((o) => o.n.id)); } // Alt+drag: the originals stay, copies move
    }
    const [db, dt] = move ? shiftDelta(drag.was, db0, dt0) : [db0, 0]; if (db === drag.db && dt === drag.dt) return draw();
    drag.db = db; drag.dt = dt; hoverTone = move ? clamp(p.tone, BOTTOM, TOP) : hoverTone;
    for (const { n, start, len, tone } of drag.was) {
      const least = Math.min(minLen(), len); // a note shorter than the grid is not stretched by touching it
      if (move) { n.start = start + db; n.tone = tone + dt; } else if (drag.kind === "resize") n.len = Math.max(p.free ? STEP / 2 : least, len + db);
      else { n.start = Math.min(Math.max(0, start + db), start + len - (p.free ? STEP / 2 : least)); n.len = start + len - n.start; }
    }
    if (J) { J.n.len = J.len + (drag.kind === "resize" ? -db : db); if (drag.kind === "resize") J.n.start = J.start + db; }
    if (move && dt !== drag.heard) { drag.heard = dt; beep(drag.was[0].tone + dt); }
    changed();
  }
}
let edgeRaf = 0;
function edgeScroll() { // a drag held at the edge of the roll scrolls it
  edgeRaf = 0; if (!drag || !lastMove || !/^(new|move|resize|resizeStart|marquee|scrub|loop|bend)$/.test(drag.kind)) return;
  const r = $("rollWrap").getBoundingClientRect(), wrap = $("rollWrap"), x = lastMove.clientX - r.left, y = lastMove.clientY - r.top, by = (d) => Math.sign(d) * Math.min(18, 2 + Math.abs(d) / 3);
  let dx = x > VW - 24 ? by(x - VW + 24) : x < KEYS + 12 && SL > 0 ? by(x - KEYS - 12) : 0, dy = /^(scrub|loop|bend)$/.test(drag.kind) ? 0 : y > VH - 20 ? by(y - VH + 20) : y < RULER + 12 ? by(y - RULER - 12) : 0;
  const mx = lastMove.clientX - pressed.clientX, my = lastMove.clientY - pressed.clientY; if (dx * mx <= 0 || Math.abs(mx) < 12) dx = 0; if (dy * my <= 0 || Math.abs(my) < 12) dy = 0; // only the way the hand went: a note drawn in the last row stays there
  if (!dx && !dy) return;
  const was = [wrap.scrollLeft, wrap.scrollTop]; wrap.scrollLeft += dx; wrap.scrollTop += dy;
  if (wrap.scrollLeft !== was[0] || wrap.scrollTop !== was[1]) dragMove(lastMove);
  edgeRaf = requestAnimationFrame(edgeScroll);
}
$("roll").addEventListener("pointermove", (e) => {
  lastMove = e;
  if (drag) { dragMove(e); if (!edgeRaf) edgeRaf = requestAnimationFrame(edgeScroll); return; }
  const p = at(e), over = p.x >= KEYS && p.y >= RULER, tone = p.y >= RULER && p.tone <= TOP && p.tone >= BOTTOM ? p.tone : null, hit = over ? noteAt(p.beat, p.tone) : null;
  const grip = over && vibAt(p), stir = grip !== vibHot || !!grip || tone !== hoverTone || tool === "knife" || tool === "bend" || tool === "eraser"; hoverTone = tone; hoverAt = over ? p : null; vibHot = grip;
  const edge = hit && (tool === "select" || tool === "pen") && atEdge(hit, p.beat, false) !== "move";
  const cursor = p.y < RULER && p.x >= KEYS ? "col-resize" : !over ? "pointer" : grip ? { on: "pointer", vib: "ns-resize" }[grip] || "ew-resize" : tool === "eraser" ? "var(--eraser)" : tool === "knife" ? (hit ? "crosshair" : "default") : tool === "bend" ? "crosshair" : edge ? "ew-resize" : hit ? "move" : tool === "pen" ? "var(--pencil)" : "default";
  if ($("roll").style.cursor !== cursor) $("roll").style.cursor = cursor;
  const tip = !hit ? "" : unread(hit) ? WHY_UNREAD(hit.lyric) : [hit.expr || hit.ph_len ? describe(hit) : "", sung && sung.whispered.has(hit.id) && sameNotes(sung) ? "모음 무성화" : ""].filter(Boolean).join("\n");
  if ($("roll").title !== tip) $("roll").title = tip;
  if (stir && !playing) drawRoll(); // while playing every frame is drawn anyway
});
const describe = (n) => [...Object.entries(n.expr || {}).map(([k, v]) => (k === "rough_type" ? `거칠기 종류 ${ROUGH_TYPES[v - 1]?.[1]}` : PROP[k] ? `${PROP[k].name} ${v}` : "")).filter(Boolean), ...(n.ph_len ? ["음소 길이"] : [])].join(", ");
function endDrag(e) {
  if (e && e.pointerType === "touch") {
    touches.delete(e.pointerId); clearTimeout(holdTimer);
    if (drag && drag.kind === "pinch") { drag = touches.size ? { kind: "pan", ...touchView(), sl: $("rollWrap").scrollLeft, st: $("rollWrap").scrollTop } : null; return; }
    if (drag && drag.kind === "pan") { if (!touches.size) drag = null; return; }
    if (drag && drag.kind === "tap") { const { p, away } = drag, own = selected.size === 1 && selected.has(lastDrawn); drag = null; if (e.type !== "pointerup") return; if (tool === "pen" && !away && (!selected.size || own)) { beginNote(p); return endDrag(); } if (selected.size) { selected = new Set(); draw(); } return; }
  }
  if (!drag) return;
  const d = drag; drag = null; hoverAt = null;
  if (d.kind === "scrub") { if (d.was) { playFrom = playhead; startOrSing(); } else focusSing(); }
  else if (d.kind === "loop" && full && pressed.button === 2 && e && e.type === "pointerup" && Math.hypot(e.clientX - pressed.clientX, e.clientY - pressed.clientY) < 4) { Object.assign(loop, d.was); syncLoop(); rulerMenu(at(pressed), e); }
  else if (d.kind === "loop") { if (!(loop.b > loop.a)) Object.assign(loop, d.was, { on: false }); syncLoop(); if (loop.on) status(`반복 구간: ${position(loop.a)} – ${position(loop.b)}`); if (playing && !playSpan && (loop.on !== d.was.on || loop.a !== d.was.a || loop.b !== d.was.b)) { const p = playhead; pause(); playhead = p; play(); } }
  else if (d.kind === "newWait") selected = new Set();
  else if (d.kind === "erase") { if (d.did) changed(); }
  else if (d.kind === "new") { coachStep(0); if (!full && d.note.len <= gridStep() && !(e && Math.hypot(e.clientX - pressed.clientX, e.clientY - pressed.clientY) >= 4)) d.note.len = Math.max(d.note.len, Math.min(1, ...proj.notes.filter((n) => n.start > d.note.start + NEAR).map((n) => n.start - d.note.start))); /* a click there, where no grid is shown, is a beat long or as far as the next note */ const gone = trimAround(new Set([d.note.id])); const cut = [...shortened]; changed(); lastDrawn = d.note.id; status(gone ? `겹친 음표 ${gone}개를 새 음표로 바꿨습니다.` : cut.length ? `겹친 음표 "${cut[0].lyric}"의 길이를 ${+(cut[0].len / beatUnit(cut[0].start)).toFixed(3)}박으로 줄였습니다.` : coachDone && !coachDone[1] ? "" : touchy ? "가사: 음표를 한 번 더 누르기" : "가사: 더블클릭 또는 Enter"); }
  else if (d.kind === "marquee" && selected.size) announce(byTime().find((n) => selected.has(n.id)));
  else if (d.kind === "bend") endBend(d);
  else if (d.kind === "vib") { if (d.did) { if (same(undo[undo.length - 1], snapshot())) { forget(); version++; } edited(d.note.start); changed(); status(vibText({ v: vibOf(d.note) }, d.key)); } }
  else if (d.was) {
    if (!d.did) { if (e && e.type === "pointerup") { if (d.held) { if (d.leave) { selected = new Set([...selected].filter((id) => id !== d.was[0].n.id)); announce(byTime().find((n) => selected.has(n.id))); } } else if (d.again) editLyric(d.again, true); else if (d.was.length > 1) { selected = new Set([d.was[0].n.id]); announce(d.was[0].n); } if (covered() && selected.size) reveal(d.was[0].n); } return draw(); } // touch: a second tap on a note opens its lyric
    if (d.copy && !d.db && !d.dt) { drag = d; abandonDrag(); return draw(); } // Alt+drag there and back: no copy
    blocked = false; if (d.kind === "move" && d.db) moveCurves(d.was.map((o) => [o.start, o.start + o.len]), d.db, d.copy);
    if (undo.length && same(undo[undo.length - 1], snapshot())) { forget(); version++; } // back where it was: nothing to undo
    edited(Math.min(...d.was.map((o) => Math.min(o.start, o.n.start)))); changed(); announce(d.was[0].n); if (blocked) status(BLOCKED().trim());
  }
  draw();
}
for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) $("roll").addEventListener(t, endDrag);
$("roll").addEventListener("pointerleave", () => { if (!drag && (hoverTone !== null || hoverAt)) { hoverTone = hoverAt = null; draw(); } });
$("roll").addEventListener("dblclick", (e) => { if (pressed && pressed.pointerType === "touch") return; const p = at(e); if (p.y < RULER) { const f = flagAt(p); if (full && p.x >= KEYS) f ? editFlag(f) : rulerMenu(p, e); return; } const hit = p.x >= KEYS && p.y >= RULER && tool !== "bend" && noteAt(p.beat, p.tone); if (hit) editLyric(hit); });
$("rollWrap").addEventListener("scroll", () => {
  placeLyric(); if (playing && $("rollWrap").scrollLeft === selfX) return; // the playhead's own gliding: drawn with it
  if (playing) { const x = playhead * ppb - $("rollWrap").scrollLeft; follow = x >= 0 && x < $("rollWrap").clientWidth - KEYS && !drag; }
  draw();
});

// ---- the pitch pen: draws where the voice should go; kept as the pitch curve, the difference from the voice's own line
const FIRST_SING = "합성한 뒤에 피치를 그릴 수 있습니다. 재생을 누르세요.";
function canBend(beat) { // the phrase under the pen has been sung as it stands
  if (!shownPhrases().some(([, , ok]) => ok)) { status(FIRST_SING, true); if (!busy && sung) render(); return false; }
  const q = pitchAt(beat); if (q && !q[2]) { status("바뀐 구절을 합성하는 중입니다. 끝나면 피치를 그릴 수 있습니다."); if (!busy) render("auto"); return false; }
  return true;
}
function beginBend(p, erase) {
  if (!canBend(p.beat)) return;
  drag = { kind: "bend", erase, did: true, before: snapshot(), last: null, first: p, own: { ...proj.curves.pitch } }; hoverAt = p; bendTo(p);
}
function bendTo(p) {
  if (p.free) p = { ...p, fine: (drag.last || { v: p.fine }).v }; // Shift: level from here on
  if (p.line && !drag.erase) { proj.curves.pitch = { ...drag.own }; drag.last = { i: Math.round(drag.first.beat / STEP), v: drag.first.fine }; } // Alt: a straight line from where it began
  const map = (proj.curves.pitch ||= {}), i = Math.round(p.beat / STEP), from = drag.last || { i, v: p.fine }, n = Math.abs(i - from.i);
  for (let k = 0; k <= n; k++) {
    const j = from.i + Math.sign(i - from.i) * k; if (j < 0) continue;
    if (drag.erase) { delete map[j]; continue; }
    const q = pitchAt(j * STEP); if (!q || !q[2]) continue; // a rest has no pitch to bend
    map[j] = clamp(Math.round((from.v + (p.fine - from.v) * (n ? k / n : 1) - q[1]) * 100), -1200, 1200);
  }
  drag.last = { i, v: p.fine }; curvesVersion++; draw();
}
function endBend(d) {
  if (proj.curves.pitch && !Object.keys(proj.curves.pitch).length) delete proj.curves.pitch; curvesVersion++;
  if (same(d.before, snapshot())) return; remember(d.before); edited((d.last ? d.last.i : 0) * STEP); changed("pitch"); status(d.erase ? "피치 편집을 지웠습니다." : "피치를 수정했습니다.");
}

// ---- vibrato on the picked note: its shape under the note, with a handle for each of the engine's own fields
const VIB_IN = 0.35, VIB_OUT = 0.12, VIB_RATE = 5.3; // what the engine takes where a note does not say (hinase_toki._pitch; the speed a little off, by where the note is: a note shaped here says its own)
function vibOf(n) {
  const e = n.expr || {}, dur = lasts(n.start, n.len), late = Math.min(e.vib_delay ?? Math.min(0.28, dur * 0.3), dur);
  return { dur, late, depth: e.vib || 0, rate: e.vib_rate ?? VIB_RATE, up: Math.min(e.vib_in ?? VIB_IN, dur - late), down: Math.min(e.vib_out ?? VIB_OUT, dur - late) };
}
function vibBox() { // where it is on the screen: under the note, over it where the view ends; null where there is none to show
  if (!full || selected.size !== 1 || editing !== null || !/^(select|pen)$/.test(tool) || (drag && drag.kind !== "vib")) return null;
  const n = byId([...selected][0]), r = n && readingOf(n); if (!n || n.len * ppb < 28 || (r && !r.length)) return null;
  const v = vibOf(n), below = drag ? drag.below : yOf(n.tone) + KEY_H + 80 < VH, s = below ? 1 : -1, edge = yOf(n.tone) + (below ? KEY_H : 0), x = (t) => xOf(n.start + (n.len * t) / v.dur), top = edge + s * 19, foot = top + s * (10 + v.depth * 36), out = [["on", x(v.dur) - 11, edge + s * 9]];
  if (v.depth && x(v.dur) - x(v.late) >= 48) { // the speed's handle is at the end of the wave nearest to the middle, so it goes along with the wave
    const k = drag ? drag.waves : Math.max(1, Math.round(((v.dur - v.late) * v.rate) / 2)), t = v.late + k / v.rate;
    out.push(["vib_delay", x(v.late), top], ["vib_in", x(v.late + v.up), foot], ["vib_out", x(v.dur - v.down), foot], ["vib", x((v.late + v.up + v.dur - v.down) / 2), foot]); if (t < v.dur) out.push(["vib_rate", x(t), top, k]);
  }
  return { n, v, s, x, top, foot, spots: out };
}
function vibAt(p, touch) { // the handle under the pointer; never beside the note, where the next one may be
  const B = p.y > RULER && p.x > KEYS && vibBox(); if (!B || p.x < B.x(0) - 5 || p.x > B.x(B.v.dur) + 5) return null;
  let best = null, near = touch ? 18 : 8; for (const [key, x, y] of B.spots) { const d = Math.hypot(p.x - x, p.y - y); if (d <= near) { near = d; best = key; } } return best;
}
const vibText = ({ v }, key) => (key === "on" ? (v.depth ? "비브라토 끄기" : "비브라토 켜기") : { vib: `비브라토 크기 ${+v.depth.toFixed(2)}반음`, vib_rate: `속도 ${+v.rate.toFixed(1)} Hz`, vib_delay: `시작 ${v.late.toFixed(2)}초 뒤`, vib_in: `페이드 인 ${v.up.toFixed(2)}초`, vib_out: `페이드 아웃 ${v.down.toFixed(2)}초` }[key]);
function drawVib(g) {
  const B = vibBox(); if (!B) return; const { v, x, top, foot, spots } = B, env = (t) => clamp((t - v.late) / Math.max(v.up, 1e-3), 0, 1) * clamp((v.dur - t) / Math.max(v.down, 1e-3), 0, 1), hot = drag ? drag.key : hoverAt && vibAt(hoverAt);
  g.save(); g.beginPath(); g.rect(KEYS, RULER, VW, VH); g.clip(); g.lineJoin = "round";
  if (v.depth) {
    const a = x(v.late), b = x(v.dur), half = (foot - top) / 2, wave = (f) => { for (let q = a; q <= b; q += 1) f(q, ((q - x(0)) / (b - x(0))) * v.dur); };
    g.beginPath(); g.moveTo(a, top); wave((q, t) => g.lineTo(q, top + env(t) * (foot - top))); g.lineTo(b, top); g.closePath(); g.fillStyle = css("--panel"); g.globalAlpha = 0.85; g.fill(); g.globalAlpha = 1; g.strokeStyle = css("--muted"); g.stroke();
    g.beginPath(); wave((q, t) => { const e = env(t), y = top + e * (half - Math.abs(half) * Math.sin(2 * Math.PI * v.rate * (t - v.late))); q === a ? g.moveTo(q, y) : g.lineTo(q, y); }); g.strokeStyle = css("--pitch"); g.lineWidth = 1.5; g.stroke(); g.lineWidth = 1;
  }
  for (const [key, px0, y] of spots) {
    g.fillStyle = key === hot ? css("--text") : css("--panel"); g.strokeStyle = css("--text"); g.beginPath();
    if (key === "on") { g.globalAlpha = v.depth || hot === "on" ? 1 : 0.65; g.roundRect(px0 - 9, y - 6, 18, 12, 3); g.fillStyle = v.depth ? css("--accent") : css("--panel"); g.fill(); g.stroke(); g.beginPath(); for (let i = -6; i <= 6; i++) g.lineTo(px0 + i, y - 2.5 * Math.sin((i * Math.PI) / 4)); g.strokeStyle = v.depth ? "#fff" : css("--text"); g.stroke(); g.globalAlpha = 1; continue; }
    if (key === "vib" || key === "vib_rate") g.roundRect(px0 - 6, y - 3, 12, 6, 3); else g.arc(px0, y, 4, 0, 7); g.fill(); g.stroke();
  }
  g.restore();
}
function vibSwitch(n) { // on: as deep as the panel's slider begins, in the shape the note had; the fades never longer than the note
  const on = !(n.expr && n.expr.vib); remember(); setExpr(n, "vib", on ? 0.3 : 0); if (on) { n.expr.vib_rate ??= VIB_RATE; vibFit(n); } edited(n.start); changed(); status(on ? "비브라토를 켰습니다." : "비브라토를 껐습니다.");
}
function vibFit(n, keep = "") { // the fades together no longer than the vibrato; keep: the one under the hand
  const v = vibOf(n), e = n.expr, L = v.dur - v.late, up = e.vib_in ?? VIB_IN, down = e.vib_out ?? VIB_OUT; if (up + down <= L + 1e-6) return; const put = (k, x) => { e[k] = Math.max(0.01, Math.floor(x * 100 + 1e-6) / 100); };
  if (keep === "vib_in") put("vib_out", L - up); else if (keep === "vib_out") put("vib_in", L - down); else { put("vib_in", (L * up) / (up + down)); put("vib_out", (L * down) / (up + down)); }
}
function vibAuto(n) { if (!n.expr || !Object.keys(n.expr).some((k) => /^vib/.test(k))) return status("비브라토: 자동"); remember(); for (const k of Object.keys(n.expr)) if (/^vib/.test(k)) setExpr(n, k, null); edited(n.start); changed(); status("비브라토: 자동"); }
function beginVib(p, key, e) {
  const B = vibBox(), { n, v } = B; if (e.button === 2) return vibAuto(n); if (e.button) return; if (key === "on") return vibSwitch(n);
  drag = { kind: "vib", key, note: n, v, below: B.s > 0, x: p.x, y: p.y, did: false, expr: { ...n.expr }, waves: (B.spots.find((q) => q[0] === "vib_rate") || [])[3] || 1 }; draw();
}
function vibTo(p) {
  const { key, note: n, v } = drag, dt = ((p.x - drag.x) / ppb / n.len) * v.dur, L = v.dur - v.late, two = (x) => +x.toFixed(2); if (!drag.did) { if (Math.hypot(p.x - drag.x, p.y - drag.y) < 2) return; remember(); drag.did = true; }
  const to = { vib: () => clamp(two(v.depth + ((p.y - drag.y) * (drag.below ? 1 : -1)) / 36), 0.05, PROP.vib.max), vib_rate: () => clamp(+(drag.waves / Math.max(0.01, drag.waves / v.rate + dt)).toFixed(1), PROP.vib_rate.min, PROP.vib_rate.max),
    vib_delay: () => two(clamp(v.late + dt, 0, Math.min(PROP.vib_delay.max, v.dur - 0.1))), vib_in: () => two(clamp(v.up + dt, 0.01, L - 0.01)), vib_out: () => two(clamp(v.down - dt, 0.01, L - 0.01)) }[key]();
  n.expr = { vib_rate: v.rate, ...drag.expr, [key]: clamp(to, PROP[key].min, PROP[key].max) }; if (/^vib_(delay|in|out)$/.test(key)) vibFit(n, key); changed();
}

// ---- zoom
const PPB = [6, 480], ROW = [8, 36], ppbMin = () => Math.min(PPB[0], ppb, Math.max(1, $("rollWrap").clientWidth - beside() - KEYS - 24) / Math.max(1, song().end)); // out until the whole song shows
function zoomX(f, x = (VW - KEYS) / 2) { const wrap = $("rollWrap"), beat = (x + wrap.scrollLeft) / ppb, to = clamp(ppb * f, ppbMin(), PPB[1]); if (to === ppb) return; ppb = to; layout(); wrap.scrollLeft = Math.max(0, beat * ppb - x); placeLyric(); draw(); }
function zoomY(f, y = VH / 2) { const wrap = $("rollWrap"), row = (y + wrap.scrollTop) / KEY_H, to = clamp(KEY_H * f, ROW[0], ROW[1]); if (to === KEY_H) return; KEY_H = to; layout(); wrap.scrollTop = Math.max(0, row * KEY_H - y); placeLyric(); draw(); }
function zoomFit() { // the whole song across the roll, its notes in the middle
  const wrap = $("rollWrap"), { end, lo, hi } = song(); if (!proj.notes.length) { ppb = 80; KEY_H = touchy ? 24 : 18; } else { ppb = clamp((wrap.clientWidth - beside() - KEYS - 24) / end, ppbMin(), 160); KEY_H = clamp((wrap.clientHeight - covered() - RULER) / (hi - lo + 7), touchy ? 18 : 10, touchy ? 26 : 22); }
  layout(); wrap.scrollLeft = 0; if (proj.notes.length) wrap.scrollTop = Math.max(0, (TOP - (hi + lo) / 2) * KEY_H - (wrap.clientHeight - covered() - RULER) / 2); placeLyric(); draw();
}
let ctrlHeld = false; for (const t of ["keydown", "keyup"]) window.addEventListener(t, (e) => { ctrlHeld = e.ctrlKey || e.metaKey; }, true); window.addEventListener("blur", () => { ctrlHeld = false; });
function onWheel(e) {
  const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1, dy = e.deltaY * unit, r = $("rollWrap").getBoundingClientRect(), afar = this === $("overview"); // its scale is not the roll's: zoom about the middle
  if (e.altKey) { e.preventDefault(); return zoomY(Math.exp(-clamp(dy, -200, 200) * 0.0015), afar ? undefined : Math.max(0, e.clientY - r.top - RULER)); }
  if (e.ctrlKey || e.metaKey) { e.preventDefault(); return zoomX(Math.exp(-clamp(dy, -200, 200) * (ctrlHeld ? 0.0015 : 0.01)), afar ? undefined : Math.max(0, e.clientX - r.left - KEYS)); } // a pinch on a trackpad comes as small steps with Ctrl
  if (this !== $("rollWrap")) { e.preventDefault(); $("rollWrap").scrollLeft += e.deltaX * unit + dy; } // over the other canvases the wheel moves along the song
}
for (const id of ["rollWrap", "expr", "phonemes", "overview"]) $(id).addEventListener("wheel", onWheel, { passive: false });

// ---------------------------------------------------------------- lyrics on a note: double click or Enter, Tab to the next note
const lyricText = (n) => (n.phonemes ? `${n.lyric}[${n.phonemes.join(" ")}]` : n.lyric);
const written = (t) => t.replace(/[\uff01-\uff9f]+/g, (x) => x.normalize("NFKC")).normalize("NFC").replace(/[\p{Extended_Pictographic}\u{1f1e6}-\u{1f1ff}\u{1f3fb}-\u{1f3ff}\u200d\ufe0e\ufe0f]/gu, ""); // half and full width as usual, letters written in pieces as one, no emoji
function readLyric(text) { // "か", "か[k a]" or "[k a]": a lyric, and the phonemes to sing instead of its reading
  text = readKanji(text); const m = /^([^[\]]*)\[([^\]]*)\]?\s*$/.exec(text.trim()); if (!m) return { lyric: text.replace(/[\s[\]]+/g, ""), phonemes: null };
  const phonemes = m[2].trim().split(/[\s,]+/).filter(Boolean); return { lyric: m[1].replace(/\s+/g, ""), phonemes: phonemes.length ? phonemes : null };
}
function placeLyric() { // and kept within the roll that can be seen
  hintLyric(); if (editing === null) return;
  const wrap = $("rollWrap"), box = $("lyricBox"), info = $("lyricInfo"), left = parseFloat(box.style.left), right = wrap.scrollLeft + wrap.clientWidth - beside() - 4;
  box.style.left = Math.min(left, right - box.offsetWidth) + "px"; info.style.left = Math.max(wrap.scrollLeft + KEYS, Math.min(left, right - info.offsetWidth)) + "px";
  if (info.offsetTop + info.offsetHeight > wrap.scrollTop + wrap.clientHeight - covered()) info.style.top = Math.max(wrap.scrollTop + RULER, box.offsetTop - info.offsetHeight - 4) + "px";
}
const NEXT_KEY = touchy ? "띄어쓰기: 다음 음표" : "Space: 다음 음표";
function hintLyric() {
  if (editing === null) return;
  const n = byId(editing), box = $("lyricBox"), wrap = $("rollWrap"), info = $("lyricInfo"); if (!n) return closeLyric(false);
  const left = Math.max(KEYS + n.start * ppb, wrap.scrollLeft + KEYS), top = Math.max(RULER + (TOP - n.tone) * KEY_H - 2, wrap.scrollTop + RULER);
  box.style.left = left + "px"; box.style.top = top + "px"; box.style.width = clamp(KEYS + (n.start + n.len) * ppb - left, 72, 240) + "px"; box.style.height = Math.max(24, KEY_H + 4) + "px";
  const t = readLyric(box.value), r = t.phonemes || readings.get(t.lyric), wrong = t.phonemes && phonemeNames && t.phonemes.filter((x) => !phonemeNames.has(x));
  info.hidden = false; info.style.left = left + "px"; info.style.top = top + Math.max(24, KEY_H + 4) + 4 + "px";
  const many = box.value !== lyricText(n) ? syllables(box.value).length : 1; if (many > 1) { info.classList.remove("bad"); info.textContent = `Enter: 음표 ${many}개에 나눠 넣기, Shift+Enter: 이 음표에 모두`; return; }
  info.classList.toggle("bad", r === null || !!(wrong && wrong.length));
  info.textContent = wrong && wrong.length ? `없는 음소: ${wrong.join(" ")} (사용 가능: ${[...phonemeNames].join(" ")})` : r === null ? WHY_UNREAD(t.lyric) : r && r.length ? `발음 ${r.join(" ")}, ${NEXT_KEY}` : r ? "쉼표" : NEXT_KEY;
}
function editLyric(n, tapped = false) {
  closeLyric(true); editing = n.id; selected = new Set([n.id]); reveal(n);
  const box = $("lyricBox"); box.value = lyricText(n); box.hidden = false; placeLyric(); box.focus({ preventScroll: true }); box.select(); draw();
  const b = box.getBoundingClientRect(), end = innerHeight - $("status").offsetHeight, low = tapped ? b.bottom : Math.max(b.bottom, $("lyricInfo").getBoundingClientRect().bottom) + 8; // in a short window the page itself scrolls; after a tap only so far that the box stays under the finger, or the tap would close it
  if (low > end) scrollBy(0, low - end); else if (b.top < 0) scrollBy(0, b.top - (tapped ? 0 : 40));
}
function setLyric(n, text) { // true if the note changed
  const t = readLyric(text), was = lyricText(n); if (!t.lyric && !t.phonemes) return false;
  if (t.lyric) n.lyric = t.lyric; if (t.phonemes) n.phonemes = t.phonemes; else delete n.phonemes; // a new lyric is read again: phonemes kept from a file no longer apply
  if (lyricText(n) === was) return false; if (n.ph_len) delete n.ph_len; return true;
}
function closeLyric(keep, whole = false) {
  if (editing === null) return;
  const n = byId(editing), text = $("lyricBox").value; editing = null; $("lyricBox").hidden = $("lyricInfo").hidden = true;
  if (keep && n && text.trim() && applyLyric(n, text, whole)) return;
  if (!fresh()) scheduleAuto();
}
const syllables = (text) => { // several typed on one note go to the notes after it; "かん", "あー" and "かっ" stay together
  text = readKanji(text); if (/\[/.test(text)) return [text]; const p = splitLyrics(text.trim()); return p.length > 1 && p.slice(1).every((t) => /^[んンーっッ]$/.test(t)) ? [text] : p;
};
function applyLyric(n, text, whole = false) { // one undo step; returns the last note written to, or null if nothing changed
  if (!text.trim() || text === lyricText(n)) return null;
  const parts = whole ? [text] : syllables(text), before = snapshot(); let last = n, made = 0, did = false;
  if (parts.length < 2) did = setLyric(n, text);
  else { const order = byTime(), i = order.findIndex((x) => x.id === n.id); parts.forEach((t, k) => { let m = order[i + k]; if (!m) { m = addNote(last.start + last.len, last.tone, last.len, t); made++; } did = setLyric(m, t) || did || made > 0; last = m; }); }
  if (!did) return null;
  remember(before); edited(n.start); changed(); coachStep(1);
  if (parts.length < 2) announce(n); else status(`음표 ${parts.length}개에 가사를 넣었습니다${made ? ` (새 음표 ${made}개)` : ""}.`);
  return last;
}
const saveKey = (e) => (e.ctrlKey || e.metaKey) && !e.altKey && (e.code === "KeyS" || e.code === "KeyO");
let lyricTimer = 0;
$("lyricBox").addEventListener("input", (e) => {
  if (touchy && /^[^[]*\S\s$/.test($("lyricBox").value)) { const n = editing; return void setTimeout(() => { if (editing !== n || n === null) return; $("lyricBox").value = $("lyricBox").value.trimEnd(); nextLyric(); }, 0); } // an on-screen keyboard names no keys: its space is only seen in what it wrote
  placeLyric(); clearTimeout(lyricTimer); lyricTimer = setTimeout(() => { const t = readLyric($("lyricBox").value); if (editing !== null && t.lyric && !t.phonemes) checkLyrics([t.lyric]); }, 200);
});
$("lyricBox").addEventListener("keydown", (e) => {
  if (saveKey(e)) return closeLyric(true); // the file keys work here too, on what has just been typed
  e.stopPropagation(); if (e.isComposing || e.keyCode === 229) return;
  if (e.key === "Enter") { e.preventDefault(); closeLyric(true, e.shiftKey); $("rollWrap").focus({ preventScroll: true }); }
  else if (e.key === "Escape") { e.preventDefault(); closeLyric(false); $("rollWrap").focus({ preventScroll: true }); draw(); }
  else if (e.key === "Tab" || (e.key === " " && !/\[/.test(e.target.value))) { e.preventDefault(); nextLyric(e.key === "Tab" && e.shiftKey); }
});
function nextLyric(back = false) { // Tab or Space: on to the next note, past those just filled
  const box = $("lyricBox"), many = syllables(box.value).length, i = byTime().findIndex((n) => n.id === editing), same0 = byId(editing) && box.value === lyricText(byId(editing)); closeLyric(true); const next = byTime()[i + (back ? -1 : same0 ? 1 : Math.max(1, many))]; if (next) editLyric(byId(next.id)); else $("rollWrap").focus({ preventScroll: true });
}
$("lyricBox").addEventListener("blur", () => closeLyric(true));

// ---------------------------------------------------------------- expression panel
let exprErase = false; // the erase button: for touch, where there is no right button
function exprAt(e) {
  const r = $("expr").getBoundingClientRect(), L = LANE[lane], [lo, hi] = laneRange(), i = Math.max(0, Math.round((e.clientX - r.left + $("rollWrap").scrollLeft) / ppb / STEP));
  let v = fromUnit(clamp(1 - (e.clientY - r.top - EXPR_PAD) / (r.height - 2 * EXPR_PAD), 0, 1), L, lo, hi); const q = 10 ** L.digits; v = Math.round(v * q) / q;
  return { i, v, y: e.clientY, line: e.altKey };
}
function exprPaint(p, erase) {
  if (erase && !proj.curves[lane]) { exprDrag.last = p; return; }
  if (p.line && !erase && exprDrag.last) { proj.curves[lane] = { ...exprDrag.own }; exprDrag.last = exprDrag.from; curvesVersion++; } // Alt: a straight line from where it began
  const map = (proj.curves[lane] ||= {}), from = exprDrag.last || p, n = Math.abs(p.i - from.i), dir = Math.sign(p.i - from.i), wide = exprDrag.last ? 0 : Math.max(0, Math.round(2 / ppb / STEP)); // a click alone leaves something to see
  if (exprDrag.flat) p = { ...p, v: exprDrag.first };
  for (let k = -wide; k <= n + wide; k++) { const i = from.i + (dir || 1) * k; if (i < 0) continue; if (erase) delete map[i]; else map[i] = +(from.v + (p.v - from.v) * (n ? clamp(k / n, 0, 1) : 1)).toFixed(LANE[lane].digits + 1); }
  exprDrag.last = p; exprDrag.changed = true; drawExpr(); if (lane === "pitch") drawRoll();
}
function endExpr() {
  if (!exprDrag) return; const d = exprDrag; exprDrag = null; curvesVersion++;
  for (const [k, m] of Object.entries(proj.curves)) if (!Object.keys(m).length) delete proj.curves[k];
  if (d.changed && !same(d.before, snapshot())) { remember(d.before); edited(d.first0 * STEP); changed(lane === "pitch" ? "pitch" : "curves");  } else draw(); // one undo step per stroke, none if nothing changed
}
$("expr").addEventListener("contextmenu", (e) => e.preventDefault());
$("expr").addEventListener("pointerdown", (e) => { try { $("expr").setPointerCapture(e.pointerId); } catch (err) { /* synthetic */ } if (exprDrag || e.button === 1) return; const p = exprAt(e); exprDrag = { erase: e.button === 2 || exprErase, last: null, before: snapshot(), first: p.v, first0: p.i, flat: e.shiftKey, from: p, own: { ...proj.curves[lane] } }; hoverExpr = p; exprPaint(p, exprDrag.erase); });
$("expr").addEventListener("pointermove", (e) => { hoverExpr = exprAt(e); if (exprDrag) { exprDrag.flat = e.shiftKey; exprPaint(hoverExpr, exprDrag.erase); } else if (!playing) drawExpr(); });
for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) $("expr").addEventListener(t, endExpr);
$("expr").addEventListener("pointerleave", () => { hoverExpr = null; drawExpr(); });
function spanChosen() { const ns = selectedNotes(); return ns.length ? [Math.min(...ns.map((n) => n.start)), Math.max(...ns.map((n) => n.start + n.len))] : loop.b > loop.a ? [loop.a, loop.b] : null; }
function editCurve(f, text) { // a change to the lane's curve that is one undo step
  const before = snapshot(), map = (proj.curves[lane] ||= {}); f(map); if (!Object.keys(map).length) delete proj.curves[lane]; curvesVersion++;
  if (same(before, snapshot())) return; remember(before); changed(lane === "pitch" ? "pitch" : "curves"); status(text);
}
const NEED_SPAN = "음표를 선택하거나 눈금자에서 Shift+드래그로 구간을 지정하세요.";
function clearCurve() { if (!proj.curves[lane]) return status(`${LANE[lane].name} 곡선이 비어 있습니다.`); editCurve((m) => { for (const i in m) delete m[i]; }, `${LANE[lane].name} 곡선을 모두 지웠습니다.`); }
function clearCurveSpan() { const s = spanChosen(); if (!s) return status(NEED_SPAN); editCurve((m) => { for (let i = Math.ceil(s[0] / STEP); i * STEP <= s[1] + NEAR; i++) delete m[i]; }, `선택 구간의 ${LANE[lane].name} 곡선을 지웠습니다.`); }

// ---------------------------------------------------------------- phoneme row: the left edge of a consonant sets its length
function phonemeAt(e) {
  const x = e.clientX - $("phonemes").getBoundingClientRect().left;
  for (const [p, t, ok] of shownPhrases()) if (ok) for (const [name, at0, d, id, nth] of p.phonemes) {
    if (!id || VOWEL.test(name) || name === "AP") continue; const a = xOf(takeBeat(t, at0)), b = xOf(takeBeat(t, at0 + d));
    if (x > a - 5 && x < b) return { id, nth, name, sec: d, end: at0 + d, t, edge: x < a + 6 || b - a < 14 };
  }
  return null;
}
$("phonemes").addEventListener("contextmenu", (e) => e.preventDefault());
$("phonemes").addEventListener("pointerdown", (e) => {
  const q = phonemeAt(e), n = q && byId(q.id); if (!n) return;
  if (e.button === 2) { if (n.ph_len) { remember(); n.ph_len[q.nth] = null; if (!n.ph_len.some(Number.isFinite)) delete n.ph_len; edited(n.start); changed(); status("자음 길이: 자동"); } return; }
  if (e.button) return; try { $("phonemes").setPointerCapture(e.pointerId); } catch (err) { /* synthetic */ } phDrag = { ...q, note: n, x: e.clientX, from: q.sec }; draw();
});
$("phonemes").addEventListener("pointermove", (e) => {
  if (!phDrag) { const q = phonemeAt(e); $("phonemes").style.cursor = q ? "ew-resize" : "default"; $("phonemes").title = q ? `${q.name} ${Math.round(q.sec * 1000)} ms (드래그: 길이 조절, 오른쪽 클릭: 자동)` : ""; return; }
  const { t, from, end } = phDrag, by = (e.clientX - phDrag.x) / ppb; phDrag.sec = clamp(t.tempos ? end - t.lead - secs(takeBeat(t, end - from) + by, t) : from - by * (60 / proj.tempo), 0.012, 0.6); drawPhonemes();
});
function endPh() {
  if (!phDrag) return; const d = phDrag; phDrag = null; if (Math.abs(d.sec - d.from) < 0.002) return draw();
  remember(); const n = d.note, len = n.ph_len ? [...n.ph_len] : []; while (len.length <= d.nth) len.push(null); len[d.nth] = +d.sec.toFixed(3); n.ph_len = len; edited(n.start); changed(); status(`자음 ${d.name}: ${Math.round(d.sec * 1000)} ms`);
}
for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) $("phonemes").addEventListener(t, endPh);

// ---------------------------------------------------------------- overview: moves the view; on the backing's part, the backing
let viewDrag = false;
function overBacking(e) { // the pointer is on the backing's own part
  if (!backing || !proj.backing || !backHeight()) return false;
  const r = $("overview").getBoundingClientRect(), b = ((e.clientX - r.left) / r.width) * songBeats(), t = proj.backing.offset + secs(b);
  return e.clientY - r.top > r.height - backHeight() && t >= 0 && t <= backing.buffer.duration;
}
function viewTo(e) { const r = $("overview").getBoundingClientRect(), beat = ((e.clientX - r.left) / r.width) * songBeats(); follow = false; $("rollWrap").scrollLeft = Math.max(0, beat * ppb - ($("rollWrap").clientWidth - KEYS) / 2); }
$("overview").addEventListener("pointerdown", (e) => {
  if (e.button) return; try { $("overview").setPointerCapture(e.pointerId); } catch (err) { /* synthetic */ }
  if (overBacking(e)) { const r = $("overview").getBoundingClientRect(); laneDrag = { x: e.clientX, at: ((e.clientX - r.left) / r.width) * songBeats(), offset: proj.backing.offset, before: snapshot(), was: playing }; pause(); return; }
  viewDrag = true; viewTo(e);
});
$("overview").addEventListener("pointermove", (e) => {
  if (viewDrag) return viewTo(e);
  if (!laneDrag) { $("overview").style.cursor = overBacking(e) ? "ew-resize" : "pointer"; return; }
  const beats = ((e.clientX - laneDrag.x) / $("overview").clientWidth) * songBeats(), step = e.shiftKey ? 0.001 : 0.01;
  setOffset(Math.round((laneDrag.offset - lasts(laneDrag.at, beats)) / step) * step, false); status(`반주 시작: ${proj.backing.offset.toFixed(3)}초`);
});
function endLaneDrag() {
  viewDrag = false; if (!laneDrag) return;
  const d = laneDrag; laneDrag = null; if (!same(snapshot(), d.before)) { remember(d.before); saveSoon(); status(`반주 시작: ${proj.backing.offset.toFixed(3)}초`); }
  draw(); if (d.was) { playFrom = playhead; startOrSing(); }
}
for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) $("overview").addEventListener(t, endLaneDrag);

// ---------------------------------------------------------------- commands
const TOOLS = [["select", "선택"], ["pen", "그리기"], ["eraser", "지우개"], ["knife", "자르기"], ["bend", "피치 펜"]];
function setTool(t) { if (!full && (t === "knife" || t === "bend")) setMode(true); tool = t; document.querySelectorAll(".tool").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tool === t))); if (t === "bend" && !$("showPitch").checked) toggle("showPitch"); draw(); }
const idle = () => !(drag || exprDrag || laneDrag || phDrag || sliding);
function doUndo() { if (!idle()) return; if (!undo.length) return status("되돌릴 것이 없습니다."); redo.push(snapshot()); const s = undo.pop(); syncUndo(); restore(s); status("되돌렸습니다."); }
function doRedo() { if (!idle()) return; if (!redo.length) return status("다시 할 것이 없습니다."); undo.push(snapshot()); const s = redo.pop(); syncUndo(); restore(s); status("다시 했습니다."); }
function deleteSelected() { if (!selected.size) return; const n = selected.size; remember(); edited(Math.min(...selectedNotes().map((x) => x.start))); removeNotes(new Set(selected)); changed(); status(`음표 ${n}개를 삭제했습니다.`); }
function selectAll() { selected = new Set(proj.notes.map((n) => n.id)); status(`음표 ${selected.size}개 선택`); draw(); }
function selectedNotes() { return proj.notes.filter((n) => selected.has(n.id)); }
function editSelected(f) { const ns = selectedNotes(); remember(); f(ns); edited(Math.min(...ns.map((n) => n.start))); changed(); announce(ns[0]); }
const PICK = "음표를 먼저 선택하세요.";
function transpose(d) {
  const ns = selectedNotes(); if (!ns.length) return status(PICK);
  const [, dt] = shiftDelta(ns, 0, d); if (!dt) return status("더 옮길 수 없습니다.");
  editSelected((l) => l.forEach((n) => { n.tone += dt; })); lastTone = ns[0].tone; beep(lastTone); reveal(ns[0]);
}
function nudge(d) { const ns = selectedNotes(); if (!ns.length) return; const [db] = shiftDelta(ns, d, 0); if (!db) return; const spans = spansOf(ns); editSelected((l) => { l.forEach((n) => { n.start += db; }); moveCurves(spans, db); }); reveal(ns[0]); if (blocked) status(BLOCKED().trim()); }
function resizeSelected(d) {
  const ns = selectedNotes(), to = ns.map((n) => Math.max(Math.min(minLen(), n.len), n.len + d)); if (ns.every((n, i) => Math.abs(n.len - to[i]) < NEAR)) return;
  editSelected((l) => l.forEach((n, i) => { n.len = to[i]; }));
}
function selectNeighbour(dir) { // keyboard: the note before or after the selection, in time
  const order = byTime(); if (!order.length) return status("음표가 없습니다. N: 재생 위치에 음표 추가");
  const cur = order.findIndex((n) => selected.has(n.id)), next = cur < 0 ? order.find((n) => n.start + n.len > playhead) || order[0] : order[clamp(cur + dir, 0, order.length - 1)];
  selected = new Set([next.id]); anchor = head = next.id; lastTone = next.tone; reveal(next); announce(next); draw();
}
function insertNote() { // keyboard: a note at the playhead on the last used pitch, in the first free place (never over a note)
  let start = Math.max(0, snap(playhead)), m; while ((m = proj.notes.find((x) => x.start < start + STEP - NEAR && x.start + x.len > start + NEAR))) start = m.start + m.len;
  const next = Math.min(Infinity, ...proj.notes.filter((x) => x.start > start + NEAR).map((x) => x.start)), len = Math.min(Math.max(gridStep(), Math.min(1, next - start)), next - start);
  remember(); coachStep(0); const n = addNote(start, lastTone, len); selected = new Set([n.id]); playhead = start + n.len; edited(start); changed(); reveal(n); announce(n);
}
let anchor = 0, head = 0; // where a selection by range began, and its other end
function selectTo(n) { // every note between the one picked first and this one
  const order = byTime(), i = (id) => order.findIndex((x) => x.id === id), first = selected.has(anchor) ? i(anchor) : order.findIndex((x) => selected.has(x.id)), to = i(n.id);
  anchor = order[first].id; head = n.id; selected = new Set(order.slice(Math.min(first, to), Math.max(first, to) + 1).map((x) => x.id)); reveal(n); status(`음표 ${selected.size}개 선택`); draw();
}
function extendSelection(dir) {
  if (!selected.size) return selectNeighbour(dir); const order = byTime(), on = order.filter((n) => selected.has(n.id));
  if (!selected.has(anchor) || !selected.has(head)) { anchor = (dir > 0 ? on[0] : on[on.length - 1]).id; head = (dir > 0 ? on[on.length - 1] : on[0]).id; }
  selectTo(order[clamp(order.findIndex((n) => n.id === head) + dir, 0, order.length - 1)]);
}
function splitHere() { const p = hoverAt; if (!p || !splitAt(noteAt(p.beat, p.tone), snap(p.beat, p.free))) status("자를 위치에 마우스를 놓고 누르세요."); }
function joinNotes() { // several notes as one: the pitch and the manner of the first, the words of all; a held ー, a rest and a breath say nothing more
  const ns = selectedNotes().sort((a, b) => a.start - b.start), a = ns[0], z = ns[ns.length - 1]; if (ns.length < 2) return status("음표를 두 개 이상 선택하세요.");
  const end = Math.max(...ns.map((n) => n.start + n.len)); if (staying().some((n) => n.start < end - NEAR && n.start + n.len > a.start + NEAR)) return status("사이에 선택하지 않은 음표가 있습니다.");
  const words = ns.filter((n) => !/^(R|r|SP|AP)$/.test(n.lyric) && (n.phonemes || !/^[ー〜~+*-]+$/.test(n.lyric))), w = words[0], said = words.some((n) => n.phonemes) ? words.map(readingOf) : [null]; remember(); // said: phonemes written on one of them go on, with the readings of the others
  if (w) { a.lyric = words.map((n) => n.lyric).join(""); if (words.length > 1 || w !== a) { delete a.ph_len; if (said.every((r) => r && r.length)) a.phonemes = said.flat(); else delete a.phonemes; } }
  setExpr(a, "fall", z.expr?.fall ?? null); a.len = end - a.start; removeNotes(new Set(ns.slice(1).map((n) => n.id))); edited(a.start); changed(); announce(a);
}
function fillGaps() { // each picked note sounds on until the next one; the last of several is left as it is
  const order = byTime(), ns = order.filter((n) => selected.has(n.id)), before = snapshot(); let k = 0; if (!ns.length) return status(PICK);
  for (const n of ns.length > 1 ? ns.slice(0, -1) : ns) { const next = order.find((m) => m.start > n.start + NEAR); if (next && Math.abs(n.start + n.len - next.start) > NEAR) { n.len = next.start - n.start; k++; } }
  if (!k) return status("메울 빈틈이 없습니다."); remember(before); edited(ns[0].start); changed(); status(`음표 ${k}개를 다음 음표까지 늘였습니다.`);
}
function repeatNotes() { // the picked notes once more, right after: a motif on the next beat, a phrase at the same place of the next bar
  const ns = selectedNotes(); if (!ns.length) return status(PICK); const a = Math.min(...ns.map((n) => n.start)), len = Math.max(...ns.map((n) => n.start + n.len)) - a, bar = barBeats(a), unit = beatUnit(a);
  const fits = [len <= unit / 2 + NEAR ? len : 0, unit, bar % (2 * unit) ? 0 : 2 * unit, bar * Math.ceil(len / bar - NEAR)].find((x) => x >= len - NEAR), kept = clipboard, head0 = playhead; copy(); const mine = clipboard; clipboard = kept;
  const gone = place(mine, a + fits); playhead = head0; reveal(byTime().find((n) => selected.has(n.id))); draw();
  const own = selectedNotes(), over = staying().some((m) => own.some((n) => m.start < n.start + n.len - NEAR && m.start + m.len > n.start + NEAR)); status(`음표 ${ns.length}개를 이어서 복제했습니다.${REPLACED(gone)}${over ? ` ${gone ? "다른" : "그 자리에 있던"} 음표와 겹칩니다.` : ""}` + BLOCKED());
}
function pasteExpr() { // how the copied note is sung, on the picked ones
  const e = clipboard && clipboard.notes[0].expr; if (!clipboard) return status("복사한 음표가 없습니다."); if (!selected.size) return status(PICK); if (!e) return status("복사한 음표에 표현이 없습니다.");
  const before = snapshot(), ns = selectedNotes(); for (const n of ns) n.expr = { ...e }; if (same(before, snapshot())) return; remember(before); edited(Math.min(...ns.map((n) => n.start))); changed(); status(`음표 ${ns.length}개에 표현을 붙여넣었습니다.`);
}
function copy() {
  const ns = byTime().filter((n) => selected.has(n.id)); if (!ns.length) return;
  const base = ns[0].start, curves = {}, rest = staying();
  for (const [k, map] of Object.entries(proj.curves)) { const pts = drawnOver(map, spansOf(ns), rest); if (pts.length) curves[k] = pts.map(([i, v, over]) => [i * STEP - base, v, over]); }
  clipboard = { notes: ns.map((n) => ({ ...structuredClone(n), start: n.start - base, take: proj.takes[n.id] })), curves }; status(`음표 ${ns.length}개를 복사했습니다. 재생 위치에 붙여넣습니다.`);
}
function cut() {
  const n = selected.size; if (!n) return; copy(); const spans = spansOf(selectedNotes()), rest = staying(); deleteSelected();
  for (const [k, map] of Object.entries(proj.curves)) { const from = drawnOver(map, spans, rest); for (const [i, , over] of from) if (over !== null) delete map[i]; closeGaps(map, from); if (!Object.keys(map).length) delete proj.curves[k]; } curvesVersion++; changed(); // they went to the clipboard with the notes
  status(`음표 ${n}개를 잘라냈습니다. 재생 위치에 붙여넣습니다.`);
}
function paste() { if (!clipboard) return status("복사한 음표가 없습니다."); place(clipboard, Math.max(0, snap(playhead))); }
function place(clipboard, base) {
  remember(); blocked = false; selected = new Set(); let end = base;
  const here = new Set(proj.notes.map((n) => n.id)), were = proj.notes.map((n) => ({ start: n.start, len: n.len })), own = [];
  for (const c of clipboard.notes) { const n = addNote(base + c.start, c.tone, c.len, c.lyric, c); if (c.take) own.push([n.id, c.take]); selected.add(n.id); end = Math.max(end, n.start + n.len); }
  const gone = trimAround(selected), rest = staying(), mine = selectedNotes(); // what was drawn for the notes they take the place of goes with those
  for (const map of Object.values(proj.curves)) for (const i of Object.keys(map)) if (under(mine, +i) && under(were, +i) && !under(rest, +i)) { delete map[i]; curvesVersion++; }
  for (const [k, pts] of Object.entries(clipboard.curves)) { if (!layCurve((proj.curves[k] ||= {}), pts.map(([b, v, over]) => [Math.round((base + b) / STEP), v, over]), rest)) blocked = true; curvesVersion++; }
  const run = new Map(); let r = null, stop = 0; for (const n of byTime()) { if (!r || apart(stop, n.start) >= 1 - NEAR) r = { old: false }; run.set(n.id, r); if (here.has(n.id)) r.old = true; stop = Math.max(stop, n.start + n.len); }
  for (const [id, take] of own) if (!run.get(id)?.old) proj.takes[id] = take; // joined to a phrase that is there, the notes take on its take
  playhead = end; edited(base); changed(); status(`음표 ${clipboard.notes.length}개를 붙여넣었습니다.` + REPLACED(gone) + BLOCKED()); return gone;
}
function quantize() {
  const ns = proj.notes.filter((n) => !selected.size || selected.has(n.id)); if (!ns.length) return; if (!snapDiv()) return status("스냅이 꺼져 있습니다. 스냅 간격을 먼저 선택하세요.");
  const before = snapshot(); for (const n of ns) { const end = snap(n.start + n.len); n.start = snap(n.start); n.len = Math.max(gridStep(), end - n.start); }
  if (same(before, snapshot())) return status("이미 그리드에 맞습니다."); remember(before); edited(0); changed(); status(`음표 ${ns.length}개를 맞췄습니다.`);
}
function fixOverlap() {
  const before = snapshot(), order = byTime(), gone = new Set(); let kept = null;
  for (const n of order) { if (kept) { if (Math.abs(n.start - kept.start) < NEAR) gone.add(kept.id); else if (kept.start + kept.len > n.start + NEAR) kept.len = n.start - kept.start; } kept = n; } // two notes on one beat: the later-drawn one stays
  if (gone.size) removeNotes(gone);
  if (same(before, snapshot())) return status("겹친 음표가 없습니다.");
  remember(before); edited(0); changed(); status(`겹친 음표를 정리했습니다${gone.size ? ` (${gone.size}개 삭제)` : ""}.`);
}
function freshProject(p, text) { // New, Example and Open: the work before it can be brought back, by undo or from the File menu
  if ($("dlg").open) $("dlg").close("cancel"); // it is about the song before
  keepPrevious(); remember(); pause(); clearAlert("sing"); if (proj.backing) keepMixer(proj.backing); songNo++; whereKept = {}; lastDrawn = 0; proj = p; if (ppb < PPB[0]) ppb = PPB[0]; curvesVersion++; selected = new Set(); playhead = playFrom = editedAt = 0; loop.on = false; loop.a = loop.b = 0; syncLoop(); autoFailed = "";
  syncHeader(); changed(); saveNow(); restoreBacking(); $("rollWrap").scrollLeft = 0; const { lo, hi } = song(); if (proj.notes.length) $("rollWrap").scrollTop = Math.max(0, (TOP - (hi + lo) / 2) * KEY_H - ($("rollWrap").clientHeight - covered() - RULER) / 2);
  draw(); if (text) status(text);
}
function exampleNotes() { let b = 0; for (const [l, t, len] of EXAMPLE) { addNote(b, t, len, l); b += len; } }
function newProject(example) {
  const had = hasNotes() && !isExample();
  freshProject(emptyProject()); if (example) { exampleNotes(); syncHeader(); changed(); saveNow(); $("rollWrap").scrollTop = (TOP - 78) * KEY_H; }
  status(had ? "새로 시작했습니다. 이전 작업은 되돌리기(Ctrl+Z)로 다시 열 수 있습니다." : "");
}
function previousProject() {
  try { const raw = JSON.parse(localStorage.getItem("toki-studio-prev") || "null"); if (!raw) return status("이전 작업이 없습니다."); const p = cleanProject(raw); for (const n of p.notes) nextId = Math.max(nextId, n.id + 1); freshProject(p, `이전 작업을 열었습니다 (음표 ${p.notes.length}개).`); } catch (e) { status("이전 작업을 읽지 못했습니다.", true); }
}
// Kanji are read as the person says: 今日(きょう), 今日《きょう》 and ruby copied from a page as they are written; for the other words the
// reading is asked once (kanjiFields), used for every same word, and kept in this browser. Common words come with a suggestion.
const KANJI = "[\\u3400-\\u9fff\\uf900-\\ufaff々〆〇]", RUN = `[0-9]*${KANJI}(?:[0-9ヶヵ]|${KANJI})*`, YOMI = "[ぁ-ゖァ-ヺー가-힣]", HAS_KANJI = new RegExp(KANJI);
const SUGGESTED = new Map(`君:きみ 僕:ぼく 私:わたし 俺:おれ 彼:かれ 彼女:かのじょ 誰:だれ 何:なに 自分:じぶん 貴方:あなた 人:ひと 人々:ひとびと 友:とも 友達:ともだち 仲間:なかま 大人:おとな 子供:こども 一人:ひとり 二人:ふたり 独:ひと 一緒:いっしょ
今:いま 今日:きょう 明日:あした 昨日:きのう 毎日:まいにち 日:ひ 日々:ひび 朝:あさ 昼:ひる 夜:よる 夜空:よぞら 夜中:よなか 夜明:よあ 夕日:ゆうひ 夕焼:ゆうや 夕暮:ゆうぐ 時:とき 時々:ときどき 時間:じかん 時代:じだい 瞬間:しゅんかん 季節:きせつ 春:はる 夏:なつ 秋:あき 冬:ふゆ 未来:みらい 過去:かこ 永遠:えいえん 何度:なんど 何処:どこ 何時:いつ 一度:いちど 一番:いちばん 一つ:ひと 二つ:ふた 最初:さいしょ 最後:さいご 最高:さいこう
空:そら 空っ:から 空く:あ 空い:あ 空け:あ 青空:あおぞら 海:うみ 星:ほし 月:つき 太陽:たいよう 光:ひかり 光る:ひか 光り:ひか 光っ:ひか 光れ:ひか 影:かげ 闇:やみ 風:かぜ 雨:あめ 雪:ゆき 虹:にじ 雲:くも 波:なみ 花:はな 花火:はなび 桜:さくら 鳥:とり 翼:つばさ 羽:はね 森:もり 川:かわ 山:やま 世界:せかい 街:まち 町:まち 道:みち 場所:ばしょ 部屋:へや 窓:まど 扉:とびら 鍵:かぎ 駅:えき 電車:でんしゃ 旅:たび 地図:ちず 家:いえ 色:いろ 色々:いろいろ 白:しろ 黒:くろ 赤:あか 青:あお
心:こころ 胸:むね 涙:なみだ 瞳:ひとみ 目:め 手:て 指:ゆび 腕:うで 背中:せなか 頬:ほほ 唇:くちびる 体:からだ 身体:からだ 命:いのち 魂:たましい 声:こえ 歌:うた 音:おと 音楽:おんがく 言葉:ことば 名前:なまえ 夢:ゆめ 希望:きぼう 奇跡:きせき 運命:うんめい 記憶:きおく 約束:やくそく 勇気:ゆうき 自由:じゆう 孤独:こどく 不安:ふあん 笑顔:えがお 気持:きも 幸:しあわ 愛:あい 恋:こい 本当:ほんとう 絶対:ぜったい 全部:ぜんぶ 全:すべ 大切:たいせつ 大事:だいじ 大丈夫:だいじょうぶ 大好:だいす 素敵:すてき 綺麗:きれい
好:す 嫌:きら 強:つよ 弱:よわ 優:やさ 悲:かな 寂:さび 淋:さび 嬉:うれ 楽:たの 苦し:くる 痛:いた 辛:つら 怖:こわ 美:うつく 切な:せつ 眩:まぶ 近:ちか 遠:とお 高:たか 深:ふか 長:なが 新:あたら 上:うえ 上げ:あ 上が:あ 上る:のぼ 下:した 下げ:さ 下が:さ 下ろ:お 下る:くだ 中:なか 前:まえ 先:さき 隣:となり 側:そば 傍:そば 遥:はる 彼方:かなた
見:み 聞:き 聴:き 言:い 話し:はな 話す:はな 思:おも 想:おも 願:ねが 祈:いの 信:しん 感:かん 考:かんが 忘:わす 覚え:おぼ 覚め:さ 知:し 教:おし 伝:つた 叫:さけ 囁:ささや 呼:よ 笑:わら 泣:な 歩:ある 走:はし 飛:と 立:た 待:ま 会:あ 逢:あ 出会:であ 別:わか 離:はな 抱:だ 握:にぎ 触:ふ 繋:つな 届:とど 探:さが 求:もと 守:まも 進:すす 戻:もど 帰:かえ 始:はじ 終:お 続:つづ 変:か 起:お 眠:ねむ 目覚:めざ 開:ひら 開け:あ 閉:と 生き:い 生ま:う 死:し 溢:あふ 流:なが 落:お 咲:さ 散:ち 揺:ゆ 輝:かがや 照:て 燃:も 染:そ 溶:と 響:ひび 鳴:な 消え:き 消し:け 消す:け 消さ:け 来る:く 来て:き 来た:き 来な:こ 来い:こ 来れ:く 出る:で 出て:で 出た:で 出し:だ 出す:だ 出せ:だ 行:い`.split(/\s+/).map((w) => w.split(":")));
const learned = new Map(); try { for (const [k, v] of JSON.parse(localStorage.getItem("toki-kanji") || "[]")) if (typeof k === "string" && typeof v === "string") learned.set(k, v); } catch (e) { /* asked again */ }
const kanjiKey = (run, tail) => run + (/^[ぁ-ゖ]/.test(tail) && (!/^[はがのをにへともで]/.test(tail) || (/[上下]$/.test(run) && /^が[らりるれろっ]/.test(tail))) ? tail[0] : ""); // 来る and 来た are read apart; the particles are no part of a word
const yomiOf = (key, run) => learned.get(key) ?? learned.get(run) ?? SUGGESTED.get(key) ?? SUGGESTED.get(run) ?? "";
function withRuby(text, told = new Map()) { // readings written beside the kanji put in their place; told: which they were, for the same words without one
  let t = written(text).replace(new RegExp(`\\|([^|《\\n]{1,20})《(${YOMI}+)》`, "g"), "$2"), was = ""; const both = new RegExp(`(${RUN})[(《[](${YOMI}+)[)》\\]](${RUN})[(《[](${YOMI}+)[)》\\]]`, "g");
  while (t !== was) { was = t; t = t.replace(both, "$1$3($2$4)"); } // 今(きょ)日(う)
  return t.replace(new RegExp(`(${RUN})([ぁ-ゖ]*)[(《[](${YOMI}+)[)》\\]]([ぁ-ゖ]?)`, "g"), (m, run, okuri, yomi, next) => {
    if (okuri && !(yomi.endsWith(okuri) && yomi.length > okuri.length)) return m; // (la la) after a word is sung, not read
    const key = kanjiKey(run, okuri || next); if (!told.has(key)) told.set(key, okuri ? yomi.slice(0, -okuri.length) : yomi); return yomi + next;
  });
}
function readKanji(text, field = () => undefined) { // field: what the dialog says of a word, before what is known of it
  const told = new Map(), t = withRuby(text, told); return t.replace(new RegExp(`(${RUN})(?=([ぁ-ゖ]{0,2}))`, "g"), (m, run, next) => { const key = kanjiKey(run, next); return field(key, run) ?? told.get(key) ?? (yomiOf(key, run) || m); });
}
function rubyText(html) { // copied from a page: its ruby as 今日(きょう). The page is only read: nothing in it runs or loads
  const doc = new DOMParser().parseFromString(html.replace(/\s*\n\s*/g, " "), "text/html"); doc.querySelectorAll("rp, script, style, rtc").forEach((e) => e.remove());
  doc.querySelectorAll("rt").forEach((e) => { const t = e.textContent.replace(/\s+/g, ""); e.replaceWith(new RegExp(`^${YOMI}+$`).test(t) ? `(${t})` : ""); });
  doc.querySelectorAll("br").forEach((e) => e.replaceWith("\n")); doc.querySelectorAll("p, div, li, tr, h1, h2, h3").forEach((e) => e.append("\n"));
  return doc.body.textContent.replace(/\)\(/g, "").replace(/[ \t]*\n[ \t]*/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
}
function kanjiFields(area, changed) { // under the lyrics: a field for each word in kanji without a reading. read(text): the lyrics to be sung
  const list = el("div"), box = el("div", { id: "kanji", hidden: true }, el("h3", { textContent: "한자 읽는 법" }), para("가나나 한글로 적으세요. 같은 낱말에 모두 쓰이고 다음에도 기억합니다. 한 곳만 다르면 가사에 生(う)まれる처럼 적으세요."), list), fields = new Map();
  area.addEventListener("paste", (e) => { const html = e.clipboardData?.getData("text/html") || ""; if (!/<ruby/i.test(html)) return; e.preventDefault(); area.setRangeText(rubyText(html), area.selectionStart, area.selectionEnd, "end"); area.dispatchEvent(new Event("input")); });
  const make = (key, run, tail) => {
    const input = el("input", { type: "text", value: yomiOf(key, run), autocomplete: "off", spellcheck: false, maxLength: 30 }), row = field(run, input, tail); input.lang = "ja"; row.querySelector("label").lang = "ja"; const f = { run, row, input, own: false };
    input.addEventListener("input", () => { f.own = true; for (const o of fields.values()) if (o.run === run && !o.own && (!o.input.value || o.follows)) { o.input.value = input.value; o.follows = true; } changed(); }); // 見る, 見た: mostly read alike
    input.addEventListener("keydown", (e) => { if (e.key !== "Enter" || e.isComposing) return; const all = [...list.querySelectorAll("input")], next = all[all.indexOf(input) + 1]; if (next) { e.preventDefault(); next.focus(); } });
    return f;
  };
  box.tell = () => {
    const told = new Map(), seen = new Map(); for (const [, run, tail] of withRuby(area.value, told).matchAll(new RegExp(`(${RUN})([ぁ-ゖ]{0,3})`, "g"))) { const key = kanjiKey(run, tail); if (!told.has(key) && !seen.has(key)) seen.set(key, [run, tail]); }
    const keys = [...seen.keys()]; if (box.keys === keys.join()) return; box.keys = keys.join(); box.hidden = !keys.length;
    for (const k of keys) if (!fields.has(k)) fields.set(k, make(k, ...seen.get(k)));
    box.now = keys.map((k) => fields.get(k)); list.replaceChildren(...[...box.now].sort((a, b) => !!a.input.value - !!b.input.value).map((f) => f.row)); // the unknown ones first
  };
  const typed = (k) => { const f = fields.get(k); return f && f.row.isConnected ? f.input.value.replace(/\s+/g, "") || undefined : undefined; }, blank = (k) => { const f = fields.get(k); return !!f && f.row.isConnected && !f.input.value.trim(); };
  box.read = (text) => { const told = new Map(); withRuby(area.value, told); return readKanji(text, (k, run) => typed(k) ?? told.get(k) ?? (blank(k) ? run : undefined)); };
  box.keep = () => { let n = 0; for (const [k, f] of fields) { const v = typed(k) || (f.input.value.trim() && f.input.value.replace(/\s+/g, "")); if (v && v !== SUGGESTED.get(k) && v !== learned.get(k) && box.now.includes(f)) { learned.delete(k); learned.set(k, v); n++; } } if (n) try { localStorage.setItem("toki-kanji", JSON.stringify([...learned].slice(-3000))); } catch (e) { /* for this visit */ } };
  return box;
}
function splitLyrics(text) {
  const body = written(text).replace(/\s+$/, ""); // a trailing newline from a paste does not switch to one-per-line
  if (body.includes("\n")) { // one lyric per line; an empty line keeps the old. Verses (several to a line) are read through
    const rows = body.split("\n"); return rows.some((l) => /\S\s+\S/.test(l) || splitLyrics(l).length > 2) ? rows.flatMap((l) => splitLyrics(l)) : rows.map((l) => l.replace(/\s+/g, ""));
  }
  const t = body.trim(); if (!t) return []; if (/^(\+[~*]|AP)$/.test(t)) return [t]; // OpenUtau's holds and a breath: one lyric each
  if (/\s/.test(t)) return t.split(/\s+/).flatMap((w) => { // kimi ga: by syllable; one syllable (san), or what is no romaji, stays whole
    if (!/^[A-Za-z+ー-]+$/.test(w)) return splitLyrics(w); const p = splitLyrics(w), C = "[bcdfghjklmnprstvwyz]{0,3}[aiueo]";
    return !new RegExp(`^${C}n$`, "i").test(w) && p.every((x) => new RegExp(`^(${C}っ?|n|[+ー-])$`, "i").test(x)) ? p : [w];
  });
  const out = [], V = /[aiueoAIUEO]/, cons = (c) => /[A-Za-z]/.test(c) && !V.test(c);
  for (let i = 0; i < t.length; i++) { // written together: one note per kana or hangul syllable, a romaji syllable per note
    const ch = t[i], next = t[i + 1] || "", last = out[out.length - 1];
    if (/[、。，．,.!！?？…・「」『』()（）♪~〜"“”'‘’:;—–]/.test(ch) && ch !== "〜" && ch !== "~") continue; // punctuation is not sung
    if (last !== undefined && HAS_KANJI.test(ch) && HAS_KANJI.test(last)) { out[out.length - 1] += ch; continue; } // a word whose reading is not known yet stays whole
    if (last !== undefined && /[ゃゅょぁぃぅぇぉゎャュョァィゥェォヮっッ]/.test(ch)) { out[out.length - 1] += ch; continue; }
    if (!/[A-Za-z]/.test(ch)) { out.push(ch); continue; }
    if (/m/i.test(ch) && /[bmp]/i.test(next) && last !== undefined && V.test(last.slice(-1))) { out.push("n"); continue; } // shimbun, sampo: the n is written m there
    if (cons(ch) && (ch.toLowerCase() === next.toLowerCase() || /^tc$/i.test(ch + next)) && ch.toLowerCase() !== "n" && last !== undefined) { out[out.length - 1] += "っ"; continue; } // tt -> っ on the note before
    const open = last !== undefined && !/['’]/.test(t[i - 1]) && /[A-Za-z]$/.test(last) && !V.test(last.slice(-1)) && !(last.toLowerCase() === "n" && !V.test(ch) && ch.toLowerCase() !== "y");
    if (open) out[out.length - 1] += ch; else out.push(ch);
  }
  return out;
}
function phraseAround(beat) { // the phrase the voice sings around this beat: its first note and its stretch
  const now = timing(), t = [sung, job && job.take].find((x) => x && x.segments.length && x.when === now), inside = (a, b) => byTime().filter((n) => n.start > a - 0.01 && n.start < b).map((n) => n.id);
  if (t) for (const s of t.segments) { const [a, b] = spanOf(t, s); if (beat >= a - NEAR && beat < b + 0.5 && byId(s.first)) return { first: s.first, ids: inside(a, b), a: Math.max(0, a), b }; }
  const order = byTime(); let run = []; // not sung yet: rests of a beat or more part the phrases
  for (const n of order) { if (run.length && apart(run[run.length - 1].start + run[run.length - 1].len, n.start) >= 1 - NEAR) { if (beat < n.start) break; run = []; } run.push(n); }
  const last = run[run.length - 1]; if (run.length && sung && sung.no === songNo && lasts(run[0].start, last.start + last.len - run[0].start) > 11.5) { // the voice cuts a long passage in two: where it did the last time
    const starts = new Set(sung.segments.map((x) => x.first)); let i = 0, j = run.length;
    for (let k = 1; k < run.length; k++) if (starts.has(run[k].id) && run[k].start - run[k - 1].start - run[k - 1].len > NEAR) { if (run[k].start <= beat + NEAR) i = k; else { j = k; break; } }
    run = run.slice(i, j);
  }
  return run.length ? { first: run[0].id, ids: run.map((n) => n.id), a: run[0].start, b: run[run.length - 1].start + run[run.length - 1].len } : null;
}
function anotherTake(reset = false) {
  const at0 = selected.size ? Math.min(...selectedNotes().map((n) => n.start)) : playhead, p = phraseAround(at0); if (!p) return status("음표가 없습니다.");
  const now = p.ids.map((id) => proj.takes[id]).find((x) => x); // under whichever note began the phrase when it was chosen
  if (reset && !now) return status("이 구절은 다르게 부른 적이 없습니다.");
  remember(); const k = (now || 1) + 1; for (const id of p.ids) delete proj.takes[id]; if (!reset) proj.takes[p.first] = k; edited(p.a); changed();
  playRange(p.a, p.b + 0.5); status(reset ? "처음 부른 대로 되돌렸습니다." : `다르게 부르기: ${k}번째`);
}
function playSelection() { const s = selected.size ? spanChosen() : null; if (!s) return status(PICK); if (playing) return pause(); playRange(s[0], s[1] + 0.25); }
function playEdited() { if (playing) return pause(); playRange(Math.max(0, editedAt - 1), Math.max(song().end, editedAt) + 1); }
function syncLoop() { const b = $("loop"); b.setAttribute("aria-pressed", String(loop.on)); b.disabled = !(loop.b > loop.a) && !selected.size && !proj.notes.length; }
function toggleLoop() { // with no stretch set: the selection, else the whole song
  if (!loop.on && (!(loop.b > loop.a) || selected.size > 1)) { const s = selected.size ? spanChosen() : [0, song().end]; if (!s || !(s[1] > s[0])) return status("반복할 구간이 없습니다."); [loop.a, loop.b] = s; }
  loop.on = !loop.on; syncLoop(); draw(); status(loop.on ? `반복 구간: ${position(loop.a)} – ${position(loop.b)}` : "반복 끔"); if (playing) { const p = playhead; pause(); playhead = p; play(); }
}

// ---------------------------------------------------------------- dialogs
let opener = null, fieldId = 0, byPointer = false;
document.addEventListener("pointerdown", (e) => { byPointer = true; const a = document.activeElement; if (a && a !== e.target && a.matches("#lyricBox, #panelLyric, #backOffset") && e.target.closest("#expr, #overview, #sliders")) a.blur(); }, true); // what was typed is entered before the drag takes its snapshot
document.addEventListener("keydown", () => { byPointer = false; }, true);
function dialog(title, body, onOk, okText = "확인", info = false) {
  opener = byPointer ? null : document.activeElement; // opened with the mouse: the keys go back to the roll afterwards
  $("dlgTitle").textContent = title; $("dlgBody").replaceChildren(...(Array.isArray(body) ? body : [body])); $("dlgExtra").replaceChildren();
  $("dlgOk").disabled = false; $("dlgOk").textContent = info ? "닫기" : okText; $("dlgCancel").hidden = info;
  $("dlg").onclose = () => { const ok = $("dlg").returnValue === "ok"; const back = opener && opener.isConnected && opener !== document.body ? opener : $("rollWrap"); opener = null; back.focus({ preventScroll: true }); if (ok && onOk) onOk(); if (!fresh()) scheduleAuto(); };
  $("dlg").returnValue = ""; $("dlg").showModal(); $("dlgBody").scrollTop = 0;
}
const WRITING = "toki-lyrics"; // lyrics being written, until the dialog is closed: a phone may drop the page while its user looks something up
function keepWriting(area, how) { area.addEventListener("input", () => { try { sessionStorage.setItem(WRITING, JSON.stringify({ ...how, text: area.value })); } catch (e) { /* storage blocked */ } }); }
$("dlg").addEventListener("close", () => { try { sessionStorage.removeItem(WRITING); } catch (e) { /* storage blocked */ } });
function writeOn() { // the dialog as it was when the page went
  let w = null; try { w = JSON.parse(sessionStorage.getItem(WRITING) || "null"); } catch (e) { /* storage blocked */ } if (!w || !String(w.text || "").trim()) return;
  if (w.picked && proj.notes.length) { selected = new Set(w.picked.filter(byId)); draw(); lyricsDialog(); } else songFromLyrics(!!w.anew || proj.notes.length > 0);
  const a = $("lyricsArea"); a.value = w.text; a.dispatchEvent(new Event("input"));
}
$("hintLyrics").onclick = () => songFromLyrics(); $("hintOpen").onclick = () => $("file").click();
$("dlgCancel").onclick = () => $("dlg").close("cancel");
$("dlg").addEventListener("invalid", (e) => { const d = e.target.closest("details"); if (d) d.open = true; }, true); // a wrong value in the folded part can be seen
function el(tag, props = {}, ...kids) { const n = Object.assign(document.createElement(tag), props); n.append(...kids.filter((k) => k !== null)); return n; }
function field(text, input, unit = "") { if (!input.id) input.id = "field" + ++fieldId; return el("div", { className: "field" }, el("label", { htmlFor: input.id, textContent: text }), el("span", {}, input, unit ? el("small", { textContent: " " + unit }) : null)); }
function check(text, on, note = "") { const input = el("input", { type: "checkbox", checked: on, id: "field" + ++fieldId }); return [input, el("p", { className: "check" }, input, el("label", { htmlFor: input.id }, text, note ? el("small", { textContent: note }) : null))]; }
const select = (options, value) => { const s = el("select", {}, ...options.map(([v, t]) => el("option", { value: v, textContent: t }))); s.value = value; return s; };
const para = (textContent, className = "muted") => el("p", { className, textContent });
function lyricsDialog() {
  const order = byTime(), only = selected.size === 1 ? order.findIndex((n) => selected.has(n.id)) : -1, target = only >= 0 ? order.slice(only) : order.filter((n) => !selected.size || selected.has(n.id)); if (!target.length) return songFromLyrics(); // one note: from there on
  const start = target.map(lyricText).join("\n"), area = el("textarea", { value: start, id: "lyricsArea", spellcheck: false }), count = el("p", { id: "lyricsCount" }), chips = el("div", { className: "chips", id: "lyricsPreview" });
  const [more, moreRow] = check("남는 가사만큼 음표 추가", target[target.length - 1] === order[order.length - 1]), tail = target[target.length - 1], after = order[order.indexOf(tail) + 1], extraLen = Math.max(gridStep(), Math.min(1, tail.len)), room = after ? after.start - tail.start - tail.len : Infinity, warn = unreadLine(), rows0 = start.split("\n"); let timer = 0;
  area.setAttribute("aria-describedby", "lyricsHelp lyricsCount");
  const byLine = () => { const rows = area.value.replace(/\s+$/, "").split("\n"); return rows.length === target.length && rows.some((r, i) => r === rows0[i]) ? rows.map((r) => kanji.read(r)).map((r) => (/\[/.test(r) ? r : r.replace(/\s+/g, ""))) : null; }; // the list as it was, with some lines changed: a long lyric stays on its note
  const kanji = kanjiFields(area, () => show());
  const parts = () => { const all = byLine(); if (all) return all; const t = kanji.read(area.value); return /\[/.test(t) ? t.replace(/\s+$/, "").split("\n") : target.length === 1 && !/\s/.test(t.trim()) && splitLyrics(t).length <= 1 ? [t.trim()] : splitLyrics(t); };
  const show = () => {
    kanji.tell(); const p = parts(), n = p.filter(Boolean).length, over = p.length - target.length; count.textContent = `가사 ${n}개, 음표 ${target.length}개` + (over > 0 ? ` (가사 ${over}개 남음)` : ""); moreRow.hidden = over <= 0 || p.slice(target.length).filter(Boolean).length * extraLen > room + NEAR; if (moreRow.hidden && after) more.checked = false; warn.tell(p.slice(0, more.checked ? undefined : target.length).filter((t) => t && !/\[/.test(t)));
    chips.replaceChildren(...p.slice(0, 200).map((t, i) => { const c = el("span", { textContent: t || "·" }); if (i >= target.length) c.className = "over"; else if (t && !/\[/.test(t) && readings.get(t) === null) { c.className = "bad"; c.title = WHY_UNREAD(t); } return c; }));
    clearTimeout(timer); timer = setTimeout(async () => { const ask = p.filter((t) => t && !/\[/.test(t) && !readings.has(t)); if (ask.length && voiceReady) { await checkLyrics(ask); if (area.isConnected) show(); } }, 250);
  };
  area.addEventListener("input", show); keepWriting(area, { picked: [...selected] }); show();
  dialog(`가사 입력 (${only >= 0 ? "선택한 음표부터" : selected.size ? "선택한 음표" : "음표"} ${target.length}개)`, [
    el("p", { className: "muted", id: "lyricsHelp", textContent: "한 글자씩 음표에 들어갑니다. 가나, 한글 발음, 로마자를 쓸 수 있습니다. 앞 소리를 이으려면 ー를 적으세요." }),
    el("label", { htmlFor: "lyricsArea", className: "sr", textContent: "가사" }), area, count, chips, warn, kanji, moreRow], () => {
    kanji.keep(); const p = parts(); if (area.value === start && kanji.hidden) return; if (!p.some(Boolean)) return;
    const before = snapshot(); let n = 0; target.forEach((note, i) => { if (p[i] && setLyric(byId(note.id) || note, p[i])) n++; });
    let made = 0; if (more.checked && p.length > target.length) { let b = tail.start + tail.len; for (const t of p.slice(target.length)) { if (!t) continue; const m = addNote(b, tail.tone, extraLen, t); setLyric(m, t); selected.add(m.id); b += extraLen; made++; } trimAround(new Set(selected)); }
    if (!n && !made) return void (redNotes() && status(redNotes().trim(), true)); const left = more.checked ? 0 : Math.max(0, p.length - target.length); remember(before); edited(target[0].start); changed(); coachStep(1); status(`가사 ${n}개를 바꿨습니다${made ? `. 음표 ${made}개를 추가했습니다` : ""}.${left ? ` 남은 가사 ${left}개는 넣지 않았습니다.` : ""}${redNotes()}`);
  });
  setTimeout(() => { area.focus(); area.select(); }, 0);
}
const redNotes = () => { const n = proj.notes.filter(unread).length; return n ? ` 빨간 음표 ${n}개는 가사를 고쳐야 합니다.` : ""; };
function unreadLine() { // under the lyrics: what in them cannot be sung, and what to write
  const p = el("p", { className: "badText", hidden: true }); p.setAttribute("role", "status");
  p.tell = (texts) => { const bad = [...new Set(texts.filter((t) => readings.get(t) === null))]; p.hidden = !bad.length; p.textContent = bad.length ? `읽을 수 없는 글자: ${bad.slice(0, 6).join(", ")}${bad.length > 6 ? " 등" : ""}.` + (bad.some((t) => HAS_KANJI.test(t)) ? " 한자는 아래에 읽는 법을 적으세요." : "") : ""; }; return p;
}
const TUNE = [67, 69, 72, 69, 72, 74, 72, 69]; // a plain up and down on five notes, to be changed by dragging
function songFromLyrics(anew = false, text = "") { // anew: in place of the song there is; an empty score: the lyrics first, the notes made for them
  const area = el("textarea", { id: "lyricsArea", spellcheck: false, placeholder: "さくら さくら\nのやまも さとも" }), count = el("p", { id: "lyricsCount" }), chips = el("div", { className: "chips", id: "lyricsPreview" }), tune = select([["wave", "오르내리는 멜로디"], ["flat", "같은 높이"]], "wave"), warn = unreadLine(), kanji = kanjiFields(area, () => show()), from = anew ? 0 : Math.round(playhead); let timer = 0; // from: where the playhead was put, past the introduction of a backing
  const lines = () => kanji.read(area.value).split("\n").map((l) => splitLyrics(l)).filter((l) => l.length);
  const show = () => { kanji.tell(); const L = lines(), all = L.flat(); count.textContent = all.length ? `${L.length}줄, 음표 ${all.length}개` : ""; warn.tell(all); $("dlgOk").disabled = !all.length; chips.replaceChildren(...all.slice(0, 200).map((t) => { const c = el("span", { textContent: t }); if (readings.get(t) === null) { c.className = "bad"; c.title = WHY_UNREAD(t); } return c; })); clearTimeout(timer); timer = setTimeout(async () => { const ask = all.filter((t) => !readings.has(t)); if (ask.length && voiceReady) { await checkLyrics(ask); if (area.isConnected) show(); } }, 250); };
  area.addEventListener("input", show); keepWriting(area, { anew });
  dialog("가사로 음표 만들기", [para("한 글자가 음표 하나, 한 줄이 한 구절이 됩니다. 가나, 한글 발음, 로마자를 쓸 수 있습니다."), el("label", { htmlFor: "lyricsArea", className: "sr", textContent: "가사" }), area, count, chips, warn, kanji, field("음높이", tune), from ? para(`${position(from)}부터 만듭니다.`) : null].filter(Boolean), () => {
    kanji.keep(); const L = lines(); if (!L.length) return; if (anew) newProject(false); else { remember(); songNo++; } let b = from; const base = selected = new Set();
    for (const row of L) { row.forEach((t, i) => { const last = i === row.length - 1; addNote(b, tune.value === "flat" ? 69 : last ? 67 : TUNE[i % TUNE.length], last ? 2 : 1, t); b += last ? 2 : 1; }); b = barAfter(b + 1); }
    selected = base; playhead = from; edited(from); changed(); zoomFit(); coachStep(0); coachStep(1); status(`음표 ${proj.notes.length}개를 만들었습니다.${redNotes()}`);
  }, "음표 만들기"); area.value = text; show(); setTimeout(() => area.focus(), 0);
}
// tempo and metre: at the start of the song, and where they change after it (a beat; for the metre a bar, from 0)
function setChange(kind, at, value) { // value null: the change goes
  remember(); const sig = kind === "sig", key = sig ? "sigs" : "tempos"; if (playing && !sig) pause(); // the metre is not heard
  if (at < NEAR) { proj[kind] = value; if (!sig && proj.tempos) proj.tempos = [...proj.tempos]; }
  else { const l = (proj[key] || []).filter(([x]) => Math.abs(x - at) > NEAR); if (value) l.push([at, ...[value].flat()]); l.sort((a, b) => a[0] - b[0]); if (l.length) proj[key] = l; else delete proj[key]; }
  if (!sig) edited(at); changed(); status(value ? (sig ? `박자 ${value.join("/")}` : `템포 ${+value.toFixed(2)} BPM`) + (at < NEAR ? "" : ` (${sig ? `${at + 1}마디` : position(at)}부터)`) : `${sig ? "박자" : "템포"} 변경을 지웠습니다.`);
}
function dropButton(kind, at) { if (!(proj[kind + "s"] || []).some(([x]) => Math.abs(x - at) < NEAR)) return; const b = el("button", { type: "button", textContent: "변경 지우기" }); b.onclick = () => { $("dlg").close("cancel"); setChange(kind, at, null); }; $("dlgExtra").replaceChildren(b); }
function tempoDialog(at = playhead, add = false) { // the stretch this beat is in; add: a change here
  const from = add ? tick(at) : proj.tempos ? rowAt(paces(proj), at + NEAR, 0)[0] : 0, was = tempoAt(from);
  const input = el("input", { type: "number", min: 30, max: 300, step: "any", value: +was.toFixed(3) }), taps = [], tap = el("button", { type: "button", className: "chip", textContent: "탭 템포" });
  tap.onclick = () => { const t = performance.now(); if (taps.length && t - taps[taps.length - 1] > 2500) taps.length = 0; taps.push(t); if (taps.length > 2) input.value = clamp((60000 * (taps.length - 1)) / (t - taps[0]), 30, 300).toFixed(1); };
  const find = backing && !from && !proj.tempos ? el("button", { type: "button", className: "chip", textContent: "반주에서 찾기" }) : null, told = para(""); let beat = null; told.hidden = true;
  if (find) find.onclick = async () => { find.disabled = true; find.textContent = "찾는 중…"; const r = await findBeat(); find.disabled = false; find.textContent = "반주에서 찾기"; if (!input.isConnected) return; beat = r; if (r) input.value = r.bpm; told.textContent = r ? "첫 박 위치도 함께 맞춥니다." : "반주에서 일정한 템포를 찾지 못했습니다."; told.hidden = false; };
  dialog("템포", [field("템포", input, "BPM"), el("div", { className: "pair" }, tap, find), told, from || proj.tempos ? para(`${position(from)}부터 적용됩니다.`) : null].filter(Boolean), () => {
    const v = Number(input.value); if (!(v >= 30 && v <= 300)) return status("템포는 30–300 BPM으로 입력하세요.", true); if (beat && v === beat.bpm && backing && proj.backing) return followBeat(beat); if (Math.abs(v - was) < 1e-6) return add && status("앞과 같은 템포입니다."); setChange("tempo", from, v);
  });
  dropButton("tempo", from); setTimeout(() => input.select(), 0);
}
function sigDialog(at = playhead, add = false) { // a metre changes at a bar line only
  const from = add ? barNo(at) : metreAt(at).bar, { n: n0, d: d0 } = metreAt(barStart(from));
  const n = el("input", { type: "number", min: 1, max: 32, step: 1, value: n0 }), u = select([1, 2, 4, 8, 16, 32].map((x) => [String(x), String(x)]), String(d0));
  dialog("박자", [field("마디당 박 수", n), field("박 단위", u), para(`${from || proj.sigs ? `${from + 1}마디부터` : "곡 전체에"} 적용됩니다. 소리는 바뀌지 않습니다.`)], () => { const v = Math.round(Number(n.value)); if (!(v >= 1 && v <= 32)) return status("마디당 박 수는 1–32로 입력하세요.", true); if (v === n0 && Number(u.value) === d0) return add && status("앞과 같은 박자입니다."); setChange("sig", from, [v, Number(u.value)]); });
  dropButton("sig", from);
}
const flagAt = (p) => flags.find((f) => f.w && p.x >= f.x - 2 && p.x <= f.x + f.w + 2) || flags.find((f) => Math.abs(p.x - f.at) < 4);
const editFlag = (f) => (f.kind === "sig" ? sigDialog(f.beat) : tempoDialog(f.beat));
function rulerMenu(p, e) { // right click or double click in the ruler; on the nearest beat (Shift: right there)
  const f = flagAt(p), m = metreAt(p.beat), b = Math.max(0, p.free ? snap(p.beat, true) : Math.min(m.end, m.at + Math.round((p.beat - m.at) / m.unit) * m.unit)), what = f && (f.kind === "sig" ? "박자" : "템포"), where = f ? f.beat : b;
  popup("popup", f ? `${position(f.beat)}, ${f.text}` : position(b), [...(f ? [[`${what} 고치기…`, "", () => editFlag(f)], ...(f.beat ? [[`${what} 변경 지우기`, "", () => setChange(f.kind, f.kind === "sig" ? f.bar : f.beat, null)]] : [])] : []),
    ...(f && f.kind === "tempo" ? [] : [["템포 바꾸기…", "", () => tempoDialog(where, true)]]), ...(f && f.kind === "sig" ? [] : [["박자 바꾸기…", "", () => sigDialog(f ? where : p.beat, true)]])], e.clientX, e.clientY);
}
let popped = null;
function closePopup(back = false) { if (!popped) return; popped.remove(); popped = null; if (back) $("rollWrap").focus({ preventScroll: true }); }
function popup(id, title, items, x, y, byKey = false) { // the menu at the pointer, of a note or of the ruler. items: as in MENUS; a title is shown where what was hit has no mark of its own
  closePopup(); const ul = el("ul", { tabIndex: -1 }, title ? el("li", { className: "title", textContent: title }) : ""), all = []; ul.setAttribute("role", "menu"); ul.setAttribute("aria-label", title || "음표");
  for (const it of items) {
    if (!it) { const r = el("li", { className: "rule" }); r.setAttribute("role", "separator"); ul.append(r); continue; }
    const [text, key, f, can] = it, ok = !can || can[0](), b = el("button", { type: "button", tabIndex: -1, title: ok ? "" : can[1] }, el("span", { textContent: text }), el("kbd", { textContent: key })), li = el("li", {}, b);
    b.setAttribute("role", "menuitem"); b.setAttribute("aria-disabled", String(!ok)); li.setAttribute("role", "none"); b.onclick = () => { if (!ok) return status(can[1] + "."); closePopup(true); f(); }; ul.append(li); all.push(b);
  }
  ul.oncontextmenu = (e) => e.preventDefault();
  ul.onkeydown = (e) => { const k = all.indexOf(document.activeElement), go = { ArrowDown: (k + 1) % all.length, ArrowUp: (k < 1 ? all.length : k) - 1, Home: 0, End: all.length - 1 }[e.key]; if (go !== undefined) all[go].focus(); else if (e.key === "Escape" || e.key === "Tab") closePopup(true); else return; e.preventDefault(); e.stopPropagation(); };
  popped = el("div", { id, className: "popup" }, ul); document.body.append(popped); const r = ul.getBoundingClientRect(); ul.style.left = Math.max(4, Math.min(x, innerWidth - r.width - 4)) + "px"; ul.style.top = Math.max(4, Math.min(y, innerHeight - r.height - 4)) + "px"; (byKey ? all[0] : ul).focus({ preventScroll: true });
}
document.addEventListener("pointerdown", (e) => { if (!popped || popped.contains(e.target)) return; closePopup(true); if (e.target.closest("canvas, #rollWrap") && !(e.button === 2 && e.target.id === "roll" && at(e).y < RULER)) e.stopPropagation(); }, true); // beside it a click only closes it; a right click in the ruler, as one on a note, opens the next
for (const t of ["wheel", "resize", "blur"]) window.addEventListener(t, (e) => { if (!(popped && e.target.closest && popped.contains(e.target))) closePopup(); }, { passive: true });
function propsDialog() { // one note or many: only what is typed over is changed
  const ns = selectedNotes().sort((a, b) => a.start - b.start); if (!ns.length) return status(PICK);
  const one = ns.length === 1 ? ns[0] : null, first = ns[0], inputs = [];
  const num = (get, set, o, f = (v) => v) => {
    const vals = ns.map(get), mixed = vals.some((v) => v !== vals[0]), v0 = mixed || vals[0] === undefined || vals[0] === null ? "" : String(+f(vals[0]).toFixed(4));
    const input = el("input", { type: "number", step: "any", value: v0, placeholder: mixed ? "여러 값" : o.auto || "자동", title: o.tip || "" }); if (o.min !== undefined) { input.min = o.min; input.max = o.max; } inputs.push({ input, v0, set, o }); return field(o.name, input, o.unit);
  };
  const tone = el("input", { type: "text", value: ns.every((n) => n.tone === first.tone) ? toneName(first.tone) : "", placeholder: "여러 값", size: 6 }), tone0 = tone.value, unit = beatUnit(first.start), bar0 = barNo(first.start);
  const start = one && el("input", { type: "number", min: 1, step: 1, value: bar0 + 1 }), beat = one && el("input", { type: "number", min: 1, step: "any", value: +((one.start - barStart(bar0)) / unit + 1).toFixed(4) }), pos0 = one && start.value + "/" + beat.value; if (one) { start.setAttribute("aria-label", "마디"); beat.setAttribute("aria-label", "박"); }
  const cons = ns.filter((n) => { const r = readingOf(n); return r && r.length > 1 && !VOWEL.test(r[0]); });
  const prop = (p) => num((n) => n.expr && n.expr[p.k], (n, v) => { n.expr ||= {}; if (v === null) delete n.expr[p.k]; else n.expr[p.k] = v; if (!Object.keys(n.expr).length) delete n.expr; }, p);
  const kind = select([["", "자동 (허스키)"], ...ROUGH_TYPES.map(([, t], i) => [String(i + 1), t])], String(first.expr?.rough_type ?? "")), kind0 = kind.value;
  dialog(one ? `세부 속성: "${one.lyric}"` : `세부 속성: 음표 ${ns.length}개`, [
    el("h3", { textContent: "음표" }), one ? el("div", { className: "field" }, el("span", { textContent: "시작" }), el("span", {}, start, el("small", { textContent: " 마디 " }), beat, el("small", { textContent: " 박" }))) : null,
    num((n) => n.len / unit, (n, v) => { if (v !== null) n.len = v * unit; }, { name: "길이", unit: "박", min: 0.01 / unit, max: 1000 / unit, auto: " " }), field("높이", tone, "예: A4, C#5"),
    cons.length ? num((n) => (cons.includes(n) ? n.ph_len && n.ph_len[0] : cons[0].ph_len && cons[0].ph_len[0]), (n, v) => { if (!cons.includes(n)) return; const l = n.ph_len ? [...n.ph_len] : [null]; l[0] = v === null ? null : v / 1000; if (l.some(Number.isFinite)) n.ph_len = l; else delete n.ph_len; }, { name: "첫 자음 길이", unit: "ms", min: 5, max: 600 }, (v) => v * 1000) : null,
    el("h3", { textContent: "표현" }), ...PROPS.filter((p) => p.main).map(prop),
    el("details", {}, el("summary", { textContent: "더 보기" }), ...PROPS.filter((p) => !p.main && (!(p.kept || dead(p.k)) || ns.some((n) => n.expr && n.expr[p.k] !== undefined))).map(prop), field("거칠기 종류", kind)),
    para("비워 두면 창법에 따라 자동으로 정해집니다.")].filter(Boolean), () => {
    const before = snapshot(), wrong = [];
    for (const { input, v0, set, o } of inputs) { if (input.value === v0 && !(input.cleared && v0 === "")) continue; const v = input.value.trim() === "" ? null : Number(input.value); if (v !== null && !(v >= o.min && v <= o.max)) { wrong.push(`${o.name} ${o.min}–${o.max}`); continue; } for (const n of ns) set(n, v); }
    if (kind.value !== kind0 || (kind.cleared && !kind.value)) for (const n of ns) { n.expr ||= {}; if (kind.value) n.expr.rough_type = Number(kind.value); else delete n.expr.rough_type; if (!Object.keys(n.expr).length) delete n.expr; }
    if (tone.value.trim() !== tone0) { const t = toneOf(tone.value); if (t === null) wrong.push("높이 (예: A4)"); else for (const n of ns) n.tone = t; }
    if (one && start.value + "/" + beat.value !== pos0) { const to = barStart(Number(start.value) - 1), b = to + (beat.value === pos0.split("/")[1] ? one.start - barStart(bar0) : (Number(beat.value) - 1) * beatUnit(to)); if (b >= 0 && Number.isFinite(b)) { const was = one.start; one.start = b; moveCurves([[was, was + one.len]], b - was); } else wrong.push("시작"); }
    if (same(before, snapshot())) return wrong.length && status(`범위를 벗어난 값: ${wrong.join(", ")}`, true);
    remember(before); if (one) trimAround(new Set([one.id])); edited(Math.min(...ns.map((n) => n.start))); changed(); status(`음표 ${ns.length}개의 속성을 바꿨습니다.` + (wrong.length ? ` 범위를 벗어나 제외한 값: ${wrong.join(", ")}` : ""), wrong.length > 0);
  });
  const reset = el("button", { type: "button", textContent: "초기화" }); reset.onclick = () => { for (const { input, o } of inputs) if (o.name !== "길이") { input.value = ""; input.cleared = true; } kind.value = ""; kind.cleared = true; }; $("dlgExtra").replaceChildren(reset);
}
function curveDialog() {
  const L = LANE[lane], s = spanChosen(), span = `${L.min} – ${L.max}`.replace("-", "−"); if (!s) return status(NEED_SPAN);
  const a = el("input", { type: "number", step: "any", min: L.min, max: L.max, value: +(valueAt(lane, s[0])).toFixed(L.digits) }), b = el("input", { type: "number", step: "any", min: L.min, max: L.max, value: +(valueAt(lane, s[1])).toFixed(L.digits) });
  dialog(`${L.name} 값 입력`, [para(`${position(s[0])} – ${position(s[1])}`), field("시작 값", a, L.unit), field("끝 값", b, L.unit), para(`범위: ${span}`)], () => {
    const x = Number(a.value), y = Number(b.value); if (![x, y].every((v) => v >= L.min && v <= L.max)) return status(`${L.name} 범위는 ${span}입니다.`, true);
    const i0 = Math.ceil(s[0] / STEP - NEAR), i1 = Math.floor(s[1] / STEP + NEAR); editCurve((m) => { for (let i = i0; i <= i1; i++) { const v = x + (y - x) * (i1 > i0 ? (i - i0) / (i1 - i0) : 0); if (Math.abs(v - L.neutral) < 1e-6) delete m[i]; else m[i] = +v.toFixed(L.digits + 2); } }, `${L.name} 곡선을 바꿨습니다.`);
  });
  setTimeout(() => a.select(), 0);
}
function songDialog() {
  const title = el("input", { type: "text", value: proj.title, maxLength: 120, className: "wide" }), [whisper, w] = check("모음 무성화 (き, く, し 등)", proj.whisper && !dead("whisper"), dead("whisper") ? DEAD_TEXT.whisper : ""), [vibrato, v] = check("긴 음에 비브라토", proj.vibrato && !dead("vibrato"), dead("vibrato") ? DEAD_TEXT.vibrato : "");
  for (const [k, box] of [["whisper", whisper], ["vibrato", vibrato]]) if (dead(k)) box.disabled = true;
  dialog("노래 설정", [field("제목", title), v, w], () => { const on = (k, box) => (box.disabled ? proj[k] : box.checked); if (title.value.trim() === proj.title && on("whisper", whisper) === proj.whisper && on("vibrato", vibrato) === proj.vibrato) return; remember(); proj.title = title.value.trim(); proj.whisper = on("whisper", whisper); proj.vibrato = on("vibrato", vibrato); edited(0); syncHeader(); changed(); status("노래 설정을 저장했습니다."); });
}
function settingsDialog() {
  const cfg = readEngineConfig(), where = select([["auto", "자동"], ["cpu", "CPU"], ...("gpu" in navigator || cfg.device === "gpu" ? [["gpu", "그래픽 카드"]] : [])], cfg.device), threads = el("input", { type: "number", min: 1, max: 16, value: cfg.threads });
  const preview = select([["10", "빠름"], ["20", "보통"], ["40", "최고 (느림)"]], String(cfg.preview)), [auto, autoRow] = check("바뀐 구절 자동 합성", cfg.auto);
  dialog("설정", [field("미리듣기 음질", preview), para("내보낼 때는 항상 최고 음질로 합성합니다."), autoRow,
    field("합성 장치", where, voiceReady ? `(현재 ${device === "gpu" ? "그래픽 카드" : "CPU"})` : ""), field("CPU 스레드", threads, `/ ${navigator.hardwareConcurrency || "?"}`),
    self.crossOriginIsolated ? null : para("이 창에서는 스레드를 하나만 쓸 수 있습니다. 새로고침하세요.")].filter(Boolean), () => {
    const t = Math.round(Number(threads.value)), next = { device: where.value, threads: t >= 1 && t <= 16 ? t : cfg.threads, preview: Number(preview.value), auto: auto.checked };
    unsavedConfig = null; try { localStorage.setItem("toki-engine", JSON.stringify(next)); } catch (e) { unsavedConfig = next; }
    if (next.device !== cfg.device || next.threads !== cfg.threads) startEngine(); else { syncRender(); status(unsavedConfig ? "설정을 바꿨습니다. 브라우저에 저장하지 못해 다음에 다시 정해야 합니다." : "설정을 저장했습니다."); if (!next.auto) clearTimeout(autoTimer); }
  });
}
function singerDialog() {
  const dl = (rows) => el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })]));
  dialog("히나세 토키", [el("img", { src: "logo.svg", alt: "", width: 56, height: 56 }), dl([["음성", "toki-1.6 (DiffSinger)"], ["언어", "일본어"], ["라이선스", "CC BY-NC-SA 4.0"], ["사용 조건", "비상업 이용, \"Hinase Toki\" 표기"]]), el("p", { className: "links" }, el("a", { href: "https://huggingface.co/HinaseToki/toki-1.6", target: "_blank", rel: "noopener", textContent: "음성 모델" }), el("a", { href: "https://github.com/HinaseToki/hinase-toki", target: "_blank", rel: "noopener", textContent: "합성 엔진" }))], null, "닫기", true);
}
function help() {
  const left = [...(touchy ? [["터치", [["빈 칸 누르기", "음표 추가"], ["길게 누른 채 끌기", "긴 음표"], ["음표 한 번 더 누르기", "가사 입력"], ["선택 도구로 길게 누르기", "음표 함께 선택"], ["두 손가락", "확대, 이동"]]]] : []),
    ["재생", [["Space", "재생 / 일시정지"], ["Shift+Space", "선택한 음표 재생"], ["E", "수정한 곳부터 재생"], ["R", "구간 반복"], ["Shift+눈금자 드래그", "반복 구간 지정"], ["눈금자 오른쪽 클릭", "템포, 박자 변경"], ["Home / End", "처음 / 끝"], ["Page Up / Page Down", "한 마디 앞 / 뒤"], ["Ctrl+Enter", "합성"], ["T, Shift+T", "다르게 부르기, 되돌리기"]]],
    ["편집", [["Ctrl+Z, Ctrl+Y", "되돌리기, 다시 하기"], ["Ctrl+C X V A", "복사, 잘라내기, 붙여넣기, 모두 선택"], ["Ctrl+Shift+V", "표현만 붙여넣기"], ["Ctrl+L", "가사 입력"], ["Ctrl+S, Ctrl+O", "저장, 열기"]]],
    ["보기", [["Ctrl+휠, + −", "가로 확대"], ["Alt+휠", "세로 확대"], ["0", "전체 보기"], ["휠 버튼 드래그", "이동"], ["I O L B", "피치, 음소, 표현, 반주 표시"]]]], right = [
    ["음표", [["1 – 5", "선택, 그리기, 지우개, 자르기, 피치 펜"], ["더블클릭, Enter", "가사 입력"], ["P", "세부 속성"], ["← →", "이전 / 다음 음표"], ["↑ ↓", "반음 (Ctrl: 옥타브)"], ["Ctrl+← →", "이동"], ["Shift+← →", "길이"], ["Shift+클릭", "범위 선택"], ["Ctrl+Shift+← →", "선택 늘리기 / 줄이기"], ["S", "마우스 위치에서 자르기"], ["Ctrl+U", "합치기"], ["G", "다음 음표까지 빈틈 메우기"], ["Ctrl+D", "이어서 복제"], ["N", "재생 위치에 음표 추가"], ["Delete", "삭제"], ["오른쪽 클릭", "삭제 (그리기, 지우개), 메뉴 (선택)"], ["Alt+드래그", "복제"], ["Alt+음표 끝 드래그", "이웃 음표와의 경계 이동"], ["드래그 중 Shift", "스냅 해제"]]],
    ["피치, 표현 곡선", [["Alt+드래그", "직선"], ["Shift+드래그", "수평선"], ["오른쪽 드래그", "지우기"], ["오른쪽 클릭", "비브라토 자동 (손잡이에서)"]]]];
  const column = (groups) => el("div", {}, ...groups.flatMap(([t, rows]) => [el("h3", { textContent: t }), el("dl", { className: "keys" }, ...rows.flatMap(([k, v]) => [el("dt", {}, el("kbd", { textContent: k })), el("dd", { textContent: v })]))]));
  dialog("단축키", el("div", { className: "columns" }, column(left), column(right)), null, "닫기", true);
}
function welcome() { $("welcomeLoad").hidden = haveVoice || !canSing; $("welcomeLoad").textContent = `음성 데이터 ${VOICE_MB} MB를 처음 한 번 받습니다.`; $("welcomeBad").hidden = canSing; $("welcomeGo").hidden = !canSing; $("welcomeCopy").hidden = canSing; $("welcome").showModal(); }
$("welcome").addEventListener("close", () => {
  try { localStorage.setItem("toki-welcome", "1"); } catch (e) { /* shown again next time */ }
  const v = $("welcome").returnValue; $("welcome").returnValue = ""; $("rollWrap").focus({ preventScroll: true });
  if (v === "listen") { pause(); if (!isExample()) newProject(true); playhead = 0; play(); } else if (v === "blank") { if (proj.notes.length) newProject(false); } else if (v === "lyrics") songFromLyrics(proj.notes.length > 0); else if (v === "open") $("file").click(); else scheduleAuto();
});
$("welcome").addEventListener("click", (e) => { if (e.target === $("welcome")) $("welcome").close(""); });
$("welcomeCopy").onclick = async () => { await copyAddress(); $("welcomeCopy").textContent = $("statusText").textContent; }; // the status bar lies behind the dialog

// ---------------------------------------------------------------- files
function download(name, bytes, type) { const a = el("a", { href: URL.createObjectURL(new Blob([bytes], { type })), download: name }); a.onclick = (e) => e.stopPropagation(); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 10000); }
function fileName(ext, tag = "") { // the song's name and the time, so one export never hides another
  const d = new Date(), two = (x) => String(x).padStart(2, "0"), base = (proj.title || "toki").replace(/[\\/:*?"<>|\u0000-\u001f]+/g, "_").slice(0, 60);
  return `${base}${tag}_${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}.${ext}`;
}
function wav(channels, sr) { // 16-bit
  const n = channels[0].length, c = channels.length, buf = new ArrayBuffer(44 + n * 2 * c), v = new DataView(buf), out = new Int16Array(buf, 44), text = (o, s) => [...s].forEach((x, i) => v.setUint8(o + i, x.charCodeAt(0)));
  text(0, "RIFF"); v.setUint32(4, 36 + n * 2 * c, true); text(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, c, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2 * c, true); v.setUint16(32, 2 * c, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, n * 2 * c, true);
  for (let k = 0; k < c; k++) { const d = channels[k]; for (let i = 0, o = k; i < n; i++, o += c) out[o] = Math.round(clamp(d[i], -1, 1) * 32767); }
  return buf;
}
// M4A: AAC as the browser encodes it (Chrome and Edge on Windows and macOS), in an MP4 container; plays on phones and in messengers, a tenth of the size
const AAC = (channels) => ({ codec: "mp4a.40.2", sampleRate: 44100, numberOfChannels: channels, bitrate: 192000 }); let aac = false;
(async () => { try { aac = (await AudioEncoder.isConfigSupported(AAC(1))).supported && (await AudioEncoder.isConfigSupported(AAC(2))).supported; } catch (e) { /* no encoder here: WAV only */ } })();
async function encodeAac(channels, sr) { // [the packets of 1024 samples, the decoder's two bytes]
  const n = channels[0].length, packets = []; let head = null, wrong = null;
  const enc = new AudioEncoder({ error: (e) => { wrong = e; }, output: (c, meta) => { const b = new Uint8Array(c.byteLength); c.copyTo(b); packets.push(b); const d = meta?.decoderConfig?.description; if (d) head = new Uint8Array(ArrayBuffer.isView(d) ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d.slice(0)); } });
  enc.configure(AAC(channels.length));
  for (let i = 0; i < n && !wrong; i += 8192) {
    const size = Math.min(8192, n - i), data = new Float32Array(size * channels.length); channels.forEach((c, k) => data.set(c.subarray(i, i + size), k * size));
    const a = new AudioData({ format: "f32-planar", sampleRate: sr, numberOfFrames: size, numberOfChannels: channels.length, timestamp: Math.round((i / sr) * 1e6), data }); enc.encode(a); a.close();
    while (enc.encodeQueueSize > 16 && !wrong) await new Promise((r) => setTimeout(r, 4));
  }
  if (!wrong) await enc.flush(); if (wrong) throw wrong; enc.close(); if (!packets.length) throw new Error("no packets");
  return [packets, head || new Uint8Array([0x12, channels.length << 3])]; // AAC-LC, 44.1 kHz
}
function m4a(packets, head, channels, sr) { // the boxes an MP4 file with one sound track needs, the table before the sound
  const u16 = (x) => [(x >> 8) & 255, x & 255], u32 = (x) => [...u16(x >>> 16), ...u16(x & 65535)], str = (t) => [...t].map((c) => c.charCodeAt(0)), zero = (k) => new Array(k).fill(0);
  const box = (name, ...parts) => { const b = parts.flat(); return [...u32(b.length + 8), ...str(name), ...b]; }, full = (name, flags, ...parts) => box(name, u32(flags), ...parts);
  const n = packets.length, long = n * 1024, PER = 43, chunks = Math.ceil(n / PER), rest = n - (chunks - 1) * PER, matrix = [1, 0, 0, 0, 1, 0, 0, 0, 0x4000].flatMap((x, i) => u32(i === 8 ? 0x40000000 : x * 65536)); // a chunk is about a second
  const starts = []; let size = 0; packets.forEach((p, i) => { if (i % PER === 0) starts.push(size); size += p.length; });
  const config = [5, head.length, ...head], decoder = [4, 13 + config.length, 0x40, 0x15, 0, 0, 0, ...u32(192000), ...u32(192000), ...config], es = [3, 3 + decoder.length + 3, 0, 1, 0, ...decoder, 6, 1, 2];
  const moov = (from) => box("moov", full("mvhd", 0, zero(8), u32(sr), u32(long), u32(0x10000), u16(0x100), zero(10), matrix, zero(24), u32(2)), box("trak",
    full("tkhd", 7, zero(8), u32(1), zero(4), u32(long), zero(8), zero(4), u16(0x100), zero(2), matrix, zero(8)), box("mdia", full("mdhd", 0, zero(8), u32(sr), u32(long), u16(0x55c4), zero(2)), full("hdlr", 0, zero(4), str("soun"), zero(12), str("Sound"), [0]),
      box("minf", full("smhd", 0, zero(4)), box("dinf", full("dref", 0, u32(1), full("url ", 1))), box("stbl",
        full("stsd", 0, u32(1), box("mp4a", zero(6), u16(1), zero(8), u16(channels), u16(16), zero(4), u32(sr * 65536), full("esds", 0, es))), full("stts", 0, u32(1), u32(n), u32(1024)),
        full("stsc", 0, rest < PER && chunks > 1 ? [...u32(2), ...u32(1), ...u32(PER), ...u32(1), ...u32(chunks), ...u32(rest), ...u32(1)] : [...u32(1), ...u32(1), ...u32(Math.min(n, PER)), ...u32(1)]),
        full("stsz", 0, u32(0), u32(n), packets.flatMap((p) => u32(p.length))), full("stco", 0, u32(chunks), starts.flatMap((x) => u32(from + x))))))));
  const type = box("ftyp", str("M4A "), u32(0), str("M4A mp42isom")), first = type.length + moov(0).length + 8;
  return new Blob([new Uint8Array(type), new Uint8Array(moov(first)), new Uint8Array([...u32(size + 8), ...str("mdat")]), ...packets]);
}
async function saveSound(name, channels, sr) { // by the name's ending; false when it could not be made
  if (!/\.m4a$/.test(name)) { download(name, wav(channels, sr), "audio/wav"); return true; }
  try { status("M4A로 바꾸는 중"); progress(true); download(name, m4a(...(await encodeAac(channels, sr)), channels.length, sr), "audio/mp4"); return true; }
  catch (e) { const w = name.replace(/m4a$/, "wav"); alertUser("file", "M4A로 만들지 못했습니다.", ["WAV로 저장", () => saveSound(w, channels, sr)], String(e.message || e)); return false; } finally { progress(busy ? true : null); }
}
const early = (t) => t.segments.length > 0 && t.segments[0].start < t.lead - 1e-6; // the first consonant sounds before beat 0: the file then begins one beat early
const fromBar1 = (t) => (early(t) ? t.pcm : t.pcm.subarray(Math.min(t.pcm.length, Math.round(t.lead * t.buffer.sampleRate)))); // beat 0 at the file's start
async function exportWav(kind = "wav") {
  const name = fileName(kind), t = await whileExporting(fullTake); if (!t) return; // named before the wait: another song may be open by then
  if (await saveSound(name, [fromBar1(t)], t.buffer.sampleRate)) { status(`내보냈습니다: ${name}${early(t) ? " (첫 자음이 잘리지 않도록 한 박 앞에서 시작)" : ""}`); coachStep(4); }
}
async function exportMix(kind = "wav") {
  if (!backing || !proj.backing) return status("반주가 없습니다.");
  const name = fileName(kind, "_mix"), b = { ...proj.backing }, tape = backing, volume = Number($("volume").value), quiet = muted(), sings = proj.notes.length > 0 && !quiet, t = sings ? await whileExporting(fullTake) : null; if (sings && !t) return;
  const sr = 44100, vocal = t ? fromBar1(t) : new Float32Array(0), pre = t && early(t) ? t.lead : 0, start = Math.min(-pre, -b.offset), len = Math.ceil((Math.max(vocal.length / sr - pre, tape.buffer.duration - b.offset) - start) * sr); // the mix starts where the earlier of the two does
  const off = new OfflineAudioContext(2, Math.max(1, len), sr), put = (buffer, level, when, from) => { const s = off.createBufferSource(), g = off.createGain(); s.buffer = buffer; g.gain.value = level; s.connect(g).connect(off.destination); s.start(when, from); };
  if (vocal.length) put(bufferOf(vocal, sr), volume, -pre - start, 0);
  if (!b.muted) put(tape.buffer, b.gain, Math.max(0, -b.offset - start), Math.max(0, b.offset + start));
  status("반주와 합치는 중"); progress(true); const out = await off.startRendering(); progress(busy ? true : null);
  const L = out.getChannelData(0), R = out.getChannelData(1); let peak = 0; for (let i = 0; i < L.length; i++) peak = Math.max(peak, Math.abs(L[i]), Math.abs(R[i]));
  const k = peak > 0.99 ? 0.99 / peak : 1; if (k < 1) for (let i = 0; i < L.length; i++) { L[i] *= k; R[i] *= k; }
  if (!(await saveSound(name, [L, R], sr))) return;
  const silent = [quiet && "노래", b.muted && "반주"].filter(Boolean);
  status(`내보냈습니다: ${name}${k < 1 ? ` (클리핑 방지를 위해 ${(20 * Math.log10(k)).toFixed(1)} dB 조정)` : ""}${silent.length ? ` (음소거되어 제외: ${silent.join(", ")})` : ""}`, silent.length > 0); coachStep(4);
}
const HOLDS = /^(\+[~*]?|[-ー〜~])$/;
function midi() { // a standard MIDI file: tempo and metre on the first track, the notes with their lyrics (UTF-8) on the second
  const be = (n, k) => Array.from({ length: k }, (_, i) => Math.floor(n / 256 ** (k - 1 - i)) % 256), utf = (t) => [...new TextEncoder().encode(t)], long = (n) => { const o = [n % 128]; while ((n = Math.floor(n / 128))) o.unshift((n % 128) + 128); return o; };
  const meta = (type, data) => [255, type, ...long(data.length), ...data], track = (events) => { let at = 0; const out = events.sort((a, b) => a[0] - b[0] || a[1] - b[1]).flatMap(([t, , d]) => { const wait = long(t - at); at = t; return [...wait, ...d]; }); return [...utf("MTrk"), ...be(out.length + 4, 4), ...out, 0, 255, 47, 0]; };
  const head = [[0, 0, meta(3, utf(proj.title || "Toki Studio"))], ...[[0, proj.tempo], ...(proj.tempos || [])].map(([b, v]) => [Math.round(b * 480), 1, meta(0x51, be(Math.min(0xffffff, Math.round(6e7 / v)), 3))]), ...metres().map((m) => [Math.round(m.at * 480), 2, meta(0x58, [m.n, Math.log2(m.d), 24, 8])])];
  const notes = byTime(), voice = [[0, 0, meta(3, utf("Hinase Toki"))]], dropped = []; let breaths = 0;
  notes.forEach((n, i) => {
    if (/^(R|r|SP|AP)$/.test(n.lyric) && !n.phonemes) { breaths += n.lyric === "AP"; return; } // a rest
    const a = Math.round(n.start * 480), b = Math.round(Math.min(n.start + n.len, i + 1 < notes.length ? notes[i + 1].start : Infinity) * 480); if (b <= a) return dropped.push(n.id); // where two overlap the first ends, as it is sung
    voice.push([a, 1, meta(5, utf(HOLDS.test(n.lyric) ? "-" : n.lyric === "ーっ" ? "っ" : n.lyric))], [a, 2, [0x90, n.tone, 100]], [b, 0, [0x80, n.tone, 0]]);
  });
  const lost = [breaths && `숨 음표 ${breaths}개`, notes.some((n) => n.phonemes || n.ph_len) && "음소 설정", (notes.some((n) => n.expr) || Object.keys(proj.curves).length) && "표현", Object.keys(proj.takes).length && "다르게 부르기 설정"].filter(Boolean);
  return { bytes: new Uint8Array([...utf("MThd"), ...be(6, 4), ...be(1, 2), ...be(2, 2), ...be(480, 2), ...track(head), ...track(voice)]), dropped, lost };
}
let choosing = false, writing = Promise.resolve(); // one save at a time: each compares the file with what the last one left
async function changedElsewhere(here) { try { const f = await here.handle.getFile(); return f.lastModified !== here.wrote.at && (await f.text()) !== here.wrote.text; } catch (e) { return false; } } // gone, or cannot be read: writing it says so
async function saveWork(name, anew, over = false) { // the first save asks where; the next ones write to that file. Where the browser has no such dialog each is a download
  const text = JSON.stringify({ format: "toki-studio", v: 2, ...proj }, null, 1), told = proj.backing ? " (반주 파일은 포함되지 않습니다)" : "", here = whereKept;
  if (choosing) return; if (window.showSaveFilePicker) {
    let to = anew ? null : here.handle;
    choosing = true; try { to ||= await showSaveFilePicker({ suggestedName: `${name.replace(/_\d{8}-\d{4}\.toki\.json$/, "")}.toki.json`, types: [{ description: "토키 스튜디오 작업 파일", accept: { "application/json": [".json"] } }] }); }
    catch (e) { if (e.name === "AbortError") return status("저장하지 않았습니다."); } finally { choosing = false; } // refused where no click asked for it: a download, as ever
    const before = writing; let done; writing = new Promise((r) => { done = r; }); await before;
    if (to) try {
      if (!over && to === here.handle && here.wrote && (await changedElsewhere(here))) return alertUser("file", `저장하지 않았습니다. 마지막으로 저장한 뒤 다른 곳에서 바뀐 파일입니다: ${to.name}. 둘 다 남기려면 메뉴의 '다른 이름으로 저장'을 쓰세요.`, ["덮어쓰기", () => (here === whereKept ? saveWork(name, false, true) : status("다른 곡을 열어 덮어쓰지 않았습니다.", true))]);
      const w = await to.createWritable(); await w.write(text); await w.close(); here.handle = to; here.wrote = null; try { here.wrote = { at: (await to.getFile()).lastModified, text }; } catch (e) { /* not compared the next time */ }
      if (!$("bannerAct").hidden && $("bannerAct").textContent === "덮어쓰기") clearAlert("file"); return status(`저장했습니다: ${to.name}${told}`);
    } catch (e) { delete here.handle; return alertUser("file", `저장하지 못했습니다: ${to.name}`, ["다른 이름으로 저장", () => exportProject("json", true)], String(e.message || e)); } finally { done(); } else done();
  }
  download(name, text, "application/json"); status(`저장했습니다: ${name}${told}`);
}
async function exportProject(ext, anew = false) {
  const name = fileName(ext === "json" ? "toki.json" : ext), project = engineProject(), { feel, whisper, vibrato, backing: back } = proj, no = songNo;
  if (ext === "json") return saveWork(name, anew);
  if (ext !== "mid") { if (!canSing) return alertUser("file", ONLY_JSON, ["작업 파일로 저장", () => exportProject("json")]); if (engineFailed) return void engineAlert(); if (!engineReady) { status("엔진 준비 중…"); if (!(await up)) return; } } // reading and writing files needs no voice
  const m = ext === "mid" ? midi() : await call({ cmd: "save", project, ext }); if (m.error) return alertUser("file", "저장하지 못했습니다.", ["작업 파일로 저장", () => exportProject("json")], m.detail || m.error);
  download(name, m.bytes, "application/octet-stream"); const lost = [...(m.lost || [])]; if (feel !== DEFAULT_FEEL) lost.push("창법"); if (!whisper || !vibrato) lost.push("노래 설정"); if (back) lost.push("반주");
  if (m.dropped && m.dropped.length) { if (no === songNo) { badNotes = new Set(m.dropped); draw(); } lost.unshift(`시작 위치가 겹친 음표 ${m.dropped.length}개(빨간색)`); }
  status(`저장했습니다: ${name}` + (lost.length ? ` (제외된 항목: ${lost.join(", ")})` : ""), !!(m.dropped && m.dropped.length));
}
function sampleCurve(src, L, end) { // points [beat, value] joined as the file says, read off at every sample; lossless for points on the grid
  const P = src.points.filter((q) => Array.isArray(q) && Number.isFinite(q[0]) && Number.isFinite(q[1])).sort((x, y) => x[0] - y[0]), map = {}; if (!P.length) return map;
  const last = Math.min(Math.max(P[P.length - 1][0], end), end + 16); let k = 0;
  for (let i = Math.max(0, Math.ceil(P[0][0] / STEP - 1e-4)); i * STEP <= last + 1e-4; i++) {
    const b = i * STEP; while (k < P.length - 1 && P[k + 1][0] <= b + 1e-4 * STEP) k++;
    const [b0, v0] = P[k], [b1, v1] = P[Math.min(k + 1, P.length - 1)], f = b1 > b0 ? clamp((b - b0) / (b1 - b0), 0, 1) : 0;
    const v = clamp(src.interp === "step" ? v0 : v0 + (v1 - v0) * (src.interp === "smooth" ? 0.5 - 0.5 * Math.cos(Math.PI * f) : f), L.min, L.max); if (Math.abs(v - L.neutral) > 5e-4) map[i] = +v.toFixed(3);
  }
  return map;
}
function loadProject(p, name, text) {
  const next = cleanProject({ ...p, notes: (p.notes || []).map((n) => ({ ...n, id: 0 })), takes: {}, curves: {} }), keep = proj.backing, own = p.format === "toki-studio" || !!p.v, ids = new Map();
  if (!next.backing && keep && !own) next.backing = keep; // a score file has no backing: the one loaded stays
  next.notes.forEach((n) => { n.id = nextId++; });
  let k = 0; for (const n of p.notes || []) if (cleanNote(n, 0)) { const m = next.notes[k++]; ids.set(n.id, m.id); } // takes name their notes: by id in our own files, by order in the engine's
  if (Array.isArray(p.takes)) for (const [i, seed] of p.takes) { const n = next.notes[i]; if (n && Number.isInteger(seed)) next.takes[n.id] = seed; }
  else if (isObj(p.takes)) for (const [id, seed] of Object.entries(p.takes)) if (ids.has(+id) && Number.isInteger(seed)) next.takes[ids.get(+id)] = seed;
  const end = Math.max(0, ...next.notes.map((n) => n.start + n.len));
  for (const [id, src] of Object.entries(p.curves || {})) {
    const L = LANE[id]; if (!L) continue;
    const map = isObj(src) && Array.isArray(src.points) ? sampleCurve(src, L, end) : cleanProject({ v: p.v, curves: { [id]: src } }).curves[id] || {}; if (Object.keys(map).length) next.curves[id] = map;
  }
  if (!next.title) next.title = name.replace(/\.[^.]+$/, "").replace(/_\d{8}-\d{4}(\.toki)?( ?\(\d+\))?$/, "").replace(/\.toki$/, "");
  freshProject(next, text);
}
const ONLY_JSON = "이 브라우저에서는 작업 파일(.json)을 열고 저장하거나 MIDI로 저장할 수만 있습니다. 다른 형식은 PC의 최신 Chrome이나 Edge를 쓰세요.";
const OPENABLE = /\.(ustx|ust|mid|midi|musicxml|mxl|xml|ya?ml|txt|json)$/i, AUDIO = /\.(wav|mp3|ogg|oga|opus|flac|m4a|aac|webm)$/i;
const handsOff = async () => { while (!idle()) await new Promise((r) => setTimeout(r, 50)); }; // what arrives in the middle of a drag waits for its end
let opening = 0; // only the file chosen last is opened
async function pickTrack(tracks, now) { // which track to sing; null: none, the song stays as it is
  await handsOff(); if ($("dlg").open) await new Promise((r) => { $("dlg").addEventListener("close", () => setTimeout(r, 0), { once: true }); $("dlg").close("cancel"); });
  const rows = tracks.map((t) => { const input = el("input", { type: "radio", name: "track", value: String(t.id), checked: t.id === now, id: "field" + ++fieldId }); return el("p", { className: "check" }, input, el("label", { htmlFor: input.id }, t.name, el("small", { textContent: `음표 ${t.notes}개, ${toneName(t.low)}–${toneName(t.high)}${t.words ? ", 가사 있음" : ""}` }))); });
  return new Promise((r) => { let id = null; dialog("부를 트랙", [para("한 번에 한 트랙만 부릅니다."), el("div", { id: "trackList" }, ...rows)], () => { id = Number($("trackList").querySelector("input:checked").value); }, "열기"); $("trackList").querySelector("input:checked").focus(); $("dlg").addEventListener("close", () => r(id), { once: true }); });
}
async function plainText(f) { const b = await f.arrayBuffer(); for (const code of ["utf-8", "shift_jis", "euc-kr"]) try { return new TextDecoder(code, { fatal: true }).decode(b); } catch (e) { /* the next */ } return ""; }
const HOW = [[/\.(mscz|mscx|sib|musx|dorico|gp\w?|ove)$/i, "악보 프로그램에서 MusicXML로 내보내면 열 수 있습니다."], [/\.(vsqx?|vpr|svp|s5p|ccs)$/i, "그 프로그램에서 MIDI로 내보내면 열 수 있습니다."]];
async function openFile(f, ask = false) { // the engine reads score files with its own loaders; a file chosen early waits for it
  if (!f) return;
  if (!OPENABLE.test(f.name)) { if (AUDIO.test(f.name) || (f.type || "").startsWith("audio/")) return loadBacking(f); return alertUser("file", `지원하지 않는 파일입니다: ${f.name}. ${HOW.find(([r]) => r.test(f.name))?.[1] || ""}`.trim()); }
  clearAlert("file"); const mine = ++opening;
  if (/\.json$/i.test(f.name)) {
    try { const p = JSON.parse(await f.text()); if (!isObj(p) || !Array.isArray(p.notes)) throw new Error("notes가 없습니다"); await handsOff(); if (mine !== opening) return; loadProject(p, f.name); return status(`열었습니다: ${f.name} (음표 ${proj.notes.length}개)`); }
    catch (e) { return alertUser("file", `토키 스튜디오 작업 파일이 아닙니다: ${f.name}`, null, String(e.message)); }
  }
  if (!canSing) return alertUser("file", ONLY_JSON, ["주소 복사", copyAddress]);
  if (engineFailed) return void engineAlert(); status(`여는 중: ${f.name}`);
  if ((!engineReady && !(await up)) || mine !== opening) return;
  if (f.size > 64e6) return alertUser("file", `파일이 너무 큽니다: ${f.name}`);
  const read = async (track) => { try { const bytes = new Uint8Array(await f.arrayBuffer()); return await call({ cmd: "load", name: f.name, bytes, track }, [bytes.buffer]); } catch (e) { return { error: String(e.message) }; } }; // a file moved or deleted meanwhile
  let m = await read(ask ? whereKept.tracks.now : undefined), picked = false; if (mine !== opening) return;
  const tracks = m.project?.tracks || [], able = ask ? tracks : tracks.filter((t) => t.can);
  if (!m.error && able.length > 1) { // which one is the melody only the person knows
    status(""); const id = await pickTrack(able, m.project.track); if (mine !== opening) return; if (id === null) return status("열지 않았습니다."); picked = true;
    if (id !== m.project.track) { m = await read(id); if (mine !== opening) return; }
  }
  if (m.error && /\.txt$/i.test(f.name)) { const text = await plainText(f); if (text.trim() && !/^\S+[ \t]+[A-G][#b]?\d[ \t]+[\d.]/m.test(text)) { await handsOff(); status(""); if ($("dlg").open) return; return songFromLyrics(proj.notes.length > 0, text.slice(0, 20000)); } } // no score: words
  if (m.error) return alertUser("file", `열지 못했습니다: ${f.name}. 파일이 손상되었거나 지원하지 않는 형식입니다.`, null, m.detail || m.error);
  if (!m.project.notes.length) return alertUser("file", `음표가 없는 파일입니다: ${f.name}`);
  await handsOff(); if (mine !== opening) return; loadProject(m.project, f.name); const lost = [...(m.project.lost || [])], mineIs = tracks.find((t) => t.id === m.project.track); if (tracks.length > 1) whereKept.tracks = { file: f, now: m.project.track };
  if (whereKept.tracks && !picked) lost.push(`다른 트랙 ${tracks.length - 1}개('${mineIs.name}'만 열었습니다. 파일 > 다른 트랙 열기)`);
  if (Math.abs(proj.tempo - m.project.tempo) > 1e-9) lost.push(`템포(${proj.tempo} BPM)`);
  const gone = ["tempos", "sigs"].map((k) => (m.project[k] || []).length - (proj[k] || []).length), past = (m.project.tempos || []).some(([, v]) => v < 10 || v > 1000); if (gone[0] > 0 || past) lost.push("일부 템포 변경"); if (gone[1] > 0) lost.push(`박자 변경 ${gone[1]}곳`);
  if (proj.notes.length < m.project.notes.length) lost.push(`음역 밖의 음표 ${m.project.notes.length - proj.notes.length}개 제외`);
  const cut = LANES.filter((L) => (m.project.curves[L.id]?.points || []).some(([, v]) => v < L.min - 0.01 || v > L.max + 0.01)); if (cut.length) lost.push(`${cut.map((L) => `${L.name} ${L.min}–${L.max} ${L.unit}`.trim()).join(", ")} 밖의 값`);
  const own = Object.keys(proj.curves).length || proj.notes.some((n) => n.expr);
  status(`열었습니다: ${f.name} (음표 ${proj.notes.length}개, ${+proj.tempo.toFixed(2)} BPM${proj.tempos ? `, 템포 변경 ${proj.tempos.length}곳` : ""}${proj.sigs ? `, 박자 변경 ${proj.sigs.length}곳` : ""})` + (lost.length ? ` 변경된 항목: ${lost.join(", ")}.` : "") + (proj.notes.some((n) => HAS_KANJI.test(n.lyric)) ? " 한자 가사는 '가사'에서 읽는 법을 적으세요." : "") + (own ? " 파일의 표현만 쓰려면 창법을 '기본'으로 바꾸세요." : ""), !!(m.project.lost || []).length);
}
$("file").addEventListener("change", () => { const f = $("file").files[0]; $("file").value = ""; openFile(f); });
$("open").onclick = () => $("file").click();
let dragDepth = 0; // a file dragged over the window: the whole editor is the drop target
const hasFiles = (e) => [...e.dataTransfer.types].includes("Files");
window.addEventListener("dragenter", (e) => { if (hasFiles(e)) { e.preventDefault(); dragDepth++; document.body.classList.add("dropping"); } });
window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
window.addEventListener("drop", async (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping"); if ($("welcome").open) $("welcome").close(""); const fs = [...e.dataTransfer.files], score = fs.find((f) => OPENABLE.test(f.name)), rest = fs.filter((f) => f !== score && !OPENABLE.test(f.name)), more = fs.length - !!score - !!rest[0]; if (score) await openFile(score); if (rest[0]) await openFile(rest[0]); if (more > 0) status(`${$("statusText").textContent} 나머지 파일 ${more}개는 열지 않았습니다.`.trim(), true); });

// ---------------------------------------------------------------- the backing track
let backing = null; // { id, buffer: AudioBuffer, peaks: Float32Array (loudest sample per 10 ms) }
const tapes = new Map(); // the last two decoded this visit, so undoing a change of backing brings the sound back too
function idb() { return new Promise((res, rej) => { const r = indexedDB.open("toki-studio", 1); r.onupgradeneeded = () => r.result.createObjectStore("files"); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); }); }
async function idbDo(mode, f) { const db = await idb(); try { return await new Promise((res, rej) => { const tx = db.transaction("files", mode), q = f(tx.objectStore("files")); tx.oncomplete = () => res(q && q.result); tx.onerror = tx.onabort = () => rej(tx.error); }); } finally { db.close(); } }
function peakAt(t0, t1) { // the loudest 10 ms block between two times of the backing (0..1)
  if (!backing) return 0; const p = backing.peaks, a = Math.max(0, Math.floor(t0 * 100)), b = Math.min(p.length, Math.max(a + 1, Math.ceil(t1 * 100)));
  let m = 0; for (let i = a; i < b; i++) if (p[i] > m) m = p[i]; return Math.min(1, m);
}
function peaksOf(buffer) {
  const n = Math.ceil(buffer.duration * 100), out = new Float32Array(n), step = buffer.sampleRate / 100, chans = []; for (let c = 0; c < buffer.numberOfChannels; c++) chans.push(buffer.getChannelData(c));
  let top = 1e-9;
  for (let i = 0; i < n; i++) { let m = 0; const a = Math.floor(i * step), b = Math.min(chans[0].length, Math.floor((i + 1) * step)); for (const d of chans) for (let j = a; j < b; j += 4) { const v = Math.abs(d[j]); if (v > m) m = v; } out[i] = m; if (m > top) top = m; }
  for (let i = 0; i < n; i++) out[i] /= top; return out; // drawn against its own loudest moment
}
const tapeId = (b) => b.id || b.name;
function previousTape() { try { const b = JSON.parse(localStorage.getItem("toki-studio-prev") || "null")?.backing; return b ? tapeId(b) : ""; } catch (e) { return ""; } } // the backing of the work that can still be brought back
function syncBacking() { // the header follows the project's backing settings
  const b = proj.backing, has = !!(b && backing), was = $("backHead").hidden;
  $("backHead").hidden = !b; $("backAdd").hidden = !!b; document.body.classList.toggle("noBacking", !b); document.querySelector("label[for=showBacking]").hidden = !b;
  if (b) { $("backName").textContent = has ? b.name : loadingBack ? "읽는 중…" : `파일 없음: ${b.name}`; $("backName").title = b.name; $("backOpen").textContent = has || loadingBack ? "변경" : "다시 찾기"; $("backOffset").value = b.offset.toFixed(3); $("backVolume").value = b.gain; $("backMute").setAttribute("aria-pressed", String(b.muted)); }
  $("backOffset").disabled = !has; $("backAlign").disabled = !has; setGain(); if (was !== !b) fitRoll();
}
function setOffset(v, undoable = true) {
  if (!proj.backing || !Number.isFinite(v)) return; const was = playing, to = clamp(+v.toFixed(3), -600, 600);
  if (undoable) { if (Math.abs(to - proj.backing.offset) < 1e-9) return; remember(); if (was) pause(); }
  proj.backing.offset = to; syncBacking(); draw(); if (undoable) { saveSoon(); if (was) { playFrom = playhead; startOrSing(); } }
}
let loadingBack = false, backSeq = 0;
async function loadBacking(file, again = null) { // again: the id the project already names (after a reload or an undo)
  const mine = ++backSeq, found = !again && proj.backing && !backing && proj.backing.name === file.name, id = again || (found ? tapeId(proj.backing) : `${file.name}|${file.size}|${file.lastModified || 0}`); // found: the file the project had lost, whose place in the song is kept
  loadingBack = true; status(`반주를 읽는 중: ${file.name}`);
  try {
    const bytes = await file.arrayBuffer(), buffer = await new OfflineAudioContext(2, 1, 44100).decodeAudioData(bytes.slice(0)); if (!again) await handsOff();
    if (mine !== backSeq || (again && (!proj.backing || tapeId(proj.backing) !== again))) return false; // something else was chosen meanwhile
    loadingBack = false; const was = again && playing; if (!again) pause(); if (!again && !found) { remember(); if (proj.backing) keepMixer(proj.backing); proj.backing = { name: file.name, id, offset: 0, gain: proj.backing ? proj.backing.gain : 0.8, muted: false }; }
    backing = { id, buffer, peaks: peaksOf(buffer) }; tapes.delete(id); tapes.set(id, backing); if (tapes.size > 2) tapes.delete(tapes.keys().next().value); syncBacking(); draw();
    let stays = true; if (!again) try { await idbDo("readwrite", (st) => { const q = st.getAllKeys(), before = previousTape(); q.onsuccess = () => { for (const k of q.result) if (!tapes.has(k) && k !== before) st.delete(k); st.put({ name: file.name, type: file.type, bytes }, id); }; return q; }); } catch (e) { stays = false; }
    if (was) { const p = playhead; pause(); playhead = p; play(); }
    syncBacking(); if (!again) saveSoon(); draw(); syncRender(); if (!again) { clearAlert("file"); status(stays ? `반주를 불러왔습니다: ${file.name}` : "반주를 불러왔지만 브라우저에 보관하지 못했습니다. 다음에 열 때 파일을 다시 선택하세요.", !stays); }
    if (!again && !found && stays && untouched()) findBeat().then(async (r) => { await handsOff(); if (r && r.sure && backing && backing.id === id && untouched() && !$("dlg").open) followBeat(r); }); // nothing is written yet: the grid follows the backing
    return true;
  } catch (e) { if (mine !== backSeq) return false; loadingBack = false; syncBacking(); alertUser("file", `반주를 읽지 못했습니다: ${file.name}. WAV나 MP3로 변환해 다시 시도하세요.`); return false; }
}
let followed = 120; // the tempo last taken from a backing: another one may change it again
const untouched = () => !proj.notes.length && [120, followed].includes(proj.tempo) && !proj.tempos && !!proj.backing && !proj.backing.offset;
async function restoreBacking() { // the sound for the backing the project names: from this visit, or kept in this browser
  const b = proj.backing; if (!b) { backing = null; loadingBack = false; backSeq++; syncBacking(); return; }
  const id = tapeId(b); if (backing && backing.id === id) return syncBacking();
  backing = tapes.get(id) || null; if (backing) { syncBacking(); draw(); return; }
  syncBacking();
  try { const f = (await idbDo("readonly", (st) => st.get(id))) || (await idbDo("readonly", (st) => st.get("backing"))); if (proj.backing && tapeId(proj.backing) === id && f && f.name === b.name) { const s = $("statusText").textContent, bad = $("statusText").classList.contains("bad"); await loadBacking(new File([f.bytes], f.name, { type: f.type }), id); if (/^반주를 읽는/.test($("statusText").textContent)) status(s, bad); return; } } catch (e) { /* no stored file */ }
  syncBacking(); draw();
}
function removeBacking() { if (!proj.backing) return status("반주가 없습니다."); remember(); pause(); keepMixer(proj.backing); delete proj.backing; backing = null; loadingBack = false; backSeq++; syncBacking(); saveSoon(); draw(); status("반주를 삭제했습니다."); }
async function resampled(buffer, rate) { const off = new OfflineAudioContext(1, Math.ceil(buffer.duration * rate), rate), src = off.createBufferSource(); src.buffer = buffer; src.connect(off.destination); src.start(); return (await off.startRendering()).getChannelData(0); } // the backing as one channel at the engine's rate
// what a recording's beat is: its BPM and a second at which a bar begins; null where it keeps no steady one. sure: enough to be followed unasked. y: one channel at 11025 Hz, looked at every 10 ms
async function beatOf(y, bar = 4) {
  const N = 512, H = N / 2, n = Math.floor((y.length - N) / 110.25), re = new Float32Array(N), im = new Float32Array(N), win = new Float32Array(N), cs = new Float32Array(H), sn = new Float32Array(H), rev = new Uint16Array(N); if (n < 800) return null;
  for (let i = 0; i < N; i++) { win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N); rev[i] = (rev[i >> 1] >> 1) | (i & 1 ? H : 0); } for (let i = 0; i < H; i++) { cs[i] = Math.cos((2 * Math.PI * i) / N); sn[i] = -Math.sin((2 * Math.PI * i) / N); }
  const B = 96, mag = new Float32Array(n * B), all = new Float32Array(n), low = new Float32Array(n), last = new Float32Array(H);
  for (let f = 0; f < n; f += 2) { // two frames in one transform: the second as the imaginary part
    if (f % 2000 === 0) await new Promise((r) => setTimeout(r, 0)); const a = Math.round(f * 110.25), b = Math.round((f + 1) * 110.25);
    for (let i = 0; i < N; i++) { re[rev[i]] = y[a + i] * win[i]; im[rev[i]] = (y[b + i] || 0) * win[i]; }
    for (let s = 2; s <= N; s *= 2) for (let h = s / 2, st = N / s, i = 0; i < N; i += s) for (let j = 0; j < h; j++) { const c = cs[j * st], d = sn[j * st], p = i + j, q = p + h, x = re[q] * c - im[q] * d, z = re[q] * d + im[q] * c; re[q] = re[p] - x; im[q] = im[p] - z; re[p] += x; im[p] += z; }
    for (let t = f; t < f + 2 && t < n; t++) for (let k = 1; k < H; k++) { const s = t > f ? -1 : 1, u = t > f ? im[k] + im[N - k] : re[k] + re[N - k], v = t > f ? re[k] - re[N - k] : im[k] - im[N - k], a = Math.hypot(u, v), m = Math.log1p(20 * a), was = last[k]; last[k] = a; if (t) { all[t] += Math.max(0, m - Math.log1p(20 * was)); if (k < 7) low[t] += Math.max(0, a - was); } if (k < B) mag[t * B + k] = m; }
  }
  const flat = (o) => { const out = new Float32Array(n); let sum = 0, sq = 0; for (let i = -50; i < n; i++) { if (i + 50 < n) sum += o[i + 50]; if (i > 50) sum -= o[i - 51]; if (i >= 0) { out[i] = Math.max(0, o[i] - sum / 101); sq += out[i] ** 2; } } const r = Math.sqrt(sq / n) || 1; return out.map((v) => v / r); };
  const lo = flat(low), on = flat(all).map((v, i) => v + 0.6 * lo[i]), mean = on.reduce((a, b) => a + b, 0) / n, ac = new Float32Array(480); for (let l = 0; l < 480; l++) { let s = 0; for (let i = l; i < n; i++) s += (on[i] - mean) * (on[i - l] - mean); ac[l] = s / (n - l); }
  const tap = (a, x) => { const i = Math.floor(x); return i + 1 < a.length ? a[i] + (a[i + 1] - a[i]) * (x - i) : 0; }, top = (from, to, step, f) => { let b = from, s = -Infinity; for (let x = from; x <= to + 1e-9; x += step) { const v = f(x); if (v > s) { s = v; b = x; } } return b; };
  const rough = top(56, 200, 0.25, (v) => { const L = 6000 / v; let s = 0; for (let k = 1; k < 5; k++) if (k * L < 479) s += Math.max(tap(ac, k * L), tap(ac, k * L + 1), tap(ac, k * L - 1)) / 4; return s * Math.exp(-0.5 * (Math.log2(v / 118) / 0.7) ** 2); });
  const wave = (v, a = 0, b = n) => { let s = 0; for (const [k, w] of [[1, 1], [2, 0.5], [4, 0.25]]) { const c = Math.cos((2 * Math.PI * v * k) / 6000), d = Math.sin((2 * Math.PI * v * k) / 6000); let x = 1, z = 0, p = 0, q = 0; for (let i = a; i < b; i++) { p += on[i] * x; q += on[i] * z; const t = x * c - z * d; z = x * d + z * c; x = t; } s += w * Math.hypot(p, q); } return s; }; // how strongly the attacks keep to v from a to b
  const near = top(rough * 0.97, rough * 1.03, 0.04, wave); let bpm = top(near - 0.05, near + 0.05, 0.005, wave); const whole = Math.round(bpm), best = wave(bpm); if (Math.abs(whole - bpm) < 0.08 && wave(whole) > 0.96 * best) bpm = whole;
  let parts = 0; for (let a = 0; a < n; a += 1000) parts += wave(bpm, a, Math.min(n, a + 1000)); const steady = best / parts, beat = 6000 / bpm, strong = best / (n * (mean || 1));
  const fold = (o, p) => { let s = 0, c = 0; for (let x = p; x < n; x += beat) { s += tap(o, x); c++; } return s / c; }, turns = (p) => { // per beat of the bar: how much the harmony turns there, and how hard the low notes fall
    const out = Array.from({ length: bar }, () => [0, 0, 0]); let was = null; for (let k = 0; p + (k + 1) * beat < n; k++) { const s = new Float32Array(B), x = p + k * beat; for (let t = Math.round(x); t < x + 0.9 * beat; t++) for (let i = 4; i < B; i++) s[i] += mag[t * B + i]; const r = Math.hypot(...s) || 1, o = out[k % bar]; for (let i = 0; i < B; i++) s[i] /= r; if (was) { o[0] += Math.hypot(...s.map((v, i) => v - was[i])); o[1] += Math.max(tap(lo, x), tap(lo, x + 1)); o[2]++; } was = s; } return out.map(([t, l, c]) => [t / (c || 1), l / (c || 1)]); };
  const p0 = top(0, beat, 0.5, (p) => fold(on, p)), sides = [p0, (p0 + beat / 2) % beat].map((p) => ({ p, bars: turns(p), on: fold(on, p), lo: Math.max(fold(lo, p), fold(lo, p + 1)) })), rel = (f) => { const m = Math.max(...sides.map(f)) || 1; return (s) => f(s) / m; }; // the off-beat may be the louder one: the bass drum and the harmony tell
  const ways = [rel((s) => s.on), rel((s) => s.lo), rel((s) => Math.max(...s.bars.map((b) => b[0])))], side = sides.sort((a, b) => ways.reduce((s, w) => s + w(b) - w(a), 0))[0], mid = [0, 1].map((i) => side.bars.reduce((s, b) => s + b[i], 0) / bar || 1), firsts = side.bars.map((b) => b[0] / mid[0] + (0.3 * b[1]) / mid[1]), one = firsts.indexOf(Math.max(...firsts)); const P = side.p;
  return steady > 0.86 && strong > 0.1 ? { bpm: +bpm.toFixed(2), at: (P + one * beat) / 100 + 0.035, sure: steady > 0.92 } : null; // an attack shows 35 ms after its frame begins
}
async function findBeat() { // of the backing there is; asked once for each metre
  const b = backing, bar = Math.round(metreAt(0).len) || 4; if (!b) return null; b.beats ||= {};
  return (b.beats[bar] ||= resampled(b.buffer, 11025).then((y) => beatOf(y.subarray(0, 11025 * 400), bar)).catch(() => null));
}
function followBeat(r) { // the tempo of the backing, and its bars on the bars of the song
  const b = proj.backing, spb = 60 / r.bpm, bar = spb * (Math.round(metreAt(0).len) || 4), first = Math.max(0, backing.peaks.findIndex((v) => v > 0.02)) / 100, was = playing, heard = secs(playhead) + b.offset; remember(); if (was) pause();
  b.offset = +(proj.notes.length ? r.at + Math.round((b.offset - r.at) / spb) * spb : r.at + Math.floor((first + 0.06 - r.at) / bar) * bar).toFixed(3); proj.tempo = followed = r.bpm; // a song already in place moves to the nearest beat; else nothing heard comes before the first bar
  edited(0); changed(); syncBacking(); if (was) { playhead = playFrom = Math.max(0, beatsAt(heard - b.offset)); startOrSing(); } // who is listening goes on listening at the same moment of it
  status(`반주에 맞췄습니다: ${r.bpm} BPM, 시작 ${b.offset.toFixed(3)}초`);
}
async function alignBacking() {
  if (!backing || !proj.backing) return status("반주가 없습니다."); if (engineAlert()) return;
  if (proj.notes.length < 12) return status("자동 정렬은 음표가 12개 이상일 때 쓸 수 있습니다.");
  status("반주 분석 중…"); progress(true); $("backAlign").disabled = true; if (!(await voiceUp)) return;
  const id = backing.id, rec = await resampled(backing.buffer, 44100), spb = 60 / proj.tempo, order = byTime(), notes = order.map((n) => (proj.tempos ? [secs(n.start), lasts(n.start, n.len), n.tone] : [n.start * spb, n.len * spb, n.tone]));
  const m = await call({ cmd: "align", notes, tempo: tempoAt(order[order.length >> 1].start), rec }, [rec.buffer]); progress(busy ? true : null); if (!busy) engineText(""); $("backAlign").disabled = !backing; if (!backing || backing.id !== id) return;
  if (m.error) return alertUser("file", "반주를 정렬하지 못했습니다.", ["다시 시도", alignBacking], m.detail || m.error);
  const r = m.result; if (!r.confidence) return status("노래와 맞는 위치를 찾지 못했습니다. 파형을 드래그해 맞추세요.", true);
  setOffset(r.offset); status(r.confidence >= 4 ? `반주를 정렬했습니다 (시작 ${r.offset.toFixed(2)}초).` : `반주를 정렬했습니다 (시작 ${r.offset.toFixed(2)}초). 정확하지 않을 수 있으니 들어 보고 조정하세요.`, r.confidence < 4);
}
$("backOpen").onclick = $("backAdd").onclick = () => $("backFile").click();
$("backFile").addEventListener("change", () => { const f = $("backFile").files[0]; $("backFile").value = ""; if (f) loadBacking(f); });
$("backAlign").onclick = alignBacking; $("backRemove").onclick = removeBacking;
$("backOffset").addEventListener("change", () => { const v = $("backOffset").valueAsNumber; if (Number.isFinite(v)) { setOffset(v); if (proj.backing) status(`반주 시작: ${proj.backing.offset.toFixed(3)}초`); } syncBacking(); });
$("backVolume").oninput = () => { if (proj.backing) { proj.backing.gain = Number($("backVolume").value); setGain(); saveSoon(); } };
$("backMute").onclick = () => { if (!proj.backing) return; proj.backing.muted = !proj.backing.muted; syncBacking(); saveSoon(); };
function syncFeel() { const own = !proj.feel && sung && sung.no === songNo && sung.auto ? autoFeel(sung.line) : ""; $("feelBtn").textContent = `창법: ${proj.feel ? FEELS[proj.feel] : "자동"}${own ? ` (${own})` : ""}`; }
function syncHeader() { syncFeel(); $("trackName").textContent = proj.title; $("trackName").hidden = !proj.title; document.title = proj.title ? `${proj.title} - 토키 스튜디오` : "토키 스튜디오"; syncBacking(); }

// ---------------------------------------------------------------- the panel: how Toki sings, the song's or the picked notes', by cards and sliders
const FEEL_TEXT = [["exact", "정확하게", "박자와 음에 딱 맞게"], ["", "자동", "사람처럼, 곡에 맞춰"], ["plain", "기본", "악보 그대로"], ["close", "가깝게", "작고 가까운 소리"], ["lead", "리드", "고르고 안정적"], ["rock", "록", "강하고 거친 고음"], ["bright", "밝게", "시원하고 열린 소리"], ["sweet", "달콤하게", "부드럽고 여린 소리"], ["clear", "맑게", "비브라토가 적고 또렷"], ["husky", "허스키", "숨 섞인 쉰 소리"], ["shout", "외치듯", "가장 강한 소리"]];
const SLIDERS = [ // rest: where the thumb waits while the note follows the manner
  { k: "dyn", name: "세기", min: -12, max: 6, step: 0.5, rest: 0, unit: "dB" },
  { k: "br", name: "숨소리", min: -12, max: 12, step: 0.5, rest: 0, unit: "dB" },
  { k: "tilt", name: "밝기", min: -6, max: 6, step: 0.5, rest: 0, unit: "dB" },
  { k: "ten", name: "긴장", min: -6, max: 4, step: 0.5, rest: 0, unit: "", tip: "왼쪽: 힘을 뺀 소리, 오른쪽: 힘을 준 소리" },
  { k: "vib", name: "비브라토", min: 0, max: 1.2, step: 0.05, rest: 0.3, unit: "반음" },
  { k: "rough", name: "거칠기", min: 0, max: 1, step: 0.05, rest: 0, unit: "" },
  { k: "scoop", name: "올려 부르기", min: 0, max: 3, step: 0.1, rest: 0, unit: "반음" },
  { k: "fall", name: "내려 끝내기", min: 0, max: 6, step: 0.2, rest: 0, unit: "반음" },
];
const FORCE = ["dyn", "br", "tilt", "voi"], VIBE = ["vib"]; // a preset replaces only the settings of its own group
const PRESETS = [["힘차게", { dyn: 3, tilt: 2 }, FORCE], ["부드럽게", { dyn: -3, br: 3, tilt: -1.5 }, FORCE], ["속삭임", { voi: -30, br: 6 }, FORCE], ["비브라토 크게", { vib: 0.7 }, VIBE], ["비브라토 없음", { vib: 0 }, VIBE]];
const DEAD_TEXT = { vibrato: "창법이 '정확하게'일 때는 음표마다 넣습니다", whisper: "창법이 '정확하게'일 때는 쓰지 않습니다" };
const PANEL_KEYS = [...SLIDERS.map((s) => s.k), "voi"];
function setExpr(n, k, v) { n.expr ||= {}; if (v === null) delete n.expr[k]; else n.expr[k] = v; if (!Object.keys(n.expr).length) delete n.expr; }
let sliding = null, panelSel = null, panelSize = -1, panelAt = -1, panelRead = null; // sliding: the slider under the hand, and the project before it
function setFeel(v) {
  if (v === proj.feel) return; remember(); proj.feel = v; edited(0); syncHeader(); changed(); coachStep(3);
  status(`창법: ${v ? FEELS[v] : "자동"}`); if ($("hearNow").checked && proj.notes.length) playRange(phraseStart(), song().end + 1);
}
const phraseStart = () => { const p = phraseAround(playhead); return p ? p.a : 0; };
function hearPhrase(anew = false) { // anew: from the start again, where the button alone would pause
  const ns = selectedNotes(), p = phraseAround(ns.length ? Math.min(...ns.map((n) => n.start)) : playhead); if (!p) return status("음표가 없습니다."); if (playing && anew !== true) return pause(); playRange(p.a, p.b + 0.5); }
function buildPanel() {
  for (const [id, name, text] of FEEL_TEXT) { const b = el("button", { type: "button", className: "feel" }, el("b", { textContent: name }), el("small", { textContent: text })); b.dataset.feel = id; b.onclick = () => setFeel(id); $("feels").append(b); }
  for (const [name, set, keys] of PRESETS) { const b = el("button", { type: "button", className: "chip small", textContent: name }); b.onclick = () => applyPreset(b.getAttribute("aria-pressed") === "true" ? `${name} 해제` : name, b.getAttribute("aria-pressed") === "true" ? {} : set, keys); $("presets").append(b); }
  for (const S of SLIDERS) {
    const input = el("input", { type: "range", min: S.min, max: S.max, step: S.step, id: "s-" + S.k }), out = el("span", { id: "o-" + S.k, className: "value" }), back = el("button", { type: "button", className: "auto", textContent: "×", title: "자동으로 되돌리기" }); back.setAttribute("aria-label", `${S.name}: 자동으로 되돌리기`); out.setAttribute("aria-hidden", "true");
    const row = el("div", { className: "slider", id: "r-" + S.k, title: S.tip || "" }, el("label", { htmlFor: input.id, textContent: S.name }), input, out, back);
    const put = (v) => { for (const n of selectedNotes()) setExpr(n, S.k, v); version++; notesVersion++; syncPanel(true); };
    input.oninput = () => { if (!sliding || sliding.k !== S.k) { commit(true); sliding = { k: S.k, before: snapshot() }; } put(Number(input.value)); drawRoll(); };
    const commit = (other = false) => { if (!sliding || (sliding.k !== S.k && other !== true)) return; const b = sliding.before; sliding = null; if (b && !same(b, snapshot())) finishPanel(b, `${S.name}: ${out.textContent}`); else if (b) draw(); };
    input.onchange = () => commit(); for (const t of ["pointerup", "blur"]) input.addEventListener(t, () => setTimeout(() => commit(), 0));
    input.addEventListener("pointercancel", () => { // the touch became a scroll of the panel: the value is taken back
      if (!sliding || sliding.k !== S.k) return; const was = new Map(JSON.parse(sliding.before.head).notes.map((n) => [n.id, n.expr])); sliding = null;
      for (const n of selectedNotes()) { const x = was.get(n.id); if (x) n.expr = x; else delete n.expr; } version++; notesVersion++; syncPanel(true); draw();
    }); // each closes only its own. Brought back to where it began, a slider tells of no change
    back.onclick = () => { const b = snapshot(); put(null); if (!same(b, snapshot())) finishPanel(b, `${S.name}: 자동`); (byPointer ? $("rollWrap") : input).focus({ preventScroll: true }); };
    $("sliders").append(row);
  }
}
function finishPanel(before, text) { remember(before); edited(Math.min(...selectedNotes().map((n) => n.start))); changed(); status(text); if ($("hearNow").checked) hearPhrase(true); }
function applyPreset(name, set, keys = PANEL_KEYS) { const b = snapshot(); for (const n of selectedNotes()) for (const k of keys) setExpr(n, k, set[k] ?? null); if (!same(b, snapshot())) finishPanel(b, name); }
function syncPanel(force = false) { // values only: the controls stay, so a slider under the hand is never replaced
  if ($("panel").hidden) return;
  if (!force && panelSel === selected && panelSize === selected.size && panelAt === version && panelRead === readings.size) return;
  panelSel = selected; panelSize = selected.size; panelAt = version; panelRead = readings.size;
  const ns = selectedNotes().sort((a, b) => a.start - b.start), n = ns[0]; $("panelSong").hidden = !!n; $("panelNote").hidden = !n; $("panelTitle").textContent = !n ? "창법" : `음표 ${ns.length}개`; $("panelBack").hidden = !n;
  if (!n) { document.querySelectorAll("#feels .feel").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.feel === proj.feel))); for (const [k, id] of [["whisper", "sWhisper"], ["vibrato", "sVibrato"]]) { const b = $(id), off = dead(k); b.checked = proj[k] && !off; b.disabled = off; b.nextElementSibling.querySelector("small").textContent = off ? DEAD_TEXT[k] : ""; } return; }
  const one = ns.length === 1, r = one ? readingOf(n) : undefined, box = $("panelLyric"); $("panelWord").hidden = !one;
  if (one) { if (document.activeElement !== box || box.dataset.id !== String(n.id)) { box.value = lyricText(n); box.dataset.id = n.id; } $("panelInfo").textContent = unread(n) ? WHY_UNREAD(n.lyric) : `${toneName(n.tone)}, ${+(n.len / beatUnit(n.start)).toFixed(2)}박${r && r.length ? `\n발음 ${r.join(" ")}` : ""}`; $("panelInfo").classList.toggle("bad", unread(n)); }
  for (const S of SLIDERS) {
    const vals = ns.map((x) => x.expr && x.expr[S.k]), mixed = vals.some((v) => v !== vals[0]), v = mixed ? undefined : vals[0], input = $("s-" + S.k), text = mixed ? "여러 값" : v === undefined ? "자동" : `${v > 0 && S.rest === 0 && S.min < 0 ? "+" : ""}${+v.toFixed(2)}${S.unit ? " " + S.unit : ""}`;
    input.value = v ?? (S.k === "vib" && dead("vibrato") ? 0 : S.rest); input.setAttribute("aria-valuetext", text); $("o-" + S.k).textContent = text; $("r-" + S.k).classList.toggle("isAuto", !mixed && v === undefined);
  }
  [...$("presets").children].forEach((b, i) => { const [, set, keys] = PRESETS[i]; b.setAttribute("aria-pressed", String(ns.every((x) => keys.every((k) => (x.expr && x.expr[k]) === set[k])))); b.hidden = set.vib === 0 && dead("vibrato") && !ns.some((x) => x.expr && x.expr.vib !== undefined); });
}
function showPanel(on) { $("panel").hidden = !on; $("panelBtn").setAttribute("aria-pressed", String(on)); syncPanel(true); fitRoll(); if (on && narrow.matches && selected.size) requestAnimationFrame(() => { layout(); const n = byTime().find((x) => selected.has(x.id)); if (n) reveal(n); draw(); }); }
function songSwitch(key, on, text) { remember(); proj[key] = on; edited(0); changed(); status(`${text}: ${on ? "켬" : "끔"}`); }
buildPanel();
$("sWhisper").onchange = () => songSwitch("whisper", $("sWhisper").checked, "모음 무성화"); $("sVibrato").onchange = () => songSwitch("vibrato", $("sVibrato").checked, "긴 음에 비브라토");
$("panelBtn").onclick = () => { showPanel($("panel").hidden); saveView(); }; $("panelClose").onclick = () => { showPanel(false); saveView(); (byPointer ? $("rollWrap") : $("panelBtn")).focus({ preventScroll: true }); };
$("panel").addEventListener("keydown", (e) => { if (e.key !== "Escape") return; e.preventDefault(); e.stopPropagation(); if (matchMedia("(max-width: 999px)").matches) { showPanel(false); saveView(); } $("rollWrap").focus({ preventScroll: true }); });
$("feelBtn").onclick = $("panelBack").onclick = () => { if (!$("panel").hidden && !selected.size) { $("feels").classList.add("point"); setTimeout(() => $("feels").classList.remove("point"), 1500); } selected = new Set(); showPanel(true); saveView(); draw(); (byPointer ? $("rollWrap") : $("feels").querySelector("[aria-pressed=true]"))?.focus({ preventScroll: byPointer }); };
$("hearBtn").onclick = () => hearPhrase(); $("panelTake").onclick = () => anotherTake(); $("panelMore").onclick = propsDialog; $("panelDelete").onclick = () => { deleteSelected(); $("rollWrap").focus({ preventScroll: true }); }; $("panelReset").onclick = () => applyPreset("초기화했습니다.", {}); $("hearNow").onchange = () => saveView();
$("panelLyric").addEventListener("keydown", (e) => {
  if (saveKey(e)) return e.target.blur();
  e.stopPropagation(); if (e.isComposing || e.keyCode === 229) return;
  if (e.key === "Escape") { const n = byId(+$("panelLyric").dataset.id); if (n) $("panelLyric").value = lyricText(n); $("rollWrap").focus({ preventScroll: true }); }
  if (e.key === "Enter") { e.preventDefault(); const n = byId(+$("panelLyric").dataset.id); if (!n) return; const last = applyLyric(n, $("panelLyric").value, e.shiftKey) || n, order = byTime(), next = order[order.findIndex((x) => x.id === last.id) + 1]; if (next) { selected = new Set([next.id]); reveal(next); } syncPanelLyric(); draw(); }
});
function syncPanelLyric() { $("panelLyric").dataset.id = ""; syncPanel(true); $("panelLyric").select(); }
$("panelLyric").addEventListener("change", () => { const n = byId(+$("panelLyric").dataset.id); if (n) applyLyric(n, $("panelLyric").value); $("panelLyric").dataset.id = ""; syncPanel(true); }); // the note's own text again

// ---------------------------------------------------------------- the simple and the full editor
let full = true;
function setMode(on, save = true) {
  const wrap = $("rollWrap"), tall = wrap.clientHeight; full = on; document.body.classList.toggle("simple", !on); $("modeSimple").hidden = !on; $("modeFull").hidden = on;
  if (!on && document.querySelector(".curves > button").tabIndex === 0) { document.querySelector(".curves > button").tabIndex = -1; $("menu0").tabIndex = 0; } // Tab still finds the menus
  if (!on && (tool === "knife" || tool === "bend")) setTool("pen"); applyView(); if (save) { saveView(); layout(); wrap.scrollTop += (tall - wrap.clientHeight) / 2; } fitRoll(); // the notes in the middle stay there
}
$("modeSimple").onclick = () => { setMode(false); if (!byPointer) $("modeFull").focus(); }; $("modeFull").onclick = () => { setMode(true); if (!byPointer) $("modeSimple").focus(); }; // each stands where the other was

// ---------------------------------------------------------------- the first song, step by step
const COACH = [touchy ? "빈 칸을 눌러 음표를 추가하세요" : "빈 칸을 드래그해 음표를 그리세요", touchy ? "음표를 한 번 더 눌러 가사를 적으세요" : "음표를 더블클릭해 가사를 적으세요", "재생을 누르세요", "왼쪽 위에서 창법을 바꿔 보세요", "내보내기를 누르면 WAV 파일로 저장됩니다"];
let coachDone = null; // null: not shown; else which steps are done
function drawCoach() { // one step at a time, at the foot of the roll
  const on = !!coachDone && proj.notes.length > 0, at = on ? coachDone.indexOf(false) : -1; $("coach").hidden = !on; // over an empty score the hint in its middle says where to begin
  [["play", 2], ["feelBtn", 3], ["export", 4]].forEach(([id, i]) => $(id).classList.toggle("point", at === i && !(i === 2 && pending) && !(i === 4 && exporting))); if (!on) return;
  $("coachText").textContent = at < 0 ? "완료" : at === 2 && pending ? "준비가 끝나면 재생됩니다" : at === 4 && exporting ? "완성되면 저장됩니다" : COACH[at]; $("coachCount").textContent = at < 0 ? "" : `${at + 1}/${COACH.length}`;
}
function keepCoach() { try { localStorage.setItem("toki-coach", coachDone ? coachDone.map(Number).join("") : "done"); } catch (e) { /* this visit only */ } }
function coachStep(i) { if (!coachDone || coachDone[i]) return; coachDone[i] = true; drawCoach(); keepCoach(); if (!coachDone.includes(false)) setTimeout(() => { coachDone = null; drawCoach(); keepCoach(); }, 3000); }
$("coachClose").onclick = () => { coachDone = null; drawCoach(); keepCoach(); $("rollWrap").focus({ preventScroll: true }); };

// ---------------------------------------------------------------- menus, toolbar, keys
const hasNotes = () => proj.notes.length > 0, hasSel = () => selected.size > 0, hasBack = () => !!(backing && proj.backing);
const NOTES = [hasNotes, "음표가 없습니다"], SEL = [hasSel, "음표를 먼저 선택하세요"], BACK = [hasBack, "반주가 없습니다"], SPAN = [() => !!spanChosen(), NEED_SPAN.slice(0, -1)];
const MENUS = [ // [label, keys, what it does, [when it can, why it cannot], 1: in the full view only]
  ["파일", [["새로 만들기", "Ctrl+Alt+N", () => newProject(false)], ["열기…", "Ctrl+O", () => $("file").click()], ["다른 트랙 열기…", "", () => openFile(whereKept.tracks.file, true), [() => !!whereKept.tracks, "연 파일에 다른 트랙이 없습니다"]], ["가사로 새로 만들기…", "", () => songFromLyrics(true)], ["예제 열기", "", () => newProject(true)], ["이전 작업 열기", "", previousProject, [() => { try { return !!localStorage.getItem("toki-studio-prev"); } catch (e) { return false; } }, "이전 작업이 없습니다"]], null,
    ["저장", "Ctrl+S", () => exportProject("json"), NOTES], ...(window.showSaveFilePicker ? [["다른 이름으로 저장…", "", () => exportProject("json", true), NOTES]] : []), ["OpenUtau 프로젝트로 저장 (.ustx)", "", () => exportProject("ustx"), NOTES], ["hinase-toki 악보로 저장 (.yaml)", "", () => exportProject("toki.yaml"), NOTES, 1], ["MIDI로 저장 (.mid)", "", () => exportProject("mid"), NOTES], null, ["소리 파일로 내보내기…", "", () => $("export").click(), [() => hasNotes() || hasBack(), "음표가 없습니다"]]]],
  ["편집", [["되돌리기", "Ctrl+Z", doUndo, [() => undo.length > 0, "되돌릴 것이 없습니다"]], ["다시 하기", "Ctrl+Y", doRedo, [() => redo.length > 0, "다시 할 것이 없습니다"]], null, ["잘라내기", "Ctrl+X", cut, SEL], ["복사", "Ctrl+C", copy, SEL], ["붙여넣기", "Ctrl+V", paste, [() => !!clipboard, "먼저 복사하세요"]], ["표현만 붙여넣기", "Ctrl+Shift+V", pasteExpr, [() => !!clipboard && hasSel(), "음표를 복사한 뒤 붙여넣을 음표를 선택하세요"], 1], ["이어서 복제", "Ctrl+D", repeatNotes, SEL, 1], ["삭제", "Delete", deleteSelected, SEL], ["모두 선택", "Ctrl+A", selectAll, NOTES], null,
    ["재생 위치에 음표 추가", "N", insertNote], ["가사 입력…", "Ctrl+L", lyricsDialog], ["세부 속성…", "P", propsDialog, SEL], null, ["음표 합치기", "Ctrl+U", joinNotes, [() => selected.size > 1, "음표를 두 개 이상 선택하세요"], 1], ["빈틈 메우기", "G", fillGaps, SEL, 1], ["그리드에 맞추기", "", quantize, NOTES, 1], ["겹친 음표 정리", "", fixOverlap, NOTES], ["한 옥타브 위로", "Ctrl+↑", () => transpose(12), SEL], ["한 옥타브 아래로", "Ctrl+↓", () => transpose(-12), SEL]]],
  ["노래", [[() => (playing ? "일시정지" : "재생"), "Space", play], ["선택한 음표 재생", "Shift+Space", playSelection, SEL], ["수정한 곳부터 재생", "E", playEdited, NOTES], [() => (loop.on ? "구간 반복 끄기" : "구간 반복"), "R", toggleLoop, NOTES], null, [() => (busy ? "합성 중지" : "합성"), "Ctrl+Enter", () => (busy ? stopSinging() : render()), NOTES, 1], ["다르게 부르기", "T", () => anotherTake(), NOTES], ["처음 부른 대로 되돌리기", "Shift+T", () => anotherTake(true), [() => Object.keys(proj.takes).length > 0, "다르게 부른 구절이 없습니다"]], null, ["템포…", "", () => tempoDialog()], ["박자…", "", () => sigDialog()], ["재생 위치부터 템포 바꾸기…", "", () => tempoDialog(playhead, true), null, 1], ["재생 위치부터 박자 바꾸기…", "", () => sigDialog(playhead, true), null, 1], ["노래 설정…", "", songDialog]]],
  ["표현", [["곡선 값 입력…", "", curveDialog, SPAN], ["선택 구간의 곡선 지우기", "", clearCurveSpan, SPAN], ["현재 곡선 모두 지우기", "", clearCurve, [() => !!proj.curves[lane], "곡선이 비어 있습니다"]]]],
  ["반주", [[() => (proj.backing ? "반주 변경…" : "반주 추가…"), "", () => $("backFile").click()], ["자동 정렬", "", alignBacking, BACK], ["반주 삭제", "", removeBacking, [() => !!proj.backing, "반주가 없습니다"]]]],
  ["도구", [["설정…", "", settingsDialog], ["엔진 다시 시작", "", startEngine]]],
  ["도움말", [["시작 화면", "", welcome], ["단축키", "?", help], ["히나세 토키 정보", "", singerDialog], ["OpenUtau에서 사용하기", "", () => window.open("https://github.com/HinaseToki/hinase-toki#openutau", "_blank", "noopener")]]],
];
let stops = 0;
function stopSinging() { stops++; cancelJob(null); setPending(null); autoFailed = keyNow(); } // and it does not start again by itself until something changes
function buildMenus() {
  const bar = $("menubar"), heads = [], lists = [], checks = [], items = (ul) => [...ul.querySelectorAll("button[role=menuitem]")].filter((b) => b.offsetParent);
  const nextHead = (i, d) => { let j = i; do j = (j + d + heads.length) % heads.length; while (!heads[j].offsetParent && j !== i); return j; }; // past a menu the simple view leaves out
  const close = (focusHead) => lists.forEach((u, i) => { if (!u.hidden) { u.hidden = true; heads[i].setAttribute("aria-expanded", "false"); if (focusHead) (byMouse ? $("rollWrap") : heads[i]).focus({ preventScroll: true }); } }); let byMouse = false; // opened with the mouse: the keys go back to the roll
  const open = (i, focus) => {
    close(false); const u = lists[i]; for (const f of checks[i]) f(); u.hidden = false; heads[i].setAttribute("aria-expanded", "true"); u.style.marginLeft = "0"; const over = u.getBoundingClientRect().right - document.documentElement.clientWidth + 4; if (over > 0) u.style.marginLeft = -over + "px";
    heads.forEach((h, j) => { h.tabIndex = j === i ? 0 : -1; }); if (focus) items(u)[focus === "last" ? items(u).length - 1 : 0].focus();
  };
  MENUS.forEach(([title, list], i) => {
    const ul = el("ul", { hidden: true }), head = el("button", { textContent: title, type: "button", id: "menu" + i }), mine = []; checks.push(mine);
    ul.setAttribute("role", "menu"); ul.setAttribute("aria-labelledby", head.id); head.setAttribute("role", "menuitem"); head.setAttribute("aria-haspopup", "menu"); head.setAttribute("aria-expanded", "false"); head.tabIndex = i === 0 ? 0 : -1;
    for (const it of list) {
      if (!it) { const r = el("li", { className: "rule" }); r.setAttribute("role", "separator"); ul.append(r); continue; }
      const b = el("button", { type: "button", tabIndex: -1 }, el("span", { textContent: typeof it[0] === "function" ? it[0]() : it[0] }), el("kbd", { textContent: it[1] })), can = it[3];
      if (typeof it[0] === "function") mine.push(() => { b.firstChild.textContent = it[0](); });
      b.setAttribute("role", "menuitem"); if (it[1]) b.setAttribute("aria-keyshortcuts", it[1].replace("Ctrl", "Control").replace("↑", "ArrowUp").replace("↓", "ArrowDown"));
      if (can) mine.push(() => { const ok = can[0](); b.setAttribute("aria-disabled", String(!ok)); b.title = ok ? "" : can[1]; });
      b.onclick = () => { if (can && !can[0]()) return status(can[1] + "."); close(false); $("rollWrap").focus({ preventScroll: true }); it[2](); };
      const li = el("li", { className: it[4] ? "fullOnly" : "" }, b); li.setAttribute("role", "none"); ul.append(li);
    }
    head.onclick = (e) => { e.stopPropagation(); if (!ul.hidden) return close(true); byMouse = e.detail > 0; open(i, false); };
    head.onpointerenter = (e) => { if (e.pointerType === "mouse" && lists.some((u) => !u.hidden) && ul.hidden) { open(i, false); head.focus(); } }; // a tap also enters: that is the click's
    head.onkeydown = (e) => {
      if (ul.hidden) byMouse = false; if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") { e.preventDefault(); open(i, "first"); } else if (e.key === "ArrowUp") { e.preventDefault(); open(i, "last"); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); const j = nextHead(i, e.key === "ArrowRight" ? 1 : -1); heads.forEach((h, k) => { h.tabIndex = k === j ? 0 : -1; }); heads[j].focus(); }
      else if (e.key === "Escape") close(true);
    };
    ul.onkeydown = (e) => {
      const all = items(ul), k = all.indexOf(document.activeElement), go = { ArrowDown: (k + 1) % all.length, ArrowUp: (k - 1 + all.length) % all.length, Home: 0, End: all.length - 1 }[e.key];
      if (go !== undefined) { e.preventDefault(); all[go].focus(); } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); open(nextHead(i, e.key === "ArrowRight" ? 1 : -1), "first"); }
      else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); } else if (e.key === "Tab") close(false);
    };
    heads.push(head); lists.push(ul); const wrap = el("div", {}, head, ul); wrap.setAttribute("role", "none"); if (title === "표현") wrap.className = "curves"; bar.append(wrap);
  });
  bar.setAttribute("role", "menubar"); bar.setAttribute("aria-label", "메뉴"); document.addEventListener("click", (e) => { if (!e.target.closest("#menubar ul")) close(false); });
  document.addEventListener("pointerdown", (e) => { if (lists.every((u) => u.hidden) || e.target.closest("#menubar")) return; close(false); if (e.target.closest("canvas, #rollWrap")) e.stopPropagation(); }, true); // beside an open menu a click only closes it
  return () => lists.some((u) => !u.hidden);
}
const NOTE_MENU = ["가사 입력…", "세부 속성…", null, "잘라내기", "복사", "표현만 붙여넣기", "이어서 복제", "삭제", null, "음표 합치기", "빈틈 메우기"]; // taken from the menus above, for the notes under the hand
function noteMenu(n, x, y, byKey = false) {
  if (!full) return; if (!selected.has(n.id)) selected = new Set([n.id]); anchor = head = n.id; draw(); const all = MENUS.flatMap(([, l]) => l).filter(Boolean);
  popup("noteMenu", "", NOTE_MENU.map((name) => { const it = name && all.find((m) => m[0] === name); return it && it[2] === lyricsDialog && selected.size === 1 ? [name, "Enter", () => editLyric(n)] : it; }), x, y, byKey);
}
function buildLanes() {
  const tabs = LANES.map((L, i) => {
    const b = el("button", { type: "button", id: "lane-" + L.id, textContent: L.short, title: `${L.name}${L.unit ? ` (${L.unit})` : ""}, OpenUtau ${L.abbr}` }); b.setAttribute("role", "tab"); b.setAttribute("aria-label", `${L.name} (${L.abbr})`); b.setAttribute("aria-controls", "expr");
    b.onclick = () => { lane = L.id; tabs.forEach((x) => { x.setAttribute("aria-selected", String(x === b)); x.tabIndex = x === b ? 0 : -1; }); $("expr").setAttribute("aria-labelledby", b.id); rangeAt = -1; draw(); };
    b.onkeydown = (e) => { const d = { ArrowDown: 2, ArrowUp: -2, ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); const on = tabs.filter((x) => !x.hidden), t = on[(on.indexOf(b) + d + on.length) % on.length]; t.click(); t.focus(); } };
    b.setAttribute("aria-selected", String(L.id === lane)); b.tabIndex = L.id === lane ? 0 : -1; $("exprSel").append(b); return b;
  });
  $("expr").setAttribute("aria-labelledby", "lane-" + lane);
}
function seekTo(beat) { // by the keyboard: the playhead, kept in view and told; a loop that plays has its own start
  seek(clamp(beat, 0, songBeats())); const b = playhead, w = $("rollWrap"), x = b * ppb; if (x < w.scrollLeft || x > w.scrollLeft + w.clientWidth - beside() - KEYS - 20) w.scrollLeft = Math.max(0, x - 80); status(`재생 위치: ${position(b)}`);
}
function toggle(id) { if (!full && id !== "showBacking") { setMode(true); $(id).checked = true; } else $(id).checked = !$(id).checked; $(id).dispatchEvent(new Event("change")); }
const menuOpen = buildMenus(), EDITOR = new Set(["rollWrap", "roll", "expr", "overview", "phonemes"]);
document.addEventListener("keydown", (e) => {
  if ($("dlg").open || $("welcome").open || e.isComposing) return;
  const t = e.target, mod = e.ctrlKey || e.metaKey, k = /^[a-z]$/i.test(e.key) ? e.key.toLowerCase() : /^Key[A-Z]$/.test(e.code) ? e.code.slice(3).toLowerCase() : e.key; // with a Korean or Japanese input method on, the key that was pressed, not what it writes
  const typing = t.matches("textarea, [contenteditable], input:not([type=checkbox]):not([type=range]):not([type=radio]):not([type=button])");
  const inEditor = t === document.body || EDITOR.has(t.id), run = (f) => { e.preventDefault(); f(); }; // plain keys act only in the editor, never on a focused control
  if (mod && !e.altKey && k === "s") return run(() => (hasNotes() ? exportProject("json") : status("음표가 없습니다.")));
  if (mod && !e.altKey && k === "o") return run(() => $("file").click());
  if (typing || (t.tagName === "SELECT" && !mod)) return; // typing belongs to the field
  if (mod && e.altKey && k === "n") return run(() => newProject(false));
  if (mod && !e.altKey) {
    if (k === "z") return run(e.shiftKey ? doRedo : doUndo);
    if (k === "y") return run(doRedo);
    if (e.key === "Enter") return run(() => render());
    if (!inEditor) return;
    const f = { a: selectAll, c: copy, x: cut, v: e.shiftKey ? pasteExpr : paste, d: repeatNotes, u: joinNotes, l: lyricsDialog, ArrowUp: () => transpose(12), ArrowDown: () => transpose(-12), ArrowLeft: () => (e.shiftKey ? extendSelection(-1) : nudge(-gridStep())), ArrowRight: () => (e.shiftKey ? extendSelection(1) : nudge(gridStep())) }[k]; if (f) run(idle() ? f : () => {}); // not in the middle of a drag
    return;
  }
  if (!inEditor || menuOpen()) return;
  if (e.key === "Escape") { if (drag) { if (drag.kind !== "scrub") abandonDrag(); draw(); } else if (pending === "play") play(); else if (selected.size) { selected = new Set(); draw(); } return; }
  if (e.key === " ") return run(e.shiftKey ? playSelection : play);
  if (drag || exprDrag || laneDrag || phDrag) return; // a key in the middle of a drag would edit under it
  if (e.key === "Delete" || e.key === "Backspace") return run(deleteSelected);
  if (e.key === "ArrowUp") return run(() => transpose(e.shiftKey ? 12 : 1));
  if (e.key === "ArrowDown") return run(() => transpose(e.shiftKey ? -12 : -1));
  if (e.key === "ArrowLeft") return run(() => (e.shiftKey ? resizeSelected(-gridStep()) : selectNeighbour(-1)));
  if (e.key === "ArrowRight") return run(() => (e.shiftKey ? resizeSelected(gridStep()) : selectNeighbour(1)));
  if (e.key === "Home") return run(() => seekTo(0));
  if (e.key === "End" || e.key === "PageUp" || e.key === "PageDown") return run(() => seekTo(e.key === "End" ? song().end : e.key === "PageUp" ? barStart(barNo(playhead) - (playhead - barStart(barNo(playhead)) > NEAR * barBeats(playhead) ? 0 : 1)) : barStart(barNo(playhead) + 1)));
  if (e.key === "Insert") return run(insertNote);
  if (e.key === "Enter") { if (selected.size > 1) run(lyricsDialog); else if (selected.size) run(() => editLyric(selectedNotes()[0])); return; }
  if (e.altKey) return;
  if (/^[1-5]$/.test(e.key)) return run(() => { setTool(TOOLS[e.key - 1][0]);  });
  if (e.key === "+" || e.key === "=") return run(() => zoomX(1.25));
  if (e.key === "-" || e.key === "_") return run(() => zoomX(0.8));
  if (e.key === "0") return run(zoomFit);
  if (e.key === "?") return run(help);
  const f = { s: splitHere, g: fillGaps, n: insertNote, p: propsDialog, e: playEdited, r: toggleLoop, t: () => anotherTake(e.shiftKey), i: () => toggle("showPitch"), o: () => toggle("showPhonemes"), l: () => toggle("showExpr"), b: () => toggle("showBacking") }[k]; if (f) run(f);
});
let soundKind = "wav"; try { if (localStorage.getItem("toki-export") === "m4a") soundKind = "m4a"; } catch (e) { /* only for this visit */ }
function exportDialog(kind = soundKind) {
  const back = hasBack(), what = select([["mix", "노래와 반주"], ["vocal", "노래만"]], "mix"), as = select([["wav", "WAV (원본 음질)"], ["m4a", "M4A (작은 파일, 공유용)"]], aac ? kind : "wav"), off = back ? [muted() && "노래", proj.backing.muted && "반주"].filter(Boolean) : [], note = para(`음소거된 트랙은 들어가지 않습니다: ${off.join(", ")}`, "badText"); (what.onchange = () => { note.hidden = what.value !== "mix" || !off.length; })();
  dialog(aac ? "내보내기" : "내보내기 (WAV)", [back ? field("내용", what) : null, aac ? field("형식", as) : null, note].filter(Boolean), () => { if (aac) { soundKind = as.value; try { localStorage.setItem("toki-export", soundKind); } catch (e) { /* only for this visit */ } } back && what.value === "mix" ? exportMix(as.value) : exportWav(as.value); }, "내보내기");
}
document.querySelectorAll(".tool").forEach((b) => { b.onclick = () => { setTool(b.dataset.tool); if (b.dataset.tool === "bend" && !shownPhrases().length) status(FIRST_SING); }; });
$("play").onclick = play; $("stop").onclick = stop; $("render").onclick = () => (busy ? stopSinging() : render()); $("toStart").onclick = toStart; $("loop").onclick = toggleLoop;
$("bpm").onclick = () => tempoDialog(); $("timesig").onclick = () => sigDialog(); $("singer").onclick = singerDialog; $("lyricsBtn").onclick = lyricsDialog; $("takeBtn").onclick = () => anotherTake();
$("undoBtn").onclick = doUndo; $("redoBtn").onclick = doRedo; $("export").onclick = () => (hasBack() || (aac && hasNotes()) ? exportDialog() : exportWav());
$("zoomIn").onclick = () => zoomX(1.25); $("zoomOut").onclick = () => zoomX(0.8); $("zoomFit").onclick = zoomFit;
$("exprErase").onclick = () => { exprErase = !exprErase; $("exprErase").setAttribute("aria-pressed", String(exprErase)); drawExpr(); };
$("exprValue").onclick = curveDialog;
$("mute").onclick = () => { $("mute").setAttribute("aria-pressed", String(!muted())); setGain(); saveView(); }; $("volume").oninput = () => { setGain(); saveView(); };
for (const bar of ["topbar", "tools", "panel", "trackHead", "backHead", "exprSel", "exprTools"]) // a mouse click on a control hands the keys back to the roll (the click still reaches it)
  $(bar).addEventListener("pointerup", (e) => { if (e.pointerType === "mouse" && e.target.closest("button, label, input[type=checkbox], input[type=range]")) $("rollWrap").focus({ preventScroll: true }); });
$("snap").onchange = () => { saveView(); draw(); if (byPointer) $("rollWrap").focus({ preventScroll: true }); };
const VIEW = ["showPitch", "showPhonemes", "showExpr", "showBacking"];
function saveView() { try { localStorage.setItem("toki-view", JSON.stringify({ snap: $("snap").value, volume: Number($("volume").value), muted: muted(), full, panel: !$("panel").hidden, hear: $("hearNow").checked, ...Object.fromEntries(VIEW.map((k) => [k, $(k).checked])) })); } catch (e) { /* only for this visit */ } }
function applyView() { document.body.classList.toggle("noPhonemes", !full || !$("showPhonemes").checked); document.body.classList.toggle("noExpr", !full || !$("showExpr").checked); }
for (const k of VIEW) $(k).onchange = () => { applyView(); saveView(); fitRoll(); };
$("statusText").onclick = () => $("status").classList.toggle("open"); // on a narrow screen: the whole of a long message
new ResizeObserver(() => { layout(); placeLyric(); draw(); }).observe($("rollWrap"));
new ResizeObserver(() => { strip = null; drawOverview(); }).observe($("overview"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { colours.clear(); strip = null; draw(); });
(function watchScale() { matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener("change", () => { draw(); watchScale(); }, { once: true }); })();
window.addEventListener("beforeunload", (e) => { saveNow(); if ((unsaved || (otherTab && dirty)) && proj.notes.length) e.preventDefault(); }); // asks only when the work could not be kept
document.addEventListener("visibilitychange", () => { sayBusy(); if (document.hidden) saveNow(); });

// ---------------------------------------------------------------- start
const localStorageHas = (k) => { try { return localStorage.getItem(k) !== null; } catch (e) { return false; } };
buildLanes();
let first = true, broken = false;
try { first = !localStorage.getItem("toki-welcome"); } catch (e) { /* storage blocked: greet every time */ }
try {
  const v = JSON.parse(localStorage.getItem("toki-view") || "null"), small = matchMedia("(max-width: 760px), (pointer: coarse)").matches; if (small) $("showExpr").checked = false; // room for the notes first
  if (isObj(v)) { for (const k of VIEW) if (typeof v[k] === "boolean") $(k).checked = v[k]; if ([...$("snap").options].some((o) => o.value === v.snap)) $("snap").value = v.snap; if (Number.isFinite(v.volume)) $("volume").value = clamp(v.volume, 0, 1.5); $("mute").setAttribute("aria-pressed", String(v.muted === true)); $("hearNow").checked = v.hear === true; }
  full = isObj(v) && typeof v.full === "boolean" ? v.full : !first; $("panel").hidden = !(isObj(v) && typeof v.panel === "boolean" ? v.panel : matchMedia("(min-width: 1000px)").matches);
} catch (e) { /* defaults */ }
let blank = true;
try {
  let raw = null; try { raw = localStorage.getItem("toki-studio"); } catch (e) { /* storage blocked: nothing was kept */ }
  if (raw) { const saved = JSON.parse(raw); proj = cleanProject(saved); blank = false; if (Number.isInteger(saved.nextId) && saved.nextId > 0) nextId = saved.nextId; }
} catch (e) { proj = emptyProject(); broken = true; try { localStorage.setItem("toki-studio-broken", localStorage.getItem("toki-studio")); } catch (err) { /* cannot be kept */ } }
for (const n of proj.notes) nextId = Math.max(nextId, n.id + 1);
if (blank && !broken) exampleNotes();
if (!blank && !isExample()) first = false; // someone who already works here is not greeted
if (!blank && first === false && !localStorageHas("toki-view")) full = true; // work from before there was a simple view
if (touchy) KEY_H = 24; // a row for a fingertip
setPending(null); setMode(full, false); showPanel(!$("panel").hidden); setTool("pen"); syncHeader(); syncUndo(); syncLoop(); $("emptyHint").hidden = proj.notes.length > 0;
layout(); { const { hi, lo } = song(), wrap = $("rollWrap"), room = wrap.clientHeight - RULER - (Math.max(hi, 72) - lo + 8) * KEY_H; wrap.scrollTop = touchy && proj.notes.length && room < 0 ? (TOP - (hi + lo) / 2 + 0.5) * KEY_H - (wrap.clientHeight - covered() - RULER) / 2 : (TOP - Math.max(hi, 72) - 6) * KEY_H; } draw(); // on a low screen the notes themselves, not the room over them
try { const c = localStorage.getItem("toki-coach"); const going = /^(?!1{4,5}$)[01]{4,5}$/.test(c || ""); if (first || going) coachDone = COACH.map((_, i) => going && c[i] === "1"); } catch (e) { /* no guide */ }
if (coachDone && !canSing) { coachDone[2] = coachDone[4] = true; if (!coachDone.includes(false)) coachDone = null; } // nothing can be sung here: those steps are left out
drawCoach();
if (broken) status("저장된 작업을 읽지 못했습니다.", true); else afterDeath();
if (touchy) for (const e of document.querySelectorAll("[data-touch]")) e.textContent = e.dataset.touch;
restoreBacking();
(async () => { // on a first visit the page reloads once to turn on threads: an engine started before that would be thrown away
  if (canSing && !self.crossOriginIsolated && navigator.serviceWorker && !navigator.serviceWorker.controller) await Promise.race([new Promise((r) => setTimeout(r, 1500)), navigator.serviceWorker.ready.then(() => new Promise((r) => setTimeout(r, 300)))]);
  startEngine(); if (first) { saveView(); welcome(); } else writeOn();
})();
for (const id of ["topbar", "tools"]) { // on a narrow screen a bar scrolls: it fades out where there is more of it
  const b = $(id), fade = () => { b.style.setProperty("--fadeL", b.scrollLeft > 4 ? "24px" : "0px"); b.style.setProperty("--fadeR", b.scrollLeft < b.scrollWidth - b.clientWidth - 4 ? "24px" : "0px"); };
  b.addEventListener("scroll", fade, { passive: true }); new ResizeObserver(fade).observe(b);
}
