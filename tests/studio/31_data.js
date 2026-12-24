// data is never wrong: every editing command in a random order (fixed seeds), and after each one all that must hold; then what was found, one by one
const { open } = require("./lib");
const MODEL = `
const R = (() => { let s = 1; const f = () => { s = (s * 48271) % 2147483647; return s / 2147483647; }; f.seed = (x) => { s = x; for (let i = 0; i < 5; i++) f(); }; return f; })();
const pick = (l) => l[Math.floor(R() * l.length)], near = (a, b) => Math.abs(a - b) < 1e-6, text = (x) => JSON.stringify(x);
const ev = (id, type, x, y, o = {}) => $(id).dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true, pointerId: 1, pointerType: "mouse", clientX: x, clientY: y, ...o }));
const hand = (id, a, b, o = {}, end = "pointerup") => { const r = $(id).getBoundingClientRect(), n = 3; ev(id, "pointermove", r.left + a[0], r.top + a[1], o); ev(id, "pointerdown", r.left + a[0], r.top + a[1], o); for (let i = 1; i <= n; i++) ev(id, "pointermove", r.left + a[0] + ((b[0] - a[0]) * i) / n, r.top + a[1] + ((b[1] - a[1]) * i) / n, o); if (end === "Escape") key("Escape"); if (end === "keys" && !idle()) for (const [k, m] of [["z", 1], ["d", 1], ["u", 1], ["v", 1], ["g"], ["s"], ["Delete"], ["ArrowUp"], ["t"]]) key(k, { ctrlKey: !!m }); /* in the middle of a drag they do nothing */ ev(id, "pointerup", r.left + b[0], r.top + b[1], o); };
const key = (k, o = {}) => $("rollWrap").dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true, ...o }));
const spot = (n, f = 0.5) => { reveal(n); readView(); return [xOf(n.start + n.len * f), yOf(n.tone) + KEY_H / 2]; };
const end = () => pick(["Escape", "keys", ...Array(8).fill("pointerup")]), mods = () => ({ shiftKey: R() < 0.25, altKey: R() < 0.3 });
const some = () => { const n = pick(proj.notes); if (!n) return null; if (R() < 0.4) selected = new Set(proj.notes.filter(() => R() < 0.3).map((x) => x.id)); if (!selected.size) selected.add(n.id); return n; };
let shut = null; // a dialog tells that it closed a moment after
const ok = (fill) => { if (!$("dlg").open) return; fill($("dlgBody")); shut = new Promise((r) => $("dlg").addEventListener("close", r, { once: true })); $("dlg").close("ok"); };
const OPS = {
  pen() { setTool("pen"); selected = new Set(); lastDrawn = 0; readView(); const x = KEYS + R() * (VW - KEYS - 200), y = RULER + 20 + R() * (VH - RULER - 60); hand("roll", [x, y], [x + R() * 150, y], mods(), end()); },
  drag() { const n = some(); if (!n) return; setTool("select"); selected = new Set([...selected, n.id]); const p = spot(n, pick([0.02, 0.5, 0.5, 0.98])); hand("roll", p, [p[0] + (R() - 0.5) * 260, p[1] + pick([0, 0, 0, KEY_H, -3 * KEY_H])], mods(), end()); },
  edge() { const l = byTime(), i = l.findIndex((n, k) => l[k + 1] && near(n.start + n.len, l[k + 1].start)); if (i < 0) return; setTool("select"); selected = new Set(); const p = spot(l[i], 1); hand("roll", [p[0] - 2, p[1]], [p[0] + (R() - 0.5) * 120, p[1]], { altKey: true, shiftKey: R() < 0.3 }, end()); },
  erase() { setTool("eraser"); const n = pick(proj.notes); if (!n) return; const p = spot(n); hand("roll", p, [p[0] + 60, p[1]], {}, end()); },
  knife() { const n = pick(proj.notes); if (!n) return; setTool("knife"); const p = spot(n, R()); hand("roll", p, p, mods()); },
  split() { const n = pick(proj.notes); if (!n) return; setTool("select"); const p = spot(n, R()), r = $("roll").getBoundingClientRect(); ev("roll", "pointermove", r.left + p[0], r.top + p[1], mods()); key("s"); },
  range() { const n = some(); if (!n) return; if (R() < 0.5) selectTo(n); else extendSelection(pick([-1, 1])); },
  join() { const n = some(); if (!n) return; if (R() < 0.6) { const l = byTime(), i = l.indexOf(n); selected = new Set(l.slice(i, i + 2 + Math.floor(R() * 2)).map((x) => x.id)); } joinNotes(); },
  fill() { if (some()) fillGaps(); }, repeat() { if (some()) repeatNotes(); }, copy() { if (some()) copy(); }, cut() { if (some()) cut(); }, looks() { if (some()) pasteExpr(); },
  paste() { paste(); }, place() { playhead = pick([0, 1, 2.5, 7, song().end, R() * song().end]); draw(); }, all() { selectAll(); },
  tone() { if (some()) transpose(pick([1, -1, 12, -12])); }, nudge() { if (some()) nudge(pick([-1, 1, 3]) * gridStep()); }, size() { if (some()) resizeSelected(pick([-1, 1]) * gridStep()); },
  quantize() { some(); quantize(); }, overlap() { fixOverlap(); }, insert() { insertNote(); }, remove() { if (some()) deleteSelected(); },
  lyric() { const n = some(); if (n) applyLyric(n, pick(["か", "さくら", "か[k a]", "kimi", "ー", "かっ"]), R() < 0.3); },
  lyrics() { if (!some()) return; lyricsDialog(); ok((b) => { const a = b.querySelector("textarea"); a.value = pick(["さくらさくら", "か\\nぜ\\nが", "あ"]); a.dispatchEvent(new Event("input")); }); },
  props() { if (!some()) return; propsDialog(); ok((b) => { for (const i of b.querySelectorAll("input[type=number]")) if (R() < 0.2) i.value = R() < 0.3 ? "" : +(i.min === "" ? R() : +i.min + R() * Math.min(4, i.max - i.min)).toFixed(2); }); },
  preset() { if (some()) pick([...$("presets").children]).click(); },
  slider() { if (!some()) return; draw(); const S = pick(SLIDERS), i = $("s-" + S.k); for (let k = 0; k < 2; k++) { i.value = S.min + R() * (S.max - S.min); i.dispatchEvent(new Event("input")); } i.dispatchEvent(new Event("change")); },
  vib() { const n = some(); if (!n) return; setTool("select"); selected = new Set([n.id]); spot(n); draw(); const B = vibBox(); if (!B) return; const [, x, y] = pick(B.spots); hand("roll", [x, y], [x + (R() - 0.5) * 90, y + (R() - 0.3) * 50], R() < 0.15 ? { button: 2 } : {}, end()); },
  curve() { lane = pick(LANES).id; rangeAt = -1; const w = $("expr").clientWidth, h = $("expr").clientHeight, x = R() * w * 0.7; hand("expr", [x, R() * h], [x + (R() - 0.2) * 250, R() * h], { ...mods(), button: R() < 0.2 ? 2 : 0 }); },
  value() { some(); lane = pick(LANES).id; curveDialog(); ok((b) => { const L = LANE[lane]; for (const i of b.querySelectorAll("input")) i.value = pick([L.min, L.max, L.neutral]); }); },
  clear() { some(); lane = pick(LANES).id; R() < 0.8 ? clearCurveSpan() : clearCurve(); },
  bend() { const l = shownPhrases().filter(([, , t]) => t), q = pick(l); if (!q) return; setTool("bend"); const n = pick(proj.notes.filter((m) => pitchAt(m.start + m.len / 2))); if (!n) return; const p = spot(n, 0.3); hand("roll", p, [p[0] + 60, p[1] + (R() - 0.5) * 40], { ...mods(), button: R() < 0.2 ? 2 : 0 }, end()); },
  phoneme() { const n = pick(proj.notes); if (!n) return; spot(n); draw(); const x = xOf(n.start) - 3; hand("phonemes", [x, 10], [x - 20 + R() * 30, 10], R() < 0.2 ? { button: 2 } : {}); },
  take() { if (some()) { anotherTake(R() < 0.3); pause(); } },
  tempo() { const old = proj.tempos && R() < 0.4 ? pick(proj.tempos)[0] : R() < 0.2 ? 0 : tick(R() * 24); setChange("tempo", old, R() < 0.25 && old ? null : pick([60, 90, 97.3, 150, 240])); },
  metre() { const old = proj.sigs && R() < 0.4 ? pick(proj.sigs)[0] : Math.floor(R() * 6); setChange("sig", old, R() < 0.25 && old ? null : pick([[3, 4], [4, 4], [7, 8], [5, 16]])); },
  switches() { R() < 0.5 ? setFeel(pick(["", "exact", "rock"])) : songSwitch(pick(["whisper", "vibrato"]), R() < 0.5, ""); pause(); },
  play() { play(); }, sing() { render(); }, stop() { stop(); },
  loop() { some(); toggleLoop(); }, zoom() { ppb = pick([30, 80, 480]); layout(); }, snap() { $("snap").value = pick([...$("snap").options]).value; },
  undo() { for (let i = 0; i < 1 + R() * 3; i++) doUndo(); }, redo() { for (let i = 0; i < 1 + R() * 3; i++) doRedo(); },
};
const FREE = new Set("pen edge drag nudge paste repeat cut curve value clear bend props undo redo".split(" ")); // the only ones that may touch a curve
const sorted = (o) => (Array.isArray(o) ? o.map(sorted) : isObj(o) ? Object.fromEntries(Object.keys(o).sort().map((k) => [k, sorted(o[k])])) : o), eq = (a, b) => text(sorted(a)) === text(sorted(b)), alike = (a, b) => same(a, b) || (eq(JSON.parse(a.head), JSON.parse(b.head)) && eq(JSON.parse(a.curves), JSON.parse(b.curves)));
const naive = (b, p) => { let s = 0, at = 0, v = p.tempo; for (const [x, w] of p.tempos || []) { if (x >= b) break; s += ((x - at) * 60) / v; at = x; v = w; } return s + ((b - at) * 60) / v; };
function wrong(op, was, steps) { // what does not hold now; was: the project before, steps: the undo steps then
  const bad = [], no = (c, t) => { if (!c) bad.push(t); }, now = snapshot(), head = JSON.parse(now.head);
  const c = cleanProject(JSON.parse(text({ v: 2, ...proj })));
  for (const k of new Set([...Object.keys(proj), ...Object.keys(c)])) no(eq(c[k], JSON.parse(text(proj[k] ?? null)) ?? undefined), "a value out of range or not finite: " + k + " " + (k === "notes" ? text(proj.notes.find((n, i) => !eq(n, c.notes[i]))) : k === "curves" ? "" : text(proj[k])));
  no(new Set(proj.notes.map((n) => n.id)).size === proj.notes.length && proj.notes.every((n) => n.id < nextId), "ids"); no([...selected].every(byId), "a picked note that is not there");
  for (const [k, m] of Object.entries(proj.curves)) no(Object.keys(m).length, "an empty curve " + k);
  // what is kept from before says the same as working it out anew
  const p = engineProject(0); delete p.sig; delete p.sigs; no(keyNow() === text(p), "the key of the song is old"); const q = engineProject(0, false); delete q.sig; delete q.sigs; no(notesKey() === text(q), "the key of the notes is old");
  no(curvesNow() === text(proj.curves), "the curves' text is old"); no(near(song().end, Math.max(0, ...proj.notes.map((n) => n.start + n.len))), "the end is old");
  // time
  for (const b of [0, 0.3, 5, 11.25, 40, ...(proj.tempos || []).map((t) => t[0])]) { no(near(secs(b), naive(b, proj)), "secs " + b); no(near(beatsAt(secs(b)), b), "beatsAt " + b); no(b >= barStart(barNo(b)) - 1e-5 && b < barStart(barNo(b) + 1) + 1e-9, "bar of " + b); }
  // what is sent is what is drawn, between the samples too
  const sent = engineProject(10); no(sent.notes === proj.notes && sent.tempos === proj.tempos, "sent notes");
  for (const [k, m] of Object.entries(proj.curves)) { const P = sent.curves[k]; no(P && P.every((x, i) => !i || x[0] > P[i - 1][0]), "points in order " + k); let at = ""; for (const i of Object.keys(m).map(Number)) for (const d of [-1, -0.5, 0, 0.5, 1]) { const b = (i + d) * STEP; if (b >= P[0][0] && !near(lineAt(P, b + 1e-12, LANE[k].neutral), valueAt(k, b)) && Math.abs(lineAt(P, b + 1e-12, LANE[k].neutral) - valueAt(k, b)) > 1e-3) at = at || b + ": " + lineAt(P, b, LANE[k].neutral) + " for " + valueAt(k, b); } no(!at, "sent " + k + " at " + at); }
  // undo and redo, to the letter
  const undoes = op !== "undo" && op !== "redo";
  if (undoes) { const moved = !same(was, now); no((!moved && /^(tempo|metre|switches)$/.test(op)) || undo.length === steps + (moved ? 1 : 0), "undo steps " + (undo.length - steps) + (moved ? " for a change" : " for none")); if (moved && undo.length) { const r = [...redo], u = [...undo], sel = selected; doUndo(); no(alike(was, snapshot()), "undo"); doRedo(); no(alike(now, snapshot()), "redo"); no(!r.length, "redo is still there after an edit"); undo = u; redo = r; selected = new Set([...sel].filter(byId)); syncUndo(); } }
  // curves only where they were drawn
  if (!FREE.has(op) && undoes) no(was.curves === now.curves, "a curve changed");
  // what moved took its curve along, what stayed kept it (where the two do not meet, and a line does not run on between them)
  if (op === "nudge" && !blocked) { const old = JSON.parse(was.head).notes, oldC = JSON.parse(was.curves), at = new Map(old.map((n) => [n.id, n])), over = (ns, i) => ns.some((n) => i * STEP >= n.start - NEAR && i * STEP < n.start + n.len - NEAR); let lost = "";
    const went = proj.notes.filter((n) => at.get(n.id).start !== n.start), by = went.length ? Math.round((went[0].start - at.get(went[0].id).start) / STEP) : 0, stay = proj.notes.filter((n) => at.get(n.id).start === n.start), from = went.map((n) => at.get(n.id));
    for (const [k, m] of Object.entries(oldC)) for (const i of Object.keys(m).map(Number)) { const now = proj.curves[k] || {}; if (over(from, i) && !over(stay, i) && !over(stay, i + by) && now[i + by] !== m[i]) lost = lost || k + " " + i + " moved by " + by; if (over(stay, i) && !over(from, i) && !over(from, i - by) && now[i] !== m[i]) lost = lost || k + " " + i + " of a note that stays: " + m[i] + " " + now[i]; } no(!lost, lost); }
  // what is drawn: the notes in view, where they are
  const real = CanvasRenderingContext2D.prototype.roundRect, seen = []; CanvasRenderingContext2D.prototype.roundRect = function (x, y, w, h, r) { if (this.canvas.id === "roll" && h === KEY_H - 3) seen.push([x, y, w].map((v) => +v.toFixed(3)).join()); return real.call(this, x, y, w, h, r); };
  try { drawRoll(); } finally { CanvasRenderingContext2D.prototype.roundRect = real; }
  const should = proj.notes.map((n) => [KEYS + n.start * ppb - $("rollWrap").scrollLeft, RULER + (TOP - n.tone) * KEY_H - $("rollWrap").scrollTop, n.len * ppb]).filter(([x, y, w]) => x + w >= KEYS && x <= VW && y + KEY_H >= RULER && y <= VH).map(([x, y, w]) => [x + 0.5, y + 1.5, Math.max(3, w - 1.5)].map((v) => +v.toFixed(3)).join()); no(text(should.sort()) === text(seen.sort()), "drawn notes");
  saveNow(); no(localStorage.getItem("toki-studio") === text(stored()), "autosave");
  return bad;
}
function reopen() { // the .json, opened again: the same song
  const file = JSON.parse(text({ format: "toki-studio", v: 2, ...proj })), u = [...undo], r = [...redo], sel = selected, clip = clipboard, bare = (p) => { const o = [...p.notes].map((n) => n.id); return text({ ...p, title: 0, notes: p.notes.map((n) => ({ ...n, id: 0 })), curves: Object.entries(p.curves).sort((a, b) => (a[0] < b[0] ? -1 : 1)), takes: Object.entries(p.takes).map(([i, s]) => [o.indexOf(+i), s]).sort((a, b) => a[0] - b[0]) }); }, keys = (t) => text(Object.entries(JSON.parse(t)).sort((a, b) => (a[0] < b[0] ? -1 : 1))), was = keys(bare(proj));
  loadProject(file, "x.json"); const now = keys(bare(proj)); doUndo(); undo = u; redo = r; selected = new Set([...sel].filter(byId)); clipboard = clip; syncUndo(); return was === now ? [] : ["reopened: " + was.slice(0, 900) + " / " + now.slice(0, 900)];
}
async function walk(seed, steps) {
  R.seed(seed); newProject(false); clipboard = null; undo = []; redo = []; syncUndo(); setMode(true); $("rollWrap").scrollLeft = 0; $("rollWrap").scrollTop = (TOP - 78) * KEY_H; $("snap").value = "4"; const names = [...Object.keys(OPS), "tempo", "tempo", "metre", "vib", "repeat"], trail = [];
  for (let i = 0; i < 6; i++) insertNote();
  for (let i = 0; i < steps; i++) {
    const op = i % 9 === 0 && proj.notes.length < 5 ? "insert" : pick(proj.notes.length > 60 ? ["remove", "erase", "undo"] : names), was = snapshot(), n = undo.length; trail.push(op);
    if (op === "bend" || op === "phoneme") { const t = performance.now(); if (!fresh()) render(); while (!fresh() && performance.now() - t < 1500) await new Promise((r) => setTimeout(r, 20)); pause(); }
    try { OPS[op](); if (R() < 0.05) await new Promise((r) => setTimeout(r, 60)); await shut; shut = null; } catch (e) { return [seed, i, op, "threw " + e.stack.slice(0, 400), trail.slice(-6)]; }
    const bad = [...wrong(op, was, n), ...(i % 7 === 0 ? reopen() : [])]; if (bad.length) return [seed, i, op, bad, trail.slice(-6)];
  }
  return null;
}
window.walk = walk;
`;
const BEFORE = { v: 2, tempo: 97.3, sig: [6, 8], title: "a", notes: [{ id: 7, start: 1 / 3, len: 1 / 3, tone: 69, lyric: "か", ph_len: [0.1, null], expr: { vib: 0.4 } }, { id: 9, start: 2, len: 1.27, tone: 60, lyric: "さ", phonemes: ["s", "a"] }], curves: { pitch: { 1: 50, 2: -7.5 }, gender: { 9: 0.5 } }, feel: "", takes: { 7: 3 }, whisper: false, vibrato: true, nextId: 40 }; // saved before tempo and metre could change
(async () => { // SEEDS=from,to,steps: a longer walk
  const { page, T, check, st, done } = await open({ init: () => { const f = CanvasRenderingContext2D.prototype.roundRect; CanvasRenderingContext2D.prototype.roundRect = function (x, y, w, h, r) { return f.call(this, x, y, w, h, typeof r === "number" ? Math.max(0, r) : r); }; } }); // the stand-in gives a very short note a vowel of less than nothing
  await T(`(() => { ${MODEL} })()`); const [from, to, steps] = (process.env.SEEDS || "1,3,80").split(",").map(Number);
  for (let k = from; k <= to; k++) { const r = await page.evaluate(([k, n]) => window.walk(k, n), [k, steps]); check(`random editing, seed ${k}`, !r, r); }
  const song = (l, more = "") => T(`stop();newProject(false);setMode(true);setTool("select");$("snap").value="4";ppb=80;for(const [b,t,d,w,e] of ${JSON.stringify(l)}){const n=addNote(b,t,d,w||"か");if(e)n.expr=e}${more};changed();layout();$("rollWrap").scrollLeft=0;if(proj.notes.length)reveal(proj.notes[0]);draw();$("rollWrap").focus()`), notes = () => T("byTime().map((n)=>[n.start,n.tone,n.lyric,n.phonemes?n.phonemes.join(' '):''].join())"), four = [0, 1, 2, 3].map((b) => [b, 60 + b, 1]);
  await song(four); await T("selected=new Set(proj.notes.slice(0,2).map((n)=>n.id));$('rollWrap').focus()"); await page.keyboard.press("Control+d"); check("a repeat over other notes says how many it stands for", (await notes()).join("|") === "0,60,か,|1,61,か,|2,60,か,|3,61,か," && /음표 2개를 대신/.test(await st()), [await notes(), await st()]);
  await song(four); await T("selected=new Set([proj.notes[0].id]);copy();playhead=3;paste()"); check("so does a paste", /음표 1개를 대신/.test(await st()), await st()); await T("copy();playhead=9;paste()"); check("and not where the place was free", !/대신/.test(await st()), await st());
  for (const [l, to] of [[["か", "R", "さ"], "かさ"], [["AP", "か", "ー"], "か"], [["R", "ー"], "R"]]) { await song(l.map((w, i) => [i, 60, 1, w])); await T("selectAll();joinNotes()"); check(`joined: ${l}`, (await notes()).join() === `0,60,${to},`, await notes()); }
  await song([[0, 60, 1, "が"], [1, 60, 1, "さ"], [2, 60, 1, "ー"]], "readings.set('が',['g','a']);proj.notes[1].phonemes=['z','a']"); await T("selectAll();joinNotes()"); check("phonemes written on a joined note are still sung", (await notes()).join() === "0,60,がさ,g a z a", await notes());
  await song([[0, 69, 1 / 6, "か", { vib: 0.5 }], [1, 69, 1]], "proj.tempo=200;ppb=480;selected=new Set([proj.notes[0].id])"); await page.waitForTimeout(100); const h = await T("(()=>{draw();const r=$('roll').getBoundingClientRect(),q=vibBox().spots.find((x)=>x[0]==='vib_delay');return [r.left+q[1],r.top+q[2]]})()"); await page.mouse.move(...h); await page.mouse.down(); await page.mouse.move(h[0] - 20, h[1], { steps: 4 }); await page.mouse.up(); const e = await T("proj.notes[0].expr"); check("a vibrato on a very short note does not begin before it", e.vib_delay === 0 && e.vib_in > 0 && e.vib_out > 0, e);
  await T("stop();saveNow()"); await page.evaluate((x) => localStorage.setItem("toki-studio", x), JSON.stringify(BEFORE)); await page.reload(); await page.waitForFunction("window.T"); const now = JSON.parse(await T("JSON.stringify(stored())")), flat = (o) => JSON.stringify(Object.entries(o).sort()); check("work saved before opens as it was", flat(now) === flat(BEFORE), now);
  await done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 900)); process.exit(1); });
