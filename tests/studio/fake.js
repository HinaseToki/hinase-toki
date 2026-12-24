// a stand-in for engine.mjs with the same messages: a sine per phrase, a set delay, no download
const P = new URL(self.location.href).searchParams, SR = 44100, FT = 512 / 44100, DELAY = 250, PAD = 0.3;
let cancelled = new Set(), chain = Promise.resolve(), log = []; const cache = new Set();
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
setTimeout(() => { self.postMessage({ type: "cached", cached: true, total: 490850665 }); self.postMessage({ type: "ready", threads: 4 }); }, 100);
setTimeout(() => self.postMessage({ type: "voice", info: { name: "Fake", license: "x", phonemes: ["a", "i", "u", "e", "o", "N", "k", "s", "t", "n", "h", "f", "g", "z", "cl", "SP", "AP"] } }), 250);
const ROMA = { か: ["k", "a"], ぜ: ["z", "e"], が: ["g", "a"], ふ: ["f", "u"], く: ["k", "u"], あ: ["a"], さ: ["s", "a"], ー: ["a"] };
const read = (l) => (/^[っッ]+$/.test(l) || /[一-龯]/.test(l) || l === "??" ? null : ROMA[l] || (l === "R" ? [] : ["a"]));
async function sing(m) {
  const p = m.project, spb = 60 / p.tempo, sec = (b) => { let s = 0, [b0, v] = [0, p.tempo]; for (const [x, w] of p.tempos || []) { if (b <= x) break; s += ((x - b0) * 60) / v; [b0, v] = [x, w]; } return s + ((b - b0) * 60) / v; }, notes = [...p.notes].sort((a, b) => a.start - b.start), groups = [];
  const bad = notes.filter((n) => !n.phonemes && read(n.lyric) === null); if (bad.length) return { error: "unread", notes: bad.map((n) => n.id) };
  for (const n of notes) { const g = groups[groups.length - 1]; if (g && sec(n.start) - sec(g[g.length - 1].start + g[g.length - 1].len) < 0.3) g.push(n); else groups.push([n]); }
  const lead = spb, segments = groups.map((g) => ({ start: lead + sec(g[0].start), end: lead + sec(g[g.length - 1].start + g[g.length - 1].len), first: g[0].id, take: (p.takes && p.takes[g[0].id]) || 0 }));
  self.postMessage({ type: "segments", id: m.id, segments });
  const order = segments.map((_, i) => i).sort((a, b) => (segments[a].end < m.focus) - (segments[b].end < m.focus) || a - b), whole = new Float32Array(Math.round((segments[segments.length - 1].end + 1) * SR)); let reused = 0;
  for (const i of order) {
    if (cancelled.has(m.id)) return { cancelled: true };
    const g = groups[i], s = segments[i], key = JSON.stringify([g.map((n) => ({ ...n, start: n.start - g[0].start, id: 0 })), p.curves, p.tempo, p.tempos, p.steps, s.take]), fresh = !cache.has(key); cache.add(key); if (!fresh) reused++;
    self.postMessage({ type: "stage", id: m.id, index: i, kind: "plan" }); await wait(fresh ? DELAY / 2 : 1); self.postMessage({ type: "stage", id: m.id, index: i, kind: "sing" }); await wait(fresh ? DELAY / 2 : 1);
    const t0 = s.start - PAD, dur = s.end - s.start + 2 * PAD, audio = new Float32Array(Math.round(dur * SR)), pitch = [], own = p.curves.pitch ? [] : null;
    const val = (b) => { const q = p.curves.pitch; if (!q) return 0; for (let k = 1; k < q.length; k++) if (b >= q[k - 1][0] && b <= q[k][0]) return q[k - 1][1] + (q[k][1] - q[k - 1][1]) * (b - q[k - 1][0]) / (q[k][0] - q[k - 1][0] || 1); return 0; };
    for (let k = 0; k < audio.length; k++) audio[k] = 0.3 * Math.sin((2 * Math.PI * 220 * k) / SR);
    for (let f = 0; f * 2 * FT < dur; f++) { const at = t0 + f * 2 * FT - lead, n = g.find((x) => at < sec(x.start + x.len)) || g[g.length - 1], b = p.tempos ? n.start + ((at - sec(n.start)) / (sec(n.start + n.len) - sec(n.start))) * n.len : at / spb; if (own) own.push(n.tone); pitch.push(n.tone + val(b) / 100); }
    const phonemes = []; for (const n of g) { const r = n.phonemes || read(n.lyric), at = lead + sec(n.start); let t = at; if (r.length > 1) phonemes.push([r[0], at - ((n.ph_len && n.ph_len[0]) || 0.07), (n.ph_len && n.ph_len[0]) || 0.07, n.id, 0]); phonemes.push([r[r.length - 1], t, sec(n.start + n.len) - sec(n.start) - 0.07, n.id, r.length - 1]); }
    const a0 = Math.round(t0 * SR); for (let k = 0; k < audio.length; k++) if (a0 + k >= 0 && a0 + k < whole.length) whole[a0 + k] += audio[k];
    self.postMessage({ type: "phrase", id: m.id, phrase: { index: i, t0, ft: FT, phonemes, pitch, own, fresh }, audio });
  }
  return { report: { line: "feel: lead at 0.8", auto: !p.feel, reused, whispered: g0(notes), gain: 1, sr: SR, lead, tempo: p.tempo, dropped: [] }, audio: whole };
}
const g0 = (notes) => notes.filter((n) => n.lyric === "く").map((n) => n.id);
self.onmessage = (e) => {
  const m = e.data; log.push(m.cmd);
  if (m.cmd === "cancel") return void cancelled.add(m.id);
  if (m.cmd === "check") return self.postMessage({ type: "result", id: m.id, result: Object.fromEntries(m.lyrics.map((l) => [l, read(l)])) });
  if (m.cmd === "sing") { chain = chain.then(async () => self.postMessage({ type: "result", id: m.id, ...(await sing(m)) })); return; }
  if (m.cmd === "load") return self.postMessage({ type: "result", id: m.id, project: { tempo: 100, sig: [3, 4], takes: [[1, 4]], lost: ["템포 변화"], notes: [{ start: 0, len: 2, tone: 60, lyric: "ら" }, { start: 4, len: 1, tone: 64, lyric: "ら", expr: { vib: 0.4 } }], curves: { dynamics: { points: [[0, 0], [2, 6], [4, 0]], interp: "linear" } } } });
  if (m.cmd === "save") return self.postMessage({ type: "result", id: m.id, bytes: new Uint8Array([1, 2]), lost: m.ext === "ustx" ? ["표정 곡선"] : [], dropped: [] });
  if (m.cmd === "align") return self.postMessage({ type: "result", id: m.id, result: { offset: 1.25, confidence: 8 } });
};
