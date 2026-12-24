// What three newcomers missed: the tempo and first beat of a backing, lyrics that begin where the playhead is, a click that draws a note one can read
const { open } = require("./lib"), SR = 22050;
let seed = 1; const rnd = () => { seed = (seed * 16807) % 2147483647; return (seed / 2147483647) * 2 - 1; };
function wav(x) { const b = Buffer.alloc(44 + x.length * 2); b.write("RIFF", 0); b.writeUInt32LE(36 + x.length * 2, 4); b.write("WAVEfmt ", 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(SR, 24); b.writeUInt32LE(SR * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(x.length * 2, 40); x.forEach((v, i) => b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32000), 44 + i * 2)); return b; }
function band(bpm, off, { bars = 16, bar = 4, drift = 0, drums = true } = {}) { // kick, snare, hat and a chord for each bar
  const x = new Float32Array(Math.round((off + (bars * bar * 60) / bpm + 2) * SR)), put = (t, d, f) => { const a = Math.round(t * SR); for (let i = 0; i < d * SR && a + i < x.length; i++) x[a + i] += f(i / SR); }; let t = off;
  for (let k = 0; k < bars * bar; k++) {
    const B = 60 / (bpm * (1 + (drift * k) / (bars * bar))), q = k % bar;
    if (drums) { q % 2 ? put(t, 0.15, (s) => 0.3 * rnd() * Math.exp(-s * 28)) : put(t, 0.18, (s) => 0.6 * Math.sin(2 * Math.PI * (50 * s + 8 * (1 - Math.exp(-s * 30)))) * Math.exp(-s * 18)); for (const h of [0, B / 2]) put(t + h, 0.05, (s) => 0.08 * rnd() * Math.exp(-s * 80)); }
    if (drums ? !q : true) for (const m of [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]][Math.floor(k / bar) % 4].slice(drums || !q ? 0 : 1)) put(t, drums ? B * bar : B, (s) => 0.07 * Math.exp(-s * 1.8) * Math.sin(2 * Math.PI * 440 * 2 ** ((m - (drums || q ? 69 : 81)) / 12) * s));
    t += B;
  }
  return wav(x);
}
(async () => {
  const { page, T, at, check, done, st, ctx } = await open(), K = (k) => page.keyboard.press(k), J = async (s) => JSON.stringify(await T(s)), still = async (f, ms = 4000) => { for (let t = 0; t < ms; t += 50) { if (await T(f)) return true; await page.waitForTimeout(50); } return false; };
  const fresh = () => T("newProject(false),setMode(false),setTool('pen'),0"), load = async (name, buffer) => { await page.setInputFiles("#backFile", { name, mimeType: "audio/wav", buffer }); await still(`!!backing&&backing.id.startsWith(${JSON.stringify(name)})&&!loadingBack`); };
  const OK = async () => { await page.click("#dlgOk"); await page.waitForTimeout(80); };
  const off = (want, spb, bar = 4) => T(`(()=>{const L=${spb * bar},e=((proj.backing.offset-${want})%L+1.5*L)%L-L/2;return Math.abs(e)})()`);

  // the backing's tempo
  await fresh(); await load("a.wav", band(96, 0.83)); check("an empty song takes the tempo of its backing", await still("proj.tempo===96"), await T("proj.tempo"));
  check("and its first bar", (await off(0.83, 60 / 96)) < 0.02 && (await T("Math.abs(proj.backing.offset-0.83)<0.02")), await T("proj.backing.offset")); check("which it says", /96 BPM/.test(await st()), await st());
  await K("Control+z"); check("undo takes the tempo back, not the backing", (await J("[proj.tempo,proj.backing.offset,!!backing]")) === "[120,0,true]", await J("[proj.tempo,proj.backing]")); await page.waitForTimeout(300); check("and it stays back", (await T("proj.tempo")) === 120);
  await K("Control+y"); check("redo", (await T("proj.tempo")) === 96 && (await T("proj.backing.offset")) > 0.8);
  await page.waitForTimeout(700); await page.reload(); await page.waitForTimeout(900); check("kept for the next visit", (await T("proj.tempo")) === 96 && (await T("proj.backing.offset")) > 0.8);
  await fresh(); await load("b.wav", band(101.37, 1.23)); check("a tempo between whole numbers", (await still("proj.tempo!==120")) && Math.abs((await T("proj.tempo")) - 101.37) < 0.02 && (await off(1.23, 60 / 101.37)) < 0.02, await J("[proj.tempo,proj.backing.offset]"));
  await fresh(); await T("(proj.sig=[3,4],changed(),0)"); await load("w.wav", band(150, 0.5, { bar: 3, drums: false, bars: 24 })); check("a waltz", (await still("proj.tempo===150")) && (await off(0.5, 0.4, 3)) < 0.02, await J("[proj.tempo,proj.backing.offset]"));
  await fresh(); await load("d.wav", band(100, 0.5, { drift: 0.06, bars: 24 })); await page.waitForTimeout(1200); check("one that runs away is left alone", (await J("[proj.tempo,proj.backing.offset]")) === "[120,0]" && /불러왔습니다/.test(await st()), await st());
  await page.click("#bpm"); await page.click(".pair button:last-child"); check("asked for, it says there is none", (await page.waitForSelector("text=일정한 템포를 찾지 못했습니다", { timeout: 3000 }).catch(() => 0)) && (await page.inputValue("#dlgBody input")) === "120"); await K("Escape");
  await fresh(); await load("n.wav", wav(new Float32Array(SR * 20).map(() => 0.2 * rnd()))); await load("s.wav", wav(new Float32Array(SR * 20))); await load("k.wav", band(90, 0.1, { bars: 1 })); await page.waitForTimeout(900); check("noise, silence, two seconds: nothing", (await J("[proj.tempo,proj.backing.offset]")) === "[120,0]", await J("[proj.tempo,proj.backing]"));

  // with a song in place
  await T("(newProject(false),addNote(0,69,1,'さ'),addNote(8,71,1,'さ'),changed(),0)"); await load("c.wav", band(96, 0.83)); await page.waitForTimeout(1200); check("a song in place keeps its tempo", (await J("[proj.tempo,proj.backing.offset]")) === "[120,0]");
  await page.fill("#backOffset", "2.1"); await K("Enter"); await page.waitForTimeout(100); check("a typed place is told", /2\.100초/.test(await st()), await st());
  await page.click("#bpm"); await page.click(".pair button:last-child"); await page.waitForFunction(() => document.querySelector("#dlgBody input").value === "96"); check("the tempo window finds it", true); await OK();
  check("the backing moves to the nearest beat only", (await T("proj.tempo")) === 96 && Math.abs((await T("proj.backing.offset")) - 2.08) < 0.02, await J("[proj.tempo,proj.backing.offset]")); await K("Control+z"); check("one step to undo", (await J("[proj.tempo,proj.backing.offset]")) === "[120,2.1]", await J("[proj.tempo,proj.backing.offset]"));
  await page.click("#bpm"); await page.click(".pair button:last-child"); await page.waitForFunction(() => document.querySelector("#dlgBody input").value === "96"); await page.fill("#dlgBody input", "98"); await OK(); check("another number typed over it counts alone", (await J("[proj.tempo,proj.backing.offset]")) === "[98,2.1]", await J("[proj.tempo,proj.backing.offset]"));
  await page.click("#bpm"); await page.click(".pair button:last-child"); await K("Escape"); await page.waitForTimeout(600); check("closed while it looks: nothing", (await T("proj.tempo")) === 98); await T("removeBacking(),0"); await page.click("#bpm"); check("no backing, no such button", (await page.locator(".pair button").count()) === 1); await K("Escape");
  await fresh(); await load("p.wav", band(96, 0.83)); await still("proj.tempo===96"); await load("q.wav", band(110, 0.4)); check("another backing, another tempo", (await still("proj.tempo===110")) && (await off(0.4, 60 / 110)) < 0.02, await J("[proj.tempo,proj.backing.offset]"));
  await fresh(); await T("(findBeat=((f)=>async()=>{const r=await f();await new Promise((k)=>setTimeout(k,900));return r})(findBeat),0)"); await load("p.wav", band(96, 0.83)); await T("play(),0"); await still("playing"); await page.waitForTimeout(300); const heard = () => T("playing?secs(playhead)+proj.backing.offset:-9"), t0 = Date.now(), h0 = await heard();
  check("who listens already goes on at the same moment", (await still("proj.tempo===96")) && (await still("playing")) && h0 >= 0 && Math.abs((await heard()) - h0 - (Date.now() - t0) / 1000) < 0.4, [h0, await heard(), (Date.now() - t0) / 1000]); await T("pause(),0");
  await T("play(),0"); await still("playing"); await page.fill("#backOffset", "0.5"); await K("Enter"); await page.waitForTimeout(500); check("moved while it is heard alone, it plays on", (await T("playing")) && (await T("proj.backing.offset")) === 0.5, await st()); await T("pause(),0");

  // lyrics from the playhead
  await fresh(); await T("(playhead=playFrom=16,draw(),0)"); await page.click("#hintLyrics"); check("the lyrics say where they begin", (await page.textContent("#dlgBody")).includes("5마디 1박부터")); await page.fill("#lyricsArea", "바람이\n불어"); await OK();
  check("lyrics begin at the playhead", (await J("byTime().map(n=>n.start)")) === "[16,17,18,24,25]" && (await T("playhead")) === 16, await J("byTime().map(n=>n.start)")); await K("Control+z"); check("undone at once", (await T("proj.notes.length")) === 0);
  await T("(playhead=playFrom=0,draw(),0)"); await page.click("#hintLyrics"); check("nothing to say at the start", !(await page.textContent("#dlgBody")).includes("부터 만듭니다")); await page.fill("#lyricsArea", "바람"); await OK(); check("from the first bar", (await J("byTime().map(n=>n.start)")) === "[0,1]");

  // the first click
  await T("(zoomFit(),ppb=80,layout(),draw(),selected=new Set(),0)"); await page.waitForTimeout(100); let p = await at(4.05, 70); await page.mouse.click(...p); check("in the simple view a click draws a beat, in the letters of the song", (await J("(n=>[n.start,n.len,n.lyric])(byTime().pop())")) === '[4,1,"아"]', await J("byTime().pop()"));
  await K("Escape"); p = await at(3.55, 65); await page.mouse.click(...p); check("or as far as the next note", (await J("(n=>[n.start,n.len])(byTime()[2])")) === "[3.5,0.5]", await J("byTime()")); await K("Control+z"); check("one step to undo it", (await T("proj.notes.length")) === 3);
  await K("Escape"); const a = await at(6.05, 70), b = await at(6.45, 70); await page.mouse.move(...a); await page.mouse.down(); await page.mouse.move(...b, { steps: 4 }); await page.mouse.up(); check("a drag is as long as drawn", (await T("byTime().pop().len")) === 0.5, await J("byTime().pop()"));
  await T("setMode(true),0"); await page.waitForTimeout(100); await K("Escape"); p = await at(8.05, 70); await page.mouse.click(...p); check("the full view keeps to its grid", (await T("byTime().pop().len")) === 0.25); await T("(newProject(false),0)"); await K("n"); check("an empty song begins with kana", (await T("proj.notes[0].lyric")) === "あ");

  // the full view shows what the simple one showed
  await fresh(); await T("([67,69,72,74,67].forEach((t,i)=>addNote(i,t,1,'さ')),changed(),zoomFit(),0)"); await page.waitForTimeout(100); await page.click("#modeFull"); await page.waitForTimeout(200);
  const seen = () => T("(readView(),proj.notes.every(n=>yOf(n.tone)>=RULER&&yOf(n.tone)+KEY_H<=$('rollWrap').clientHeight))"); check("no note is hidden by the rows below", await seen()); const top = await T("$('rollWrap').scrollTop"); await page.click("#modeSimple"); await page.click("#modeFull"); await page.waitForTimeout(100); check("there and back it stands still", Math.abs((await T("$('rollWrap').scrollTop")) - top) <= 1);
  await done();
  const ph = await open({ viewport: { width: 390, height: 844 }, touch: true, mobile: true }); await ph.T("(newProject(false),setMode(false),setTool('pen'),0)"); const q = await ph.at(1.05, 70); await ph.page.touchscreen.tap(...q); await ph.page.waitForTimeout(100);
  ph.check("a tap on a phone draws a beat", (await ph.T("proj.notes[0].len")) === 1, await ph.T("JSON.stringify(proj.notes)")); await ph.page.setInputFiles("#backFile", { name: "f.wav", mimeType: "audio/wav", buffer: band(96, 0.83) }); await ph.page.waitForTimeout(600); await ph.T("tempoDialog(),0"); const box = await ph.page.locator(".pair").boundingBox(); ph.check("both buttons fit a phone", box.x >= 0 && box.x + box.width <= 390 && box.height < 60, box); await ph.done();
})();
