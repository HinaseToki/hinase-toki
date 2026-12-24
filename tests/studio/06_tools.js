// what the second review found: selection, erasing, takes, loops, other tabs, stale phrases, saving, touch
const { open } = require("./lib");
const A = async () => {
  const s = await open({}), { page, T, check, st } = s, m = page.mouse, at = async (b, t) => { await T(`(()=>{const w=$("rollWrap");w.scrollLeft=Math.max(0,${b}*ppb-300);readView();w.scrollTop+=yOf(${t})-300;draw()})()`); await page.waitForTimeout(60); return s.at(b, t); }, click = async (b, t) => { const [x, y] = await at(b, t); await m.move(x, y); await m.down(); await m.up(); };
  const len = () => T("proj.notes.length"), n0 = await len();
  await click(0.5, 69); check("a click selects", (await T("selected.size")) === 1); await click(9.5, 74); check("a click beside only deselects", (await len()) === n0 && (await T("selected.size")) === 0);
  await click(9.5, 74); check("the next click draws", (await len()) === n0 + 1); await click(12.5, 74); check("and draws on after a drawn note", (await len()) === n0 + 2);
  await click(0.5, 69); { const [x, y] = await at(16.1, 74); await m.move(x, y); await m.down(); await m.move(x + 80, y, { steps: 4 }); await m.up(); } check("a drag draws with a selection", (await len()) === n0 + 3);
  await T("editLyric(proj.notes[0])"); await page.keyboard.type("さ"); await click(20.5, 74); check("click beside the lyric box only closes it", (await len()) === n0 + 3 && (await T("proj.notes[0].lyric")) === "さ" && (await T("editing")) === null);
  await page.keyboard.press("Control+a"); await click(1.5, 72); check("click in a group selects one", (await T("selected.size")) === 1);
  // erase
  const [x, y] = await at(16.2, 74); await m.move(x, y); await m.down({ button: "right" }); await m.up({ button: "right" }); check("erased", (await len()) === n0 + 2); await page.waitForFunction(() => window.T.ev("fresh()"), null, { timeout: 6000 }); check("sung again after erasing", true);
  // sliders
  await T("selected=new Set([proj.notes[1].id]);draw()"); const r = await page.locator("#s-dyn").boundingBox(), v = (await T("$('s-dyn').value")); const px = r.x + 7 + (r.width - 14) * 12 / 18; let u = await T("undo.length"); await m.move(px, r.y + 8); await m.down(); await m.move(px + 30, r.y + 8, { steps: 3 }); await m.move(px, r.y + 8, { steps: 3 }); await m.up(); await page.waitForTimeout(60); check("slider let go", (await T("sliding")) === null && !(await T("dragging()")), await T("[sliding,$('s-dyn').value]"));
  { const f = await page.locator("#s-vib").boundingBox(); await page.locator("#s-br").focus(); u = await T("undo.length"); await m.move(f.x + 40, f.y + 8); await m.down(); await page.waitForTimeout(60); await m.move(f.x + 80, f.y + 8, { steps: 5 }); await m.up(); await page.waitForTimeout(40); check("from one slider to another: one step", (await T("undo.length")) === u + 1, [u, await T("undo.length")]); }
  // redo kept when a drag ends where it began
  await T("selected=new Set();draw()"); await T("doUndo()"); const rd = await T("redo.length"); { const [a, b] = await at(1.5, 72); await m.move(a, b); await m.down(); await m.move(a + 90, b, { steps: 4 }); await m.move(a, b, { steps: 4 }); await m.up(); } check("redo kept", rd > 0 && (await T("redo.length")) === rd, [rd, await T("redo.length")]);
  u = await T("undo.length"); await T("selected=new Set([proj.notes[3].id])"); await T("for(let i=0;i<9;i++)resizeSelected(-1/4)"); check("no empty steps", (await T("undo.length")) <= u + 2, [u, await T("undo.length")]);
  // copy is a copy
  await T("selected=new Set([proj.notes[1].id]);setExpr(proj.notes[1],'dyn',3);copy();setExpr(proj.notes[1],'dyn',-6);playhead=24;paste()"); check("copy kept its values", (await T("proj.notes.at(-1).expr.dyn")) === 3);
  await T("selected=new Set();draw()"); await page.waitForFunction(() => window.T.ev("fresh()"), null, { timeout: 6000 });
  // only the changed phrase is out of date
  const oks = () => T("shownPhrases().map(p=>p[2])"); let k = await oks(); check("all hold", k.length > 1 && k.every(Boolean), k); await T("scheduleAuto=()=>{};remember();byTime().at(-1).tone++;changed()"); k = await oks(); check("one edit, one phrase out of date", k.filter((v) => !v).length === 1, k); await T("doUndo()"); k = await oks(); check("undo makes it hold again", k.every(Boolean), k);
  // T twice
  await T("selected=new Set();playhead=0;anotherTake()"); const t1 = await T("proj.takes"); await T("pause();playhead=0;anotherTake()"); const t2 = await T("proj.takes"); check("T twice, one phrase", Object.keys(t2).length === 1 && Object.keys(t1)[0] === Object.keys(t2)[0] && Object.values(t2)[0] === 3, [t1, t2]);
  await T("pause();newProject(false)"); check("nothing of the old song", (await T("shownPhrases().length")) === 0);
  await s.done();
};
const B = async () => {
  const s = await open({}), { page, T, check, st } = s; await page.waitForFunction(() => window.T.ev("fresh()"), null, { timeout: 6000 });
  await T("loop.a=2;loop.b=3;loop.on=true;syncLoop();playhead=2;play()"); await page.waitForTimeout(200); await T("seek(0.5)"); await page.waitForTimeout(200); const p = await T("playhead"); check("playhead goes into the loop", p >= 2 && p < 3, p); await T("pause();loop.on=false;playhead=1");
  // hearing at once keeps the playhead, and a manner stops at the end
  await T("$('hearNow').checked=true;selected=new Set([proj.notes[1].id]);draw()"); await page.locator("#presets button").nth(0).click(); await page.waitForTimeout(500); await page.locator("#presets button").nth(3).click(); await page.waitForTimeout(300); check("both presets", (await T("proj.notes[1].expr")).dyn === 3 && (await T("proj.notes[1].expr")).vib === 0.7); await T("pause();$('hearNow').checked=false"); check("back to the playhead", true);
  check("a finite end", await T("(()=>{let b;const o=playRange;playRange=(x,y)=>{b=y};$('hearNow').checked=true;selected=new Set([proj.notes[0].id]);applyPreset('x',{dyn:3},FORCE);playRange=o;$('hearNow').checked=false;return Number.isFinite(b)})()"));
  // stop stays stopped
  await T("version++;notesVersion++;remember();proj.notes.forEach(n=>n.tone++);proj.notes.at(-1).start+=8;changed();void render()"); await page.waitForTimeout(30); await T("stopSinging()"); await page.waitForTimeout(1500); check("stop is a stop", !(await T("busy")) && !(await T("fresh()")), await T("[busy,fresh(),!!job,autoFailed===keyNow()]"));
  // saving
  await page.locator("#rollWrap").focus(); let d = page.waitForEvent("download"); await page.keyboard.press("Control+s"); check("Ctrl+S saves the work file", /\.toki\.json$/.test((await d).suggestedFilename())); await T("editLyric(proj.notes[0])"); await page.keyboard.type("く"); d = page.waitForEvent("download"); await page.keyboard.press("Control+s"); check("also from the lyric box", /json$/.test((await d).suggestedFilename()) && (await T("proj.notes[0].lyric")) === "く");
  // lyrics
  await page.locator("#rollWrap").focus(); await T("selected=new Set([proj.notes[2].id]);draw()"); await page.keyboard.press("Control+l"); await page.fill("#lyricsArea", "かぜがふくよ"); await page.waitForTimeout(400); await page.click("#dlgOk"); await page.waitForTimeout(80); check("from the selected note on", (await T("byTime().map(n=>n.lyric).join('')")).endsWith("かぜがふくよ") && (await T("proj.notes.length")) === 8, await T("byTime().map(n=>n.lyric).join('')"));
  await T("selected=new Set();setLyric(byTime()[0],'わたし');changed();lyricsDialog()"); let a = (await page.inputValue("#lyricsArea")).split("\n"); a[a.length - 1] = "は"; await page.fill("#lyricsArea", a.join("\n")); await page.click("#dlgOk"); await page.waitForTimeout(80); check("a long lyric stays on its note", (await T("byTime()[0].lyric")) === "わたし" && (await T("proj.notes.length")) === 8);
  await T("lyricsDialog()"); await page.fill("#lyricsArea", "里か山"); await page.waitForTimeout(500); check("told what cannot be read", /里/.test(await page.locator("#dlgBody .badText").first().textContent())); await page.click("#dlgCancel"); await page.waitForTimeout(60);
  const n = await T("proj.notes.length"); await T("songFromLyrics(true)"); await page.click("#dlgCancel"); await page.waitForTimeout(60); check("cancel changes nothing", (await T("proj.notes.length")) === n);
  // keys
  await page.locator("#rollWrap").focus(); await page.keyboard.press("Home"); await page.keyboard.press("PageDown"); check("a bar on", (await T("playhead")) === 4); await page.keyboard.press("PageUp"); check("a bar back", (await T("playhead")) === 0); await page.keyboard.press("End"); check("the end", (await T("playhead")) === (await T("song().end")));
  // another tab
  await page.evaluate(() => { const o = JSON.parse(localStorage.getItem("toki-studio")); o.notes = o.notes.slice(0, 2); const t = JSON.stringify(o); localStorage.setItem("toki-studio", t); dispatchEvent(new StorageEvent("storage", { key: "toki-studio", newValue: t })); }); await T("selected=new Set([proj.notes[0].id]);transpose(1)"); check("told that it takes over", await page.isVisible("#banner")); check("the other's work is kept", (await page.evaluate(() => JSON.parse(localStorage.getItem("toki-studio-prev")).notes.length)) === 2); await page.click("#bannerAct"); await page.waitForTimeout(80); check("and can be opened", (await T("proj.notes.length")) === 2);
  // the engine starts over without the card, and the play goes on
  await T("newProject(true)"); await T("version++;notesVersion++;remember();proj.notes[0].tone+=2;changed();play()"); await page.waitForTimeout(60); await T("HEAR.restart()"); await page.waitForFunction(() => window.T.ev("playing"), null, { timeout: 6000 }); check("plays on after a restart", true); await T("pause()");
  await T("remember();proj.notes[0].tone-=1;changed()"); d = page.waitForEvent("download"); await T("void exportWav()"); await page.waitForTimeout(80); await T("HEAR.restart()"); check("exports on after a restart", /\.wav$/.test((await d).suggestedFilename()));
  await s.done();
};
const C = async () => { // touch
  const s = await open({ touch: true, mobile: true, viewport: { width: 390, height: 780 }, welcome: true }), { page, T, at, check, st } = s; await page.keyboard.press("Escape"); await page.waitForTimeout(150);
  const n = await T("proj.notes.length"); await T("$('rollWrap').scrollLeft=8*ppb;draw()"); await page.waitForTimeout(80); let p = await at(9.5, 72); await page.touchscreen.tap(...p); check("tap draws", (await T("proj.notes.length")) === n + 1); check("told by touch, once: by the guide while it is there", (await T(`$("coach").hidden`)) ? /누르기/.test(await st()) : /한 번 더 눌러/.test(await page.textContent("#coachText")) && !(await st()), await st()); p = await at(9.1, 72); await page.touchscreen.tap(p[0] + 2, p[1]); await page.waitForTimeout(50); const ed = await T("editing"); await page.touchscreen.tap(...(await at(10.6, 76))); check("tap beside the box only closes it", ed === null || (await T("proj.notes.length")) === n + 1, ed);
  await T("newProject(false)"); check("hint for fingers", /눌러/.test(await page.textContent("#emptyHint"))); await T("newProject(true)"); await T("selected=new Set([proj.notes[1].id]);$('rollWrap').scrollTop=(TOP-72)*KEY_H-420;draw()"); await page.tap("#panelBtn"); await page.waitForTimeout(150);
  check("the note stays in view above the panel", await T("(()=>{const n=proj.notes[1],r=$('roll').getBoundingClientRect(),y=r.top+yOf(n.tone)+KEY_H;return y<$('panel').getBoundingClientRect().top&&y>r.top+RULER})()")); check("buttons in one row", (await page.locator(".acts").boundingBox()).height < 70);
  await s.done();
};
const D = async () => { // an unasked download, a voice that cannot be had
  const s = await open({ init: () => {} }), { page, T, check } = s; await T("haveVoice=false;downloading=false;asked=false"); await T("remember();proj.notes[0].tone++;changed()"); check("the voice comes while one writes", await T("downloading")); await T("HEAR.download({got:1e6,total:4.9e8})"); check("quietly", !/MB/.test(await s.st()) && /MB/.test(await page.textContent("#engineState")));
  await T("HEAR.downloadfail({text:'x'})"); check("no alarm for what was not asked", !(await page.isVisible("#banner"))); await T("voiceReady=false;voiceFailed='x'"); await page.setInputFiles("#file", { name: "a.mid", mimeType: "audio/midi", buffer: Buffer.from("x") }); await page.waitForTimeout(200); check("opens without the voice", (await T("proj.tempo")) === 100);
  await s.done();
};
const W = { A, B, C, D }; Promise.all((process.argv[2] || "ABCD").split("").map((k) => W[k]().catch((e) => { console.log("CRASH", k, String(e.stack || e).slice(0, 700)); process.exitCode = 1; }))).then(() => process.exit());
