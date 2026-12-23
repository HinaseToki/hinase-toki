// notes with the mouse and the keyboard
const { open } = require("./lib");
(async () => {
  const s = await open(), { page, T, at, check, st } = s, m = page.mouse; await page.waitForTimeout(900);
  const drag = async (a, b, o = {}) => { await m.move(...a); await m.down({ button: o.button || "left" }); await m.move((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, { steps: 3 }); await m.move(...b, { steps: 3 }); if (o.mid) await o.mid(); await m.up({ button: o.button || "left" }); };
  const off = (p, x, y = 0) => [p[0] + x, p[1] + y];
  await drag(await at(6, 72), await at(7.4, 72)); let n = await T("proj.notes[proj.notes.length-1]");
  check("draw snaps", n.start === 6 && n.len === 1.5 && n.tone === 72, n);
  check("hint to write a lyric", /가사/.test(await st()), await st());
  await page.keyboard.press("Enter"); check("Enter edits", await page.isVisible("#lyricBox"));
  await page.keyboard.type("さ"); await page.keyboard.press("Tab"); check("Tab at the last note closes", !(await page.isVisible("#lyricBox")));
  check("lyric set", (await T("proj.notes.at(-1).lyric")) === "さ");
  // resize right edge, left edge
  await drag(off(await at(7.5, 72), -2), off(await at(8, 72), -2)); check("resize", (await T("proj.notes.at(-1).len")) === 2, await T("proj.notes.at(-1)"));
  await drag(off(await at(6, 72), 2), off(await at(6.5, 72), 2)); n = await T("proj.notes.at(-1)"); check("resize start", n.start === 6.5 && n.len === 1.5, n);
  // move with Shift: free
  await m.move(...(await at(7, 72))); await m.down(); await page.keyboard.down("Shift"); await m.move(...off(await at(7, 72), 13), { steps: 4 }); await m.up(); await page.keyboard.up("Shift"); n = await T("proj.notes.at(-1)"); check("Shift moves freely", Math.abs(n.start - 6.6625) < 0.003, n);
  await page.keyboard.press("Control+z"); check("undo a move", (await T("proj.notes.at(-1).start")) === 6.5);
  await page.keyboard.press("Control+y"); await page.keyboard.press("Control+z");
  // no-op drag leaves no undo step
  let u = await T("undo.length"); const a = await at(7, 72); await m.move(...a); await m.down(); await m.move(a[0] + 40, a[1], { steps: 3 }); await m.move(...a, { steps: 3 }); await m.up(); check("a drag back leaves no undo step", (await T("undo.length")) === u, await T("undo.length"));
  // alt-drag copies
  let c = await T("proj.notes.length"); await page.keyboard.down("Alt"); await drag(await at(7, 72), await at(10, 74)); await page.keyboard.up("Alt"); check("Alt+drag copies", (await T("proj.notes.length")) === c + 1 && (await T("proj.notes.at(-1).tone")) === 74 && (await T("proj.notes.at(-1).lyric")) === "さ");
  // right click deletes
  await page.mouse.click(...(await at(10, 74)), { button: "right" }); check("right click deletes", (await T("proj.notes.length")) === c);
  // knife
  await page.keyboard.press("4"); await m.move(...(await at(7, 72))); await page.mouse.click(...(await at(7, 72))); check("knife", (await T("proj.notes.length")) === c + 1 && (await T("proj.notes.at(-1).start")) === 7, await T("proj.notes.at(-1)"));
  await page.keyboard.press("Control+z");
  // marquee
  await page.keyboard.press("1"); await drag(await at(3, 80), await at(-0.0 + 0.1, 66)); check("marquee picks", (await T("selected.size")) >= 3, await T("selected.size"));
  await page.keyboard.press("Control+a"); let all = await T("selected.size"); check("select all", all === c);
  await page.keyboard.press("ArrowUp"); check("transpose", (await T("proj.notes[0].tone")) === 70); await page.keyboard.press("Control+ArrowDown"); check("octave", (await T("proj.notes[0].tone")) === 58); await page.keyboard.press("Control+z"); await page.keyboard.press("Control+z");
  // group resize left never moves; clamp at 0
  await page.keyboard.press("Control+ArrowLeft"); check("nudge stops at 0", (await T("proj.notes[0].start")) === 0);
  // copy/paste chain
  await page.keyboard.press("Control+c"); await T("playhead=20"); await page.keyboard.press("Control+v"); await page.keyboard.press("Control+v"); check("paste twice in a row", (await T("proj.notes.length")) === 3 * c, await T("proj.notes.length"));
  check("no overlaps after paste", await T("byTime().every((n,i,a)=>!i||a[i-1].start+a[i-1].len<=n.start+1e-6)"));
  await page.keyboard.press("Control+z"); await page.keyboard.press("Control+z"); check("undo pastes", (await T("proj.notes.length")) === c);
  // triplet grid
  await page.selectOption("#snap", "3"); await page.keyboard.press("2"); await T("$('rollWrap').scrollLeft=0;$('rollWrap').scrollTop=(TOP-80)*KEY_H"); await drag(await at(9.05, 72), await at(9.3, 72)); n = await T("proj.notes.at(-1)"); check("triplet exact", n.start === 9 && Math.abs(n.len - 1 / 3) < 1e-9, n);
  await page.selectOption("#snap", "4");
  // insert never overlaps
  await T("playhead=0;selected=new Set()"); await page.keyboard.press("n"); check("insert goes to the free place", await T("byTime().every((n,i,a)=>!i||a[i-1].start+a[i-1].len<=n.start+1e-6)"));
  await page.keyboard.press("Delete");
  // Hangul IME: key is ㅔ but code KeyP
  await T("selected=new Set([proj.notes[0].id])"); await page.evaluate(() => $q().dispatchEvent(new KeyboardEvent("keydown", { key: "ㅔ", code: "KeyP", bubbles: true })), await page.evaluate(() => { window.$q = () => document.getElementById("rollWrap"); })); check("P with a Korean keyboard", await page.evaluate(() => document.getElementById("dlg").open));
  await page.keyboard.press("Escape");
  // zoom
  let z = await T("ppb"); await page.keyboard.press("+"); check("+ zooms", (await T("ppb")) > z); await page.keyboard.press("0"); check("0 fits", (await T("song().end*ppb")) < 1280);
  await m.move(700, 400); await page.keyboard.down("Control"); await m.wheel(0, -100); await page.keyboard.up("Control"); await page.waitForTimeout(100); check("Ctrl+wheel", (await T("ppb")) > 0);
  // Escape in a drag takes it back
  await page.keyboard.press("0"); const k = await T("proj.notes[1]"); const q = await at(k.start + k.len / 2, k.tone); await m.move(...q); await m.down(); await m.move(q[0] + 200, q[1] + 30, { steps: 4 }); await page.keyboard.press("Escape"); await m.up(); const k2 = await T("byId(" + k.id + ")"); check("Escape cancels a drag", k2.start === k.start && k2.tone === k.tone, [k, k2]);
  // edge scroll
  await T("ppb=80;layout();$('rollWrap').scrollLeft=0"); await page.keyboard.press("2"); await m.move(...(await at(12, 60)).map((v, i) => v)); const y = (await at(12, 66))[1]; await m.move(900, y); await m.down(); await m.move(996, y, { steps: 3 }); await page.waitForTimeout(500); await m.up(); check("a drag at the edge scrolls", (await T("$('rollWrap').scrollLeft")) > 50, await T("$('rollWrap').scrollLeft"));
  await s.done();
})().catch((e) => { console.log("CRASH", e); process.exit(1); });
