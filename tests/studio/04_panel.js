// touch, welcome, layout, menus
const { open } = require("./lib");
(async () => {
  const w = await open({ welcome: true }); w.check("welcome shows", await w.page.evaluate(() => document.getElementById("welcome").open)); await w.page.click("#welcomeGo"); await w.page.waitForFunction(() => window.T.ev("playing"), null, { timeout: 6000 }); w.check("example sings from the card", true); await w.page.keyboard.press("Space");
  // menus by keyboard
  await w.page.focus("#menu1"); await w.page.keyboard.press("ArrowDown"); w.check("disabled item says why", /되돌릴/.test(await w.page.evaluate(() => document.activeElement.title)), await w.page.evaluate(() => document.activeElement.outerHTML)); await w.page.keyboard.press("Escape"); w.check("focus back on the head", (await w.page.evaluate(() => document.activeElement.id)) === "menu1"); await w.page.click("#menu2"); await w.page.keyboard.press("Escape"); await w.done();
  const s = await open({ viewport: { width: 390, height: 780 }, touch: true, mobile: true }), { page, T, at, check, st } = s; await page.waitForTimeout(800);
  const cdp = await s.ctx.newCDPSession(page), touch = (type, pts) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: pts.map(([x, y], i) => ({ x, y, id: i })) });
  let n = await T("proj.notes.length"); await page.touchscreen.tap(...(await at(2.6, 78))); await page.waitForTimeout(100); n = n; check("tap draws", (await T("proj.notes.at(-1).start")) === 2.5, await T("proj.notes.at(-1)"));
  await page.touchscreen.tap(...(await at(2.62, 78))); await page.waitForTimeout(100); check("tap on it again writes the lyric", await page.isVisible("#lyricBox")); await page.keyboard.press("Escape");
  const a = await at(3, 64); await touch("touchStart", [a]); for (let i = 1; i <= 6; i++) await touch("touchMove", [[a[0] - 20 * i, a[1]]]); await touch("touchEnd", []); await page.waitForTimeout(100); check("drag pans", (await T("$('rollWrap').scrollLeft")) > 80, await T("$('rollWrap').scrollLeft"));
  await T("$('rollWrap').scrollLeft=0"); const b = await at(1, 64); await touch("touchStart", [b]); await page.waitForTimeout(450); for (let i = 1; i <= 5; i++) await touch("touchMove", [[b[0] + 24 * i, b[1]]]); await touch("touchEnd", []); await page.waitForTimeout(80); check("hold and drag draws long", (await T("proj.notes.at(-1).len")) >= 1, await T("proj.notes.at(-1)"));
  const n1 = await T("proj.notes.length"), z = await T("ppb"), c = await at(2, 62); await touch("touchStart", [[c[0] - 30, c[1]], [c[0] + 30, c[1]]]); for (let i = 1; i <= 5; i++) await touch("touchMove", [[c[0] - 30 - 10 * i, c[1]], [c[0] + 30 + 10 * i, c[1]]]); await touch("touchEnd", []); await page.waitForTimeout(80); check("pinch zooms", (await T("ppb")) > z * 1.5, [z, await T("ppb")]); check("nothing drawn by the pinch", (await T("proj.notes.length")) === n1);
  check("no sideways page scroll", await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await s.done();
  // long song speed
  const L = await open({ init: () => { const notes = []; for (let i = 0; i < 1500; i++) notes.push({ id: i + 1, start: i * 0.5, len: 0.5, tone: 60 + (i % 12), lyric: "か" }); if (!localStorage.getItem("toki-studio")) localStorage.setItem("toki-studio", JSON.stringify({ v: 2, tempo: 120, notes, curves: { dynamics: Object.fromEntries(Array.from({ length: 24000 }, (_, i) => [i, Math.sin(i / 50) * 6])) } })); } }); await L.page.waitForTimeout(500);
  const ms = await L.T("(()=>{draw();const t=performance.now();for(let i=0;i<50;i++)draw();return (performance.now()-t)/50})()"); L.check("draws 1500 notes quickly", ms < 8, ms); console.log("draw ms", ms.toFixed(2));
  const e = await L.T("(()=>{const t=performance.now();for(let i=0;i<10;i++){remember();proj.notes[0].len=0.4+i/100;changed()}return (performance.now()-t)/10})()"); L.check("an edit is quick", e < 25, e); console.log("edit ms", e.toFixed(2)); await L.done();
})().catch((e) => { console.log("CRASH", e); process.exit(1); });
