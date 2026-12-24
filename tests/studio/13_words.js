// the seventh check: lines moved from beat 0, OpenUtau's marks, true status words, the guide's last step, forced colours, a tab in the background
const { open } = require("./lib");
(async () => {
  const s = await open({}), { page, T, check } = s, K = (k) => page.keyboard.press(k), st = () => page.textContent("#statusText");
  await page.waitForFunction(() => window.T.ev("fresh()&&!busy"), null, { timeout: 8000 });
  const song = (ns, ...lines) => T(`newProject(false);for(const [x,l] of ${JSON.stringify(ns)})addNote(x,60,l,'さ');for(const [a,b] of ${JSON.stringify(lines)})for(let i=Math.round(a/STEP);i*STEP<=b;i++)(proj.curves.dyn||={})[i]=-6;curvesVersion++;changed();$('rollWrap').focus()`), at = (b) => T(`proj.curves.dyn?.[Math.round(${b}/STEP)]??null`);
  await song([[0, 1], [1, 1], [2, 1]], [0, 5]); await T("selected=new Set(proj.notes.map(n=>n.id))"); for (let i = 0; i < 8; i++) await K("Control+ArrowRight"); check("8 presses: 2 beats", (await T("byTime()[0].start")) === 2);
  check("moved from 0: nothing is left behind", (await at(0.2)) === null && (await at(1)) === null, [await at(0.2), await at(1)]); check("the line went along", (await at(2.5)) === -6 && (await at(4)) === -6);
  await song([[0, 4], [4, 4], [8, 4]], [0, 4], [8, 12]); await T("selected=new Set(proj.notes.map(n=>n.id));"); await K("1"); await K("Control+-"); await page.waitForTimeout(150); const p0 = await s.at(1.5, 60), q0 = await s.at(5.5, 60); await page.mouse.move(...p0); await page.mouse.down(); await page.mouse.move(q0[0], p0[1], { steps: 10 }); await page.mouse.up();
  check("dragged a bar", (await T("byTime()[0].start")) === 4, await T("byTime()[0].start")); check("two lines stay two", (await at(10)) === null && (await at(1)) === null && (await at(6)) === -6 && (await at(14)) === -6, [await at(10), await at(1), await at(6), await at(14)]);
  await song([[0, 0.9], [1, 1], [2, 1]], [0, 3]); await T("selected=new Set([byTime()[0].id]);cut()"); check("first note cut: the next consonant keeps its line", (await at(0.95)) === -6, await at(0.95));
  for (const [w, r] of [["+~", "+~"], ["+*", "+*"], ["AP", "AP"], ["ka+", "ka +"], ["apa", "a pa"]]) check(`lyric ${w}`, (await T(`splitLyrics('${w}').join(' ')`)) === r, await T(`splitLyrics('${w}').join(' ')`));
  await song([[0, 1], [1, 1], [8, 1]]); await page.focus("#rollWrap"); await K("End"); check("End names its place", /재생 위치/.test(await st()), await st()); await K("Home"); check("Home names the start", !/3마디|[2-9]마디/.test(await st()), await st());
  await K("End"); await page.click("#toStart"); check("⏮ leaves no old place", !/[2-9]마디/.test(await st()), await st()); await K("End"); await page.click("#stop"); check("stop leaves no old place", !/[2-9]마디/.test(await st()), await st());
  await page.setViewportSize({ width: 1280, height: 800 }); 
  await page.emulateMedia({ forcedColors: "active" }); const bg = (q) => page.evaluate((q) => getComputedStyle(document.querySelector(q)).backgroundColor, q); check("forced colours: the chosen tool shows", (await T("(()=>{const a=document.querySelector('.tools [aria-pressed=true], [data-tool][aria-pressed=true]')||document.querySelector('[aria-pressed=true]'),b=[...document.querySelectorAll('[aria-pressed=false]')].find(e=>e.offsetParent);return getComputedStyle(a).backgroundColor!==getComputedStyle(b).backgroundColor})()"))); await page.emulateMedia({ forcedColors: null });
  await s.done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 600)); process.exit(1); });
