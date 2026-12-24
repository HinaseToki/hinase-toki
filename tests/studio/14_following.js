// the check of the seventh check's fixes: following after ⏮ and Home, Home in a loop, no "합성 중" left over
const { open } = require("./lib");
(async () => {
  const s = await open({}, { delay: 1200 }), { page, T, check } = s, K = (k) => page.keyboard.press(k), st = () => page.textContent("#statusText"), until = (c, ms = 15000) => page.waitForFunction((c) => window.T.ev(c), c, { timeout: ms });
  await until("fresh()&&!busy"); await page.focus("#rollWrap");
  await K("ArrowRight"); await K("ArrowUp"); await until("busy"); await K("Control+z"); await K("PageDown"); await K("Space"); await page.waitForTimeout(150); const now = await st(); await until("!busy"); await page.waitForTimeout(300);
  check("no 합성 중 when nothing is sung for it", !/합성 중/.test(await st()), [now, await st()]); await T("stop&&0"); await page.click("#stop"); await until("fresh()&&!busy");
  await T("newProject(false);for(let i=0;i<40;i++)addNote(i,60,1,'さ');changed()"); await until("fresh()&&!busy", 25000); await page.focus("#rollWrap");
  for (const [n, act] of [["⏮", () => page.click("#toStart")], ["Home", () => K("Home")]]) { await K("End"); await K("PageUp"); await K("Space"); await until("playing"); await page.waitForTimeout(300); await act(); await page.waitForTimeout(700); check(`${n} while playing: the view follows`, await T("playing&&follow&&playhead<6"), await T("[playing,follow,playhead,$('rollWrap').scrollLeft]")); await page.click("#stop"); await page.focus("#rollWrap"); }
  await s.done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 600)); process.exit(1); });
