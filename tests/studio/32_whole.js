// the product as one: the two pop-up menus alike, menus that say what is so, one name for one thing, the keys back to the roll
const { open } = require("./lib");
(async () => {
  const s = await open(), { page, T, at, check, st } = s, m = page.mouse, focus = () => page.evaluate(() => document.activeElement.id);
  const item = (text) => page.locator("#menubar button[role=menuitem]", { hasText: text }).first(), grey = (text) => item(text).getAttribute("aria-disabled");
  await T("setMode(true)");
  // a menu opened with the mouse gives the keys back
  await page.click("#menu1"); await page.keyboard.press("Escape"); check("Escape: the keys are the roll's", (await focus()) === "rollWrap", await focus()); await page.keyboard.press("1"); check("and work at once", (await T("tool")) === "select");
  await page.click("#menu1"); await page.click("#menu1"); check("so after a second click on its head", (await focus()) === "rollWrap" && !(await item("되돌리기").isVisible()));
  await page.focus("#menu1"); await page.keyboard.press("ArrowDown"); await page.keyboard.press("Escape"); check("opened with the keys, its head has them", (await focus()) === "menu1");
  // the menu of a note and the menu of the ruler
  const ruler = async (beat) => { const [x] = await at(beat, 69); await m.click(x, (await page.locator("#roll").boundingBox()).y + 8, { button: "right" }); }, look = (id) => page.evaluate((i) => { const u = document.querySelector(`#${i} ul`), c = getComputedStyle(u), b = getComputedStyle(u.querySelector("button")); return [c.position, c.borderRadius, c.padding, c.minWidth, c.boxShadow, b.padding, b.fontSize, b.outlineStyle, document.activeElement === u].join("|"); }, id);
  await m.click(...(await at(0.5, 69)), { button: "right" }); const a = await look("noteMenu"); await page.keyboard.press("Escape"); await ruler(4); const b = await look("popup"); check("look and begin the same", a === b && /^fixed/.test(a), [a, b]);
  await page.keyboard.press("ArrowUp"); check("the last by the keys", /박자/.test(await page.evaluate(() => document.activeElement.textContent))); await m.wheel(0, 40); await page.waitForTimeout(60);
  await ruler(4); await ruler(2); check("a right click elsewhere in the ruler opens the next", (await page.locator(".popup").count()) === 1 && /^1마디 3박/.test(await page.textContent("#popup")), await page.locator(".popup").allTextContents());
  await m.move(...(await at(3, 66))); await m.wheel(0, 60); await page.waitForTimeout(60); check("the wheel closes it", !(await page.locator(".popup").count()));
  await ruler(4); await T("setTool('pen')"); const n0 = await T("proj.notes.length"); await m.click(...(await at(0.5, 69)), { button: "right" }); check("beside it a right click erases nothing", (await T("proj.notes.length")) === n0 && !(await page.locator(".popup").count())); check("no loop is left", !(await T("loop.on")));
  // menus say what is so
  await T("(selected=new Set(),draw())"); await page.click("#menu3"); check("no stretch: no curve to enter, and why", (await grey("곡선 값 입력")) === "true" && /구간을 지정하세요$/.test(await item("곡선 값 입력").getAttribute("title"))); await page.keyboard.press("Escape");
  await T("selectAll()"); await page.click("#menu3"); check("with notes picked it can", (await grey("곡선 값 입력")) === "false" && (await grey("선택 구간의 곡선")) === "false"); await page.keyboard.press("Escape");
  await T("toggleLoop()"); await page.click("#menu2"); check("a loop that is on can be put off", await item("구간 반복 끄기").isVisible()); await page.keyboard.press("Escape"); await T("toggleLoop()");
  await page.click("#play"); await page.waitForFunction(() => window.T.ev("playing")); await page.click("#menu2"); check("while it plays: pause", await item("일시정지").isVisible()); await page.keyboard.press("Escape"); await page.click("#stop"); await page.click("#menu2"); check("then play", !(await item("일시정지").isVisible())); await page.keyboard.press("Escape");
  const name = async () => { await page.click("#menu4"); const t = await page.locator("#menubar ul:visible button").first().textContent(); await page.keyboard.press("Escape"); return t; }; check("the backing by the name of its button", (await name()).startsWith((await page.textContent("#backAdd")).trim()));
  await T("(proj.backing={name:'x.wav',gain:.8,offset:0,muted:false},syncBacking())"); check("another in its place", /변경/.test(await name())); await T("removeBacking()");
  // export: one way, the button's
  await page.click("#menu0"); check("one export", (await page.locator("#menubar ul:visible button", { hasText: "내보내기" }).count()) === 1); await T("(aac=true)"); await item("내보내기").click(); check("it asks what the button asks", (await page.isVisible("#dlg")) && (await page.textContent("#dlgTitle")) === "내보내기"); await page.click("#dlgCancel"); await T("(aac=false)");
  const [d] = await Promise.all([page.waitForEvent("download"), (async () => { await page.click("#menu0"); await item("내보내기").click(); })()]); check("nothing to choose: the file", /\.wav$/.test(d.suggestedFilename())); await page.waitForFunction(() => /^내보냈습니다/.test(document.querySelector("#statusText").textContent));
  // the keys on one page
  await T("help()"); check("no scrolling at 1280x800", await page.evaluate(() => { const b = document.querySelector("#dlgBody"); return b.scrollHeight <= b.clientHeight && b.scrollWidth <= b.clientWidth; })); await page.setViewportSize({ width: 700, height: 800 }); check("one column where it is narrow", await page.evaluate(() => { const [a, b] = document.querySelectorAll(".columns > div"), q = document.querySelector("#dlgBody"); return b.getBoundingClientRect().top >= a.getBoundingClientRect().bottom && q.scrollWidth <= q.clientWidth; })); await page.setViewportSize({ width: 1280, height: 800 }); await page.click("#dlgOk");
  // dialogs: the box of a tick stands where the labels begin; the same order as in the panel
  await T("settingsDialog()"); check("ticks in line", await page.evaluate(() => Math.abs(document.querySelector("#dlgBody .check input").getBoundingClientRect().left - document.querySelector("#dlgBody .field label").getBoundingClientRect().left) < 1)); await page.click("#dlgCancel");
  // the simple view's menus leave out what its bars leave out
  await T("setMode(false)"); const none = []; for (const [i, t] of [[0, "yaml"], [1, "그리드"], [2, "합성"]]) { await page.click("#menu" + i); if (await item(t).isVisible()) none.push(t); await page.keyboard.press("Escape"); } check("simple menus", !none.length, none); await s.done();
  // the guide and the line below do not say the same twice
  const w = await open({ welcome: true }); w.check("one name for a song from lyrics", (await w.page.textContent("#welcome [value=lyrics]")) === (await w.page.textContent("#hintLyrics"))); await w.page.click("#welcome [value=blank]"); const draw = async (beat) => { const [x, y] = await w.at(beat, 69), [x2] = await w.at(beat + 1, 69); await w.page.mouse.move(x, y); await w.page.mouse.down(); await w.page.mouse.move(x2 - 4, y, { steps: 4 }); await w.page.mouse.up(); };
  await draw(1); w.check("the guide says it", /더블클릭/.test(await w.page.textContent("#coachText")) && !(await w.st()), await w.st()); await w.page.click("#coachClose"); await draw(4); w.check("without it the line does", /더블클릭/.test(await w.st()), await w.st()); await w.done();
})().catch((e) => { console.log(e); process.exit(1); });
