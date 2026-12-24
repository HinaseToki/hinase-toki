// tension, controls that do nothing in a manner, and a sing that goes on while the voice still downloads
const { open } = require("./lib");
(async () => {
  const s = await open({}), { page, T, check, st } = s, m = page.mouse, settle = () => page.waitForFunction(() => window.T.ev("fresh()&&!busy"), null, { timeout: 8000 }), J = async (c) => JSON.stringify(await T(c));
  await settle(); await T("setMode(true);showPanel(true);draw()");
  // the lane
  await page.click("#lane-tension"); check("a tension lane", (await page.getAttribute("#lane-tension", "title")).includes("TENC") && (await T("lane")) === "tension");
  const ex = await page.locator("#expr").boundingBox(); let u = await T("undo.length"); await m.move(ex.x + 40, ex.y + 100); await m.down(); await m.move(ex.x + 160, ex.y + 110, { steps: 8 }); await m.up();
  check("drawn, one undo step", (await T("undo.length")) === u + 1 && Object.values(await T("proj.curves.tension")).every((v) => v < 0 && v >= -5), await T("proj.curves.tension")); check("the engine is told", (await T("engineProject().curves.tension.length")) > 2);
  check("the take is out of date", !(await T("fresh()"))); await settle(); const drawn = await J("proj.curves.tension");
  await T("$('rollWrap').focus()"); await page.keyboard.press("Control+z"); check("undone", !(await T("proj.curves.tension"))); await page.keyboard.press("Control+y"); check("redone", (await J("proj.curves.tension")) === drawn);
  check("kept in our own file", await T(`JSON.stringify(cleanProject(JSON.parse(JSON.stringify({v:2,...proj}))).curves.tension)===${JSON.stringify(drawn)}`));
  await T("loadProject({tempo:120,sig:[4,4],takes:[],notes:[{start:0,len:2,tone:60,lyric:'ら',expr:{ten:-2.5}}],curves:{tension:{points:[[0,0],[1,-4],[2,0]],interp:'linear'}}},'x.ustx')"); check("opened from the engine's reading", (await T("proj.curves.tension[32]")) === -4 && (await T("proj.notes[0].expr.ten")) === -2.5, await J("proj"));
  // the slider
  await T("newProject(true);selected=new Set([proj.notes[1].id]);draw()"); await settle(); u = await T("undo.length"); await page.locator("#s-ten").fill("-3"); await page.waitForTimeout(80);
  check("the slider writes the note", (await T("proj.notes[1].expr.ten")) === -3 && (await T("undo.length")) === u + 1, await J("proj.notes[1]")); check("and tells it", /^-3$/.test(await page.textContent("#o-ten"))); await page.locator("#r-ten .auto").click(); check("taken back", !(await T("proj.notes[1].expr")));
  // what does nothing in a manner
  await T("selected=new Set();draw()"); check("exact: both switches off, with the reason", (await page.isDisabled("#sWhisper")) && (await page.isDisabled("#sVibrato")) && !(await page.isChecked("#sVibrato")) && /정확하게/.test(await page.textContent("#panelSong .switch small")));
  await T("songDialog()"); await page.fill("#dlgBody input[type=text]", "새 노래"); await page.click("#dlgOk"); await page.waitForTimeout(60); check("the settings themselves are kept", (await T("proj.whisper&&proj.vibrato")) && (await T("proj.title")) === "새 노래");
  await page.locator("#feels .feel", { hasText: "리드" }).click(); check("another manner: on again", (await page.isEnabled("#sWhisper")) && (await page.isChecked("#sWhisper")) && (await page.isChecked("#sVibrato")) && !(await page.textContent("#sVibrato + span small"))); await page.click("#sVibrato"); check("and they work", (await T("proj.vibrato")) === false);
  await page.locator("#feels .feel", { hasText: "정확하게" }).click(); await T("selected=new Set([proj.notes[1].id]);draw()"); const none = page.locator("#presets button", { hasText: "비브라토 없음" }); check("no button for what is so already", await none.isHidden()); check("the vibrato slider waits at 0", (await page.inputValue("#s-vib")) === "0");
  await T("setExpr(proj.notes[1],'vib',0.5);changed();draw()"); check("but where a note has one", await none.isVisible()); await T("setFeel('rock')"); check("and in another manner", await none.isVisible());
  await T("setFeel('exact')"); await page.keyboard.press("Escape"); await T("selected=new Set([proj.notes[1].id]);propsDialog()"); await page.locator("#dlgBody summary").click(); const names = await page.locator("#dlgBody .field label").allTextContents(); check("the details: tension, and nothing that does nothing", names.includes("긴장") && !names.includes("음정 고정") && !names.includes("억양"), names); await page.click("#dlgCancel");
  // a sing beside the download
  await T("newProject(true)"); await settle(); await T("proj.notes[0].tone++;changed();render();0"); await page.waitForFunction(() => window.T.ev("busy&&job.state.length>0"), null, { polling: 5 });
  await T("HEAR.download({got:3e8,total:5.74e8});HEAR.stage({id:job.id,index:0,kind:'plan'});HEAR.opening({n:2,total:8})"); check("the text stays the download's", /받는 중 300 \/ 574 MB/.test(await st()), await st());
  await T("job&&(job.began=1);HEAR.download({got:5.74e8,total:5.74e8})"); check("the wait is not counted as singing", await T("!job||job.began>1")); await settle(); check("and the song is sung", (await T("sung.phrases.length")) > 0);
  await s.done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 600)); process.exit(1); });
