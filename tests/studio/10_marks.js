// play at the end while the song is still to be sung; takes of several pasted phrases
const { open } = require("./lib");
(async () => {
  const s = await open({}), { page, T, check, st } = s; const K = (k) => page.keyboard.press(k);
  await page.waitForFunction(() => window.T.ev("fresh()&&!busy"), null, { timeout: 8000 });
  await T("globalThis.hold=true;{const o=worker.postMessage.bind(worker);worker.postMessage=(m,t)=>{if(m.cmd==='sing'&&globalThis.hold)setTimeout(()=>o(m,t||[]),1500);else o(m,t||[])}}");
  await page.locator("#rollWrap").focus(); await T("selected=new Set(proj.notes.map(n=>n.id));draw()"); await K("Control+c"); await K("End"); await K("Control+v"); const e = await T("song().end");
  await K("Space"); await page.waitForTimeout(80); check("waiting, still at the end", (await T("pending")) === "play" && Math.abs((await T("playhead")) - e) < 1e-6, [await T("pending"), await T("playhead"), e]);
  await K("Control+v"); check("the next paste goes behind", (await T("proj.notes.length")) === 15 && Math.abs((await T("song().end")) - e * 1.5) < 1e-6, await T("byTime().map(n=>n.start)"));
  await page.waitForFunction(() => window.T.ev("playing"), null, { timeout: 9000 }); check("and it sounds from the start", (await T("playhead")) < 1.5, await T("playhead")); await K("Space"); 
  await K("End"); await T("remember();byTime()[0].tone++;changed()"); await K("Space"); await page.waitForTimeout(60); await T("stopSinging()"); await page.waitForTimeout(60); check("stopped: still at the end", Math.abs((await T("playhead")) - (await T("song().end"))) < 1e-6, await T("playhead"));
  await T("remember();byTime()[0].tone++;changed()"); await K("End"); await K("Space"); await page.waitForTimeout(60); await T("seek(3)"); await page.waitForFunction(() => window.T.ev("playing"), null, { timeout: 9000 }); check("moved while waiting: from there", (await T("playhead")) >= 2.9, await T("playhead")); await T("pause()");
  await T("newProject(false);for(const b of [0,1,2,4,5,6])addNote(b,60,1,'あ');proj.takes={[byTime()[3].id]:2};changed();selected=new Set(proj.notes.map(n=>n.id));copy();playhead=7;paste()"); check("each phrase its own take", JSON.stringify(await T("byTime().map(n=>proj.takes[n.id]||0)")) === "[0,0,0,2,0,0,0,0,0,2,0,0]", await T("byTime().map(n=>proj.takes[n.id]||0)"));
  await T("doUndo()"); check("undone whole", (await T("proj.notes.length")) === 6 && (await T("Object.keys(proj.takes).length")) === 1);
  await s.done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 600)); process.exit(1); });
