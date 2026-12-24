// Saving to the same file again when something else wrote to it meanwhile; a stop in .mid; readings offered for kanji
const { open } = require("./lib.js");
const disk = () => { // files as the browser hands them out: with a time of the last change
  window.disk = {}; let clock = 1000; window.picks = 0; window.pick = "a.json"; window.slow = 0; window.touch = (n, t) => { disk[n] = { t: t ?? disk[n].t, at: ++clock }; };
  window.showSaveFilePicker = async () => { picks++; const name = pick; disk[name] ||= { t: "", at: ++clock }; return { name, getFile: async () => { if (!disk[name]) throw new DOMException("gone", "NotFoundError"); return new File([disk[name].t], name, { lastModified: disk[name].at }); },
    createWritable: async () => { await new Promise((r) => setTimeout(r, slow)); let t = ""; return { write: async (x) => { t += x; }, close: async () => { disk[name] = { t, at: ++clock }; } }; } }; };
};
(async () => {
  const x = await open({ init: disk }), { page, T, check, st, done } = x;
  const save = async () => { await page.locator("#rollWrap").focus(); await page.keyboard.press("Control+s"); await page.waitForTimeout(100); }, more = () => T('remember();addNote(byTime().at(-1).start+1,62,1,"か");changed()');
  const held = (n) => page.evaluate((f) => { try { return JSON.parse(disk[f].t).notes.length; } catch (e) { return disk[f]?.t ?? null; } }, n), song = (t) => T(`loadProject({format:"toki-studio",v:2,title:"${t}",notes:[{id:1,start:0,len:1,tone:60,lyric:"か"}]},"x.json")`), banner = () => page.locator("#banner").isVisible();
  await song("하나"); await save(); await more(); await save(); check("the same file, asked once", (await held("a.json")) === 2 && (await page.evaluate("picks")) === 1, await held("a.json"));
  await page.evaluate('touch("a.json", "theirs")'); await more(); await save(); check("a file changed elsewhere is not written over", (await held("a.json")) === "theirs", await held("a.json")); check("and it is said", /바뀐 파일/.test(await st()) && (await banner()), await st());
  await save(); check("nor at the next Ctrl+S", (await held("a.json")) === "theirs"); await page.click("#bannerAct"); await page.waitForTimeout(100); check("unless the person says so", (await held("a.json")) === 3 && !(await banner()), await held("a.json"));
  await page.evaluate('touch("a.json", "theirs")'); await save(); await page.evaluate('pick = "b.json"'); await T('exportProject("json", true)'); await page.waitForTimeout(100); check("another name keeps both", (await held("a.json")) === "theirs" && (await held("b.json")) === 3 && !(await banner()), [await held("a.json"), await held("b.json")]);
  await page.evaluate('touch("b.json")'); await more(); await save(); check("the same words with a new date: no question", (await held("b.json")) === 4, await held("b.json"));
  await page.evaluate("slow = 60"); await more(); await page.keyboard.press("Control+s"); await more(); await page.keyboard.press("Control+s"); await page.waitForTimeout(350); check("two saves at once: the later one stays, nothing is asked", (await held("b.json")) === 6 && !(await banner()), await held("b.json")); await page.evaluate("slow = 0");
  await page.evaluate('touch("b.json", "theirs")'); await save(); await page.evaluate('pick = "c.json"'); await song("둘"); await page.click("#bannerAct").catch(() => {}); await page.waitForTimeout(100); check("the question is not answered with another song", (await held("b.json")) === "theirs", await held("b.json"));
  await save(); check("another song has a file of its own", (await held("c.json")) === 1 && (await held("b.json")) === "theirs", await held("c.json")); await page.evaluate('delete disk["c.json"]'); await save(); check("a file that is gone is written again", (await held("c.json")) === 1);

  const words = await T('(()=>{ loadProject({format:"toki-studio",v:2,notes:["ま","ーっ","て"].map((lyric,i)=>({id:i+1,start:i,len:1,tone:60+i,lyric}))},"x.json"); return new TextDecoder().decode(midi().bytes); })()'); check("a stop of its own is written to .mid as one", words.includes("\u0005\u0003っ") && !words.includes("ーっ"));
  const read = (t) => T(`splitLyrics(readKanji(${JSON.stringify(t)})).join(" ")`);
  for (const [t, want] of [["空っぽの空", "か らっ ぽ の そ ら"], ["空く", "あ く"], ["上がる", "あ が る"], ["下がった", "さ がっ た"], ["上が空", "う え が そ ら"], ["見上げる 上げて", "見上 げ る あ げ て"], ["上を下ろす", "う え を お ろ す"], ["窓を開ける", "ま ど を あ け る"], ["来れば来る", "く れ ば く る"], ["青空の人々", "あ お ぞ ら の ひ と び と"]]) check(`suggested: ${t}`, (await read(t)) === want, await read(t));
  check("a year in kanji is one word", (await T('withRuby("二〇二六年(にせんにじゅうろくねん)")')) === "にせんにじゅうろくねん");
  await done();
})();
