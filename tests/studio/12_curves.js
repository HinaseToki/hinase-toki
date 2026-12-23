// curves beside notes that stay, and Hepburn spellings
const { open } = require("./lib");
(async () => {
  const s = await open({}), { page, T, check } = s, K = (k) => page.keyboard.press(k), J = async (c) => JSON.stringify(await T(c));
  await page.waitForFunction(() => window.T.ev("fresh()&&!busy"), null, { timeout: 8000 });
  const song = (ns, a, b) => T(`newProject(false);for(const [x,l] of ${JSON.stringify(ns)})addNote(x,60,l,'さ');for(let i=Math.round(${a}/STEP);i*STEP<=${b};i++)(proj.curves.dyn||={})[i]=-6;curvesVersion++;changed();$('rollWrap').focus()`), whole = (a, b) => T(`(()=>{for(let i=Math.round(${a}/STEP);i*STEP<=${b}-STEP;i++)if(proj.curves.dyn?.[i]===undefined)return +(i*STEP).toFixed(2);return true})()`);
  await song([[0, 1], [1, 1], [3, 1], [4, 1]], 0, 5); await T("selected=new Set(byTime().slice(0,2).map(n=>n.id))"); await K("Control+ArrowRight"); check("moved: whole", (await whole(0.3, 5)) === true, await whole(0.3, 5)); await K("Control+ArrowLeft"); check("and back: whole", (await whole(0, 5)) === true, await whole(0, 5)); check("at their places", (await J("byTime().map(n=>n.start)")) === "[0,1,3,4]");
  await song([[0, 1], [1, 1], [2, 1]], 0, 3); await T("selected=new Set([byTime()[1].id]);cut()"); check("cut from the middle: whole", (await whole(0, 3)) === true, await whole(0, 3)); await T("doUndo()"); check("undone", (await T("proj.notes.length")) === 3 && (await whole(0, 3)) === true);
  await song([[0, 1], [4, 1]], 4, 5); await T("selected=new Set([byTime()[1].id]);cut()"); check("a curve of its own goes along", !(await T("Object.keys(proj.curves.dyn||{}).length")));
  for (const [w, r] of [["matcha", "maっ cha"], ["kotchi", "koっ chi"], ["shimbun", "shi n bu n"], ["sampo", "sa n po"], ["gambatte", "ga n baっ te"], ["kitto", "kiっ to"], ["konna", "ko n na"], ["kimi ga suki da", "ki mi ga su ki da"], ["mata ne", "ma ta ne"]]) check(w, (await T(`splitLyrics('${w}').join(' ')`)) === r, await T(`splitLyrics('${w}').join(' ')`));
  await s.done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 600)); process.exit(1); });
