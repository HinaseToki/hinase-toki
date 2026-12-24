// where one part of the editor meets another: changes of tempo in a .mid, vibrato and repeats under them, a guide that ends with the export
const { open } = require("./lib");
(async () => {
  const s = await open({}), { page, T, check } = s, K = (k) => page.keyboard.press(k), J = async (c) => JSON.stringify(await T(c));
  const song = (more = "") => T(`newProject(false);for(let b=0;b<20;b++)addNote(b,60+b%5,1,"か");${more};changed();syncHeader();setMode(true);$("rollWrap").focus()`);
  await song("proj.tempos=[[8,60],[14,150]];proj.sigs=[[2,3,4]]");
  const ev = await T(`(()=>{const b=midi().bytes,out=[];let i=22;const v=()=>{let n=0,x;do{x=b[i++];n=n*128+(x&127)}while(x&128);return n};let t=0;const end=22+b[18]*2**24+b[19]*65536+b[20]*256+b[21];while(i<end){t+=v();i++;const k=b[i++],n=v();if(k===0x51)out.push(["bpm",t/480,Math.round(6e7/(b[i]*65536+b[i+1]*256+b[i+2]))]);if(k===0x58)out.push(["sig",t/480,b[i],2**b[i+1]]);i+=n}return out})()`);
  check("a .mid keeps every change", JSON.stringify(ev) === JSON.stringify([["bpm", 0, 120], ["sig", 0, 4, 4], ["bpm", 8, 60], ["sig", 8, 3, 4], ["bpm", 14, 150]]), ev);
  await T("selected=new Set(byTime().slice(8,10).map(n=>n.id))"); await K("Control+d"); check("a repeat goes to the next bar of its own metre", (await J("selectedNotes().map(n=>n.start).sort((a,b)=>a-b)")) === "[10,11]" || (await J("selectedNotes().map(n=>n.start).sort((a,b)=>a-b)")) === "[11,12]", await J("selectedNotes().map(n=>n.start)")); await K("Control+z");
  check("vibrato takes the seconds of its own stretch", Math.abs((await T("vibOf(byTime()[9]).dur")) - 1) < 1e-6 && Math.abs((await T("vibOf(byTime()[2]).dur")) - 0.5) < 1e-6, [await T("vibOf(byTime()[9]).dur"), await T("vibOf(byTime()[2]).dur")]);
  await T("selected=new Set([byTime()[9].id,byTime()[10].id])"); await K("Control+u"); check("joined under a change", (await T("proj.notes.length")) === 19 && (await J("proj.tempos")) === "[[8,60],[14,150]]"); await K("Control+z");
  await T("selected=new Set(proj.notes.map(n=>n.id));transpose(1)"); await K("Control+z"); check("undo leaves the changes", (await J("[proj.tempos,proj.sigs]")) === "[[[8,60],[14,150]],[[2,3,4]]]");
  // notes put in the place of others bring their own curve, or none; the others' goes with them
  await T("newProject(false);for(let b=0;b<8;b++)addNote(b,60,1,'か');for(let i=Math.round(4/STEP);i*STEP<=8;i++)(proj.curves.dyn||={})[i]=-6;curvesVersion++;changed();selected=new Set(byTime().slice(0,2).map(n=>n.id));$('rollWrap').focus()"); await K("Control+c"); await T("playhead=4"); await K("Control+v");
  const dyn = (b) => T(`proj.curves.dyn?.[Math.round(${b}/STEP)]??null`); check("the replaced notes' curve goes", (await dyn(4.5)) === null && (await dyn(5.5)) === null && (await dyn(6.5)) === -6, [await dyn(4.5), await dyn(5.5), await dyn(6.5)]); await K("Control+z"); check("and comes back", (await dyn(4.5)) === -6 && (await T("proj.notes.length")) === 8);
  await T("newProject(false);addNote(0,60,4,'か',{expr:{vib:1,vib_delay:1.2}});changed();splitAt(byTime()[0],2)"); check("a split note waits no second time", Math.abs((await T("byTime()[1].expr.vib_delay")) - 0.2) < 1e-6 && (await T("byTime()[0].expr.vib_delay")) === 1.2, await J("byTime().map(n=>n.expr)"));
  await s.done(); process.exit();
})().catch((e) => { console.log("CRASH", String(e.stack || e).slice(0, 600)); process.exit(1); });
