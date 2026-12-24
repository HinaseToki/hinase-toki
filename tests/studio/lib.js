// Opens the editor in Chromium with a quick stand-in for the engine (fake.js). T(code) runs inside the app module;
// at(beat, tone) is where that is on the screen. Needs `playwright` where node finds it.
const { chromium } = require("playwright"), fs = require("fs"), path = require("path"), studio = path.join(__dirname, "../../docs/studio");
const URL0 = require("./serve") + "index.html";
exports.open = async (o = {}) => {
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
  const ctx = await browser.newContext({ viewport: o.viewport || { width: 1280, height: 800 }, colorScheme: o.scheme || "dark", hasTouch: !!o.touch, isMobile: !!o.mobile, deviceScaleFactor: o.dpr || 1, acceptDownloads: true, serviceWorkers: "block" });
  const page = await ctx.newPage(), errors = []; page.setDefaultTimeout(6000); page.on("pageerror", (e) => errors.push(String(e.stack || e))); page.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
  const js = fs.readFileSync(__dirname + "/fake.js", "utf8"), app = fs.readFileSync(path.join(studio, "app.js"), "utf8");
  await page.route("**/engine.mjs*", (r) => r.fulfill({ body: js, contentType: "text/javascript", headers: { "Cross-Origin-Embedder-Policy": "require-corp" } }));
  // the module's own names, for looking inside
  await page.route("**/app.js*", (r) => r.fulfill({ body: app + "\n;window.T = { ev: (s) => eval(s) };", contentType: "text/javascript" }));
  if (!o.welcome) await ctx.addInitScript(() => { if (!localStorage.getItem("toki-welcome")) localStorage.setItem("toki-welcome", "1"); });
  await ctx.addInitScript(() => { delete window.showSaveFilePicker; }); // the system's own dialog cannot be answered here: saving is a download, unless init puts a stand-in
  if (o.init) await ctx.addInitScript(o.init);
  await page.goto(URL0); await page.waitForTimeout(600);
  const T = (s) => page.evaluate((x) => window.T.ev(x), s);
  const at = async (beat, tone) => { const p = await T(`(()=>{const r=$("roll").getBoundingClientRect();readView();return [r.left+xOf(${beat}),r.top+yOf(${tone})+KEY_H/2]})()`); return p; };
  let ok = 0, bad = 0; const check = (name, c, extra = "") => { c ? ok++ : bad++; if (!c || process.env.V) console.log((c ? "PASS " : "FAIL ") + name, c ? "" : JSON.stringify(extra)); };
  const done = async () => { check("no page errors", !errors.length, errors); console.log(`${ok} passed, ${bad} failed`); await browser.close(); };
  const st = () => page.textContent("#statusText");
  return { browser, ctx, page, errors, T, at, check, done, st };
};
