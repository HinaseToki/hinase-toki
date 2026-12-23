// The page for one test: docs/studio as it is, and with TOKI_VOICE (a folder from voice.js) the voice too.
// It lives and ends with the process that asks for it.
const http = require("http"), fs = require("fs"), path = require("path");
const studio = path.join(__dirname, "../../docs/studio"), port = 20000 + (process.pid % 30000), voice = process.env.TOKI_VOICE || path.join(__dirname, ".voice");
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".whl": "application/zip" };
http.createServer((req, res) => {
  const p = decodeURIComponent(req.url.split("?")[0]), [root, f] = p.startsWith("/voice/") ? [voice, path.join(voice, p.slice(7))] : [studio, path.join(studio, p)];
  if (!f.startsWith(root) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); return res.end("no"); }
  let body = null; if (p === "/engine.mjs" && fs.existsSync(path.join(voice, "toki.json"))) body = Buffer.from(fs.readFileSync(f, "utf8").replace(/^const VOICE = .*/m, 'const VOICE = new URL("/voice/", self.location.href).href;'));
  res.writeHead(200, { "Content-Type": types[path.extname(f)] || "application/octet-stream", "Content-Length": body ? body.length : fs.statSync(f).size, "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp", "Cross-Origin-Resource-Policy": "cross-origin", "Cache-Control": "no-store" });
  if (body) res.end(body); else fs.createReadStream(f).pipe(res);
}).listen(port, "127.0.0.1").unref();
module.exports = `http://127.0.0.1:${port}/`;
