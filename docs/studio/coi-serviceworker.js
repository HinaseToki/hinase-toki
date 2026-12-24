/*! coi-serviceworker v0.1.7 - Guido Zuidhof and contributors, licensed under MIT
 *  Toki Studio adds what is between "kept for no connection" and its end: the page and the engine's libraries without a connection. */
let coepCredentialless = false;
if (typeof window === 'undefined') {
    self.addEventListener("install", () => self.skipWaiting());
    self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

    self.addEventListener("message", (ev) => {
        if (!ev.data) {
            return;
        } else if (ev.data.type === "deregister") {
            self.registration
                .unregister()
                .then(() => {
                    return self.clients.matchAll();
                })
                .then(clients => {
                    clients.forEach((client) => client.navigate(client.url));
                });
        } else if (ev.data.type === "coepCredentialless") {
            coepCredentialless = ev.data.value;
        }
    });

    // ---- kept for no connection. The page is kept as one set of files, written whole once its engine has started, and named by
    // what is in it. A visit asks the network for index.html first, so an update arrives at once. Only without an answer does the
    // kept index.html open, and its addresses carry the name of its set (&kept=): old and new files never meet.
    const PAGE = "toki-studio-page", LIBS = "toki-studio-libs", HERE = self.registration.scope, NOW = HERE + "kept/now", WAIT = 5000;
    const PINNED = /^https:\/\/(cdn\.jsdelivr\.net\/(pyodide\/v[\d.]+|npm\/[^/]+@[\d.]+)\/|files\.pythonhosted\.org\/)/, INDEX = /^https:\/\/pypi\.org\//; // an address with a version in it never changes what it gives
    const open = (name) => caches.open(name).catch(() => null);
    const find = async (name, key) => { const c = await open(name); return c ? c.match(key, { ignoreVary: true }).catch(() => undefined) : undefined; };
    const sets = async () => { const r = await find(PAGE, NOW); return r ? r.json() : []; }; // the names of the sets, the newest first
    const isPage = (url) => url.origin + url.pathname === HERE || url.origin + url.pathname === HERE + "index.html";

    const isHtml = (r) => /^text\/html/i.test(r.headers.get("Content-Type") || ""); // where none was asked for: a login or block page of the network in between
    let keeping = Promise.resolve(), doubted = 0; // one at a time; when an engine last could not start from the libraries kept

    async function keepPage() { // the site as it is now: the name of its set and its version, or false when it is not kept
      const get = async (path) => { const r = await fetch(new URL(path, HERE), { cache: "no-cache" }); if (!r.ok || (path !== "index.html" && isHtml(r))) throw new Error(path); return r; };
      const html = await (await get("index.html")).text(), names = [...new Set([...html.matchAll(/(?:src|href)="([\w-]+\.(?:m?js|css|svg|json)(?:\?v=\d+)?)"/g)].map((m) => m[1]))];
      const app = await (await get(names.find((n) => n.startsWith("app.js")))).text(), engine = /engine\.mjs\?v=\d+/.exec(app)[0]; names.push(engine);
      const files = await Promise.all(names.map(async (n) => { const r = await get(n); return [n, await r.text(), r.headers.get("Content-Type") || ""]; }));
      if (new Set(names.map((n) => n.split("?v=")[1]).filter(Boolean)).size > 1 || (await (await get("index.html")).text()) !== html || files.find((f) => f[0].startsWith("app.js"))[1] !== app) return false; // the site was changing just now: the next visit keeps it
      const sum = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify([html, files]))), set = [...new Uint8Array(sum, 0, 6)].map((b) => b.toString(16).padStart(2, "0")).join("");
      const c = await caches.open(PAGE), before = await sets(), after = [set, ...before.filter((x) => x !== set)].slice(0, 2); // the one before too: a tab may still run on it
      if (before[0] !== set || !(await c.match(`${HERE}kept/${set}/index.html`))) {
        const put = (name, text, type) => c.put(`${HERE}kept/${set}/${name}`, new Response(text, { headers: { "Content-Type": type } }));
        await put("index.html", html.replace(/((?:src|href)="[\w-]+\.(?:m?js|css|svg|json))(\?v=\d+)?"/g, (_, a, b) => `${a}${b ? b + "&" : "?"}kept=${set}"`), "text/html; charset=utf-8");
        for (const [n, text, type] of files) await put(n.split("?")[0], text, type);
        await c.put(NOW, new Response(JSON.stringify(after))); // last: a set that was cut short is never used
        for (const r of await c.keys()) if (r.url !== NOW && !after.some((x) => r.url.startsWith(`${HERE}kept/${x}/`))) await c.delete(r);
      }
      await dropLibs(files.find((f) => f[0] === engine)[1]);
      return { set, v: names.find((n) => n.startsWith("app.js")).split("?v=")[1] };
    }
    async function dropLibs(engine) { // libraries of an engine that is gone
      const c = await open(LIBS), need = [/pyodide\/v[\d.]+\//.exec(engine), /ORT_VERSION = "([\d.]+)"/.exec(engine), /const PACKAGES = (\[.*?\])/.exec(engine)]; if (!c || need.includes(null)) return;
      const packages = JSON.parse(need[2][1]).map((p) => p.replace(/-/g, "_").replace("==", "-") + "-"), used = (url) => url.includes(need[0][0]) || url.includes(`@${need[1][1]}/`) || packages.some((p) => url.split("/").pop().startsWith(p)) || INDEX.test(url);
      for (const r of await c.keys()) if (!used(r.url)) await c.delete(r);
    }
    self.addEventListener("message", (ev) => {
      if (ev.data && ev.data.type === "keep") ev.waitUntil((keeping = keeping.then(keepPage).catch(() => false)).then((r) => ev.ports[0] && ev.ports[0].postMessage(r)));
      if (ev.data && ev.data.type === "doubt") doubted = Date.now();
    });

    const orKept = (net, kept) => Promise.race([net.then(async (r) => ((r.status >= 500 || r.status === 429) && (await kept())) || r).catch(async (e) => { const r = await kept(); if (r) return r; throw e; }), new Promise((r) => setTimeout(r, WAIT)).then(kept).then((r) => r || net)]); // no answer for so long is no connection
    async function stored(request, event) { // the answer from what is kept, or from the network and then kept; null: not for here
      if (request.method !== "GET" || request.headers.has("range")) return null;
      const url = new URL(request.url), set = url.searchParams.get("kept");
      if (request.mode === "navigate" && isPage(url)) {
        const kept = async () => { const [now] = await sets(); return now && find(PAGE, `${HERE}kept/${now}/index.html`); };
        return orKept(fetch(request), kept);
      }
      if (url.origin === self.location.origin && url.href.startsWith(HERE)) {
        const file = url.pathname.slice(new URL(HERE).pathname.length);
        if (set && /^\w+$/.test(set)) return (await find(PAGE, `${HERE}kept/${set}/${file}`)) || fetch(request);
        if (url.search) return fetch(request).catch(() => fetch(request.url, { cache: "force-cache", credentials: "same-origin" })); // an engine started again after the connection went: the file this visit began with, however old
        return orKept(fetch(request), async () => { const [now] = await sets(); return now && find(PAGE, `${HERE}kept/${now}/${file}`); }); // the mark in a dialog
      }
      const pinned = PINNED.test(url.href); if (!pinned && !INDEX.test(url.href)) return null;
      const fresh = Date.now() - doubted < 60000, held = pinned && !fresh && (await find(LIBS, url.href)); if (held) return held;
      const res = await orKept(fetch(request, fresh ? { cache: "reload" } : {}), () => find(LIBS, url.href));
      if (res.status === 200 && res.type !== "opaque" && !(pinned && isHtml(res))) { const copy = res.clone(); event.waitUntil(open(LIBS).then((c) => c && c.put(url.href, copy)).catch(() => {})); } // full storage: the browser's own cache may still have it
      return res;
    }
    // ---- its end

    self.addEventListener("fetch", function (event) {
        const r = event.request;
        if (r.cache === "only-if-cached" && r.mode !== "same-origin") {
            return;
        }

        const request = (coepCredentialless && r.mode === "no-cors")
            ? new Request(r, {
                credentials: "omit",
            })
            : r;
        event.respondWith(
            stored(request, event)
                .then((response) => response || fetch(request))
                .then((response) => {
                    if (response.status === 0) {
                        return response;
                    }

                    const newHeaders = new Headers(response.headers);
                    newHeaders.set("Cross-Origin-Embedder-Policy",
                        coepCredentialless ? "credentialless" : "require-corp"
                    );
                    if (!coepCredentialless) {
                        newHeaders.set("Cross-Origin-Resource-Policy", "cross-origin");
                    }
                    newHeaders.set("Cross-Origin-Opener-Policy", "same-origin");

                    return new Response(response.body, {
                        status: response.status,
                        statusText: response.statusText,
                        headers: newHeaders,
                    });
                })
                .catch((e) => console.error(e))
        );
    });

} else {
    (() => {
        // You can customize the behavior of this script through a global `coi` variable.
        const coi = {
            shouldRegister: () => true,
            shouldDeregister: () => false,
            coepCredentialless: () => !(window.chrome || window.netscape),
            doReload: () => window.location.reload(),
            quiet: false,
            ...window.coi
        };

        const n = navigator;

        if (n.serviceWorker && n.serviceWorker.controller) {
            n.serviceWorker.controller.postMessage({
                type: "coepCredentialless",
                value: coi.coepCredentialless(),
            });

            if (coi.shouldDeregister()) {
                n.serviceWorker.controller.postMessage({ type: "deregister" });
            }
        }

        // If we're already coi: do nothing. Perhaps it's due to this script doing its job, or COOP/COEP are
        // already set from the origin server. Also if the browser has no notion of crossOriginIsolated, just give up here.
        if (window.crossOriginIsolated !== false || !coi.shouldRegister()) return;

        if (!window.isSecureContext) {
            !coi.quiet && console.log("COOP/COEP Service Worker not registered, a secure context is required.");
            return;
        }

        // In some environments (e.g. Chrome incognito mode) this won't be available
        if (n.serviceWorker) {
            n.serviceWorker.register(window.document.currentScript.src).then(
                (registration) => {
                    !coi.quiet && console.log("COOP/COEP Service Worker registered", registration.scope);

                    registration.addEventListener("updatefound", () => {
                        !coi.quiet && console.log("Reloading page to make use of updated COOP/COEP Service Worker.");
                        coi.doReload();
                    });

                    // If the registration is active, but it's not controlling the page
                    if (registration.active && !n.serviceWorker.controller) {
                        !coi.quiet && console.log("Reloading page to make use of COOP/COEP Service Worker.");
                        coi.doReload();
                    }
                },
                (err) => {
                    !coi.quiet && console.error("COOP/COEP Service Worker failed to register:", err);
                }
            );
        }
    })();
}
