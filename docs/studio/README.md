# Toki Studio (prototype)

A piano-roll editor in the browser, laid out the way OpenUtau lays out its window (menus, transport, a track
header, the piano roll with its tools, a phoneme row, an expression panel), singing with the `hinase-toki` engine.
It shares no code or assets with OpenUtau.

- `engine.mjs`: a worker. Pyodide loads `hinase-toki` 17.0 from PyPI unchanged; the voice's graphs run on
  onnxruntime-web (wasm threads or WebGPU). Phrases are kept in the engine's phrase cache, so singing again after
  an edit sings only what changed.
- `app.js`, `style.css`, `index.html`: the editor. No build step, no dependencies.
- `coi-serviceworker.js` (MIT, Guido Zuidhof and contributors): cross-origin isolation on a static host.

The project lives in the browser (localStorage). File > Open reads `.ustx`, `.ust`, `.mid`, `.toki.yaml` and
`.txt` through the engine's own loaders; File > Save writes `.toki.yaml`, `.ustx` and `.wav`.

Not there yet: several tracks and parts, tempo and time-signature changes, editing phoneme lengths, pitch points
and vibrato handles, backing audio, kanji lyrics. The page also carries two patches the package should take over
(`_rough._stft` on 32-bit wasm, a browser session factory).
