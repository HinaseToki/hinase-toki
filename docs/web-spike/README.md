# Browser spike (throwaway)

One page that sings a five-second phrase with the Python engine running in the browser: Pyodide loads
`hinase-toki` 17.0 from PyPI unchanged, and the voice's graphs run on onnxruntime-web (WebGPU or wasm) through a
session adapter in `worker.mjs`. It exists to measure speed on real machines and on GitHub Pages; nothing else
depends on it and it is not part of the package.

- `coi-serviceworker.js` (MIT, Guido Zuidhof and contributors) gives the page cross-origin isolation on a static
  host, which wasm threads need.
- The voice (`HinaseToki/toki-1.5`, CC BY-NC-SA 4.0) is fetched from Hugging Face and kept in the browser's cache.
- Needs a browser with JSPI (current Chrome or Edge).

Serve this folder from any static server over https or localhost and open `index.html`.
