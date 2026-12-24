# Toki Studio

A singing editor for one voice, Hinase Toki, in the browser: draw notes, write lyrics, listen. It is laid out the
way OpenUtau lays out its window (menus, transport, a track header, the piano roll with its tools, a phoneme row,
an expression panel) and sings with the `hinase-toki` engine. It shares no code or assets with OpenUtau.

- `engine.mjs`: a worker. Pyodide loads `hinase-toki` 17.4 from PyPI unchanged; the voice's graphs run on
  onnxruntime-web (wasm threads or WebGPU). What a graph computed is kept (in memory and in IndexedDB) by what went
  into it, so only a changed phrase is sung again, to the bit the same as singing it all. Phrases are posted as
  they are done, the one at the playhead first; a sing can be cancelled between phrases.
- `app.js`, `style.css`, `index.html`: the editor. No build step, no dependencies.
- `coi-serviceworker.js` (MIT, Guido Zuidhof and contributors): cross-origin isolation on a static host.

## For whoever sings

- A first visit opens the simple view (draw, lyrics, play, manners, sliders) with a one-line guide. The full view
  adds the snap grid, the knife, the pitch pen, phoneme lengths and six expression curves. Gender and consonant speed, which this voice does not follow, are
  shown only where a file brings them.
- Lyrics are kana, Hangul or romaji. Several syllables typed on one note go to the notes after it. A song can also
  start from its lyrics.
- The panel on the right holds the manner of the song, or, with notes picked, what those notes do differently.
- Kanji are read by furigana, 今日(きょう), 今日《きょう》 or ruby pasted from a page. Other words are asked once, used for
  every same word and remembered in the browser; about 270 common words come with a suggestion. There is no dictionary.
- One phrase can be sung another way until it is right.
- A backing track can be loaded, lined up by hand or by itself, and mixed into the export.

The voice, Toki 1.6 (574 MB; 370 MB where the page has been used with 1.5, whose other files it shares), is fetched once, from the first note written or the first play on, and kept in the browser.
Listening takes 10 steps by default, exports 40. With a graphics card, the page times one graph on it and on the
processor, compares what they give, and keeps the card only where it is right and clearly faster. The project is
saved in the browser (localStorage; the backing in IndexedDB) and nothing is uploaded. File > Open reads `.ustx`,
`.ust`, `.mid`, `.toki.yaml` and `.txt` through the engine's own loaders, `.musicxml`, `.mxl` and `.xml` (MusicXML:
ties, lyrics by verse, transposition, repeats, endings, D.C., D.S. and coda are played out) and the studio's own
`.json`; a `.txt` that is no score is taken as lyrics. Where several tracks could be the melody it asks which; File >
"다른 트랙 열기" changes it later. Ctrl+S writes `.json`, after the first time to the same file; `.ustx`, `.toki.yaml`,
`.mid` (with lyrics) and `.wav` are in the menu, and `.m4a` where the browser encodes AAC (Chrome and Edge on Windows
and macOS). A format that cannot hold something says so.
`logo.svg` is the official mark of Hinase Toki.

It needs WebAssembly JSPI: Chrome or Edge on a computer, with about 1.7 GB of memory free.

The voice is CC BY-NC-SA 4.0: not for commercial use, and what is published with it names "Hinase Toki".

## Not there

Several tracks or parts, changes of tempo or time signature inside a song, vibrato handles on the roll. The page carries patches the package should take over: `_rough._stft` on 32-bit wasm, a browser session
factory, and in `.ustx` files whole-number curve values (OpenUtau cannot open others), YAML 1.2 words (`no`), single
phoneme overrides, phoneme hints, overlapping notes and rounding that adds up.
