# Toki Studio

A singing editor for one voice, Hinase Toki, in the browser: draw notes, write lyrics, listen. It is laid out the
way OpenUtau lays out its window (menus, transport, a track header, the piano roll with its tools, a phoneme row,
an expression panel) and sings with the `hinase-toki` engine. It shares no code or assets with OpenUtau.

- `engine.mjs`: a worker. Pyodide loads `hinase-toki` 17.4 from PyPI unchanged; the voice's graphs run on
  onnxruntime-web (wasm threads or WebGPU). What a graph computed is kept (in memory and in IndexedDB) by what went
  into it, so only a changed phrase is sung again, to the bit the same as singing it all. Phrases are posted as
  they are done, the one at the playhead first; a sing can be cancelled between phrases.
- `app.js`, `style.css`, `index.html`: the editor. No build step, no dependencies.
- `coi-serviceworker.js` (MIT, Guido Zuidhof and contributors): cross-origin isolation on a static host. Added to it: the
  page and the engine's libraries (32 MB) are kept for a visit without a connection. The page is kept as one set, only when
  every `?v=` in `index.html` and `app.js` is the same number, and opens only when the network gives no `index.html` within 5 s,
  or answers 429 or 5xx. After an update an open tab goes on with the engine it began with. An engine that could not load its
  libraries asks the network for them again, not what is kept.
- `manifest.json`: the page can be installed.

## For whoever sings

- A first visit opens the simple view (draw, lyrics, play, sliders) with a one-line guide. The full view
  adds the snap grid, the knife, the pitch pen, vibrato handles on the picked note, phoneme lengths and six expression
  curves (tension among them, OpenUtau's TENC). Gender and consonant speed, which this voice does not follow, and
  the depth of the melody's own line, which is straight here, are shown only where a file brings them.
- Lyrics are kana, Hangul or romaji. Several syllables typed on one note go to the notes after it. A song can also
  start from its lyrics.
- There is one way of singing, the engine's `exact` (`FEEL` in `app.js`): on the beat, straight from pitch to pitch, every
  vowel voiced. The engine's other manners are not offered; work saved with one is sung in `exact`, and the page says so.
- The panel on the right holds what the picked notes do differently.
- Kanji are read by furigana, 今日(きょう), 今日《きょう》 or ruby pasted from a page. Other words are asked once, used for
  every same word and remembered in the browser; about 280 common words come with a suggestion. There is no dictionary.
- One phrase can be sung another way until it is right.
- Tempo and time signature may change inside a song: right click or double click in the ruler, or the song menu at the
  playhead. They are kept in every file the studio writes.
- On a phone the tools and the transport lie under the thumb. Two fingers zoom, a note held with the selection tool joins
  those picked, and the bars give way to the on-screen keyboard.
- After the first song was heard, the page opens and sings without a connection.
- A page that died while it sang says so at the next visit and waits to be asked.
- A backing track can be loaded, lined up by hand or by itself, and mixed into the export. A song without notes takes its tempo and
  first bar from it (`beatOf` in `app.js`; also in the tempo window), where the recording keeps one tempo.

The voice, Toki 1.6 (574 MB; 370 MB where the page has been used with 1.5, whose other files it shares), is fetched once, from the first note written or the first play on, and kept in the browser.
Listening takes 10 steps by default, exports 40; the pitch and the voice curves take 10 while listening (`VSTEPS`) and the
voice's own 20 in an export. Over 48 phrases 10 steps move the pitch by 0.7 cents rms and 2.4 at the 99th percentile (another
take: 6.5 and 26) and the level by 0.26 dB (2.2), but the worst phrase by 6.6 cents and 0.74 dB, so an export keeps 20. The
first song is planned while the largest file still downloads. Every phrase draws the same noise wherever it stands (the
package draws it by the phrase's number), so words sung twice alike are computed once, but `exact` sets level and timing by the whole song, so a phrase
put in front may change others. With a graphics card, the page times one graph on it and on the
processor, compares what they give, and keeps the card only where it is right and clearly faster. The project is
saved in the browser (localStorage; the backing in IndexedDB) and nothing is uploaded. File > Open reads `.ustx`,
`.ust`, `.mid`, `.toki.yaml` and `.txt` through the engine's own loaders, `.musicxml`, `.mxl` and `.xml` (MusicXML:
ties, lyrics by verse, transposition, repeats, endings, D.C., D.S. and coda are played out) and the studio's own
`.json`; a `.txt` that is no score is taken as lyrics. Where several tracks could be the melody it asks which; File >
"다른 트랙 열기" changes it later. Ctrl+S writes `.json`, after the first time to the same file, and asks first where something else changed that file; `.ustx`, `.toki.yaml`,
`.mid` (with lyrics) and `.wav` are in the menu, and `.m4a` where the browser encodes AAC (Chrome and Edge on Windows
and macOS). A format that cannot hold something says so.
`logo.svg` is the official mark of Hinase Toki.

It needs WebAssembly JSPI: Chrome or Edge on a computer, with about 1.7 GB of memory free.

The voice is CC BY-NC-SA 4.0: not for commercial use, and what is published with it names "Hinase Toki".

## Not there

Several tracks or parts, a tempo that glides (a file's many small steps are kept as they are). The page carries patches the package should take over: `_rough._stft` on 32-bit wasm, a browser session
factory, and in `.ustx` files whole-number curve values (OpenUtau cannot open others), YAML 1.2 words (`no`), single
phoneme overrides, phoneme hints, overlapping notes and rounding that adds up.

## Time

A project has one `tempo` and one `sig` from its start and, only where they change, `tempos: [[beat, BPM], ...]` and
`sigs: [[bar, beats, unit], ...]` (bars from 0). Notes, curves and changes stand on beats; `secs` and `beatsAt` in
`app.js` are the only way from beats to seconds and back, and take the project or a take with the tempo it was sung at.
