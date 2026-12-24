# Checks of Toki Studio (docs/studio)

They open the page in Chromium with real mouse and keyboard input. `node` and `playwright` are all they need.

- `node tests/studio/run.js`: every check of the editor, about a minute. `fake.js` stands in for the engine: a sine for
  each phrase, no download. `run.js curves lyrics` runs the files with these words in their names.
- `node tests/studio/voice.js`, then `node tests/studio/real.js`: the page with the real engine and voice.
- `python tests/studio/files.py`: the readers and writers inside `engine.mjs`, natively, on small made-up files, whole and
  damaged (needs `pip install hinase-toki==17.4`). So does `35_sound.js`, one of `run.js`'s: it is skipped where the package is not installed.
