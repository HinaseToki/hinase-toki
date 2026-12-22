# Contributing

## Checks

    pytest
    ruff check . && ruff format --check .
    mypy
    python tools/forbidden.py .

`pytest` needs no voice: the graphs are stand-ins (`tests/fakes.py`, `tests/song/song_fakes.py`) and the scores are
made up. Never put another person's song, score or recording into the repository, not even as a test fixture.

## Snapshots

`tests/snapshots/` keeps what the engine decides and writes, with no model: the performance of a made-up song in
every manner, the plan, what the acoustic graph is given by a voice flagged as Toki 1.5 and one flagged as Toki
1.6, and the bytes `Score.save` and `openutau.bake` write. A change under the voice fails there, case by case. If
the change is meant, write them again and commit the new files with it:

    TOKI_SNAPSHOTS=update pytest tests/snapshots

A known loss (something a file cannot carry yet) is a test marked `xfail(strict=True)` with the reason: the fix
makes it pass, and the mark goes with the fix.

## Sound changes

A change that makes a take sound different (the same score, voice, feel and seed giving other samples) is listed
in the CHANGELOG under **Sound changes**, with what moved and how to get the old sound back. The defaults of
`toki sing`, `toki render` and `toki bake` change only in a release that says so at the top of its entry.

- The goldens (`tests/golden/*.sha256`, `tests/test_golden.py`, the voice alone) and the snapshots of what is sung
  (`perform_*`, `plan`, `conditions_*`) change only in a pull request that says **Sound: yes**, which of them
  changed, and why.
- A pull request that says **Sound: no** leaves those as they were. The snapshots of written files (`save.*`,
  `bake_*`) change only with a change to that file format, said in the pull request and the CHANGELOG.
- What a voice from Hugging Face sings is pinned per platform and onnxruntime (`tests/golden/hub/`), checked with
  `TOKI_HUB_GOLDEN=1 pytest tests/test_hub_golden.py`; `python tools/pin_voice.py --voice NAME --write` records
  this platform's hashes.

## Ways of singing

A change to how a manner sounds is measured before it is believed: `python tools/style_bench.py NAME --voice VOICE`
sings the bench score plain and styled with the same seed and says what moved, against thresholds that count the
voice's own noise ([docs/style-meter.md](docs/style-meter.md)). A measure added to the meter
(`hinase_toki._measure`) first reads back a value planted in a made-up signal (`tests/test_measure.py`).
