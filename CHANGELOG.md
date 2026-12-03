# Changelog

All notable changes are listed here ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/), [SemVer](https://semver.org/)).

## [Unreleased]

### Changed
- Sound: with exports whose graphs take their noise as an input (toki.json `noise_inputs`, HF tag `v14.0-n1`), a
  phrase's noise comes from (seed, phrase, graph), so a take no longer depends on what was sung before it in the
  process. The same seed sings differently from before. `tools/noise_inputs.py` rewrites an export.

### Added
- `hinase_toki.load`, `Voice.sing`, `Score`, `Note`, `SingOptions`, `Song`: sing a score with a local export folder or a voice from Hugging Face.
- `toki sing`, `toki voices`, `toki download`.
- `hinase_toki.song`: song making (harmony, band, mix, master, the whole cover pipeline, `song.yaml`), `toki song`, `toki score`; the note-scoring aligner runs in numpy (weights: HinaseToki/toki-aligner).
