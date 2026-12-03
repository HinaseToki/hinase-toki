# Changelog

All notable changes are listed here ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/), [SemVer](https://semver.org/)).

## [Unreleased]

### Added
- `hinase_toki.load`, `Voice.sing`, `Score`, `Note`, `SingOptions`, `Song`: sing a score with a local export folder or a voice from Hugging Face.
- `toki sing`, `toki voices`, `toki download`.
- `hinase_toki.song`: song making (harmony, band, mix, master, the whole cover pipeline, `song.yaml`), `toki song`, `toki score`; the note-scoring aligner runs in numpy (weights: HinaseToki/toki-aligner).
