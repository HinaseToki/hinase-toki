# Changelog

All notable changes are listed here ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/), [SemVer](https://semver.org/)).

## [Unreleased]

## [15.0] - 2026-12-05

A new default voice (workshop v15.0).

### Changed
- `latest` is Toki 1.5 (`toki-1.5`, internal `jadur1x`): Toki 1.4 with its phoneme lengths learned again from
  GTSinger's Japanese singers. In a listening test (3 seeds) Whisper got 0.286 of the letters wrong against Toki 1.4's
  0.313; misheard r, h and z 36 % (41 %). Timbre, melody and curves are Toki 1.4's. `toki-1.4` stays available.
- A written `.ustx` names the new default voice's OpenUtau voicebank, `HinaseToki_1.5`.

## [14.3.1] - 2026-12-03

### Fixed
- しぇ and じぇ are sung (and written to a .ustx) as `sh e` / `j e`; the dictionary's own small vowels had made them
  `sh i e`.

## [14.3] - 2026-12-03

OpenUtau projects. The package follows the workshop's numbers again (workshop v14.3).

### Fixed
- A written `.ustx` names its singer (the default voice's OpenUtau voicebank, `HinaseToki_1.4`), the DiffSinger
  renderer and the Japanese phonemizer, so OpenUtau sings it as it opens; a .ustx read and saved again keeps its own
  singer and phonemizer.
- A written `.ustx` sings every note in OpenUtau: lyrics the voicebank's dictionary has no entry for (っ, ー, two
  morae on one note) are written as Toki's phonemes (`k a cl`) and read back as phonemes.
- A lone small vowel (しぇ, いぇ, うォ) is sung as that vowel instead of stopping the song.
- The bundled Japanese dictionary is toki-1.4's: it no longer reads いぇ, うぃ, うぇ, うぉ, しぇ, じぇ as phonemes
  (`ye`, `wi`, `we`, `wo`) the voice does not have.

## [14.2.2] - 2026-12-03

First release on PyPI (the v14.2.1 tag stopped at the API check and was never published).

### Fixed
- `hinase_toki.song.band_mix.CHORD_SHAPES` is importable again (moved when the file was split).
- Song making without ffmpeg: the mix stays a WAV (with a warning) instead of failing at the MP3; WAV bands read
  without ffmpeg.
- Windows: text files read and written as UTF-8; cached arrays closed before they are replaced.
- `song.yaml`: `listen: {enabled: ...}` and `harmony: {enabled: ...}` (YAML read a bare `on:` key as `true`); `on`
  is still accepted.

### Changed
- `hinase_toki.song` is type-checked; files over 400 lines split (no change in sound).

## [14.2] - 2026-12-03

First release; the voice is Toki 1.4 (HinaseToki/toki-1.4).

### Changed
- Sound: with exports whose graphs take their noise as an input (toki.json `noise_inputs`, HF tag `v14.0-n1`), a
  phrase's noise comes from (seed, phrase, graph), so a take no longer depends on what was sung before it in the
  process. The same seed sings differently from before. `hinase_toki.export` rewrites an export.

### Added
- Files: tempo maps (`Score(tempo=[(beat, bpm), ...])`, `tempo: 140 at 32` in .txt), `.toki.yaml` projects
  (lossless), OpenUtau `.ustx` read/write (PITD/DYN/BREC/VOIC/GENC/VELC curves), `Score.from_midi(..., lyrics=)`,
  `toki render project.ustx|.toki.yaml`.
- Editing: note `phonemes` and `ph_len`, `vel`, `expr`, `vib_rate`, `vib_delay`, `vib_in`, `vib_out`, `port`; `Curve`
  lanes over the song (`Score.curves`: pitch, dynamics, breathiness, voicing, gender, velocity, expr), applied after
  the engine's shaping; `Score.phrase_seeds`; `Voice.info.controls` lists what a voice takes.
- Step by step: `Voice.plan` -> edit `Plan` / `PhrasePlan` (durations, pitch, curves) -> `Voice.replan` (keep pitch or
  durations; masked re-prediction around kept frames) -> `Voice.render`; `Voice.acoustic`, `Voice.vocode`;
  `Voice.retake(song, phrase=... | at=(a, b))` keeps every other sample and the song's level.
- `hinase_toki.load`, `Voice.sing`, `Score`, `Note`, `SingOptions`, `Song`: sing a score with a local export folder or a voice from Hugging Face.
- `toki sing`, `toki voices`, `toki download`.
- `hinase_toki.song`: song making (harmony, band, mix, master, the whole cover pipeline, `song.yaml`), `toki song`, `toki score`; the note-scoring aligner runs in numpy (weights: HinaseToki/toki-aligner).
