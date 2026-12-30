# Changelog

All notable changes are listed here ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/), [SemVer](https://semver.org/)).

## [Unreleased]

## [17.6] - 2026-12-30

17.5 was not tagged and never on PyPI: coming from 17.4, this release also brings what 17.5 lists below, above all
**the OpenUtau voicebank of Toki 1.6** (`toki voicebank`).

**A line's first consonant is heard whole, and the voice leaves a note on that note's pitch.** Both were found by
holding the engine against DiffSinger's own code and OpenUtau's. The notes themselves stay as they were: on a test song in
`exact` with Toki 1.6 no vowel moved by more than 6 cents or 0.2 dB.

**What Toki writes for OpenUtau sings there as it should**: checked against OpenUtau itself, its own loader, Japanese
phonemizer and DiffSinger renderer (December 2026) run on the files Toki writes. A `.ustx` or `.ust` that was read wrong
is read as OpenUtau reads it, and sounds different where it was.

### Sound changes
In every way of singing (there is no switch for the old sound: 17.4 sings it):
- **The first consonant of a line that starts without a breath** (`breaths: none`, which `toki cover` writes; `few`,
  `score`, and a long line cut at a rest) was cut: a consonant is sung before the beat, and all but its last 40 ms were
  silenced. す lost 0.11 of its 0.15 s, し two thirds of its energy, つ half. It is whole now. Lines that start with a
  breath sing as before.
- **A rest inside a line**: the pitch model was told the whole rest at the pitch of the note after it, so the voice
  left a note for the next one's pitch: 11 semitones up in the rest between a C4 and a C5. It is now told what it was
  trained on and what OpenUtau tells it, the nearest note: the first half of the rest is the note before, the second
  the note after. Lines with no rest inside sing as before.
- **The vibrato of a line's last note keeps its lower half** (outside `exact`). `hold` 0, which the voices ask for,
  took every dip under the note for a fall and pressed it flat: a vibrato of +-0.5 semitones was +0.5 / -0.13.
- **A long note held level** (`flat`; the rule `flat_long`, notes of 1 s or more) is joined to its start and its end
  over 70 ms. It stepped there, by up to 0.8 semitones between two frames where the voice sagged most.
- **`port`** starts on the note before. It was added to the voice's own way up and started past it, 3.5 semitones
  under the lower note of a fifth.
- `toki sing --quiet-rests` keeps 0.18 s before a note, not 0.15, and the audit no longer takes such a consonant for
  a leak (`toki check`, `refine`, which would have sung the line again).

In finished songs (`toki song`, `toki cover`), and in `toki sing --follow` where a reference vocal is named:
- **A note that stops dead is eased where it is.** The step ran ahead of the song by 2.3 ms a second, so from about a minute
  on it leaned the wrong place: at 4 minutes the 0.2 s from 0.55 s after the stop, often the start of the next note, up
  to 14 dB down.
- **A reference vocal that is not at 44.1 kHz is followed.** It was read as if it were, matched nothing and was left out.
- **A reference vocal is placed where most of it lies on the score.** The place was chosen by the share of what
  overlapped, so notes with rests between them were placed up to 0.4 s off, and a song sung twice through once a whole
  round late: its scoops were then missed or written on other notes. The way up from a lower note the voice sings on
  from is no longer written as a scoop. `--follow` places and reads its recording the same way.
- **Breaths from the takes stop before the next note's consonant** (`assemble: {post: ...}` with `breaths`, the default
  of `toki song`): 0.16 s before a note that starts on a hiss (s, sh, ts, h ...), 0.08 s before any other consonant. They
  ran to 15 ms before the note, over the consonant, with the other take's own in them. A short rest before such a note
  gets no breath.
- **The second voice.** A phrase of it that goes over C6 is an octave lower all through, one mostly under C3 an octave
  higher: single notes jumped an octave inside a line. With `fit` (the default), a note the band does not play while it
  plays the one a semitone away goes to the nearest one the band does play, a minor third to a major sixth under the
  lead; that happened where a song changes key. Without a band, or with `steps`, the notes are chosen as before.
- **Curves are kept.** `toki cover` of a score with curves (a `.toki.yaml`, a `.ustx`) dropped them without a word. Its
  dynamics and breathiness are now the notes' own `dyn` and `br`, and the other curves, which a `.txt` cannot hold,
  are named. Without `--feel` the cover is sung in `exact` as before, those levels on top; a score whose notes carry
  an expression of their own is still sung as written.
- **A stem's note without length ends** (`band: {source: stems}`): it sounded on to the end of the song.
- **The band is brought down only for a clarity that was measured**: a song with under 0.4 s of singing on end lost 6 dB
  of band for nothing. The report says "not measured".

### Added
- `toki bake` for the voice's own voicebank (`--singer HinaseToki_1.6` with Toki 1.6) writes the tension the score asks
  for, a note's `ten` and a tension curve, as TENC. It was in the report's `dropped`, as something OpenUtau has no
  place for. `tension_cut_short` in the report says where TENC's 5 logit are too few.
- `cents` on a note is written to a `.ustx` as OpenUtau's tuning, and read from it.
- A warning when a song starts on its first consonant: it is sung before the beat, so before the file starts, and was
  cut without a word. A rest before the first note keeps it.

### Fixed
In song making:
- `toki cover`: a second voice whose file has another tempo than the lead's is in time with it. Its beats were sung at the
  lead's tempo (at 60 under a lead at 120: twice too fast).
- `toki score midi`: a score from a MIDI keeps the MIDI's time. Gaps too short to write as a rest (0.01 beat) were
  dropped and lengths cut to three digits, so the voice ran ahead: 3.2 beats over 400 sixteenths with 4 ticks between
  them. Such a gap is now sung through.
- A pitch struck again on the tick it ends on (note_on written before note_off) is two notes in the melody, the band's
  chords, layers and piano arrangements. Both were lost, or had no length; `Score.from_midi` read them.
- A MIDI with every instrument on one track (`melody_track` counts its channels): its sections, chords and the guitars and
  bass filled in for `stems` are read by channel. The whole track counted as drums, so the whole song was a chorus.
- Sections and drum bars follow `beats_per_bar`: with 3.5 a chorus was placed 5 s early after 20 bars, with 3 it ended a
  bar late.
- A MIDI whose first tempo comes after its start is at 120 BPM until then for the band's layers too.
- `toki song`'s report counts the levels of a reference vocal that were written. It named all it had read, though with
  `style: {push: false}` (the default) none is used.
- `mix.mix` and the mix toward a profile take a sound under 2 seconds.
- `toki score ust` reads every score the engine reads: breaths (`AP`), `tempo:120`, a byte order mark.
- A lyric problem is named by its own line in a score with a `signature:` line, a byte order mark or `tempo:120`.
- `toki score melody` holds a long vowel (ー) in words. It wrote a rest.

In files for OpenUtau and from it:
- **`toki voicebank`: しゃ, しゅ, しょ, ゔ, ゔぁ, うぃ, うぇ, いぇ, くぁ and others were not sung** ("Unrecognized phoneme").
  OpenUtau looks a kana lyric up in romaji (`sha`), which the bank's dictionary did not have. **Make the zip again** if
  you made one with 17.5; the published `HinaseToki_1.5` always had しゃ, しゅ, しょ and ゔ.
- **`toki bake`: a blip at every change of pitch.** Up to 5 ticks before a note OpenUtau's pitch was already on the new
  note while the baked curve still counted on the old one: for about 10 ms the pitch was off by the whole interval.
  Bake the project again.
- A note sung with more phonemes than its lyric has (`か` as `k a cl`, `あ` as `s a`) lost the rest in OpenUtau, in a
  saved and a baked `.ustx`. It is written with the phonemes as its lyric. A phoneme override left at an index its lyric
  has no phoneme at is not sung any more: OpenUtau does not sing it either.
- Dynamics of -24 dB and less in a saved or baked `.ustx` muted the note: OpenUtau takes DYN's lowest value for silence.
  Only -40 dB and less is written so now, and a DYN of -240 is read as silence, not as -24 dB.
- Pitch drawn in OpenUtau over the end of the note before was read from the wrong note: a slide up into a note came
  from below the note before. Bends of two notes that lie over each other are added.
- Lyrics OpenUtau sings and Toki refused in a `.ustx`: a phonetic hint (`か[s a]`, `[k a]`), romaji (`ka`), and `+2`.
- A note's tuning and a vibrato's drift in a `.ustx` were dropped without a word. A vibrato's shift still is left out,
  now with a warning.
- A scoop in a `.ust` was no scoop in OpenUtau where the note touches the one before (there it moves a note's first pitch
  point onto that note). It is written as a point of its own, and read back; a scoop written before is still read.
- A `.ust` with `Delta` and `Duration` (UST 2.0) is read with them, and `?き` and `!k u` as OpenUtau reads them.
- A vibrato outside OpenUtau's range (5 to 200 cents, a period of 5 to 500 ms) is clipped with a warning when a `.ustx` is
  saved, and one below 0, which OpenUtau made 5 cents deep, is written half a cycle on.

### Changed
- `judge.clarity` gives None where nothing could be measured, and so does `mix.mix_clear`. It was 0.

## [17.5] - 2026-12-24

**Toki 1.6 sings in OpenUtau**: `toki voicebank` makes its voicebank from the voice, on your computer.

No sound changes: every score 17.4 could sing sings the same.

### Added
- **An OpenUtau voicebank of Toki 1.6** (`toki voicebank toki-1.6 -o HinaseToki_1.6.zip`, `hinase_toki.openutau.bank`;
  extra `[export]`; docs/voices.md): made from the voice on your computer, with its tension, which has networks of its
  own and is joined to the one graph OpenUtau asks for every curve. Its dictionary has borrowed syllables (じぇ, つぇ,
  ふゅ ...) and the spellings of UTAU's VCV banks.
- `toki bake --singer NAME` (`openutau.bake`, `bake_part`: `singer=`): the OpenUtau singer the project names.
- ゃ, ゅ and ょ after any consonant: ふゅ, ゔゅ, ぢゃ had no reading.

### Fixed
- A `.ustx` made for a VCV or CVVC voice is read as its `.ust` always was: `- か` and `a か` are か, `a R` a rest. Its
  lyrics had no reading before.

## [17.4] - 2026-12-23

**The default way of singing has changed**: `toki sing`, `toki cover`, `toki song` and `Voice.sing` now sing in the new
style `exact` when none is named. `--feel auto` (`feel: auto`, `feel="auto"`) is what they did before.

### Sound changes
- Where no `feel` is given, a score is sung with `exact` and no longer in a manner chosen from the song: notes on the
  beat, straight steps from pitch to pitch, every syllable voiced. To get the old sound back: `--feel auto` in `toki
  sing` and `toki cover`, `feel: auto` in `song.yaml`, `feel="auto"` in Python. As before, a score that carries its own
  expression is sung as written, a `.feel.yaml` file sings what it says, and `toki bake` writes the voice alone.
- `toki bake --set ...` without `--feel` bakes `exact`, too.
- `--devoice-top 0` now does what it says (see Fixed). Nothing is autotuned unless it is asked for.

### Added
- **Autotune** (`hinase_toki.tune`, docs/autotune.md; numpy only): `toki tune vocal.wav -o tuned.wav` puts the notes
  of any recording of one voice right, a person's or Toki's: onto a score (`--score`, in any octave, its place in the
  recording found with `--offset auto`) or onto a key (`--key Dm`; without one, the key the recording fits best).
  `--mode natural` (default) moves each note and keeps its slides and vibrato, `pop` is quicker and keeps half the
  vibrato, `hard` is the robotic effect; `--amount`, `--speed` and `--vibrato` set each by itself. The voice's colour
  stays (each period is moved as it was sung), and breath, consonants without a pitch and notes already in tune are
  the same samples. A note sung more than 3.5 semitones from the one meant is left, and counted in the report.
- **A ninth way of singing, `exact`** (`--feel exact`; docs/performance.md, "Exact"): the line as it is written, not as a
  person would bend it. Notes start on the beat, the pitch steps from note to note without a slide or a vibrato, every
  syllable is voiced, held vowels keep their level and r, n and m are a light tap. It was set by listening on one song
  with Toki 1.6. `auto` never chooses it. A note may ask for it alone (`exact`, 0..1).
- `toki sing --tune [natural|pop|hard]`: the take autotuned onto its own score.

### Fixed
- `--devoice-top 0` (and `rules={"devoice_top": 0}`) keeps every short syllable voiced. The 0 was read as "off", which
  whispers them at any pitch: the opposite.

## [17.3] - 2026-12-23

17.2 is on GitHub but was never on PyPI (a release candidate of NumPy that a development tool pulled in stopped its
checks): coming from 17.0, this release also brings what 17.2 and 17.1 list below, above all **the new default
voice, Toki 1.6** (`--voice toki-1.5` keeps the old one).

**Eight ways of singing as full styles, only when asked for** (`--feel shout@2`): set by measurement, not yet by ear.

Apart from what Sound changes lists below (`toki song` and `toki cover`; a voice that takes tension, Toki 1.6),
no sound changes: with `toki sing`, `toki render` and `toki bake` on Toki 1.5 every score sings as in 17.2.

### Added
- Revision 2 of the performance: a manner sung as a full style, only when asked for with `@2` (`--feel shout@2`,
  `--feel husky:0.5@2`, `rev: 2` in a feel file, `Feel(rev=2)`), for lead, sweet, bright, rock, shout, close, clear
  and husky. A style (`hinase_toki.styles`) says what the voice is told on each note, the tone, how it follows the
  level, the level's range, the gestures, their share of the notes, the timing and the rough voice; `style:` in a
  feel file lays your own values over it. What it writes stays inside `styles.limits()` and the curves' trained
  range; what a score holds wins. **Its numbers were set by measurement on Toki 1.5 and Toki 1.6, not by ear:
  nobody has listened to them yet** (docs/style-meter.md, "What the styles read", with what is not met). Without `@2` nothing changes: the default is revision 1, value for value.
  The phrase is then finished in the order tone, consonants, level, the level measured again after it is moved.
  A feel file's `engine:` line also holds the elements, sections and rough voice you had set, so a file written
  with them is read back with the engine's lines still the engine's.
  In a style the score rules (a devoiced す, `center` and `flat` on long notes) go by the length a note is written
  with, so the seed's few ms no longer decide them.
  A performed score saved as a `.toki.yaml` keeps the voice's options its style asked for (`style_options`), and
  `retake(score=, feel="shout@2")` sings its phrase with them, from where the style starts it, with its fades and swells.
  It also keeps the length a note is written with where the style moved its start (`written`; a `.txt` too, and so
  `toki song` and `toki cover`), so the score rules find the same notes when it is read back.
  The engine asks no note for more than 1 dB over its part's level (over 0 where the part lies under it; the `dyn`
  you write on a note is asked as written), so that one high
  note no longer has the ceiling turn the whole song down (by up to 3 dB on the meter's bench); a styled song is
  held under the ceiling between its samples too; and after a phrase's last vowel the level only falls
  (`_curves.let_go`: a breath let out into the rest is sound where nothing is sung), and a long, high last note that
  the voice sings on for a quarter second into the rest ends where it is written to.
- `toki style check SCORE --feel NAME@2`: the score sung plain and in the style, and the style's targets on the
  difference (met, missed, not measured).
- Note expression `scoop_ms` (how long a scoop takes, 160 ms where it is left out), and `keep` and `rev`, which the
  styles write (how much of the loudness the tone changes stays; the order the phrase is finished in).
- Four note expressions for the tone of the sung audio (`hinase_toki/_tone.py`; docs/performance.md, "The tone of
  a note"): `pres` (dB: the harmonics around 3 kHz; `pres_hz` moves the bell's top), `press` (dB: the first
  harmonic against the second, a pressed or a slack voice), `asp` (dB: the noise between the harmonics of a
  vowel) and `sib` (dB: the hiss of s, sh, ts, ch, z, j, f, h). Vowel keys leave every consonant as sung, a note
  stays as loud as it was sung, and a phrase that asks for none is the same samples. No manner of
  revision 1 writes them: without `@2` nothing sings differently unless a score or a feel file asks.
  `voice.info.controls` lists them; a UST names
  them as left out.
- `hinase_toki/_hn.py`: the split of a sung phrase into its harmonics and the noise between them, shared by the
  rough voices (moved from `_rough.py`, which sings the same samples) and the tone keys, with the voice's
  envelope read at its harmonics (`harmonic_envelope`), the steadiness of the pitch (`stability`), the bins
  clear of every harmonic (`noise_mask`), and a spectrum whose frames follow a pitch that moves
  (`_stft_following`): a frame on the flank of a vibrato is read so that its pitch stands still, so its harmonics
  stay as narrow as a held note's and apart from the breath between them. A frame whose pitch moves faster than
  is followed (a semitone a frame: the step to the next note) has harmonic lobes as wide as its harmonics lie
  smeared, so `pres` and `press` are all there through a note change.
- `tests/data/voice_clip.npz`: 2.6 s of Toki 1.5 singing one of the project's own test lines, with its pitch and
  phoneme frames, so that what is made from sung audio is tested on a voice and not only on a made-up tone.
- Note expression for a singer's gestures, read only where a note carries it (a score without these keys sings
  the same samples): `kobushi` and `kobushi_n` (quick turns, cents and how many), `flip` (a break upward at the
  note's end, or an entry from above), `ovs` (an overshoot after a leap), `drop` and `drop_ms` (a fall at the
  note's end); the vibrato's shape `vib_grow`, `vib_ramp` (depth and rate at the note's end, as factors) and
  `vib_at` (where in the note it starts); the level's shape `lvib` (the level moves with the note's own vibrato,
  dB) and `on` (a soft onset from -6 dB at a line's start, ms); `rough_len` (rough over the note's first seconds
  only). The pitch keys are in the pitch line and `lvib` and `on` in the dynamics, so `toki bake` writes them as
  PITD and DYN. `on` can be written bare (`on: 40`) in a `.toki.yaml`, a feel file's note line and a `song.yaml`:
  a mapping key written exactly so is the word there, not YAML's true (`yes:`, `true:` and `1:` are refused as
  before). The sizes and times are first settings, measured on synthetic curves and the test suite's
  stand-in voice only: not yet rendered with a real voice or heard. The manners of
  revision 1 do not write these keys; the styles (`@2`) write some of them.
  docs/performance.md lists them.
- A meter for ways of singing, with no change to how anything is sung (docs/style-meter.md). `hinase_toki._measure`
  (numpy only, no model) measures a take note by note beside the pitch that was asked, and a styled take against the
  plain take of the same score and seed: presence, harmonic and noise level by band, H1-H2, H1-A3,
  harmonics-to-noise ratio, cepstral peak prominence, attack and release, the notes' level spread and how they
  follow what was asked, loudness, vibrato (rate, extent, start, the level's swing), scoops, how much of an asked
  gesture was sung, the formant shift, onsets, leaks, clicks and whether a note at A5 or above stands on its pitch.
  Every measure reads back a value planted in a made-up signal (tests/test_measure.py).
  How noisy a take is is read against its own level (`noise_rel`), a rise from the area it leaves open and not from
  where 90 % is first touched, and a note whispered on purpose is no part of the pitch or of the levels' spread.
  The style bench and `toki style check` read every target of the styles by the same code (`release_fade`, `am_x`,
  the drop at a line's end, and `crest_mix` with the [song] extra).
- `tools/style_bench.py`: sings a score plain and styled with the same seed and gives every target a status (met,
  at_bound, guard, below_noise, missed); `--mix` measures after the mix's voice chain, `--identify` asks whether
  styles can be told apart, `--calibrate` makes the calibration's renders one at a time, `--offline` and `--ablate`
  check tilt and the shout kind. Two bench scores (tests/data/bench_a.toki.yaml, bench_b.toki.yaml).
  Its calibration on Toki 1.5 and 1.6 is in docs/data: how much each measure moves by chance, and what one step of
  each input changes (`gen` moves neither voice's formants; tension is Toki 1.6's strongest tone control).
- `tools/style_listen.py`: a blind listening page a way of singing (plain and styled as A and B), and the verdict
  from the saved answers.
- **`toki check --ear`: are the words understood?** A speech recogniser (faster-whisper, `medium` unless another
  model is named; `pip install "hinase-toki[listen]"`, which now also brings pykakasi) writes down each line of the
  take, and the letters it gets wrong are counted against the score's lyrics as they sound (hiragana, particles as
  sung), as the voice's own evaluation counts them: the CER of the take and the worst lines with their times
  (`hinase_toki.song.ear`; any function from 16 kHz audio to text can stand in for the recogniser). Nothing
  changes without `--ear`. Measured on three evaluation scores sung by Toki 1.5 and 1.6 (4 CPU cores): medium
  takes about as long as the take, small 0.4 of that, large-v3-turbo 1.3; CER 0.40, 0.23, 0.32 (1.5) and 0.60,
  0.36, 0.57 (1.6, performed: see Sound changes for why 1.6 came out worse) with medium, and the same take moved by up to 0.3 between small, medium and large-v3-turbo (small
  looped on a word, large-v3-turbo wrote words never sung). A rough guide to compare takes of one song, not a
  listener.
- `SingOptions(tail=True)` (`tail:` in a `.toki.yaml`'s options or `toki.json` defaults): each phrase fades out over
  30 ms from its last sung frame and is silent after, so a voice that hums on into the rest is not heard there
  (`toki check`'s "sound in rests" after a phrase). Off by default: a take with the defaults is the same sample for
  sample; with it on, only the samples after each phrase's last sung frame change. Checked on the stand-in voice of
  the test suite, which hums through every rest (2 leaks without, 0 with); not yet on a real take, not by ear. Its
  value is true or false: anything else (a quoted "false", a number) is an error, not a fade turned on. The
  fade is made where a phrase is put into the song, so a `cache=` folder serves the same phrases with and without it.
- One warning per render when what a person wrote (a note's `br`, `voi` or `ten`, a breathiness, voicing or
  tension curve over the song) takes one of those curves on a sung vowel out of the range the voices were trained
  on (-96..-20 dB, -96..-12 dB, -4..2.5 logit) and further out than it would be there without. Each frame is held
  against the same frame without the score's own values, so what a voice predicts in its silent margins or on a
  consonant neither hides a note nor is reported, and what the performance, a score rule or the options wrote is
  never the score's: a score with none of those keys says nothing, however it is performed. The line gives the
  values on the vowels the score wrote on; a value that is no number (NaN) is said as that. Nothing is clamped: a
  score is sung as written. A phrase taken from the phrase cache (`cache=`, the default of `toki sing`) is the
  same take and is warned of like one sung, and every `retake` says what its own phrase does (the phrase cache
  of the takes of `toki cover` is another: a phrase it serves is not looked at again). Who wrote a value is known while a score is in memory (`Voice.sing`, `toki sing`,
  `toki bake`) and in a `.toki.yaml`: a note whose `br`, `voi` or `ten` the performance wrote is saved with
  `auto: [ten]` beside them, so a performance saved and sung again is as quiet as it was from memory (a value
  changed in the file is a person's once its key is taken out of that list; a score nobody performed is written
  as before; a file with `auto` is not read by 17.2 or earlier). No other format keeps the mark: a performed
  score read back from a `.txt`, `.ust` or `.ustx` is a score like any other, and what it holds counts as
  written. Sung side by side (`workers=`), the line is still one per curve and names the same first phrase: it
  is then said when all phrases are sung. `hinase_toki._limits` holds those ranges, the limits a style may write within and their
  clamp (used on every note a style writes, never on what a score holds; a style's value that is no number is left
  out, not written). The three ranges are the design's first
  values, not yet checked against a voice's training data.
- A warning for notes at C6 or above when the voice is Toki 1.5, which loses its pitch there: from `Voice.plan`
  (so `toki sing` and `toki render`), from `toki song` / `toki cover` for a song whose voice is Toki 1.5, and from
  `toki bake` with any voice, because Toki 1.5's voicebank sings the baked project (the report's `too_high`; it
  counts the sung notes, not the breaths written beside them).
- `toki bake --feel NAME[:STRENGTH]` and `--set ELEMENT=VALUE`: a performance baked (the default stays `plain`,
  byte for byte as before). `toki bake`'s report gains `dropped`: every key the score asks for that OpenUtau's
  renderer has no place for (`tilt`, `fit`, `art`, `rough`, `ten`, the tone keys (`pres`, `press`, `asp`, `sib`), a voicing
  the engine raised, a roughness or tension curve), with the notes it is on, its median and its largest size (the median of the
  sizes: a key written up on some notes and down on others does not cancel) and its unit, and says them in one line on stderr (`--quiet`: not). In Python: `openutau.bake(..., dropped=True)` and
  `bake_part(...).dropped`; without `dropped=True` the report of `bake` has the keys it had.
- `audit.guards(audio, score)`: the faults no take may have and its level as one row (sound in rests, clicks,
  breaths sung as notes, squeaks, faulted notes, samples that are no number, the noise in the rests, peak, what the
  ceiling turned it down by, LUFS); `tools/perform_report.py` prints it for every take. It reads one channel or
  two and float or whole-number samples, refuses a take with no samples or more than two channels by name, measures a take of any
  length from one sample on, and every value of the row is a finite number or None.
- `tools/bench_speed.py`: the time of everything the engine does itself in a render (all of it outside the model's
  graphs, with the steps after the vocoder also one by one), on the test suite's stand-in voice or a real one. A
  test holds the stand-in numbers under two limits (all of the engine's own time; the part outside the named
  steps), so a cost added anywhere in the render fails the suite, and tests show that it does.

### Fixed
- A saved feel file (`--explain`, `Performance.save`) holds what it left out: the note expression you wrote on a note
  line (`cents`, `br`, `drop`, ...), the recording that was followed (`follow:`), and the edges of your own sections to
  the last digit. A value of the wrong kind in a feel file is refused by file and key, not with a traceback, and two
  lines for one note give a warning (the last is used, as before).
- A feel file of a song with triplets past beat 100 could not be sung again ("no sung note starts on beat
  102.667"): its beats were written in six digits. They are written to the fourth decimal now, at both revisions.
- `toki check`: a note both whispered and made rough on purpose is no longer called off its pitch.
- `toki check` no longer calls a pitch a squeak where the note itself asks it to move there (`drop`, `fall`,
  `scoop`, `kobushi`, `flip`, `ovs`, `port`): a line's end dropped by 300 cents read as one every time. What goes
  2.5 semitones past the pitch asked still is one. `--mend` and `--refine` count squeaks the same way, so they may
  keep a phrase that they used to sing again for such a fall.
- With the song's plan at hand, neither is a leap that is on its way within 60 ms of the seam of two notes sung on
  without a rest, where the voice does what the plan says and is between the two notes.

### Sound changes
- **`toki song` and `toki cover` mix around what the performed score asks.** The voice's levelling and compression
  in the song pipeline now take `mix.intent` of the performed score (17.0 had the path, but the two commands still
  levelled around the voice's own slow level). A song sung `plain` asks nothing and is mixed as before;
  `mix: {levels: voice}` in `song.yaml` gives the 17.0 mix for any song. Measured on a 26 s test score (the same
  two lines sung soft, mid and out, the engine's default manner, 3 seeds), after the voice chain: Toki 1.5 kept
  83 % of the soft/out level contrast before and 107 % now, the level asked against the level sung r 0.36 before
  and 0.52 now (0.58 as sung); Toki 1.6 69 % and 77 %, r 0.36 and 0.50 (0.71 as sung). Clarity after the chain is
  that of the take as sung (0.966 and 0.955) where the old chain raised it a little (0.984 and 0.967). Still open:
  the compressor itself moves single notes' levels (r falls from 0.71 to 0.49 through it alone, around the score's
  levels or not), so part of the notes' dynamics is still lost in the mix.
- **Dynamics in the tone of a voice that takes tension.** The level a note is asked under the song's middle now
  lowers its tension 4 logit per dB (times `dynamics`), at most 6 under; a note asked over it keeps the voice's own
  tension (17.0: 0.65 per dB and 3.2 either way). The soft side goes to the low end of the tension Toki 1.6 was
  trained on; the loud side is not raised, because Toki 1.6 sung plain already sits near the top of it and raising
  it (4 over, tried in this round) cost words. On a test score sung soft, mid and out (3 seeds) the soft and the
  sung-out part now differ by 6.6 dB in the balance of 2-5 kHz against 0.1-1 kHz (8.2 dB with 4 over, 4.3 dB in
  17.0, 2.8 dB on Toki 1.5), with clarity, pitch, rough and faulted notes and clipping held. The level contrast
  and how the sung level follows the asked one depend on the seed (seeds 1-3: 8.13 dB against 8.23 with 4 over;
  seeds 4-5: 6.73 against 7.58; seed 4's follow r 0.593 against 0.786). A voice may set its own mapping in `toki.json`
  (`"tension": {..., "per_db": 4, "over": 0, "under": 6}`, each key optional; the constants `perform.TENSION`,
  `TENSION_MOST` (now 0) and the new `TENSION_UNDER` otherwise). A voice without tension (Toki 1.5) sings the same
  samples as before. Not checked by ear. Heard by a recogniser (`toki check --ear`'s method; eval_mix, eval_fast,
  eval_sokuon, 10 seeds; mean CER with medium / large-v3-turbo): Toki 1.6 plain 0.318 / 0.364, performed with 4
  over 0.375 / 0.371, performed now 0.358 / 0.360. Against 4 over this is a small real gain (medium 0.017
  ±0.007 better, on 8 of 10 seeds; turbo 0.011 ±0.007, 7 of 10), but it does not remove 1.6's loss from performing
  on medium: performed minus plain +0.040 ±0.023 over the three scores, worse on 8 of 10 seeds (eval_mix +0.035,
  eval_fast 0.000, eval_sokuon +0.086). Turbo hears no loss only in that mean (-0.004 ±0.021); on eval_mix it is
  +0.050 worse, offset by eval_fast and eval_sokuon (docs/performance.md).
- **Tension is a line's, limited in how fast it moves, and the engine's `ten` never takes it out of the trained range** (a voice
  that takes tension, Toki 1.6; this changes the bullet above, which was measured with each note's own value).
  Every note of a line now gets the mean of the line's `ten` (weighted by the notes' seconds; a line through two
  parts of the song: each part's mean); between neighbouring notes it differs by at most 8 logit per second
  (`perform.TENSION_SLEW`, a voice's `"tension": {"slew": ...}`; 0 or `null`: each note's own value as before);
  and the `ten` the engine wrote never takes the tension sung out of the range the voice was trained on
  (`"tension": {"range": [low, high]}`, -4.0 to 2.5 where a voice with a tension predictor names none; `null`: no
  range). A `ten` a person wrote is not held to it: it is sung as written and warned about once per render, as
  the entry under Added says (the range is written in one place, `_limits.TRAINED`; a voice's own `"range"` is
  what its warning holds a score against). A note whose `ten` a person wrote, in the score or on the note's line
  of a feel file, keeps it and is no part of the mean or the limit. The limit counts the notes' starts as
  written: by the starts as sung (some notes start a little late) one pair of a 758-note cover came to 8.25 logit
  per second. On a song with one part the mean makes `ten` nearly one offset: the evaluation scores are sung 1.0
  to 2.8 logit less tense on every note, and the notes of a line no longer differ in `ten`. `toki song` and
  `toki cover` sing from a `.txt`, which keeps no mark of who wrote a value: where every `ten` of the performed
  score is the engine's they tell their takes so (`sing-exact --engine-ten`) and the range holds as in
  `toki sing`; with one `ten` of a person's in the song, all of its `ten` are sung as written. `per_db`, `over`,
  `under` and `slew` are numbers, 0 or more (anything else: `NotAVoice` from a `toki.json`, `ValueError` from
  `perform(tension=...)`, by name; a `range` of things that are no numbers: `NotAVoice`). Before, on a fast line (eval_fast, seeds 1-6) neighbouring notes differed by a median of 4.6 logit, up
  to 6.0 and 35 logit per second, and the tension sung went down to -9.2 (-10.6 on eval_sokuon); now, on the three evaluation scores, neighbours in
  a line do not differ, lines differ by up to 1.5 over a rest and 2.1 logit per second at most, and no frame is
  under -4.0 that is not there with the voice sung plain. **Not fixed:** the predictor's own curve with the bias
  leaves the range by itself (sung plain 28 to 42 % of the frames are over 2.5, 2 to 5 % under -4.0, lowest -7.8,
  highest 8.1), and that curve is sung as it is. Cost, measured: the soft/out balance contrast is 6.47 dB against
  6.60 (seeds 1-3); the recognisers hear no clear change on medium and large-v3-turbo leans worse (10 seeds,
  paired against the engine before: medium -0.010 ±0.008, better on 6 seeds and worse on 3; large-v3-turbo
  +0.016 ±0.013, worse on 7 and better on 3; two fresh seeds, 11 and 12, did not repeat medium's lean: +0.015
  and +0.028, turbo +0.081 and -0.014; over the 12 seeds about -0.005 and +0.019), so
  Toki 1.6's loss from performing on medium stays. Taking the mean of the levels asked instead (a line at the
  song's middle then gets no `ten`) gave 7.40 dB but turbo heard it worse by 0.065 ±0.019 (5 of 6 seeds), so it
  was not taken. Not judged by ear. The snapshots of the performance for such a voice (`perform_*.json`: only
  `ten` moved; `conditions_toki-1.6.json`: only the tension fed) and the pin of Toki 1.6 performed
  (`tests/golden/hub/toki-1.6.json`) were written again for this and for the bullet above; Toki 1.5's snapshots and
  pins are as they were, and Toki 1.6 sung plain is the same samples (docs/performance.md, docs/voices.md).
- **`toki song` and `toki cover` perform for the song's voice, as `toki sing` does.** Until now they performed
  the score without asking the voice what it takes, so no note got `ten` (tension) or `gen`; now a voice that takes
  them gets them (and its own `toki.json` tension mapping). **Covers made with these commands sound different
  from 17.2 for that reason**: on Toki 1.6 the dynamics move tension, and on Toki 1.5 and 1.6 a louder note's
  formants go a little up (`gen`). A voice that cannot be found where the song is prepared is performed as before.

## [17.2] - 2026-12-22

17.1 was not published on its own: coming from 17.0, this release also brings what 17.1 lists below, above all
**the new default voice, Toki 1.6** (`--voice toki-1.5` keeps the old one).

**OpenUtau and UTAU files are read and written as OpenUtau means them.** Projects of several tracks, a UST writer,
and a round of fixes to every score format (see Fixed). A `.ustx` or `.ust` that was read wrongly before can sing
differently now (see Sound changes).

**One breath policy.** Where the voice breathes is one setting, `breaths`: `auto` (before each phrase and in its
rests of 0.25 s or more: what the engine always did, and the default of `toki sing`, `toki render` and `toki bake`),
`few` (only in rests of 0.6 s or more), `none` (no breaths; a breath the score writes is a rest) or `score` (only
the breaths the score writes, `AP`, as long as written). A take with the defaults is the same sample for sample.

Apart from new covers and the fixes listed under Sound changes, below, no sound changes: every score sings as in
17.1, except a `.ustx` with a TENC curve, overlapping notes or parts, or a first track without notes (see
Changed); bakes with the defaults are byte for byte as before. (A slice of a score that has curves now sings them,
as the whole score does; before, the slice lost them.)

### Added
- `SingOptions(breaths=...)` (and `breaths:` in a `.toki.yaml`'s options or `toki.json` defaults), honoured where
  the engine makes its phrases (`plan`, `render`, `retake`, `toki song`'s takes, and where `toki song` numbers
  them for retakes, `--jobs` and `high_phrases`). `OFF` (or `null` in the defaults) is `none`.
- `--breaths auto|few|none|score` on `toki bake` (`--breaths none` writes no AP notes) and `toki cover`;
  `voice: {breaths: ...}` in `song.yaml`; `toki sing-exact --breaths`.
- `song.yaml` `assemble.post` takes a list of the post pass's steps (`[splice, attacks, booth]`: all but the
  breaths it adds from the takes); `true` and `false` as before.
- `Score.same(other)`: the notes, tempo, curves, phrase seeds and meta compared (`==` compares notes and tempo).
- A snapshot suite that needs no model (`tests/snapshots/`): the performance of a made-up song in every manner
  and auto with two seeds, the plan, what the acoustic graph is given by a voice flagged as Toki 1.5 and one flagged
  as Toki 1.6, and the bytes of `Score.save` (.txt, .toki.yaml, .ustx) and `openutau.bake` (one bake with wide
  gender, breath and voicing lanes, so that a change of their scale is caught). `TOKI_SNAPSHOTS=update pytest tests/snapshots` writes them again.
- `tools/pin_voice.py`: the sha256 of what a voice from Hugging Face sings, pinned per platform and onnxruntime
  (`tests/golden/hub/`), checked with `TOKI_HUB_GOLDEN=1`. Toki 1.5 and Toki 1.6 are pinned for Linux x86-64 with
  onnxruntime 1.32.0.
- CONTRIBUTING.md: the checks, the snapshots, and the rule for sound changes.
- `hinase_toki.openutau.Project`: an OpenUtau project of several tracks, each with its volume, pan, mute and
  solo; voice parts placed by tick; wave parts (a backing). `offset` (the backing's time of the score's start)
  moves the voice parts, because OpenUtau does not skip the start of a wave part's audio: 1.25 s at 120 BPM puts
  them at tick 1200 and the backing at 0; a negative offset places the backing at that time of the score,
  through its tempo map. `Project.load` reads every track and part of a `.ustx` (`offset=`: the lead-in it was
  made with, so that more baked parts line up with it).
- `openutau.bake_part()`: a baked voice part to place in a project (its `report` is what `bake` returns).
  `openutau.bake()` writes a project of one such part, byte for byte as before.
- `Score.load(path, track=n)` reads any track of a `.ustx`.
- A `tension` curve lane (logit, added to the tension a voice that takes it sings), read from and written to a
  `.ustx` as TENC (100 = 5 logit, as OpenUtau's DiffSinger renderer adds it).
- `Score.save("song.ust")` writes a UTAU score: cp932 (UTF-8 with `Charset=UTF-8` when a lyric needs it), 480
  ticks a beat, tempo changes, and a note's dyn, vel, vibrato, scoop/fall/port and gen/br as Intensity, Velocity,
  VBR, PBS/PBW/PBY and the g and B flags. It warns of what a UST has no place for.
  `Score.from_ust(path, expression=True)` reads those fields back (off by default: a voicebank's UST keeps
  singing as before). docs/formats.md says what every score file keeps.
- A `.toki.yaml` keeps `feel` (`toki render` and `toki sing` perform it so; `toki sing --feel` wins; a
  `.feel.yaml` it names is beside the project) and what an OpenUtau project it came from says (`openutau_track`,
  `openutau_offsets`).

### Changed
- A `.ustx` is read from the first track that has notes (before: always track 0, so a project whose first track
  holds only audio read as empty).
- A note of a `.ustx` that starts before the note before it in its part has ended is left out with a warning, as
  OpenUtau leaves it out (before: it was sung, and every note after it moved later). Notes of parts that overlap,
  which OpenUtau sings together, are all kept, each cut short where the next starts, with a warning (before: every
  note after them moved later).
- A `.ustx` with a TENC curve now carries it as a tension curve: singing it with a voice that takes no tension
  (Toki 1.5) raises `UnsupportedControl`, as any curve the voice has no control for does (before: TENC was
  ignored).
- `hinase_toki.openutau` is a package (`openutau/__init__.py`, `openutau/project.py`); its names are unchanged.
- `toki sing --breaths` sets where the engine breathes. Before, `none` and `few` only edited the score's AP notes,
  which the engine then replaced with its own breaths, so nothing heard changed. Its old names `keep` and `normal`
  are read as `auto`. `--cut` is as it was.
- A song folder made before is sung again once (the engine's files changed), with the same settings and sound.

### Fixed
- A slice of a score (`score[4:12]`) keeps its meta, and the curves and tempo map under its notes, moved to start
  where its first note starts (before, it kept the notes and tempo only). The meta placed in time moves with it:
  the time signatures from the bar it starts in, and the phonemes moved by hand in OpenUtau of its own notes, so a
  baked slice keeps each on its note. A slice from the first note also keeps the phrase seeds; a slice with a step
  keeps the meta only, without what is placed in time. The meta is copied all the way down: changing a slice's
  `meta["options"]` leaves the score's alone.
- `Score.save` raises on `.mid`, `.midi`, `.wav`, `.flac`, `.mp3` and `.ogg` instead of writing a text score
  into them.
- `.ustx`: a pitch curve that replaces the pitch (MIDI) is written as cents from the notes; it came back as
  +60 cents for a C4. A curve in a mode its OpenUtau curve has no place for raises instead of being written as
  if it were one.
- `toki score ust` and `toki song piano-band` read a UST through `Score.from_ust`: a UTF-8 UST's lyrics were
  read as Shift-JIS mojibake, and VCV aliases and romaji are now read as their kana. As `Score.from_ust` reads
  it, a stop (`k`, `っ`) is now part of the note before it (`き` + `k` is one `きっ`), a breath is `br`, every
  rest is MIDI 60, rests after the last sung note are left out, and a UST of only rests is an error.
- `Score.load` and `Score.from_ust`: a UST lyric `+` or `+~` (OpenUtau's extenders) holds the note before it; it
  was sung as a note with the lyric `+`.
- A score with a tempo map can be hashed (in a set, as a dict key); it raised `TypeError`.
- `Score.transpose` moves a pitch curve that replaces the pitch (MIDI) with the notes. It was left where it was, so
  the transposed score sang the old pitch wherever the curve ran, and a `.ustx` saved from it undid the move.
- A note's pitch is checked where the note is made: a MIDI number from 0 to 127 (`G#15`, 200, -5, `true` raise a
  `ScoreError`). A pitch above 127 reached the models and failed there with onnxruntime's error, a traceback in
  the command; a negative one was sung.
- A tempo or a note length of NaN or infinity raises a `ScoreError` (`Score(tempo=nan)`, a `tempo: nan` line,
  `Note(beats=inf)`). They passed the checks, were saved as `tempo: nan` and `bpm: .nan`, and failed later with
  other errors. An error in a `.txt`'s tempo lines names the file.
- A `.txt` score saved as UTF-8 with a byte order mark (Windows Notepad) is read; its first line was refused, or
  the mark became part of the first lyric. A `--lyrics` file with one starts on the first note (the mark was
  sung as a syllable, every word one note late).
- A `.txt`'s tempo line is the same line to every reader: `  tempo: 100`, `Tempo 100`, `tempo : 100` and
  `tempo:100` give the tempo (the first three were skipped as a tempo line and then gave no tempo). A file whose
  only tempo line is a change (`tempo: 140 at 32`) is refused, as a tempo map that does not start at beat 0 is;
  it was read as 140 from the start.
- `Score.save("x.txt")` writes a lyric that has spaces (the phonemes a `.ustx` gives for っ, `k a cl`) in double
  quotes, and `Score.load` reads it; it wrote a file that `Score.load` refused.
- MIDI: a note struck again while the same pitch still sounds is a note of its own. Its start replaced the first
  note's, so the first note was read as a rest (and both were lost where the second started a few ticks early).
  A note-on that is never ended (written twice, or with its note-off missing or before it) is no note, as before,
  and the notes after it are read as they are written.
- MIDI: a tempo of 0 or a header with 0 ticks a beat raises a `ScoreError` that names the file; both divided by
  zero.
- UST, read: a `[` in a value no longer ends the note's section. A lyric such as `か [k a]` lost the note's
  `NoteNum` (it was sung at 60), and a file `Score.save` wrote under a name with `[#1]` in it could not be loaded.
- UST, read with `expression=True`: the `g` and `B` flags are read among flags without a number and with a sign
  (`Ng-10B80`, `g+10`; they were dropped), and a field that cannot be read (`Intensity=loud`) leaves the note's
  other fields alone (every field after it was dropped).
- UST, read: a Korean file in cp949 whose bytes are all valid Shift-JIS is read as Korean (it came back as
  half-width katakana). A file that is half-width katakana and nothing else stays Japanese unless its Korean
  reading is made of syllables Korean commonly uses: the bytes of `ｶﾞ` and `ｶｷ` are also those of `뜅` and `떱`.
- UST, read: an extender (`+`, `+~`) at another pitch than the note before it is a held note at its own pitch
  (`ー`); it was joined to the note before, and its pitch was lost.
- UST, read: a tempo of 0, a negative one, NaN or infinity, and a length that is no whole number of ticks
  (`inf`, negative), raise a `ScoreError` that names the file (`Tempo=0` divided by zero).
- `Score.save("x.ust")` says when it clips a vibrato: a `vib` deeper than 2 semitones, a `vib_rate` whose cycle is
  outside 10 to 512 ms, and a `vib` too small to write (left out, where a depth of 0 was written). It said nothing.
- `Score.save("x.ust")` spells a lyric that is phonemes (`k a cl`, as a `.ustx` gives a note with っ) in kana
  (`かっ`). Written as it was, the UST reader took its last word for a stop: the note was joined to the note
  before it, or became a rest. A lyric with no such spelling that a reader would take for a rest is named.
- `.ustx`, written: every note is placed at the tick of the beat it starts on. Lengths were rounded to ticks one
  by one and added up, so notes whose lengths are not whole ticks (septuplets, MIDI at another resolution) drifted
  away from the tempo map and the curves, and the saved song was longer or shorter than the score.
- `.ustx`, read: a note `AP` is a breath (`Note.breath`), as in every other score file. It was read as a sung
  note on its tone, so `--breaths none` still sang and baked it and `auto` put its own breath in front of it:
  `toki bake` of a baked project doubled every breath.
- `.ustx`, read: a phoneme override replaces the phoneme at its index (`か` with `{index: 1, phoneme: o}` is `k o`);
  the overrides present were taken for the note's whole phoneme list (`o`). A note sung with fewer phonemes than
  its lyric has is written as those phonemes, not as overrides that leave the lyric's last phonemes in place.
- `.ustx`, read: a curve is at its default after its last point and each part's curve keeps to its part, as
  OpenUtau samples them. The last value was held to the end of the song, the curves of a track's parts were
  joined into one line (a ramp across the gap between two parts, a zig-zag where parts overlap), and a PITD
  drawn over one note bent every later note. `Score.save` writes a curve Toki holds to the end with a last
  point at the part's end; a `.ustx` saved before, whose curve ends off its default before the end, now reads as
  OpenUtau sings it.
- `.ustx`, written: curve values are whole numbers within the curve's range (clipped with a warning) and no two
  points share a tick. OpenUtau's curves hold ints: a project with `ys: [0.0, -12.34]` does not load there.
- `.ustx`: a vibrato's fade in and out are written (they stayed OpenUtau's 10 %), and Toki's own 0.35 s and 0.12 s
  where the note names none. The known loss of 17.1 is gone.
- `.ustx`: a file with a missing or wrongly shaped field (a note without `duration`, a tempo without `bpm`,
  `resolution: 0`, `tracks: abc`, a curve with `xs` and no `ys`) raises a `ScoreError` that names the file and the
  field, from `Score.load` and `openutau.Project.load`; they raised `KeyError`, `AttributeError`, `TypeError` or
  `ZeroDivisionError`, a traceback in the command.
- `openutau.Project.load` reads a project saved before ustx 0.6 at its top-level `bpm` (it was read at 120 and
  saved back at 120), and both readers keep its `beat_per_bar` and `beat_unit` (a 3/4 project became 4/4).
- `openutau.Project.load` on Linux and macOS reads the wave part paths OpenUtau writes on Windows: `audio\inst.wav`
  is the file in `audio/` (it was one file name with a backslash in it), and a path on another drive (`D:\...`)
  is kept as written (`WavePart.named`) and written back so, where it was joined under the project's folder.
- A `.toki.yaml` with a wrongly shaped value raises a `ScoreError` that names the file and the value: a tempo
  that is a flat list, a length that is `null`, `notes`, `curves` or `phrase_seeds` of the wrong kind, curve points
  that are not pairs, a pitch that is `true` or a list, `voice: 5`, `lyrics: 5`, keys of mixed types. They raised
  `TypeError` or `AttributeError` (a traceback and exit 1 from `toki render` and `toki bake`), or loaded as a
  note that failed later.
- `toki sing`, `toki bake` and `toki check` take `--track` for a `.ustx` too (`Score.load(path, track=n)`). It was
  dropped for anything but a `.mid`, and the first track with notes was sung without a word. Asked of a file that
  has no tracks (`Score.load("score.txt", track=3)`), it is refused.
- The command says what is wrong and exits 3, where it ended in a traceback and exit 1: an output that is a
  folder or lies under a file, or no permission to write it (checked before anything is sung: `toki sing` only
  opened its output after the whole render; a file that is there and can be written is written whatever its
  folder allows, `-o /dev/null` and `-o /dev/stdout` too), a folder given as the score, a `song.yaml` that is not valid YAML or
  is a list, a vocal given to `toki check` that is not a WAV file.
- `toki sing --tempo 0` and `toki check --tempo 0` are refused (`tempo must be positive`); they were sung and
  measured at the score's own tempo. `--tempo nan` is refused by name. `toki sing --keep-score` without
  `--refine`, which wrote no file and said nothing, is a usage error.
- `toki sing-exact --help` lists every option (`--breaths`, `--seed`, ...); it listed `--preset`, `--fast` and
  `--jobs` only.
- `toki sing --cut`: the help says what it does (a breath the score writes shorter than S is a rest). It promised
  silent rests, which the engine's own breaths (`--breaths auto`, `few`) do not leave; the flag itself is as it was.
- A pause is phrased by its whole length however it is written. Rests side by side, and with `auto`, `few` and
  `none` a breath the score writes beside a rest, were each judged alone: the same silence written as two rests
  did not separate phrases, and a UST's `R` followed by a breath sample (0.75 s + 0.2 s) got no breath at all
  under `auto`, where the same pause as one rest gets one. Scores without such pauses sing as before.
- `breaths: score`: a phrase longer than `max_seconds` is cut at a breath the score writes, as at a rest. A song
  whose pauses are written breaths was one phrase of any length.
- The performance's `breath` element shapes the breath before the first line when the score starts with a rest
  (it was skipped: with `breath=0` every breath but the first was taken down), and with `breaths: score` it shapes
  a written breath over its whole length (only its last 0.2 s was shaped). `perform.perform(breaths=...)` and
  `Voice.perform(options=...)` say where the voice will breathe; `plan`, `sing`, `retake`, `toki sing` and
  `toki bake` pass it.
- A score whose only sung note has no length (`か A4 0`) raises `the score has no notes to sing`; the performance
  engine divided by zero.
- The snapshot suite compares the bytes of a written file (it compared the text, so a file with CRLF line ends
  passed), and `Score.save` (.txt, .toki.yaml, .ustx) and `openutau.Project.save` write LF line ends on every
  system (on Windows they wrote CRLF). `.gitattributes` keeps the snapshots and fixtures as they are on checkout.

### Sound changes
- **New covers have as few breath sounds as can be:** `toki cover` writes `voice: {breaths: none, vowel_br: -6}`
  and `assemble: {post: [splice, attacks, booth], lead: 0.18}` into the `song.yaml` it makes: no breaths sung, none
  added from the takes, vowels 3 dB less breathy than the song default (-3), and a rest between phrases silent up
  to 0.18 s before the next note (was 0.30 s, which kept room for the breath), as a rest inside a phrase already
  is. Which rests count as between phrases does not move with `lead` (`assemble.clean_rests`). `toki cover --breaths auto` writes none of it and
  gives the sound of before; a `song.yaml` already written is not changed. Not judged by ear.
- **Fixes that change how some scores sing** (see Fixed; every other score sings sample for sample as before, and
  the snapshots of the performance, the plan and the bakes are unchanged). None was judged by ear.
  - A pause written as rests side by side, or as a rest and a written breath, is phrased by its whole length: it
    separates phrases and takes a breath as one rest of that length does. To get the old phrasing, write the pause
    as the pieces were judged: only the last piece counted for the breath. Where such a pause now separates two
    phrases, every phrase after it has a new number: check the `phrase_seeds` saved with such a score (a kept
    `.toki.yaml`) and the `high_phrases` of its `song.yaml`, which name phrases by number.
  - With a feel whose `breath` element is not 0.5, the breath before the first line of a score that starts with a
    rest is shaped like every other breath (`--feel plain` sings as before).
  - A `.ustx`: a note `AP` is a breath (sung as the breath policy says, not as a note on its tone), a curve is at
    its default after its last point and each part's curve keeps to its part, and a phoneme override replaces the
    phoneme at its index. A project `Score.save` wrote with 17.1 whose curve ends off its default before the end
    now sings that curve as OpenUtau does; add a last point at the end to hold it.

## [17.1] - 2026-12-21

(Published as part of 17.2.)

**A new default voice: `latest` is Toki 1.6** (`toki-1.6`, internal `jaten1x`, Hugging Face tag `v16.0`; workshop
v16.0). **A take of the same score differs from 17.0**, with the same feel and seed, because the voice differs.
Nothing else in the engine changed. Toki 1.6 needs the engine of 17.0 (its tension predictor).

**To stay on Toki 1.5:** `toki.load("toki-1.5")`, `--voice toki-1.5` (`toki sing`, `toki render`, `toki bake`),
`voice: toki-1.5` in a `.toki.yaml`, `voice: {timbre: toki-1.5}` in `song.yaml`. A project that names its voice
keeps it.

### Changed
- `hub.LATEST` is `toki-1.6`. Against Toki 1.5 it takes a tension curve and carries a tension predictor
  (`tension/`, `"tension": {"folder": "tension", "bias": 1.9}` in `toki.json`), so the performance engine moves
  tension with the dynamics (`ten`, docs/performance.md). Measured on the evaluation scores against Toki 1.5:
  notes more than 50 cents off .018 (.026), faults per 100 notes 2.84 (4.77), the recognizer's error rate the same
  within the method's noise, the pitch held up to D#6/E6 where Toki 1.5 fails at C6. The r after く starts
  slightly shallower; the change in tone colour with the dynamics is small. Nothing was judged by ear. The
  download is ~575 MB (~490 MB).
- The song settings (`hinase_toki.song.spec.VOICE`: `vowel_br`, `floor`, ...) were tuned on Toki 1.5 and are kept
  as they were.
- **OpenUtau stays on Toki 1.5**: Toki 1.6 ships no OpenUtau voicebank. `hub.VOICEBANK` (`toki-1.5`) names the
  newest voice that has one; a written `.ustx` names its voicebank, `HinaseToki_1.5`, as in 17.0, and `toki bake`
  with a voice newer than that writes `HinaseToki_1.5` as the singer (not a `HinaseToki_1.6` OpenUtau cannot find)
  and says so in the project's comment. A baked Toki 1.6 project is sung in OpenUtau in Toki 1.5's timbre and
  without tension; bake with `--voice toki-1.5` for the voice OpenUtau sings with.
- README, help and docs name the default voice; docs/voices.md compares the two and says how to keep Toki 1.5.

## [17.0] - 2026-12-21

**A score is now performed by default**: `toki sing`, `toki cover`, `toki song` and `Voice.sing` /
`Voice.plan` run a performance engine before they sing, and a take of the same score no longer comes out as it
did in 16.0. Nothing is trained; the voice is Toki 1.5.

**To get the sound of 16.0 and before:** `toki sing ... --feel plain`, `toki cover ... --feel plain`, `feel: plain`
in `song.yaml`, `voice.sing(score, feel="plain")`, or `toki.load("latest", feel="plain")` for a voice that never
performs. `plain` is exactly the old path: the same samples.

### Changed
- **The default sound.** With nothing asked for, the engine reads the song, picks a manner (conservatively: `lead`
  at strength 0.7 unless the song is plainly slow or fast, and `plain` for a score that carries its own
  expression: curves, or expression on a fifth of its notes) and prints one line saying what it chose. Existing
  `.ust`, `.mid`, `.txt`, `.toki.yaml` and `song.yaml` files run without edits.
- `--feel NAME` (`toki sing`, `toki cover`) is the performance engine: the names of 16.0 (`close`, `lead`, `rock`,
  `bright`, `sweet`, `clear`) keep working and now also get timing, entries, releases, per-note vibrato and the
  rest. `toki cover --feel` no longer bakes the manner into `score.txt`; it writes `feel: NAME` into `song.yaml`
  and the run performs the score. `feel.shape` itself is unchanged.
- `toki sing --breaths` / `--cut` still place the breaths; they no longer imply `--feel plain`.
- `audit.refine` returns the performed score (sing it again and the same take comes out), sings with the engine
  unless `feel="plain"`, and its report has `softened` and `feel`.
- `Voice.render` returns `Song.reused`; `hinase_toki.plan.sing` returns a fourth value (the phrases taken from the
  cache).
- **The mix keeps the dynamics.** `mix.polish`, `mix.voice_chain`, `backing_mix.vocal_chain` and so `mix.mix` level
  and compress the voice around what the singing means instead of toward one level: around `intent` (dB per
  sample, `mix.intent(performed_score, samples)`; `s["intent"]` for `mix.mix`) or, with nothing given, the voice's
  own slow level (`backing_mix.ride`). The voice's compression is 2:1 (3:1 before). On the song above the chain
  of 16.0 left 45 % of the notes' spread and none of the verse-chorus difference; now 91 % and 92 % (93 % and
  94 % with the score's intent), at a cost of 0.03 of clarity. The voice's hall steps back 6 dB under the words
  (`reverb_duck`, `mix: {reverb_duck: 0}` for the hall as it was): a closure of k or t, 28 dB deep as sung, was
  filled to 16 dB by the hall at 0.15 and is 19 dB with it ducked. Loudness and ceiling are as they were; the
  default mix's fingerprint (`tests/song/golden/mix_default.json`) was written again.
- `feel.sections` lives in `hinase_toki.perform` (the base install needs it); `feel.sections` is the same function.
- The shared `voice` fixture of the test suite, the goldens (`tests/test_golden.py`, `tests/golden/toki.json` has
  no feel: its voice is loaded as before and the scores are sung with `feel="plain"` by the fixture) and the tests
  that pin what the voice alone sings run under `plain`, on purpose. `tests/test_perform.py` and the `performer`
  fixture sing with the engine.

### Added
- **A tension predictor in a voice.** `toki.json` may declare `"tension": {"folder": ..., "bias": ...}`: a second
  variance model that predicts tension, run after the voice's own on the same lengths and pitch; its curve (plus
  `bias`, logit) is what the acoustic model is given as tension, with each note's `ten` on top. On a voice that
  takes tension the performance engine writes `ten` from the level each note is asked (0.65 logit per dB over or
  under the song's middle level, times `dynamics`, within ±3.2). A voice without the entry (Toki 1.5) runs no
  second model and is unchanged. `hub` also fetches a voice's `tension/` folder. See docs/performance.md.
- **Dynamics that are heard, and diction** (after a listener's note on a cover: "the pronunciation is a bit
  blurred, and there is no strong and weak in the sound"). Measured on Toki 1.5 before: a note's level wanders 2 dB
  by itself, so the engine's small dynamics were not sung (asked against sung level: r 0.04 over a 546-note song at
  185 bpm; the soft part 1.6 dB under the sung-out one); `dyn` is only a gain (the same spectrum at -6 and +6 dB);
  an unvoiced stop is clear as sung (closure 28 dB under the vowel), but a nasal dips 1.7 dB, a flap 2.8 dB, a
  vowel sung again 1.1 dB.
  - `dynamics` now builds the song downward from the voice's own level (its peaks lie 2 dB under full scale:
    `dyn=+6` on every note gave +1.8 dB, the rest was the ceiling): soft parts up to 11 dB under the last chorus,
    each part growing, each line toward its top and over its middle, its end falling away, the beat stressed, a
    held note swelling and decaying. Short notes repeating one pitch stay within 3 dB of each other.
  - Three note expressions made from the sung audio and the phonemes' times (`hinase_toki._finish`, numpy only):
    `fit` (0..1: the note's level brought to its phrase's usual level before `dyn`), `tilt` (dB: the voice above
    1.5 kHz up or down: a louder note is brighter) and `art` (0..1: a nasal, a flap, a voiced stop or a repeated
    vowel brought toward the dip of clear speech, at most 6 dB, eased; never a gate). The engine writes them; a
    phrase without them is the same samples as before.
  - A new element, `diction` (0..1, `--set diction=1`, `elements: {diction: ...}` in a feel, any section): `art`
    on every note, short notes most, and on notes of a quarter second or less the vowel's share of the note (`vs`).
    The manners carry it (`clear` 1.0, `bright` 0.8, `lead` 0.7, ...); `plain` has none.
  - The same song sung again (the manner chosen by the engine, bright at 0.7; no refine): the notes' levels spread
    3.3 dB (2.1 before), the sung-out part 8.8 dB over the soft one (1.6), asked against sung r 0.90 (0.04), 0.24 dB
    brighter per dB louder at one pitch (-0.25); nasals dip 4.4 dB (1.7), flaps 5.1 (2.8), repeated vowels 3.0
    (1.1), s and sh 58 ms long (81); clarity score 0.84 (0.68). Notes within a third of a semitone 98.7 % (98.4 %),
    rough notes 0 (7), no clipped sample, no cut onset or release. Not measured: whether it sounds better; nobody
    listened. Vowels under 60 ms stayed at 42: they are on notes of 81 ms whose consonant is already at its floor.
- `hinase_toki.song.diction`: `diction` (per kind of consonant: length, burst or noise, the closure's dip against
  the vowel after it; a clarity score; `cuts`: onsets and releases chopped out of silence), `evenness` (the spread
  of the notes' levels, sections, asked against sung, brightness per dB), `compare` (two takes of one score).
  `toki check` prints both and has `--chain` (the take again after the mix's voice chain); `audit.audit` and
  `audit.refine` report them as `diction` and `dynamics`.
- **The performance engine** (`hinase_toki.perform`, numpy only, in the base install). Eight elements, each 0..1:
  `timing` (notes that follow a note start up to 35 ms off the grid, strong beats late, a line's last note
  early), `entry` (scoops into a line's first note and after leaps, a small overshoot), `release` (a line's last
  note falls and fades), `vibrato` (late, growing, each held note's depth and rate its own), `dynamics` (a plan
  for the song on top of `sections`: verses held back, choruses sung out, the last one most; each line toward its
  top; the beat stressed; a louder note less breathy, more voiced and, where the voice has the control, its
  formants a little up; see the entry above), `breath` (how much of the breath before a line is heard: quiet by
  default), `rough` (below) and `diction` (above). A repeated line is not sung identically; the same score, feel and seed always are.
- Three levels, each over the one under it, none needed. 0: nothing given. 1: `--feel NAME` or `--feel NAME:0.5`
  (strength 0..1), with the new manners `husky` and `shout`. 2: `--set ELEMENT=VALUE`, the song's sections (found
  by the engine, movable), single notes, and in a score `rough=`, `rough_type=` beside `vib=`, `dyn=`, `scoop=`.
- **The feel file.** `toki sing ... --explain` writes `OUT.feel.yaml`: the manner and the elements at the top,
  then the sections, then every note the engine shaped. `--feel OUT.feel.yaml` sings it. A line a person changed
  is used as written (over the engine and over `--refine`), a line left alone follows the top of the file, a line
  taken out is the engine's again. `perform.Feel`, `perform.perform(score, feel)`, `Performance.save`.
- **Rough voices** (`hinase_toki._rough`), made after singing from the sung audio and the pitch it was sung at:
  the vowels are split into harmonics and noise, and `breathy`, `hoarse` (jitter and shimmer), `fry`, `growl`
  (30-80 Hz modulation, sub-harmonics), `shout` (the harmonics alone saturated, brighter, the formants up) and
  `scream` (an approximation) are made from the parts. Consonants, breaths and rests are untouched. `rough=0..1`
  and `rough_type=NAME` on a note, per section and per song in a feel, a `roughness` curve. The engine places it
  where singers do (a line's top note, a high note reached by a leap), very lightly by default.
- `Voice.sing`, `plan`, `retake` and `toki.load` take `feel=`; `Voice.perform(score, feel)` performs without
  singing; `plan.performance` / `song.plan.performance` say what was decided. `openutau.bake(..., feel=)`
  (default `"plain"`: a bake is the voice alone, and a rough voice cannot be baked).
- `toki sing --follow VOCAL.wav`: a person's recording of the song followed for its scoops and levels.
- Only what changed is sung again: `Voice.render(plan, cache=FOLDER)` keeps each phrase by everything that
  decides its sound and takes a phrase planned the same from there (`song.reused`). `toki sing` does it by itself
  (`$TOKI_HOME/phrases`, the newest 600; a voice whose graphs take their noise as an input) and says how many
  phrases it kept.
- `audit` knows a note rough on purpose (not a fault; counted as `roughened`), and what the tracker reads an
  octave under a growl, fry or scream is `doubtful`. `refine(..., feel=)` softens the engine's own scoop, fall or
  vibrato on a note that is off pitch before it writes a detune, and never changes what a person wrote.
- `song.yaml`: `feel:` (a name, `name:strength`, a file, the file's keys, `plain`); each run writes
  `cover/feel.yaml`.
- `hinase_toki.song.human`: jitter, shimmer, harmonics-to-noise ratio, modulation and sub-harmonics of a stretch
  (`roughness`); entries, vibrato, level spread and note starts of a take (`manner`); what a performance moved
  (`timing`); the distance from the ranges a person's singing falls in (`distance`), with the sources.
  `tools/perform_report.py` sings a score in every manner and every rough kind and prints them.
- [docs/performance.md](docs/performance.md): the manual for the fine controls.

### Measured (Toki 1.5, CPU, a 17 s score of four lines, one seed; `python tools/perform_report.py`)
Nothing below was checked by ear, and every constant of the engine and of the rough voices is a first guess set
against these measures.
- `toki check` on every take, in every manner: all notes within a third of a semitone, no faults, no squeaks.
- Note starts moved (standard deviation): 4.8 ms by default (`lead` at 0.7), 7.1 ms `lead`, 9.0 ms `rock`.
  Notes scooped into: 7 % plain, 13 % by default, 17-20 % `sweet`, `rock`, `husky`. Vibrato on held notes: 19
  cents plain, 24 by default, 32 `lead`, 39 `rock`, starting 0.36-0.50 s into the note.
- Held notes, plain: jitter 0.47 %, shimmer 2.6 %, harmonics-to-noise 19.9 dB. `husky`: 1.1 %, 6.3 %, 14.2 dB.
  `rock` (a growl on the top notes): 2.0 %, 5.9 %, 17.2 dB. Each kind at 1.0 on every note: `breathy` 1.9 %,
  9.6 %, 10.5 dB; `hoarse` 3.0 %, 11.3 %, 9.8 dB; `growl` 6.8 dB with sub-harmonics 23 dB up; `shout` 18.8 dB
  (harmonics, not noise); `scream` 0.9 dB. Intelligibility left against the plain take (STOI, a proxy): 0.90
  breathy, 0.83 hoarse, 0.80 shout, 0.76 growl and fry, 0.58 scream.
- Render time: plain 21.4-21.9 s, default 21.9-22.3 s (about 2 % more), `husky` and `shout` 22.0-22.6 s. Deciding
  the performance: 5 ms. The rough voice of a whole `husky` take: 0.47 s.
- Not measured: singing by people (the ranges in `hinase_toki.song.human` are from the literature), and whether
  the words are still heard (no recognizer was run). This voice sings a line's high notes quieter than its low
  ones, so the lean toward a line's top mostly evens the line: the spread of note levels hardly grew (2.8 dB
  plain, 2.8-3.7 dB performed).
## [16.0.1] - 2026-12-18

Fixes found reviewing 16.0; nothing else changed. The voice is Toki 1.5.

### Fixed
- A MIDI file's texts decide their encoding together: Korean lyrics in CP949 were read as Shift-JIS one event at a
  time and came out as half-width katakana (`text_encoding`; `meta_text(text, encoding)`).
- A MIDI whose words are on a track of their own (a karaoke file's Words track, lyric or KAR text events) is sung
  with them, not on la; a one-track file's drums (channel 10) are no longer sung with the tune.
- A CVVC UST's vowel-to-consonant notes ("a s", "a n") hold the syllable before them instead of becoming a lyric
  "s" or a ん that is not in the song.
- `band.align_score` searches offsets from -30 s (it stopped at -5 s: a recording that starts well after the
  score's start was never found), says it found nothing (offset 0, confidence 0) when the recording covers too
  little of the score, and `band.chroma` takes audio shorter than one frame.
- `toki cover --feel plain|close|lead|rock` is the manner `toki sing --feel` sings: only bright, sweet and clear
  find the song's sections.
- `toki check --tempo`: a take sung with `toki sing --tempo` is measured at that tempo.
- `audit.refine` writes the seed mend kept for a phrase into the returned score's `phrase_seeds` (and the report's
  `refine.phrase_seeds`), so the score sings the take again. A `.txt` score holds no phrase seeds: keep it as
  `.toki.yaml`.
- `song.yaml` `voices`: a `pan` or `db` that is not a number is said when the file is read, not after the takes.

## [16.0] - 2026-12-18

Singing that corrects itself, manners with the song's sections found, a harmony fitted to the band, named
mixes, and a `toki cover` that takes a short backing. The voice is Toki 1.5, as before; nothing here needs a new
model. One default changed (devoicing, below); the public API is otherwise as it was.

### Changed
- **Devoicing knows pitch.** The devoice rule whispers a short き/く/し/す/ち/つ/ひ/ふ/ぴ/ぷ before a voiceless
  onset only below `devoice_top`, a MIDI number, default 72 (C5): a note at or above it stays voiced. Before, it
  whispered at any pitch, and on high chorus notes that left holes in the line. Takes of scores with such notes
  come out different from 15.2. The old behaviour: `rules={"devoice_top": None}` (`Voice.sing`, `plan`,
  `apply_rules`), `toki sing --devoice-top 128`, `arrange: {devoice_top: null}` in `song.yaml`, `"devoice_top":
  null` in a voice's `toki.json` rules, `rules.devoice(..., top=None)`.
- The cover's harmony is fitted to the band by default (`harmony: {fit: true}`, see below). A `song.yaml` that
  names `harmony.steps` without `fit` keeps its fixed interval; `harmony: {fit: false}` is the 15.2 behaviour.
- `toki song compare --ab` plays both versions at the same loudness (the quieter one's), so the louder mix does not
  win for being louder; `--as-mixed` keeps each mix's own level.

### Added
- `toki check` / `audit.audit` know what was meant. A note whispered on purpose (by the devoice rule, or its own
  `voi`) is no longer reported as unvoiced, quiet, rough or off: `audit(audio, score, plan=song.plan)` takes them
  from the song's plan, without a plan the rule is applied to the score (`devoice=False`, `toki check
  --no-devoice`: the take was sung with the rule off; `devoice_top=`, `--devoice-top`). The report counts them
  (`whispered`), and each faulted note has its place in the score (`index`) and its cure: `retake` (rough,
  unvoiced, quiet, a squeak) or `score` (voiced but off pitch: a detune on the note). `audit.whispered(score)`.
- `audit.refine(voice, score, rounds=2)` and `toki sing --refine [ROUNDS]`: sing, mend the phrases that squeak
  with other seeds, then write a detune on notes still off pitch in the kept take (`cents`, -75 % of the measured
  offset, within +-110) and less breathiness on rough ones (`br`), sing only those phrases again, and keep a
  phrase's changes only if its faults went down. Returns the audio, the mended score and the report.
  `--keep-score FILE` writes the mended score.
- `Voice.retake(song, phrase=3, score=changed)`: a phrase sung again from the score with expression changed (a
  detune, a breathiness), with its own seed; every other sample stays.
- `feel`: the manners `bright`, `sweet` and `clear`; `feel.sections(score)` finds the song's soft and sung-out
  parts from the score, `feel.arc(score, manner)` / `feel.shape(..., arc="auto")` build the arc from them (the new
  manners by default, the old ones as before); `feel.bake(score)` writes the dynamics and breathiness curves as
  per-note `dyn` / `br`, so a `.txt` score carries the manner. `toki sing --feel bright|sweet|clear`.
- `harmony.under(score, band=..., offset=..., spans=...)`, `harmony.fitted`, `harmony.choose`: a second voice
  that takes, note by note, a third, a fourth or a sixth below inside the key, whichever the backing plays most
  while the note sounds, leaning to the third and to the interval of the note before. `under` sings in the
  sung-out sections unless `spans` says otherwise. The report's `band.harmony_fit` counts the intervals chosen.
- Mix presets: `mix: {preset: sweet | dry | bright | loud}` in `song.yaml`, laid under the song's own keys
  (`mix.PRESETS`, `mix.preset(name)`; an unknown name is an error that names the choices). `mix.band_reverb`: the
  hall on the band, 0.18 as it always was. `dry` has no hall and no added width, the words forward and the box at
  350 Hz out; `bright` has presence, an open top and little hall; `loud` is -10 LUFS with the band up.
- `toki cover --feel MANNER --mix PRESET --no-harmony`, and a backing shorter than the score: when the recording
  ends before the score does (`--offset` given, or found by `band.align_score` with confidence 4 or more), only
  the notes the recording covers are written (the other parts with them) and the command says so. A recording
  that starts after the score's 0 (a negative offset) is placed as it should be.
- Progress with the time left: `toki sing` prints `phrase 5/14, about 40 s left` (phrases weighted by their
  length); `toki song` / `toki cover` print `take 2/3, about 50 s left` while whole takes are sung.
- `band: {source: stems}`: the MIDI band by instrument (`hinase_toki.song.stems`): drums (not on a grid;
  `band.drum_soundfont` for a kit of their own), a mono bass that gives way to the kick, a guitar on each side (a
  lone guitar played twice by two players; a distortion guitar rendered clean and driven through an amp and cabinet
  made here), keys and the rest, kept in `cover/stems/`. A band without a guitar or a bass gets the layer players.
  With `mix.profile` the drums and the bass are treated on their own. Never picked by `auto`.
- `mix: {profile: band}` (or a JSON from `toki song profile`): the mix shaped and mastered toward a profile: the
  band as wide per band as the profile and in the middle under 120 Hz, its tone toward the profile's balance (never
  lifted at 1-4 kHz), a bus compressor, a short plate and an eighth-note echo on the voice, a denser master
  (`master.master_dense`: -12 LUFS, `mix.profile_loudness`, -10 at most), the harmony beside the lead in the
  choruses. Off by default: the plain mix is unchanged.
- Every cover keeps its structure (`cover/structure.json`) and its report says how far the mix is from the `band`
  profile (or the one in `mix.profile`), row by row.
- `toki song profile mix.wav -o name.json`: a finished mix as numbers (loudness, loudness range, crest, and per
  octave the middle's level and the width); `hinase_toki.song.profile`. A `band` profile ships.
- `hinase_toki.song.structure`: a song's bars, sections (intro, verse, chorus, inst, outro) and energy read once.
- `master.lra` (EBU Tech 3342) and `master.crest`.

## [15.2] - 2026-12-17

Not published on its own: 15.2 was never tagged, and everything in it ships in 16.0.

A MIDI or a UST straight to a song: scores read from what you have, one command to a finished mix, a take
checked against its score (workshop v15.2). The voice is Toki 1.5, as in 15.1. No break of the public API; a MIDI
file's melody track is now chosen instead of being the first track with notes (`track=` pins it).

### Added
- A MIDI file is sung as it is: `toki sing song.mid -o vocal.wav` and `Score.load("song.mid")` need no lyrics file.
  The file's own lyric events are sung (kana, Korean or romaji; UTF-8, Shift-JIS and CP949 text is read), and a
  file with no words is sung on la. `lyrics=` still wins when given.
- The melody track is chosen, not assumed: `Score.midi_tracks(path)` and `toki tracks song.mid` list each track
  with notes (name, range, how much of it is one voice, its words) and mark the one sung by default. Before, it
  was the first track with notes. Chords in the melody track are sung by their top note, and a note still
  sounding when the next starts ends there.
- UTAU scores: `Score.load("song.ust")` / `Score.from_ust`. A UST's lyric field holds a voicebank's sample names,
  and they are read as what they mean: a VCV alias (`a か`) and a pitch suffix (`か D4`) as the syllable, romaji as
  kana, a breath sample (息, br2) as a breath, a lone t or k as a っ on the syllable before it, a vowel's release
  (`a R`) as a rest; tempo changes are kept. `through=` sings through a bank-style score's small stops,
  `breath=` drops or grows breaths too short to be breaths, `shortest=` gives a clipped syllable room.
- `toki cover`: a finished song from the file you have. `toki cover song.mid`, `toki cover main.ust
  harm_r.ust:1:-10 harm_l.ust:-1:-10 --backing inst.wav`, `--quick` for a one-take draft. It writes a song folder
  (scores, band, `song.yaml`) and runs `toki song` on it.
- `song.yaml`: `voices:` (other sung parts, each a score of its own with a `pan` and a `db` under the lead) and
  `band: {source: none}` (the voices alone).
- `toki check vocal.wav score.ust` (`hinase_toki.song.audit`): a take measured against its score frame by frame.
  It lists squeaks (voiced more than 2.5 semitones from the note), sound in rests, breaths sung as notes and
  notes with faults, each with its time; a short "octave" on a very high note is listed apart as doubtful (the
  pitch tracker, most likely). `audit.mend` sings the faulted phrases again with other seeds and keeps the best,
  `audit.patch` sings one stretch again and sets it into an existing take, `audit.quiet_rests` silences the rests.
  `toki sing --mend [SEEDS] --quiet-rests` does the first and the last from the command line.
- A recording is lined up with the song when there is no MIDI beside it (`band: {source: audio}` with a UST or a
  plain score; `toki cover main.ust --backing inst.wav`): by where the held sung notes are in its harmony, to
  10 ms. Before, `band.offset: auto` needed a MIDI. It says how sure it is: a recording that plays the tune lines
  up clearly; one made by taking the voice out of the song does not, and the run says to check `band.offset`
  (`toki cover --offset`).
- `hinase_toki.song.chords`: the chord under a sung note for a band written from a bass line and a tune. The
  chord is chosen among the key's triads that contain the bass's note (so D over F sharp is not F sharp minor), by
  what is sung and played there, and its third gives way to a note she holds a semitone from it. `key`,
  `triads`, `choose`, `chart`, `rubbing`.
- `hinase_toki.song.feel`: how she sings a score, written into it. `feel.shape(score, "close" | "lead" | "rock")`
  sets level and air, a lean toward each line's top, a push on the beat and vibrato on held notes; `arc=` gives
  sections their own level and air; `breaths=` (`keep`, `none`, `few`, `normal`) says where she breathes and
  `cut=` keeps short rests silent. `toki sing --feel lead --breaths few --cut 0.4`.
- `hinase_toki.song.mix.stage`: a part placed on a stage around the listener (a direction and a distance, for
  headphones) instead of a level between two speakers.
- `toki cover --loudness -10`; a UST's readme next to it is copied into the song folder as its terms of use, and
  the run says to read them before sharing.

### Fixed
- A song without a band is not turned down for clarity (there is nothing to turn down).
- Type checks pass under mypy 2.5 (three array expressions it reads as untyped).

## [15.1] - 2026-12-16

The engine read end to end: its faults fixed, one way to make a song, and the engine's singing for OpenUtau
(workshop v15.1). The voice is Toki 1.5, as in 15.0. Breaks of the public API made on purpose are listed in
`docs/api-breaks.txt`.

### Added
- `toki bake` / `hinase_toki.openutau.bake`: a score planned by the engine and written as a `.ustx` that
  OpenUtau's own DiffSinger renderer sings the same way (the pitch line as PITD over stepped notes, dynamics, the
  engine's breathiness and voicing shaping, breaths, gender, velocity, moved consonants). What OpenUtau has no place
  for is named in the result.
- `toki sing song.mid --lyrics words.txt [--track n]` sings a MIDI melody from the command; `toki --help` lists the
  song-making commands and the exit codes.
- `NotAVoice` (a `VoiceNotFound`, and still a `ValueError`): a folder that is there but is no voice this version can
  sing, with the reason. A voice made for another sample rate is refused when it is loaded.
- A song is checked before a take is sung: `Spec.missing()` names every file a song.yaml points at that is not
  there and a band it has no source for (a missing MIDI was found after every take).
- Voices beside the lead in the mix: `mix.mix(..., sides=[mix.Side(audio, pan, db, delay)])` puts a harmony or a
  double to one side (-1 left .. 1 right, equal power), level set against the lead where both sing. In a song.yaml,
  `harmony: {pan: 0.25}` sits the harmony a little right; 0 (the default) keeps it in the centre under the lead, as
  before.
- `Voice.sing(..., workers=n)`, `Voice.render(plan, workers=n)` and `toki sing/render --workers n`: phrases sung side
  by side. The song is the same sample for sample (checked on toki-1.5); it is sooner only on machines with more
  cores than one phrase already uses (no gain measured on 4 cores).
- A breath can be written in a `.txt` score (`AP 0 0.5`) and is written back as one.

### Removed
- `examples/`: the README shows the calls; the real voice is checked by `tools/smoke.py` (CI) instead of by scripts
  that only ran. The original test song lives in `tests/data/song`.
- `toki song run` (the phrase-search runner) with its learned corrector, the aligner-based note scores and
  `toki song corrector`: there is one way to make a song, `toki song song.yaml`. `search:`, `workers:` and
  `budget_minutes:` in a song.yaml are read past with a warning.
- `song/_lang.py`, `song/score_check.py`, `sing_exact.keep_phrases`: unused.

### Changed
- A `.ustx` is read with what was drawn and moved by hand in OpenUtau: pitch drawn on a note (its pitch points,
  where they leave the note's own pitch) is added to the pitch curve, eased as OpenUtau eases it; phoneme starts
  moved by hand are kept for `toki bake`. Before, only OpenUtau sang a drawn scoop.
- `.ustx` curves are read and written as OpenUtau's renderer means them: BREC and VOIC are 0.12 dB a step (they were
  read as 0.1), GENC 100 is 12 semitones down against the voice's range of 5 (it was read as +1 a 100, the other
  way round), VELC is 100 + 100 log2 of the speed. A `.ustx` with these curves sings a little differently with
  `toki render` than before, and as OpenUtau does.
- Takes sing through a phrase cache (`<work>/takes/phrases`): a take made again after a note or a part's setting
  changed sings only the phrases that are not as they were. A take's recipe names the engine's version, so the
  first `toki song` after this update sings its takes once more.
- A phrase's cache key holds its place in the song where that matters (noise inputs, curves): the same words later
  in a song are no longer the first phrase's take.
- Band layers, flourishes, the piano band and a MIDI melody read from a file that changes tempo stay at their real
  time (they drifted after the change); a file at one tempo is read as before.
- `toki score midi`: when a line has fewer morae than notes, the first note sings the first mora (it sang a
  spurious あ), and the morae start evenly over the notes.

### Fixed
- What a user can put right is a `TokiError` with the place and the cure, and one line from the command instead of
  a traceback: a bad note name, an unknown word on a score line, a lyric with no vowel, a negative seed, a bad
  `TOKI_THREADS`, a project's unknown option or a curve without points.
- A song.yaml's `tempo`, `takes.seeds`, `voice.steps` / `vsteps` and a section written as a word instead of settings
  are refused when it is read (they loaded and failed later).
- `Voice.replan(keep="durations")` and `Voice.retake(at=...)` sang the pitch model's own line where they predicted
  again: notes not kept on pitch, no vibrato, no scoop / fall / cents / portamento, no pitch curve. The predicted
  frames are now shaped like a first plan's; `raw_pitch` follows.
- `ph_len` on a note that is one vowel changed the phoneme lengths without the pitch's frames.
- `Score.from_midi` dropped a tempo of 120 at beat 0 when the file changed tempo later, and failed on a file whose
  first tempo comes after beat 0.
- `toki render --seed 0` used the project's seed; `--quiet` is taken after the command too.
- `python -m hinase_toki.export X X` emptied the export it was reading.
- Song making: a note cut before a rest was only eased in the first 66 s of a song; lyrics on a melody that never
  rests (more than 12 lines a phrase) or on an empty melody, and a UST that shares no lyric with the melody, stop
  with a reason; `toki song ...` says why a tool stopped (a bad `song.yaml` printed nothing or a traceback).
- README and help name the default voice (`toki-1.5`).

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
