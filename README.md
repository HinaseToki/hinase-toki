<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HinaseToki/hinase-toki/main/docs/assets/toki_logo_dark.png">
  <img src="https://raw.githubusercontent.com/HinaseToki/hinase-toki/main/docs/assets/toki_logo_light.png" alt="Hinase Toki" width="480">
</picture>

# hinase-toki

Hinase Toki, a Japanese singing voice (DiffSinger, ONNX), as a Python library and a `toki` command.

```bash
pip install hinase-toki            # Python 3.10+; or the wheel of a GitHub release
```

The voice: [HinaseToki/toki-1.6](https://huggingface.co/HinaseToki/toki-1.6), the default since 17.1.
Against Toki 1.5 it takes a tension curve and carries a tension predictor, and the performance engine moves
tension with the dynamics. On the evaluation scores, against Toki 1.5: notes more than 50 cents off .018 against
.026, faults per 100 notes 2.84 against 4.77, the recognizer's error rate the same within the method's noise, the
pitch held up to D#6/E6 where Toki 1.5 fails at C6; the r after く starts slightly shallower, and the tone colour
changes little with the dynamics. Nothing was judged by ear. Toki 1.5 is still there by name (`toki.load` or
`--voice` with its name), and its OpenUtau voicebank is the one published: `toki voicebank` makes Toki 1.6's.
**[docs/voices.md](docs/voices.md)** says how to keep Toki 1.5.

```python
import hinase_toki as toki

voice = toki.load("toki-1.6")  # downloads the voice once (~575 MB)
score = toki.Score([toki.Note("か", "A4", 1), toki.Note("ぜ", "C5", 1, vib=0.3), toki.Note.rest(1)], tempo=120)
voice.sing(score).save("vocal.wav")
```

```bash
toki sing score.txt -o vocal.wav --tempo 120
```

A MIDI file: `toki sing song.mid -o vocal.wav` sings the track that is the tune (`toki tracks song.mid` shows which)
with the file's own words, or with yours (`--lyrics words.txt`); a file with no words is sung on la.

Score file: one note per line, `lyric NOTE beats [key=value ...]`, rests `- 0 beats`, optional `tempo: 120`.
Lyrics are hiragana, katakana or Korean spelling of Japanese.

## How it is sung

Since 17.4 a score is sung **exactly** unless you say otherwise: notes on the beat, straight steps from pitch to pitch,
every syllable voiced, held notes that stand still, and of a person only the song's plan of loud and soft. A score that
carries expression of its own (curves, or expression on its notes) is sung as you wrote it.

```bash
toki sing song.ust -o vocal.wav                       # exact
toki sing song.ust -o vocal.wav --feel auto           # like a person, in a manner chosen from the song (the default of 17.0 to 17.3)
```

### Sung like a person

With `--feel auto`, or a manner by its name, a score is performed: notes a few milliseconds off the grid, scoops into some of them,
phrase ends that let go, a vibrato of its own on each held note, a plan for the whole song (verses held well
under the choruses, the last one sung out most), strong and weak notes inside each line, a louder note brighter,
nasals, flaps and repeated vowels articulated so that fast words stay apart, quiet breaths, and a rough voice
where singers put one. Nothing is trained for it; on Toki 1.6 softer is also less tense. One line says what was chosen:

```bash
toki sing song.ust -o vocal.wav --feel auto
# feel: lead at 0.7 (chosen from the song: 128 bpm, notes of 0.31 s, A3-D5; 5 sections, 2 sung out, ...)
toki sing song.ust -o vocal.wav --feel husky          # a manner: close lead rock bright sweet clear husky shout
toki sing song.ust -o vocal.wav --feel shout:0.5      # and how strongly, 0..1
toki sing song.ust -o vocal.wav --feel shout@2        # the fuller style of revision 2 (set by measurement, not yet by ear)
toki sing song.ust -o vocal.wav --feel plain          # the voice alone: the sound before 17.0
```

Every detail is yours when you want it, and none of it is needed:

```bash
toki sing song.ust -o vocal.wav --set vibrato=0.3 --set rough=0     # one of eight elements, 0..1
toki sing song.ust -o vocal.wav --explain                           # writes vocal.feel.yaml: every choice made
toki sing song.ust -o vocal.wav --feel vocal.feel.yaml              # edit a line, sing again: your line wins
```

The feel file lists the manner and the elements (timing, entry, release, vibrato, dynamics, breath, rough,
diction), then the song's sections, then each note that was shaped. A line you change is used as written, a line you leave
follows the top of the file, a line you take out is the engine's again; only the phrases an edit changed are
sung again. In a score, `rough=0.6 rough_type=growl` on a note makes it rough (breathy, hoarse, fry, growl,
shout, scream: made from the sung vowel, the consonants untouched; scream is an approximation), and a note's own
expression is never replaced. In Python: `voice.sing(score, feel="husky:0.5")`, `feel="plain"`,
`toki.load("latest", feel="plain")`. **[docs/performance.md](docs/performance.md)** is the manual.

## Autotune

    toki tune vocal.wav --score song.ust -o tuned.wav            # any recording of one voice, onto a score
    toki tune vocal.wav --key "D minor" --mode hard -o tuned.wav # onto a key; hard: the robotic effect
    toki sing song.ust --tune -o vocal.wav                       # Toki's own take

Each note is moved onto its pitch, and the voice's colour, slides and vibrato stay (`--mode natural`). No score and no
key: the key the recording fits best. **[docs/autotune.md](docs/autotune.md)** has every setting and what it cannot do.

## Editing

```python
n = toki.Note("ら", "C5", 2, vib=0.3, vib_rate=5.5, port=0.08, expr=1.2)  # note expressions
toki.Note("x", "A4", 1, phonemes=["k", "a"], ph_len=[0.06, None])  # phonemes and their lengths
score.curves["pitch"] = toki.Curve([(12.0, 0), (12.4, 80), (12.8, 0)], unit="cents")  # lanes over the song
score.phrase_seeds = {3: 9}

plan = voice.plan(score)  # phoneme lengths, pitch, voice curves per phrase (numpy, editable)
plan.phrases[3].pitch[120:160] += 0.5
plan = voice.replan(plan, keep="pitch", seed=7)
song = voice.render(plan)
song = voice.retake(song, phrase=3, seed=11)  # or at=(32.0, 34.5): only that stretch predicted again
```

Lanes: pitch, dynamics, breathiness, voicing, gender, velocity, expr, roughness, tension (`voice.info.controls`
lists what a voice takes). A slice (`score[8:20]`) keeps the meta, and the curves and tempo under its notes, moved to
where it starts (with the time signatures and the phonemes moved by hand in OpenUtau); `a == b` compares notes and
tempo, `a.same(b)` also the curves, phrase seeds and meta.

Breaths: `SingOptions(breaths=...)`, `--breaths` on `toki sing`, `toki bake` and `toki cover`, `breaths:` in a
`.toki.yaml`'s options. `auto` (the default of sing, render and bake) breathes before each phrase and in its rests of
0.25 s or more, `few` only in rests of 0.6 s or more, `none` nowhere (a breath the score writes is a rest), `score`
only where the score writes `AP`.

## Files

`Score.load` / `save`: `.txt`, `.toki.yaml` (a whole project), `.ustx` (OpenUtau; `track=` for a track other than the
first with notes), `.ust` (UTAU: sample names read as syllables, breaths and stops; `Score.from_ust` for its
options), `.mid` (read only: its own words or `lyrics=`).
Only a `.toki.yaml` keeps everything; [docs/formats.md](docs/formats.md) says what each format keeps, and how a
note's dynamics, velocity, vibrato, scoops and falls go into a `.ust` and come back.
`toki render song.ustx -o vocal.wav` sings an OpenUtau project with the recommended settings.

## OpenUtau

The published OpenUtau voicebank is Toki 1.5's (`HinaseToki_1.5`), and a `.ustx` written here names it. Toki 1.6's is
made from the voice with `toki voicebank toki-1.6 -o HinaseToki_1.6.zip` (extra `[export]`), a zip to drop onto
OpenUtau; `toki bake ... --singer HinaseToki_1.6` then names it ([docs/voices.md](docs/voices.md)).
OpenUtau runs the voice's graphs but not Toki's engine, so the same notes sound different there. `toki bake` writes
what the engine decides into a project that OpenUtau's own renderer sings with the play button:

```bash
toki bake song.ustx -o song_baked.ustx      # or a .txt / .toki.yaml score, or a .mid with --lyrics
toki bake song.ustx -o song_baked.ustx --breaths none   # no breath notes (auto, few, none, score)
toki bake song.ust -o song_baked.ustx --feel lead:0.6   # a performance baked (default: plain, the voice alone)
```

Written: the score rules and the engine's breaths (notes), its whole pitch line (PITD over notes kept as steps),
dynamics, what it adds to breathiness and voicing, gender, velocity, tension (for the voice's own bank, `--singer
HinaseToki_1.6`; Toki 1.5's takes none), and the consonants its limits moved. Pitch
drawn on notes and phonemes moved by hand in the source `.ustx` are read and kept. Not
written, because OpenUtau has no place for them: the take's noise (a seed), voicing raised above the model's or
lowered by more than 12 dB, the gate on rests. With `--feel` (and `--set element=value`) the performance is baked
too, and the report's `dropped` lists what it asks for that only Toki's own renderer makes (the tone and level of a
note: `tilt`, `fit`, `art`; a rough voice; tension, for a bank without it), each with the notes it is on and its size, so a baked project
that sounds plainer than `toki sing` says why. Notes at C6 or above get a warning: Toki 1.5's voicebank sings the
project and loses its pitch there. Set the steps and depth the project's comment names in
OpenUtau's preferences, and do not use Load Rendered Pitch on a baked part. `.ustx` curves are read and written in
OpenUtau's own units (BREC and VOIC 0.12 dB a step, GENC 100 = 12 semitones down, VELC 100 + 100 log2, TENC
100 = 5 logit of tension).

A project of several tracks, each with its volume and pan, with the backing as a wave part:

```python
from hinase_toki import openutau

song = openutau.Project(lead.tempo_map, offset=1.25)  # the backing's time of the score's start (s)
song.add_voice(openutau.bake_part(voice, lead), name="Lead")
song.add_voice(openutau.bake_part(voice, harmony), name="Harmony", volume=-6, pan=-30)
song.add_wave("inst.wav", name="Backing", volume=-3)
song.save("cover.ustx")
```

OpenUtau does not skip the start of a wave part's audio, so the offset moves the voice parts instead (1.25 s at
120 BPM: 1200 ticks; the backing stays at 0). `openutau.Project.load` reads every track of a `.ustx` and writes it
again with its tracks, parts, volume and pan (`offset=`: the lead-in it was made with, to add more baked parts).
Tempo maps: `Score(notes, tempo=[(0, 120), (32, 140)])`.

## Song making

```bash
pip install "hinase-toki[song]"
toki cover song.mid                      # a finished song from the file you have: writes the song folder, runs it
toki cover main.ust harm.ust:-1:-10 --backing inst.wav --quick
toki check vocal.wav score.ust           # the take against its score: squeaks, sound in rests, breaths sung as notes,
                                         # how clear each kind of consonant is, how even the levels are
toki check vocal.wav score.ust --ear     # also a speech recogniser's letters wrong and the worst lines ([listen])
toki song song.yaml                      # harmony, a band from the MIDI, takes chosen, mixed and mastered
toki song explain                        # every song.yaml setting and its default
toki song profile mix.wav -o rock.json   # a mix you like as numbers (loudness, range, balance and width by octave)
```

```yaml
# song.yaml: a score, its tempo, and a band (a MIDI with the melody's track named, or a recording)
score: score.txt
tempo: 112
midi: song.mid
melody_track: 1
lyrics: lyrics.txt        # the song's words in kana (puts back small っ)
harmony: {pan: 0.25}      # optional: the harmony a little to the right of the lead
mix: {profile: band}      # optional: mixed and mastered toward a profile (denser, wider; `toki song profile`)
band: {source: stems}     # optional: the MIDI band by instrument (two guitar players, an amp, a looser drummer)
```

### Singing that corrects itself

```bash
toki sing song.ust --refine -o vocal.wav --keep-score mended.txt   # sing, measure, mend, keep what helped
toki check vocal.wav song.ust                                      # what is still wrong, and what cures it
```

`--refine [ROUNDS]` (`audit.refine(voice, score)`) sings the score, sings the phrases that squeak again with other
seeds, then writes a detune (`cents`) on notes the kept take still sings off pitch and less breathiness (`br`) on
rough ones, sings only those phrases again, and keeps a phrase's changes only if its faults went down. It returns
the take, the mended score and the report. `toki check` no longer calls a note whispered on purpose a fault (it
counts them), and each faulted note names its cure: `retake` (another seed) or `score` (a detune on the note).
`toki sing` shows `phrase 5/14, about 40 s left`.

Short き/く/し/す/... before a voiceless consonant are whispered, as Japanese does, but only below C5: on a high
chorus note the syllable stays voiced. `--devoice-top 76` moves that pitch (`rules={"devoice_top": 76}`,
`arrange: {devoice_top: 76}`); `--devoice-top 128` (`None`, `null`) whispers at any pitch, as before 16.0.

### A manner written into the score

`--feel` is the performance engine now (above). The function that writes a manner's level, air and vibrato into
a score as curves is still there, unchanged, for scores made by hand:

```python
from hinase_toki.song import feel

score = feel.shape(score, "sweet")  # bright, sweet, clear: the song's sections are found
feel.sections(score)  # [(0, 64, "soft"), (64, 96, "out"), ...] in beats
feel.bake(score).save("score.txt")  # the curves as per-note dyn / br: a .txt carries the manner
```

A score shaped this way carries its own expression, so the engine sings it as written.

### Harmony that fits the band, named mixes

```python
from hinase_toki.song import harmony

second = harmony.under(score, band=backing, offset=1.2)  # a third, a fourth or a sixth below, note by note
```

Each harmony note takes the interval whose pitch the backing plays most while it sounds, leaning to the third and
to the interval of the note before. `toki song` does this when the song has a band (`harmony: {fit: true}`, the
default; `harmony: {steps: -2}` keeps a fixed interval).

```yaml
mix: {preset: dry}        # sweet (the default) | dry (no hall, no width, words forward) | bright | loud (-10 LUFS)
```

A preset lies under the song's own `mix:` keys; `band_reverb` is the hall on the band (0.18).

### A mix toward a profile, the band by instrument

```bash
toki song profile reference.wav -o rock.json     # a finished mix you like, as numbers (nothing of the recording)
toki song compare song.yaml v1 v2 --ab 8         # two versions side by side; a blind A/B at the same loudness
```

```yaml
mix: {profile: rock.json}     # or `band`, the profile that ships; profile_loudness: -12 (LUFS, -10 at most)
band: {source: stems}         # with a MIDI, FluidSynth and a soundfont; drum_soundfont: kit.sf2 for the drums
```

A profile holds a mix's loudness, loudness range and crest, and per octave how much of it there is and how wide
it sits. With `mix.profile` the band is made as wide in each band as the profile and kept in the middle under
120 Hz, its tone moved toward the profile's balance (never lifted at 1-4 kHz, where the words are), and held
together by a slow compressor; the voice gets a short plate and an eighth-note echo instead of the hall, and the
master is denser. On this path `mix.reverb`, `wide`, `loudness` and `band_tone` are not used, and a harmony
without a `pan` sits a little to the side.

`band.source: stems` renders the MIDI by instrument into `cover/stems/`: drums that are not on a grid, a bass in
the middle that gives way to the kick, the guitar that carries the song played twice (one player on each side), a
distortion guitar rendered clean and driven through an amp and cabinet made here, keys, and the rest. A band
without a guitar or a bass gets one. `auto` never picks it.

Both are off unless asked for: without them a song is mixed as before. Every cover keeps its structure
(`cover/structure.json`: bars and sections) and its report says, row by row, how far the mix is from the profile.

### toki cover

```bash
toki cover main.ust --backing short.mp3 --offset -1.4 --feel bright --mix dry --no-harmony
```

The song is performed like `toki sing` performs one: `--feel` names the manner (default: exact; auto: chosen from the song;
`--feel plain`: the voice alone) and is kept in `song.yaml` as `feel: ...`; each run writes its choices to
`cover/feel.yaml`. `--mix` names the mix, `--no-harmony` leaves the second voice out. A cover keeps breath sounds
to a minimum: `song.yaml` gets `voice: {breaths: none, vowel_br: -6}` and `assemble: {post: [splice, attacks,
booth], lead: 0.18}` (no breaths sung or added from the takes, less air in the vowels, rests silent up to the next
consonant); `--breaths few` or `score` writes only `voice: {breaths: ...}`, and `--breaths auto` none of it (the
song breathes as covers did in 17.1 and before). A
backing shorter than the score (a short version): only the notes the recording covers are written, and the
command says how many. It needs the recording's place: `--offset` (negative when the recording starts after the
score does), or the place it finds itself when that is sure.

Extras: `[listen]` (Whisper hears the takes, and `toki check --ear`), `[judge]` (SingMOS naturalness), `[separate]`
(Demucs), `[all]`.
A soundfont band needs FluidSynth and a `.sf2`; reading other audio and MP3 output need ffmpeg.

## License

Code: MIT. The voice model: CC BY-NC-SA 4.0 (non-commercial, credit "Hinase Toki").
