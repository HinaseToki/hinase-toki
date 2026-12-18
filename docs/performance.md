# The performance: sung like a person, every detail yours to change

Since 17.0 a score is not only sung, it is performed: before a note is sung the engine decides where a note
comes a little late, which notes are scooped into, where the voice lets go, which notes get vibrato and how
much, how loud each line and each part of the song is, how much of a breath is heard, and where the voice
turns rough. Nothing is trained for this. The voice is Toki 1.5; it is told more, and the rough voices are
made from what it sang.

You do not have to do anything to get it:

    toki sing song.ust -o vocal.wav
    toki cover song.ust --backing inst.mp3

and it prints one line that says what it chose:

    feel: lead at 0.7 (chosen from the song: 128 bpm, notes of 0.31 s, A3-D5; 5 sections, 2 sung out, 143 notes shaped); --feel plain sings the voice alone, --explain writes every choice to edit

**The sound before 17.0** is `--feel plain` (`feel: plain` in `song.yaml`, `feel="plain"` in Python): the voice
alone, sample for sample what it sang before.

There are three levels. Each one overrides the one under it, and none is needed.

## Level 0: nothing given

The engine reads the song and picks a manner, conservatively:

| the song | the manner |
| --- | --- |
| carries its own expression (curves, or expression on a fifth of its notes) | `plain`: sung as written |
| slow (notes of 0.55 s or more) | `sweet` |
| fast and dense (150 bpm or more, notes of 0.22 s or less) | `bright` |
| anything else, and whenever unsure | `lead` |

A manner the engine chose is sung at strength 0.7.

## Level 1: a manner, and how strongly

    toki sing song.ust -o vocal.wav --feel husky
    toki sing song.ust -o vocal.wav --feel shout:0.5
    toki cover song.ust --backing inst.mp3 --feel rock:0.8

| manner | in a few words |
| --- | --- |
| `plain` | the voice alone: nothing added |
| `close` | at the ear: soft, a little air, straight notes |
| `lead` | carrying the song: moderate in everything |
| `rock` | over a loud band: full, the beat stressed, a growl on the top notes |
| `bright` | open and forward: less air, a quick shallow vibrato |
| `sweet` | soft-edged: a little under, a little air, a slow gentle vibrato |
| `clear` | every word plain: hardly any air, straight notes, almost on the grid |
| `husky` | a breathy, hoarse voice on every note |
| `shout` | sung out hard: the voice driven and bright, the top notes most |

The strength (0..1) scales every element of the manner at once (all but `breath`, see below). `lead:0` is nearly
`plain`; a name alone is strength 1.

## Level 2: the details

### The seven elements

Each is a number from 0 to 1. `--set` sets one for the whole song:

    toki sing song.ust -o vocal.wav --set vibrato=0.3 --set rough=0
    toki sing song.ust -o vocal.wav --feel rock --set rough_type=fry --set timing=0.2

| element | what it does | at 1 |
| --- | --- | --- |
| `timing` | a note that follows a note starts a little off the grid: strong beats late, a line's last note early, each note by a few ms of its own | up to 35 ms, never more than an eighth of the shorter note |
| `entry` | a scoop from below into a line's first note and after a leap up; a small overshoot after a leap down | up to 1.2 semitones |
| `release` | a line's last note lets go: a small fall and a fade | about half a semitone, 6 dB |
| `vibrato` | on held notes: late, growing, each note's depth and rate its own | about a third of a semitone each way |
| `dynamics` | the song's plan (soft parts under, sung-out parts over, the last one most), each line toward its top, the beat stressed; a louder note is less breathy and more voiced | about 3 dB between verse and last chorus, 2 dB inside a line |
| `breath` | how much of the breath before a line is heard: 0 none, 0.5 as the voice breathes by itself, 1 more; longer before a long line | |
| `rough` | a rough voice on a line's top note and on high notes reached by a leap (in `husky` and `shout`: on every note) | see the kinds below |

`breath` is the one element the strength does not scale: every manner but `plain` keeps the breaths quiet (0 to
0.3), because a loud breath is rarely wanted. `--set breath=0.5` gives the voice's own breaths back.

`timing` never moves the first note of a line or the edge of a rest: where the voice breathes and where a phrase
ends depend on the rests' lengths, and those stay as written.

### The kinds of rough voice

`rough_type` is one of:

| kind | what it is |
| --- | --- |
| `breathy` | a breathy hoarseness: more of the voice's noise, and noise between the harmonics that follows the pitch |
| `hoarse` | a rough hoarseness: every cycle a little longer or shorter and louder or softer than the last (jitter, shimmer) |
| `fry` | irregular pulses far under the pitch at a note's start and end |
| `growl` | a rough modulation at 30-80 Hz and sub-harmonics |
| `shout` | the harmonics driven into saturation, brighter, the formants a little up, less breath |
| `scream` | **an approximation**: the harmonics turned down, noise shaped like the voice's formants, strong sub-harmonics. A real scream is another way of making sound; this only moves the sung tone toward one |

Only the vowels are touched. Consonants, breaths and rests are the samples the voice sang, so the words stay as
clear as they were. None of this was chosen by ear: the amounts are set so that the measures a clinic uses for
a rough voice (jitter, shimmer, harmonics-to-noise ratio) come out where the literature puts rough voices; see
`hinase_toki/_rough.py` and `hinase_toki/song/human.py` for the numbers and the sources.

### The feel file: everything the engine chose, to edit

    toki sing song.ust -o vocal.wav --explain          # writes vocal.feel.yaml next to vocal.wav
    toki sing song.ust -o vocal.wav --feel vocal.feel.yaml

```yaml
feel: lead   # chosen from the song: 120 bpm, notes of 0.50 s, C4-C5
strength: 0.7   # 0..1 over every element
seed: 1
elements:   # each 0..1 (breath: 0 none, 0.5 as the voice breathes by itself)
  timing: 0.28
  entry: 0.28
  release: 0.28
  vibrato: 0.315
  dynamics: 0.35
  breath: 0.15
  rough: 0.042
rough_type: hoarse   # breathy, hoarse, fry, growl, shout, scream
sections:   # the song's parts, in beats; level in dB; scale: how much of the manner the part gets
  - {from: 0, to: 64, kind: soft, scale: 0.75, level: -0.6}
  - {from: 64, to: 128, kind: out, scale: 1, level: 0.4}
notes:   # the notes that were shaped (beat: where the note starts in the score)
  - {beat: 1, lyric: い, scoop: 0.15, fall: 0.15, fade: 1.7, vib: 0.11, dyn: 0.7, rough: 0.04}
  - {beat: 11, lyric: き, late: 5, dyn: 0.6}
engine: {feel: lead, strength: 0.7, seed: 1}   # what the lines above were made from: leave it
```

Three rules, and they are the whole of it:

1. **A line you change is used as you wrote it.** It wins over everything, including what `--refine` would
   correct.
2. **A line you leave follows the top of the file.** Change `strength: 0.7` to `0.4` and every line you did not
   touch becomes what the engine would choose at 0.4.
3. **A line you take out is decided by the engine again.**

(The `engine:` line is how the file knows which lines are still the engine's. Leave it. A file without it is
taken as written, line for line. The file belongs to its score: note lines are found by the beat they start on.)

What can be written:

- at the top: `feel`, `strength`, `seed`, `elements` (any of the seven), `rough_type`, `follow` (see below);
- in a section: `from`, `to` (beats), `kind` (`soft`, `mid`, `out`), `level` (dB), `scale` (how much of the manner
  the part gets), and any element or `rough_type` for that part alone, e.g.
  `- {from: 64, to: 96, kind: out, rough: 0.4, rough_type: growl, vibrato: 0.6}`. Move a boundary by changing
  `from` and `to`; add or remove sections freely;
- in a note line: `late` (ms; negative: early), `scoop`, `fall` (semitones), `fade` (dB at the note's end), `vib`
  (depth in semitones; 0: none), `dyn` (dB over its section's level), `rough` (0..1), `rough_type`, and any other
  note expression (`cents`, `br`, ...).

The same score, feel and seed always give the same take. With a voice whose graphs take their noise as an input
(Toki 1.5 does), `toki sing` keeps the phrases it sang (in `$TOKI_HOME/phrases`, the newest 600) and a song sung
again after an edit sings only the phrases the edit changed; it says how many.

### In the score

A note's own expression is never replaced by the engine, so the score is the place for a decision that belongs
to the song rather than to one take:

    か A4 1 vib=0.3
    ら C5 2 rough=0.6 rough_type=growl
    と A4 1 scoop=0 dyn=-2

`rough=` alone uses the song's kind (`hoarse` in most manners). A curve does the same over a stretch of time:
the `roughness` lane, 0..1, applies on the vowels it covers (`.toki.yaml`, `Score.curves["roughness"]`).

### Following a recording

    toki sing song.ust -o vocal.wav --follow original_vocal.wav

copies a person's scoops and levels, note by note, from a recording of the same song (44.1 kHz, the voice alone;
it is lined up with the score, and refused when it does not line up). The engine's own guesses give way to what
the person did; what you wrote still wins. Needs the `[song]` extra. In a feel file: `follow: FILE`.

### With --refine

`toki sing --refine` sings, measures and corrects. It knows who wrote what: where a note is off pitch and the
engine had given it a scoop, a fall or a vibrato, those are softened on that note first, and a detune is written
only if the note is still off. A value you wrote (in the score or in the feel file) is never changed. A note that
is rough on purpose is not reported as a fault.

### song.yaml and toki cover

    feel: husky:0.6            # or a name, plain, a .feel.yaml file next to the song, or the file's keys inline

`toki cover --feel ...` writes that line. Left out, the manner is chosen from the song. Each run writes the
choices it made to `cover/feel.yaml`: copy it, change it, and name the copy under `feel:`. (In the song pipeline
the scores are `.txt` files, which hold no curves: the fades become the notes' own levels.)

### In Python

```python
import hinase_toki as toki
from hinase_toki import perform

voice = toki.load("latest")                    # toki.load("latest", feel="plain"): this voice never performs
song = voice.sing(score)                       # performed; song.plan.performance says what was decided
song = voice.sing(score, feel="husky:0.5")
song = voice.sing(score, feel="plain")         # the voice alone
song = voice.sing(score, feel=perform.Feel("lead", elements={"vibrato": 0.3, "rough": 0},
                                           notes=[{"beat": 12, "scoop": 0.5}]))

done = voice.perform(score, "rock")            # nothing sung yet
done.score, done.line, done.sections, done.notes
done.save("vocal.feel.yaml")
song = voice.sing(score, feel="vocal.feel.yaml")

plan = voice.plan(score, feel="lead")
song = voice.render(plan, cache="phrases/")    # song.reused: phrases taken from the cache
```

## What it costs

Deciding the performance takes milliseconds. The rough voice is made per phrase, after the vocoder, and only
in phrases that have a rough note; it adds a few percent to the render. The measured numbers are in the
CHANGELOG entry for 17.0.

## Measuring without ears

`hinase_toki.song.human` measures a take: jitter, shimmer, harmonics-to-noise ratio, the level's modulation and
the sub-harmonics of a stretch (`roughness`); the entries, the vibrato, the spread of the levels and where the
notes start (`manner`); how far a performance moved the notes (`timing`); and each trait's distance from the
range a person's singing falls in (`distance`, with the ranges and their sources in the module).
`python tools/perform_report.py` sings a short score in every manner and every kind of rough voice and prints
those numbers with `toki check`'s findings. Nothing in it hears whether a take is beautiful.
