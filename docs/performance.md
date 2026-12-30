# The performance: sung like a person, every detail yours to change

Since 17.0 a score is not only sung, it is performed: before a note is sung the engine decides where a note
comes a little late, which notes are scooped into, where the voice lets go, which notes get vibrato and how
much, how loud each line, each note and each part of the song is, how much of a breath is heard, how clearly
the words are articulated, and where the voice turns rough. Nothing is trained for this. The voice is Toki 1.6 (since 17.1; Toki 1.5 in 17.0); it is told more, and the rough voices are
made from what it sang.

You do not have to do anything to get it:

    toki sing song.ust -o vocal.wav --feel auto
    toki cover song.ust --backing inst.mp3 --feel auto

and it prints one line that says what it chose:

    feel: lead at 0.7 (chosen from the song: 128 bpm, notes of 0.31 s, A3-D5; 5 sections, 2 sung out, 143 notes shaped); --feel plain sings the voice alone, --explain writes every choice to edit

**The sound before 17.0** is `--feel plain` (`feel: plain` in `song.yaml`, `feel="plain"` in Python): the voice
alone, sample for sample what it sang before.

There are three levels. Each one overrides the one under it, and none is needed.

## Level 0: nothing given

Since 17.4 a score is sung in the style [`exact`](#exact) when no way of singing is named; one that carries its own
expression (curves, or expression on a fifth of its notes) is sung as written. From 17.0 to 17.3 the manner was chosen
from the song, which is now `--feel auto` (`feel: auto` in `song.yaml`, `feel="auto"` in Python). A feel file without a
`feel:` line is still `auto`.

### auto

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
| `exact` | on the beat and on the note: a step from pitch to pitch, every syllable voiced, no breath (revision 2 only; [below](#exact)) |

The strength (0..1) scales every element of the manner at once (all but `breath`, see below). `lead:0` is nearly
`plain`; a name alone is strength 1.

### Revision 2: a manner as a full style

    toki sing song.ust -o vocal.wav --feel shout@2
    toki sing song.ust -o vocal.wav --feel husky:0.5@2

`@2` after a manner's name (and strength) sings it as a *style*. Without it, everything is as described above and
as it was: revision 1 stays the default, and `shout` and `shout@1` are the same take. `plain@2` is `plain`;
`auto@2` lets the engine pick the manner and sings that one as a style.

**The numbers in the styles are measured, not judged by ear.** They started from published measures of singing and
from estimates and were set on takes of Toki 1.5 and Toki 1.6 so that each style meets its own targets there
([what each reads, and what it does not meet](style-meter.md#what-the-styles-read)). Nobody has listened to them yet,
so nothing is claimed about how they sound, and they may still change. On another voice they are a starting point.

A manner is eight strengths. A style (`hinase_toki.styles`) starts from them and adds, for each note:

| block | what it is |
| --- | --- |
| `model` | what the voice is told: breathiness and voicing (`br`, `voi`, dB), gender (`gen`; no style writes it: neither voice answers to it), tension (`ten`, only on a voice that takes it), consonant speed (`vel`), the vowel's share (`vs`). A note written a quarter second long or less keeps its `br`, `voi` and `gen` (the devoice rule may whisper it; in a style that rule, and those for long notes, go by the length a note is written with, not by the few ms a performance moves it; a performed score saved as a `.toki.yaml` or `.txt` keeps that length, `written`); tension is made even over a line, as at revision 1 |
| `exact` | sung exactly, 0..1 ([Exact](#exact)); only the style `exact` has it |
| `tone`, `keep` | the tone keys below (`pres`, `press`, `asp`, `sib`, `pres_hz`), and how much of the loudness they change stays |
| `slope` | how much more `pres`, `press` and `asp` a note gets for every dB it is asked over the song's middle level, 2 dB at most; for a level you set yourself, as much of it as the strength says |
| `level` | `range` (how wide the song's plan and the lines' arcs are), `fit` (how far a note's sung level is brought to the one asked), `offset` (dB), a line end's `fade` and `fade_s`, the least `art` |
| `pitch` | the vibrato (`vib`; a long note the style gives none is sung straight, without the voice's own late vibrato; `close` has none at all until you ask for one with `--set vibrato=0.4`), how many notes are scooped into and how (`scoop`), `ovs`, `drop` on line ends, `sharp` on a line's top note, `center` |
| `time` | `late` (a line starts late, out of the rest before it), `late_mid` (how much of `timing` is kept inside a line; 0.3 where it is not said and the voice takes tension), `on` |
| `rough` | how much, which kind, on how many notes, for how long |
| `parts` | how much of `model` and `tone` the soft, middle, sung-out and last parts of the song get |
| `options` | the voice's `attack`, where you left it alone. A performed score you save as a `.toki.yaml` keeps it (`style_options`), so it sings the same again; the other formats have no place for it, and saving one says so |
| `elements` | its own element strengths. Laid over a style, one counts against what the style has of it, as `--set` does: twice the style's `vibrato` is a vibrato twice its `depth`. `rough` here is the `rough` block's `amount` |

The strength scales what the voice is told, the tone and how *many* notes get a gesture; a scoop at half strength
is as deep as at full. What a style writes on a note stays inside `styles.limits()`, and what it adds to the
breathiness, voicing and tension curves never takes them out of the range the voices were trained on (nor
further out than they are). **What you wrote in the score always wins** and is not held to either: a note with its
own `pres` keeps it (where its bell lies, too), one with its own `scoop`, `fall` or `drop` gets none of the style's,
your own `rough` is not cut to the style's `span`, a note with a `rough_type` is rough in that way or not at all, and
a vibrato starts at the `vib_delay` you gave it. A note's `vel` reaches the consonant it starts with, and is eased
from note to note.

At revision 2 the phrase is finished in another order: the tone, then the consonants, then the level. The
level is measured again after it was moved, so that a note is as loud as asked when everything is done.

To lay your own values over a style, write them in a feel file:

```yaml
feel: shout
rev: 2
style: {tone: {pres: 2}, pitch: {drop: {share: 0.5}}}
```

`python -c "from hinase_toki import styles; print(styles.get('shout'))"` prints a style; a block or key that does
not exist is an error that names the ones that do. `per_voice: {NAME: blocks}` lays blocks over it for one voice (a
name that YAML would read as a number or as true wants quotes). `mix` and `targets` are kept with a style but do not change a
take. A file written by `--explain` holds `rev: 2`, the `style:` you gave, and on its note lines also `scoop_ms`,
`ovs`, `drop`, `drop_ms`, `cents`, `on`, `center` and `rough_len`.

**Is it measurably that style on my song?**

    toki style check song.ust --feel shout@2

sings the song twice with the same seed (plain, then the style) and prints the style's targets with what was
measured: met, missed (and which control moves it), or not measured. It is one seed on one song: a sign, not a
proof. It reads the same measures as the style bench ([the style meter](style-meter.md)); the crest factor after the
mix (`crest_mix`) needs the `[song]` extra and is "not measured" without it. It does not measure the words or how
natural a take is. It needs
the meter (`hinase_toki._measure`) and says so in a version that lacks it.

What does not reach everywhere: `toki bake` writes a style as far as OpenUtau's voicebank carries it (no tension;
the report's `dropped` names the rest); a text score (`.txt`, and so `toki cover`) keeps what a style wrote but
not that it was the engine that wrote it, so there only the note limits hold for breathiness and voicing, not the
curves' range (tension is kept in it there too). In `toki cover` a style's `attack` is used where the song's
`voice: attack` is at its default. `retake(score=, feel="shout@2")` sings its phrase with the style's options too,
unless you gave the song your own; the other phrases keep theirs. The phrase starts where that style starts it
(`close@2`: 20 ms late) and has that style's fades and swells: it is sung under the curves of the score you give.
Between two feels of revision 1 the song's own curves, with the fades and swells it was sung with, stay as before.

### Exact

    toki sing song.ust -o vocal.wav --feel exact

The other way round from the rest: not how a person would sing the line, but the line as it is written, as a singing
synthesizer is known for. (`exact` has no revision 1: the name alone is the style. It is the default; `auto` never chooses it.)

- Every note starts where it is written, and its pitch is there when its vowel starts: a step of 46 ms from the note
  before, no scoop, no fall, no vibrato. A tenth of the voice's own movement on a note stays.
- Every syllable is voiced: the devoice rule leaves き, く, し, す and the like alone (your own `voi` still counts).
- A held vowel keeps its level; `fit` is 1, so each note is as loud as it is asked to be. The song's plan and the lines'
  arcs stay: that, and the voice, is what is left of a person in it.
- r, n and m between two vowels fall by 5 dB at most, each in the shape it was sung.

A note asks for it with the expression `exact` (0..1), in a score as well: `exact=1` on one note makes that note so in
any manner. A scoop, a vibrato or `cents` you write on a note is laid over the straight pitch. In a style it is the
block `exact`. `toki bake` carries the pitch into OpenUtau, not the level and the taps (the report's `dropped`).

## Level 2: the details

### The eight elements

Each is a number from 0 to 1. `--set` sets one for the whole song:

    toki sing song.ust -o vocal.wav --set vibrato=0.3 --set rough=0
    toki sing song.ust -o vocal.wav --feel rock --set rough_type=fry --set timing=0.2

| element | what it does | at 1 |
| --- | --- | --- |
| `timing` | a note that follows a note starts a little off the grid: strong beats late, a line's last note early, each note by a few ms of its own | up to 35 ms, never more than an eighth of the shorter note |
| `entry` | a scoop from below into a line's first note and after a leap up; a small overshoot after a leap down | up to 1.2 semitones |
| `release` | a line's last note lets go: a small fall and a fade | about half a semitone, 6 dB |
| `vibrato` | on held notes: late, growing, each note's depth and rate its own | about a third of a semitone each way |
| `dynamics` | the song's plan (the sung-out parts where the voice is, the last one most, the soft parts well under them, each part growing), each line toward its top and over its middle, its end falling away, the beat stressed, a held note swelling and decaying; a louder note is brighter, less breathy and more voiced, and every note's level is brought to what was decided | 11 dB between a soft part and the last chorus (reached at 0.7 and held from there), up to 6 dB either way inside a line |
| `breath` | how much of the breath before a line is heard: 0 none, 0.5 as the voice breathes by itself, 1 more; longer before a long line | |
| `rough` | a rough voice on a line's top note and on high notes reached by a leap (in `husky` and `shout`: on every note). At `@2`: in `husky` on every note, in `shout` only on those; the light `breathy` voice of `sweet` and `close` lies on every note, another `rough_type` you choose there only on those | see the kinds below |
| `diction` | the words: a nasal (n, m), a flap (r), a voiced stop (b, d, g, z, j) and a vowel sung again on the next note get the dip in level they have when spoken clearly, short notes most; on notes of a quarter second or less the vowel keeps more of the note against a long consonant after it | each brought to the dip of clear speech (4 to 9 dB under the vowel), by 6 dB at most; the vowel keeps 0.7 of a short note |

`breath` is the one element the strength does not scale: every manner but `plain` keeps the breaths quiet (0 to
0.3), because a loud breath is rarely wanted. `--set breath=0.5` gives the voice's own breaths back. Whether there
is a breath at all is not the performance's: `--breaths` (auto, few, none, score; `SingOptions.breaths`) says
where the voice breathes, and with `none` the element has nothing to shape. `toki cover` writes `none`.

`dynamics` and `diction` are the two to reach for when a take sounds even or its words run together:

    toki sing song.ust -o vocal.wav --set dynamics=0.8 --set diction=1
    toki sing song.ust -o vocal.wav --set dynamics=0.3      # nearer one level
    toki sing song.ust -o vocal.wav --set diction=0         # the consonants as the voice sings them

Nothing has to be set: the manner `auto` picks has both (`lead` at 0.7: dynamics 0.56, diction 0.49), and
what a note gets is read from the song (its place in the line and on the beat, its length: a note of 0.2 s is
articulated in full, one of half a second or more 0.6 of that). See "What is made after singing" below for how.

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
  dynamics: 0.56
  breath: 0.15
  rough: 0.042
  diction: 0.49
rough_type: hoarse   # breathy, hoarse, fry, growl, shout, scream
sections:   # the song's parts, in beats; level in dB; scale: how much of the manner the part gets
  - {from: 0, to: 64, kind: soft, scale: 0.75, level: -9}
  - {from: 64, to: 128, kind: out, scale: 1, level: -1.1}
notes:   # the notes that were shaped (beat: where the note starts in the score)
  - {beat: 1, lyric: い, scoop: 0.15, fall: 0.15, fade: 1.7, vib: 0.11, dyn: 1.9, rough: 0.04}
  - {beat: 11, lyric: き, late: 5, dyn: -1.4}
engine: {feel: lead, strength: 0.7, seed: 1}   # what the lines above were made from: leave it
```

Three rules, and they are the whole of it:

1. **A line you change is used as you wrote it.** It wins over everything, including what `--refine` would
   correct.
2. **A line you leave follows the top of the file.** Change `strength: 0.7` to `0.4` and every line you did not
   touch becomes what the engine would choose at 0.4.
3. **A line you take out is decided by the engine again.**

(The `engine:` line is how the file knows which lines are still the engine's; at revision 2 it also holds the
elements, sections and rough voice you had set when the file was written. Leave it. A file without it is
taken as written, line for line. A file of revision 1 that you change to `@2` is asked for them itself: its lines
are the engine's where revision 1 chooses the same with the elements, sections and rough voice the file has. At
revision 2 you may also write on a note of the score after the file was saved: the score wins over the engine's line, and
a line that says exactly what the engine would choose counts as the engine's. One exception: a `vib: 0` in the file stays, so take it off the line before you shape a vibrato on that note in the score (`vib_rate`, `vib_delay`); the file cannot tell a style's straight note from one you asked for. The file belongs to its score: note lines are found by the beat they start on; of two lines for one beat the last is used, and a warning says so.)

What can be written:

- at the top: `feel`, `strength`, `rev` (1 or 2), `style` (at revision 2), `seed`, `elements` (any of the eight), `rough_type`, `follow` (see below);
- in a section: `from`, `to` (beats), `kind` (`soft`, `mid`, `out`), `level` (dB), `scale` (how much of the manner
  the part gets), and any element or `rough_type` for that part alone, e.g.
  `- {from: 64, to: 96, kind: out, rough: 0.4, rough_type: growl, vibrato: 0.6}`. Move a boundary by changing
  `from` and `to`; add or remove sections freely. At revision 2 a part starts with the note its `from` names to a
  hundredth of a beat (4.67 is the note on 4 2/3);
- in a note line: `late` (ms; negative: early), `scoop`, `fall` (semitones), `fade` (dB at the note's end), `vib`
  (depth in semitones; 0: none), `dyn` (dB over its section's level; at revision 2 the engine's
  own are held to 1 dB over the voice, yours are asked as written), `rough` (0..1), `rough_type`, and any other
  note expression (`cents`, `br`, and the three of "What is made after singing": `art`, `tilt`, `fit`).

A feel file written before `diction` existed still sings: the element is the engine's choice. Its `dyn` values
are the smaller ones of that engine and are kept as written, as any line that differs from the engine's is; take
the `notes:` and `sections:` lines out (or write the file again with `--explain`) to get the new dynamics.

The same score, feel and seed always give the same take. With a voice whose graphs take their noise as an input
(Toki 1.5 and 1.6 do), `toki sing` keeps the phrases it sang (in `$TOKI_HOME/phrases`, the newest 600) and a song sung
again after an edit sings only the phrases the edit changed; it says how many.

### In the score

A note's own expression is never replaced by the engine, so the score is the place for a decision that belongs
to the song rather than to one take:

    か A4 1 vib=0.3
    ら C5 2 rough=0.6 rough_type=growl
    と A4 1 scoop=0 dyn=-2

`rough=` alone uses the song's kind (`hoarse` in most manners). A curve does the same over a stretch of time:
the `roughness` lane, 0..1, applies on the vowels it covers (`.toki.yaml`, `Score.curves["roughness"]`).

#### Pitch gestures, the vibrato's shape, the level's shape

More of a singer's manner can be written on a note. The manners do not write these keys (the styles of
[revision 2](#revision-2-a-manner-as-a-full-style) write some), and a score without them sings exactly as before:

    あ A4 2 on=40 kobushi=80 kobushi_n=2
    い C5 1 ovs=40 flip=150
    う A4 4 vib=0.3 vib_at=0.4 vib_grow=1.5 vib_ramp=1.12 lvib=1.5 drop=200 drop_ms=160
    え A4 2 rough=0.6 rough_len=0.25

| Key | Unit | What is sung |
|---|---|---|
| `kobushi`, `kobushi_n` | cents, 1..3 | `kobushi_n` quick turns (one where it is left out) of 90 ms each, 30 ms apart, upward (below 0: downward), the first from 35 % of the note, earlier where they would not fit. Not on a note under 0.45 s (the length written in the score: notes written alike are treated alike, whichever way their frames were rounded and wherever the performance's timing has moved their starts; a performed score that is saved to a file and read again holds the lengths as performed, unless a style of revision 2 sang it: then it keeps the written ones too). The turns are sung before the next note's consonant where they fit there. A note written that long that a feel file's `late` makes shorter gets the turns there is room for, each of them whole |
| `flip` | cents | above 0: the voice breaks upward over the last 40 ms of the note's own sound (its vowel: the next note's consonant, which is sung before that note starts, comes after the break). Below 0: the note is entered from that far above, over its first 30 ms |
| `ovs` | cents | after a leap from the note just before it, the pitch goes past the note in the leap's direction (at its most after 60 ms) and is back on it 120 ms later. Nothing after a rest or the same pitch |
| `drop`, `drop_ms` | cents, ms | the pitch falls that far over the last `drop_ms` (130; at most half of that stretch) of the note's own sound, before the next note's consonant, a cosine's shape |
| `scoop_ms` | ms | how long a `scoop` takes to come up to the note (160; at most half the note) |
| `vib_grow` | x | the vibrato's depth grows (or shrinks) in a straight line from 1 x where it starts to this at the note's end |
| `vib_ramp` | x | its rate does: 1.10 to 1.15 is the speed-up at the end that singers' vibratos have |
| `vib_at` | 0..1 | the vibrato starts at this share of the note (and `vib_delay` is not read) |
| `lvib` | dB | the level moves with the note's own vibrato (`vib`): louder as the pitch rises, by this much where the vibrato is fully grown, with its start, growth and rate. On the vowels; nothing on a note without `vib`. The plan keeps the vibrato that is in its pitch, so the level stays with it when phoneme lengths are changed by hand (`replan`) |
| `on` | ms, at most 60 | a soft onset: the first vowel of a line's first note (or of a note after a rest or breath) rises from -6 dB over this long. Not read inside a line; the consonants before it are not touched. A vowel shorter than this does not cut the rise short: it goes on through what is sung next and ends only at a rest or a breath |
| `rough_len` | s | the note is rough over its first `rough_len` seconds only (from its vowel's start), eased out over the last 40 ms of that |

The pitch gestures and the vibrato's shape are part of the pitch line, `lvib` and `on` of the dynamics, so
`toki bake` writes them into PITD and DYN and OpenUtau sings them; a `.toki.yaml` and a `.txt` score keep the keys,
a `.ust` and a `.ustx` written by `Score.save` do not (the `.ust` writer's warning names them; a `.ustx` is
written without them and without a warning, as with the other note expression it has no place for). In a
`.toki.yaml`, a feel file's note line and a `song.yaml` the key can be written bare (`on: 40`): YAML reads a bare
`on` as true, and these three files take a key written exactly so as the word. A gesture's size is the size
asked on the frame it peaks on; its timing is within a frame (11.6 ms). Under the `natural` option a long note's
vibrato takes `vib_at`, `vib_grow` and `vib_ramp` too. The sizes and times above are first settings: none of
this has been tuned by ear on the real voices yet.

### Following a recording

    toki sing song.ust -o vocal.wav --follow original_vocal.wav

copies a person's scoops and levels, note by note, from a recording of the same song (44.1 kHz, the voice alone;
it is lined up with the score, and refused when it does not line up). The engine's own guesses give way to what
the person did; what you wrote still wins. Needs the `[song]` extra. In a feel file: `follow: FILE`
(`--explain` writes it, so the file read back follows the recording again).

### With --refine

`toki sing --refine` sings, measures and corrects. It knows who wrote what: where a note is off pitch and the
engine had given it a scoop, a fall or a vibrato, those are softened on that note first, and a detune is written
only if the note is still off. A value you wrote (in the score or in the feel file) is never changed. A note that
is rough on purpose is not reported as a fault.

### song.yaml and toki cover

    feel: husky:0.6            # or a name, plain, a .feel.yaml file next to the song, or the file's keys inline

`toki cover --feel ...` writes that line. Left out, it is `exact`; `auto` is chosen from the song. Each run writes the
choices it made to `cover/feel.yaml`: copy it, change it, and name the copy under `feel:`. (In the song pipeline
the scores are `.txt` files, which hold no curves: the fades become the notes' own levels.)

### In Python

```python
import hinase_toki as toki
from hinase_toki import perform

voice = toki.load("latest")  # toki.load("latest", feel="plain"): this voice never performs
song = voice.sing(score)  # performed; song.plan.performance says what was decided
song = voice.sing(score, feel="husky:0.5")
song = voice.sing(score, feel=perform.Feel(elements={"dynamics": 0.8, "diction": 1.0}))  # the manner still chosen
song = voice.sing(score, feel="plain")  # the voice alone
song = voice.sing(
    score, feel=perform.Feel("lead", elements={"vibrato": 0.3, "rough": 0}, notes=[{"beat": 12, "scoop": 0.5}])
)

done = voice.perform(score, "rock")  # nothing sung yet
done.score, done.line, done.sections, done.notes
done.save("vocal.feel.yaml")
song = voice.sing(score, feel="vocal.feel.yaml")

plan = voice.plan(score, feel="lead")
song = voice.render(plan, cache="phrases/")  # song.reused: phrases taken from the cache
```

## What is made after singing

The voice is told lengths, pitch, breathiness and voicing. Three things it cannot be told, measured on Toki 1.5 (Toki 1.6 can be told tension, below):

- **How loud a note comes out.** Its level wanders about 2 dB from note to note by itself, so a dynamic of a
  decibel or two was not heard at all (the level asked and the level sung did not correlate: 0.04 over a
  546-note song).
- **A louder note's tone.** `dyn` is a gain: at +6 and at -6 dB the balance of 2-5 kHz against 0.1-1 kHz was the
  same to a tenth of a dB. Breathiness and voicing move the level a little and the balance hardly.
- **The dip that starts a syllable.** In a fast line a nasal sat 1.7 dB under the vowel after it, a flap 2.8 dB,
  a vowel sung again 1.1 dB; clear speech has 4 to 9. An unvoiced stop (k, t, p) was already clear: its closure
  28 dB under the vowel, its burst 11 dB under it.

So they are made from the sung audio and the phonemes' own times (`hinase_toki/_finish.py`, numpy only), when a
note asks for them. The engine writes all three; they are ordinary note expressions and can be written in a
score or a feel file:

| on a note | what it does |
| --- | --- |
| `fit=0..1` | how far the note's level is brought to its phrase's usual level before `dyn` is applied (1: the voice's own wandering is taken out; at most 6 dB). The engine writes 1.5 x dynamics, up to 0.7 |
| `tilt=dB` | the note brighter (+) or darker (-): the voice above about 1.5 kHz turned up or down, within 6 dB. The engine writes 0.35 dB per dB the note is over or under the song's middle level |
| `art=0..1` | the note's first consonant articulated: a nasal, a flap, a voiced stop or the same vowel again brought down toward the dip of clear speech, by at most 6 dB, eased over 8 ms. Never to silence, never a gate; unvoiced stops, sibilants and every burst are the samples the voice sang |

A phrase none of whose notes has one of them is not touched: `--feel plain` is still the same samples.

The loudest part of the song is sung where the voice is and everything else under it (the voice's own peaks lie
2 dB under full scale, so there is no room over it: a whole take with `dyn=+6` on every note came out 1.8 dB
louder, the rest was the ceiling turning the song down). If a stressed note still passes the ceiling the whole
take is turned down by that much, as ever; nothing is clipped. At revision 2 a level over its part's own (over 0
where the part lies under it) is eased toward 1 dB over it, and the tone goes on brightening past that: a last
line's top asked 4 dB over the voice had the whole song turned down by up to 3 dB for that one note. There the
ceiling also holds what lies between the samples (the true peak), and after a phrase's last vowel the level only
falls: the breath the voice sometimes lets out a tenth of a second later, as loud after a soft line as after a
loud one, is not left standing in the rest.

### The tone of a note

Four more note expressions change the balance of the sung audio itself (`hinase_toki/_tone.py`, numpy only). The
phrase is split into its harmonics and the noise between them with the pitch it was sung at, and each key moves
one part. A manner without `@2` writes none of them; the styles (`@2`) write them on most notes, inside
`styles.limits()`, and a score or a feel file may write them anywhere.

| on a note | what it does |
| --- | --- |
| `pres=dB` | presence: the harmonics around 3 kHz up (+) or down (-), a bell from 1.8 kHz over 3.2 kHz to 5.5 kHz. `pres_hz=Hz` moves its top (2600 to 3800) |
| `press=dB` | a pressed (+) or a slack (-) voice: the first harmonic falls `press` dB against the second (-0.6 x on the first, +0.4 x on the ones over it, fading out from 4 to 7 kHz). On notes over 600 Hz the amount fades, to nothing at 900 Hz, where it would only be a change of volume |
| `asp=dB` | the breath in the vowel: the noise between the harmonics down (to -12 dB) or the voice's own noise from 2 to 8 kHz up (to +6 dB); less of either where the pitch glides (a vibrato is not a glide). No noise is added; more air than that is sung with `br` and `voi` |
| `sib=dB` | the hiss of s, sh, ts, ch, z, j, f and h: 5 to 10 kHz on those consonants, up or down (within 6 dB) |

`pres`, `press` and `asp` act on voiced vowels only, coming in over 8 ms inside the vowel: every consonant,
breath and rest is the samples the voice sang. `sib` acts on the hissing consonants only. `pres` and `press` move
the harmonics and leave the breath between them, `asp` moves that breath and leaves the harmonics, on a note with
vibrato as on a held one, so the three can be written on one note and each does what it says. All keys together move
the harmonics by 6 dB at most. A note stays as loud as it was sung (its vowel's level is measured before and
after and the difference taken back), so a tone key is not a hidden `dyn`. It is done first, on the vocoder's own
output, before `art`, `fit`, `dyn` and a rough voice. A phrase none of whose notes has one of the four is not
touched.

    さ C5 2 pres=3 press=2
    ら D5 2 asp=-4 sib=-3

Past about 4 dB of `pres` or `press` a voice begins to sound filtered. `toki bake` does not carry them (OpenUtau
sings the track itself, and these are made from the audio the library sings); a UST names them as left out.

### Tension, on a voice that takes it

A voice whose acoustic model takes a tension curve (`use_tension_embed`) gets that curve from its own tension
predictor: a second variance model, declared in `toki.json`

```json
"tension": {"folder": "tension", "bias": 1.9}
```

and run after the voice's variance model on the same phoneme lengths and pitch. `bias` (logit) is added to all
it predicts, so that the voice sung plain is as bright as the voice it replaces (measured, not heard: on a 28 s
test score the balance of 2-5 kHz against 0.1-1 kHz). A voice without a `"tension"` entry, Toki 1.5 among them,
runs no second model and sings the same samples as before. Toki 1.6, the default voice since 17.1, is such a
voice; on it the change in tone colour with the dynamics is small (measured, not judged by ear; docs/voices.md).

On such a voice the engine also writes `ten` on the notes it gives a level to: 4 logit per dB the note is asked
under the song's middle level, times `dynamics` (none at `dynamics=0`), at most 6 under. Softer asked is less
tense; a note asked over the middle keeps the voice's own tension (nothing over). The tone is then the line's,
not the note's: every note of a line (sung notes with nothing between them) gets the mean of the line's values,
weighted by the notes' seconds and rounded to the tenth (a line that runs through two parts of the song: each
part's own mean). Between two neighbouring notes the `ten` then differs by at most 8 logit per second, counted
from one note's start to the next one's with the rests between them, in whole tenths rounded down: a step
between two lines or two parts is spread over the notes on both sides of it. The starts are the ones the score
writes: the engine then lets some notes start a little late, and the count does not follow that (on a cover of
758 notes one pair of neighbours came to 8.25 logit per second by the starts as sung, none over 8 by the
written ones). And the `ten` the engine wrote never takes the tension sung out of the range the voice was
trained on (-4.0 to 2.5 on Toki 1.6); the predictor's own curve is sung as it is
([what was measured](#how-fast-tension-moves-and-how-far)). A `ten` a person wrote is not held to that range:
like everything a person writes it is sung as written, and where it takes the tension out of the range one
warning per render says so ([Ranges](#guards-phrase-ends-ranges-speed), below; changing the value is the writer's to do).
In the sung curve a note's `ten` moves over 8 frames
at its edges. The constants are `TENSION`, `TENSION_MOST` (0), `TENSION_UNDER`, `TENSION_SLEW` and
`TENSION_LINES` in `hinase_toki/perform.py` and `TEN_RANGE` in `hinase_toki/_voice.py`; a voice may carry its
own in its `toki.json` (`"tension": {"folder": "tension", "bias": 1.9, "per_db": 4, "over": 0, "under": 6,
"slew": 8, "range": [-4.0, 2.5]}`, each key optional, [voices.md](voices.md) has the table; a voice that has
room above its own tension may allow some with `over`; `"slew": 0` gives each note its own value with no limit,
as before; `"range": null` no range). Each of `per_db`, `over`, `under` and `slew` is a number, 0 or more, and
anything else is refused by name (`NotAVoice` for a `toki.json`, `ValueError` for `perform(tension=...)`). `tilt`
and the rest are written as before; a note whose `ten` a person wrote, in the score or on the note's line of a
feel file, keeps it and is left out of the mean and the limit.

What the line's mean does to a song with one part: a note asked over the middle counts as 0 and one asked
under it as down to -6, so every line's mean lies under 0, and `ten` becomes nearly one offset for the whole
song. On the evaluation scores every note is sung 1.0 to 2.8 logit less tense than the voice sings plain (fresh
seeds: eval_fast -2.0 to -2.8 on every note, eval_sokuon -2.5 to -1.0, eval_chouon -2.4 to -1.0), and the notes
inside a line no longer differ in `ten` at all: a note asked loud in a soft line gets the line's value (in the
snapshot of the `lead` manner, notes that 17.0 raised by 2.1 and 2.8 now have -3.0). The tone tells the lines
and the parts of a song apart, not the notes of a line; that is what was chosen here, and it has not been
judged by ear.

`toki song` and `toki cover` sing their takes from a `.txt`, which keeps no mark of who wrote a value. Where
every `ten` in the performed score is the engine's, the song tells its takes so (`sing-exact --engine-ten`) and
they keep it inside the range as `toki sing` does. If a person wrote a `ten` too (in the score, or on a note in
the feel file) none is marked: every `ten` of that song is sung as written, and the range warning says where
that leaves the range. The other sung parts (`voices:`) are sung from their own scores, as written.

Only the soft side moves because that is where the voice has room: Toki 1.6 sung plain already sits near the
top of the tension it was trained on (bias 1.9 on a mean of -0.13; the data's 5th and 95th percentiles are -4.0
and 2.5), so 6 under reaches the low end of what it learned, and the loud side is already past the top. Measured
on a 26 s test score (eval_mix three times: soft, mid, out; the default manner; 3 seeds), the balance of 2-5 kHz
against 0.1-1 kHz differs between the soft and the sung-out part by 6.6 dB (5.9, 6.8, 7.1; each note its own
`ten`, as this paragraph and the tables under it were measured; 6.5 dB with the line's mean and the limits,
[below](#how-fast-tension-moves-and-how-far)), 4.3 dB with the
values of 17.0 (0.65 per dB, 3.2 either way) and 2.8 dB on Toki 1.5. The clarity of the consonants (0.951), the
notes within 50 cents (all), rough or faulted notes, unvoiced short notes and clipped samples (none) held. The
level contrast and how closely the sung level follows the asked one depend on the seed: on seeds 1-3 the level
contrast was 8.13 dB against 8.23 sung with the old mapping, on seeds 4-5 6.73 against 7.58, and on seed 4 the
follow (r) fell to 0.593 from 0.786. So they are not as good or better on every seed. Raising the louder notes too (4 over) gave 8.2 dB but cost words (below). Further under went on
brightening the contrast (12.6 dB at 15 under, with 4 over) without any of these measures falling, but so far
outside what the voice learned that only listening could say it is still the voice; it was not tried by ear.
Scaling the predictor's own contour (x0.5, x1.5) changed nothing measurable.

Whether the words are still understood was measured with `toki check --ear`'s method (a recogniser, not a
listener) on eval_mix, eval_fast and eval_sokuon; the mean CER over the three (lower is better). Two seeds were
too few: one condition's two seeds differ by up to 0.13, so the main rows were sung with 10 seeds (± the standard
error over seeds; "paired" is the change against the same seed sung plain):

| Toki 1.6 | medium, 10 seeds | large-v3-turbo, 10 seeds | medium, seeds 1 and 2 | turbo, seeds 1 and 2 |
| --- | --- | --- | --- | --- |
| plain (the predictor's tension and the bias only) | 0.318 ±0.017 | 0.364 ±0.013 | 0.35 (0.41, 0.29) | 0.32 (0.36, 0.28) |
| performed, 4 over and 6 under | 0.375 ±0.018, paired +0.058 ±0.025 | 0.371 ±0.018, paired +0.007 ±0.022 | 0.44 (0.49, 0.40) | 0.43 (0.52, 0.34) |
| performed, nothing over (each note its own `ten`) | 0.358 ±0.018, paired +0.040 ±0.023 | 0.360 ±0.015, paired -0.004 ±0.021 | 0.42 (0.46, 0.38) | 0.42 (0.48, 0.36) |

Toki 1.5 (2 seeds): plain 0.29 / 0.34, performed 0.29 / 0.35 (medium / turbo).

Against the old mapping (4 over), nothing over is a small real gain: better on 8 of 10 seeds on medium (by 0.017
±0.007) and on 7 of 10 on turbo (0.011 ±0.007). It does not remove Toki 1.6's loss from performing on medium.
Performed minus plain, 10 seeds:

| Toki 1.6, nothing over | eval_mix | eval_fast | eval_sokuon | mean of the three |
| --- | --- | --- | --- | --- |
| medium | +0.035 ±0.027 | 0.000 | +0.086 ±0.043 | +0.040 ±0.023, worse on 8 of 10 seeds |
| large-v3-turbo | +0.050 ±0.029 | -0.027 | -0.036 | -0.004 ±0.021 |

So medium's loss is not only in eval_sokuon: eval_mix loses too, and the mean is worse on 8 of 10 seeds. Turbo
hears no loss only in the mean of the three; on eval_mix it hears one, offset by eval_fast and eval_sokuon. On
eval_sokuon with medium (plain 0.300, 4 over 0.457, nothing over 0.386) medium heard いっしょに as 一生で on 6 of 10
seeds with the louder notes' tension raised, 1 of 10 with nothing over, 0 of 10 sung plain; the lines もっとさきへ and
はっぱのうえ (empty in most performed takes, and in Toki 1.5's plain and performed takes alike) carry much of the
rest. With no tension written at all eval_sokuon is no better (0.399 against 0.405 on seeds 1-6; 4 over 0.512).
Leaving the whole dynamics element out comes near plain (0.328 over the three scores, 10 seeds), so the loss lies
in the rest of the dynamics; it has not been narrowed further.

### How fast tension moves, and how far

Until this round each note had its own `ten`, and on fast lines the levels of neighbouring notes swing, so the
tone swung with them; and the tension sung (the predictor's curve, the bias and the `ten`) left the range the
tension model was trained on (-4.0 to 2.5). Measured on what the engine writes for Toki 1.6 (eval_mix, eval_fast,
eval_sokuon; the default manner; seeds 1-6; nothing sung for these rows), each note's own value before and the
line's mean with the limits now:

| | eval_mix | eval_fast | eval_sokuon |
| --- | --- | --- | --- |
| `ten`, lowest to highest: before | -6.0 to 0.0 | -6.0 to 0.0 | -6.0 to 0.0 |
| now | -2.5 to -2.1 | -2.8 to -2.0 | -2.5 to -1.0 |
| difference between neighbours in a line, median (most): before | 0.0 (6.0) | 4.6 (6.0) | 0.9 (6.0) |
| now | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) |
| difference over a rest, most: before | 0.0 | 0.4 | 6.0 |
| now | 0.4 | 0.8 | 1.5 |
| fastest, logit per second from start to start: before | 41.3 | 35.2 | 41.6 |
| now | 0.4 | 2.1 | 1.2 |
| tension sung, lowest to highest: before | -10.3 to 5.2 | -9.2 to 7.5 | -10.6 to 8.1 |
| now | -7.8 to 5.2 | -7.8 to 7.5 | -7.7 to 8.1 |
| the voice sung plain | -7.8 to 5.2 | -7.8 to 7.5 | -7.7 to 8.1 |
| frames under -4.0: before / now / plain | 6.1 % / 3.6 % / 3.6 % | 7.8 % / 5.1 % / 5.1 % | 3.1 % / 1.9 % / 1.9 % |
| frames over 2.5: before / now / plain | 10.5 % / 2.0 % / 34.6 % | 8.7 % / 3.0 % / 27.9 % | 23.9 % / 9.2 % / 41.9 % |

On these three scores it is the line's mean that does it: the 8 logit per second were never reached (2.1 at
most). The limit is what holds a step between two parts of a song inside one line, and lines that follow each
other closely.

**Not fixed: the tension sung still leaves the trained range**, because the predictor's own curve with the bias
does so by itself, sung plain too (the last three rows: 28 to 42 % of the frames lie over 2.5 with no `ten` at
all, and a few under -4.0). The range holds back only what the engine's `ten` adds: now no frame is under -4.0
that is not there sung plain, and the engine's `ten` only brings the frames over 2.5 down. Clipping the
predictor's curve itself was not done here: it would change how the voice sings plain. With the line's mean the
range still acts, most on real songs, whose parts differ more than the evaluation scores' do: on the three
scores (8 seeds) it cuts the engine's `ten` on 1.3 to 3.8 % of the frames, and without it 2.7 to 8.3 % of the
frames would lie under -4.0 (lowest -9.4) against 2.0 to 5.1 % (lowest -8.0, the voice's own); on two covers
of 398 and 758 notes it cuts on 5.4 and 11.7 % of the frames, and without it 10.0 and 14.8 % would lie under
-4.0 (lowest -9.8 and -13.1) against 5.2 and 4.1 % (lowest -8.1, the voice's own).

What it costs and what it does not, sung and measured (the same 26 s soft / mid / out score and the same three
evaluation scores as above; "before" is this round's engine without the three limits):

| Toki 1.6, performed | soft/out balance, seeds 1-3 | CER medium, 10 seeds, paired | CER large-v3-turbo, 10 seeds, paired |
| --- | --- | --- | --- |
| before (each note its own `ten`) | 6.60 dB (5.94, 6.78, 7.07) | 0.358 | 0.360 |
| now (line's mean, 8 per second, the range) | 6.47 dB (5.80, 6.64, 6.96) | 0.348, -0.010 ±0.008 | 0.376, +0.016 ±0.013 |

So the balance contrast lost 0.13 dB of 6.60 (seeds 4-6 now: 6.60, 6.44, 6.64), and the clarity of the
consonants (0.951), the notes within 50 cents (all), rough or faulted notes, unvoiced short notes and clipped
samples (none) held; the level contrast was 8.19 dB against 8.13. The words are not clearly changed on medium,
and turbo leans worse. On the 10 seeds medium leaned better (on 6 seeds, worse on 3) and turbo worse (on 7,
better on 3), both by about 1.2 standard errors, and by score medium's eval_fast was the only one that moved by
more than that (-0.023 ±0.010; turbo 0.000 ±0.007; eval_sokuon +0.004 ±0.014 and +0.039 ±0.042). Two fresh
seeds did not repeat medium's lean: seeds 11 and 12, the mean of the three scores, medium +0.015 and +0.028
(worse or equal on all six pairs of score and seed, better on none), turbo +0.081 and -0.014; the balance
contrast there was 6.69 and 6.66 dB against 6.84 and 6.78. Over the 12 seeds that is about -0.005 on medium
and +0.019 on turbo. Toki 1.6's loss from performing on medium (above) is therefore still there. Nothing was
judged by ear.

What else was tried, on seeds 1-6 (paired CER against "before" on the same seeds, medium / turbo; the balance
on seeds 1-3):

| | balance | medium | large-v3-turbo |
| --- | --- | --- | --- |
| the range only, each note its own value | 6.60 dB | -0.004 ±0.013 | -0.001 ±0.007 |
| 8 per second on each note's own value, and the range | 6.31 dB | -0.005 ±0.022 | +0.014 ±0.016 |
| the line's mean, 8 per second, the range (now) | 6.47 dB | -0.010 ±0.012 | +0.011 ±0.016 |
| the mean of the line's asked levels before 6 under and nothing over | 7.40 dB | +0.006 ±0.026 | +0.065 ±0.019 |

The range alone changes least, but leaves the swing between neighbours as it was. The limit on each note's own
value still lets neighbours swing, by up to the limit, and costs more of the contrast. The last row gives a line whose mean
level is at the song's middle no `ten` at all (-0.3 to 0.0 on the three scores), which makes the parts of a song
differ most, but turbo heard it worse on 5 of 6 seeds and better on none, so it was not taken.

### In the mix

A mix that levels the voice toward one loudness takes the dynamics out again (the chain of 16.0 left 45 % of
the notes' spread and none of the difference between verse and chorus). `mix.polish`, `mix.voice_chain` and
`mix.mix` now level and compress (2:1, 3:1 before) around what the singing means:

```python
from hinase_toki.song import mix as mx

v = mx.polish(vocal)  # nothing to give: the voice's own slow level is what was meant
meant = mx.intent(performed_score, len(vocal))  # or the score's own word, note by note
v = mx.polish(vocal, intent=meant)
out = mx.mix(v, left, right, {**settings, "intent": meant})
```

`performed_score` is `song.plan.performance.score`, or what `audit.refine` returns. The hall steps back 6 dB
under the words and returns in the pauses (`reverb_duck`), so that it does not fill the closures of k and t.

`toki song` and `toki cover` do this by themselves: the voice is levelled and compressed around the levels the
performed score asks (`mix.intent` of the score as the takes sang it), not around its own slow level. A song sung
`plain` asks nothing and is mixed as before; `mix: {levels: voice}` in `song.yaml` mixes any song as 17.0 did.

## What it costs

Deciding the performance takes milliseconds. The rough voice is made per phrase, after the vocoder, and only
in phrases that have a rough note; it adds a few percent to the render. The measured numbers are in the
CHANGELOG entry for 17.0.

## Guards: phrase ends, ranges, speed

**Phrase ends.** A voice may hum on for a moment after a phrase's last note, into the rest (`toki check` lists it
under sound in rests). `SingOptions(tail=True)` (`options: {tail: true}` in a `.toki.yaml`, `"tail": true` in a
voice's `toki.json` defaults) fades each phrase out over 30 ms from its last sung frame and keeps it silent after.
Its value is true or false (anything else is an error). It is off by default: with it on, the release after every phrase is shorter, which is a change of sound. Everything
before a phrase's last sung frame is the same samples either way.

**Ranges.** The voices were trained on breathiness from -96 to -20 dB, voicing from -96 to -12 dB and tension
from -4 to 2.5 logit (the design's first values, not yet checked against a voice's training data; the tension
range is the 5th and 95th percentile of Toki 1.6's, and a voice that names its own `"range"` in `toki.json` is
held against that one). A score is sung
as written, but when a note's `br`, `voi` or `ten` or a curve over the song takes one of them on a sung vowel out of
that range, and further out than it would be there without, one warning per render names the curve, the values on
the vowels the score wrote on and the first phrase where it happened: out there the tone is a guess. Only what a
person wrote counts. A voice predicts outside these ranges by itself (Toki 1.6: tension about -7.8 and +7.3 in a
phrase's silent margins, voicing above -12 dB on its loudest vowels), and the performance, the score rules and the
options write `br`, `voi` and `ten` of their own: none of that is reported, and none of it hides what a note asks,
because each frame is compared with the same frame without the score's own values. A value that is no number is
warned of too. A render whose phrases come from the phrase cache says it like the render that sang them, and a
retake says what its own phrase does. Sung side by side (`workers=`), the line is the same and is said when all phrases
are sung. Who wrote a value is known while a score is in memory and in a `.toki.yaml` (a note keeps
`auto: [ten]` for the `br`, `voi` and `ten` the performance wrote; take a key out of the list when you change its
value by hand); a performed score read back from any other format is a score like any other, and what it holds
then counts as written. The values a style
may write on a note are narrower and are clamped (`hinase_toki._limits`: `br` within 6 dB, `voi` and `ten` never
raised, the gains on the harmonics within 6 dB together), and the `ten` the performance wrote is kept inside
the tension range ([above](#tension-on-a-voice-that-takes-it)); nothing a person writes is clamped to these. Only what no
sound can be is cut, for anyone and as in OpenUtau: breathiness and voicing end at -96 and 0 dB, tension at -10 and 10.

**Speed.** `python tools/bench_speed.py` splits a render's time into the model's graphs and everything the engine
does itself, and of that times the steps after the vocoder one by one (a note's level, tone and consonants; the
dynamics; the rough voice; the gate; placing the phrase). Without a voice it sings with the test suite's stand-in
graphs, and the test suite holds two numbers under limits, counted in a fixed piece of numpy work timed beside
them: all of the engine's own time, and the part of it outside the named steps (the curves the graphs are given,
the checks, the mix). A named step that grows several times slower fails the first, a cost added anywhere else
the second; `--voice`, `--max-post-share` and `--max-own-share` measure a real voice.

## Measuring without ears

`hinase_toki.song.human` measures a take: jitter, shimmer, harmonics-to-noise ratio, the level's modulation and
the sub-harmonics of a stretch (`roughness`); the entries, the vibrato, the spread of the levels and where the
notes start (`manner`); how far a performance moved the notes (`timing`); and each trait's distance from the
range a person's singing falls in (`distance`, with the ranges and their sources in the module).
`hinase_toki.song.diction` measures the words and the levels, and `toki check` prints both: per kind of consonant
its length, its burst or noise and the dip of its closure against the vowel after it, one clarity score from 0 to
1 (set against the ranges of clear speech, not against ears), onsets and releases cut out of silence; the spread
of the notes' levels, the sung-out parts against the soft ones, and for a performed score how closely the take
follows the level asked of each note and how much brighter a louder note is. `toki check vocal.wav score --chain`
measures the take again after the mix's voice chain and says what is left.
`toki check vocal.wav score --ear` also has a speech recogniser write the words down, line by line, and counts
the letters it gets wrong against the lyrics (CER, compared as the words sound: hiragana, particles as sung),
with the worst lines and their times (`hinase_toki.song.ear`; faster-whisper `medium` on the CPU unless another
model is named, `--ear small`; needs `pip install "hinase-toki[listen]"`). It is a recogniser trained on speech,
not a listener. On three short evaluation scores (eval_mix, eval_fast, eval_sokuon) it took about as long as
the take on four cores (medium; small 0.4 of that, large-v3-turbo 1.3), and the same take's CER moved by up to
0.3 from one model to another; small looped on a word, large-v3-turbo wrote words that were never sung. Compare
takes of one song heard by one model, and read the worst lines as places to listen to, not as a verdict.
`python tools/perform_report.py` sings a short score in every manner and every kind of rough voice and prints
those numbers with `toki check`'s findings and the guards no take may fail (`audit.guards`: sound in rests, clicks,
breaths sung as notes, samples that are no number, the noise in the rests, the peak, what the ceiling turned the take down by, LUFS). Nothing in it hears whether a take is beautiful.
