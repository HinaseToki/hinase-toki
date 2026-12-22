# The performance: sung like a person, every detail yours to change

Since 17.0 a score is not only sung, it is performed: before a note is sung the engine decides where a note
comes a little late, which notes are scooped into, where the voice lets go, which notes get vibrato and how
much, how loud each line, each note and each part of the song is, how much of a breath is heard, how clearly
the words are articulated, and where the voice turns rough. Nothing is trained for this. The voice is Toki 1.6 (since 17.1; Toki 1.5 in 17.0); it is told more, and the rough voices are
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

### Revision 2: a manner as a full style

    toki sing song.ust -o vocal.wav --feel shout@2
    toki sing song.ust -o vocal.wav --feel husky:0.5@2

`@2` after a manner's name (and strength) sings it as a *style*. Without it, everything is as described above and
as it was: revision 1 stays the default, and `shout` and `shout@1` are the same take. `plain@2` is `plain`;
`auto@2` lets the engine pick the manner and sings that one as a style.

**The numbers in the styles are untuned starting values.** They come from published measures of singing and from
estimates. No take has been rendered with them yet, measured or listened to, so nothing is claimed about how they
sound, and they will change.

A manner is eight strengths. A style (`hinase_toki.styles`) starts from them and adds, for each note:

| block | what it is |
| --- | --- |
| `model` | what the voice is told: breathiness and voicing (`br`, `voi`, dB), gender (`gen`), tension (`ten`, only on a voice that takes it), consonant speed (`vel`), the vowel's share (`vs`). A note of a quarter second or less keeps its `br`, `voi`, `gen` and `ten` |
| `tone`, `keep` | the tone keys below (`pres`, `press`, `asp`, `sib`, `pres_hz`), and how much of the loudness they change stays |
| `slope` | how much more `pres`, `press` and `asp` a note gets for every dB it is asked over the song's middle level, 2 dB at most |
| `level` | `range` (how wide the song's plan and the lines' arcs are), `fit` (how far a note's sung level is brought to the one asked), `offset` (dB), a line end's `fade` and `fade_s`, the least `art` |
| `pitch` | the vibrato (`vib`), how many notes are scooped into and how (`scoop`), `ovs`, `drop` on line ends, `sharp` on a line's top note, `center` |
| `time` | `late` (a line starts late, out of the rest before it), `late_mid` (how much of `timing` is kept inside a line; 0.3 where it is not said and the voice takes tension), `on` |
| `rough` | how much, which kind, on how many notes, for how long |
| `parts` | how much of `model` and `tone` the soft, middle, sung-out and last parts of the song get |
| `options` | the voice's `attack`, where you left it alone |

The strength scales what the voice is told, the tone and how *many* notes get a gesture; a scoop at half strength
is as deep as at full. What a style writes on a note stays inside `styles.limits()`, and what it adds to the
breathiness, voicing and tension curves never takes them out of the range the voices were trained on (nor
further out than they are). **What you wrote in the score always wins** and is not held to either: a note with its
own `pres` keeps it, one with its own `scoop`, `fall` or `drop` gets none of the style's.

At revision 2 the phrase is finished in another order: the tone, then the consonants, then the level. The
level is measured again after it was moved, so that a note is as loud as asked when everything is done.

To lay your own values over a style, write them in a feel file:

```yaml
feel: shout
rev: 2
style: {tone: {pres: 2}, pitch: {drop: {share: 0.5}}}
```

`python -c "from hinase_toki import styles; print(styles.get('shout'))"` prints a style; a block or key that does
not exist is an error that names the ones that do. `mix` and `targets` are kept with a style but do not change a
take. A file written by `--explain` holds `rev: 2`, the `style:` you gave, and on its note lines also `scoop_ms`,
`ovs`, `drop`, `drop_ms`, `cents`, `on`, `center` and `rough_len`.

**Is it measurably that style on my song?**

    toki style check song.ust --feel shout@2

sings the song twice with the same seed (plain, then the style) and prints the style's targets with what was
measured: met, missed (and which control moves it), or not measured. It is one seed on one song: a sign, not a
proof. It does not measure the words, how natural a take is, or how closely a scoop or a drop came out. It needs
the meter (`hinase_toki._measure`) and says so in a version that lacks it.

What does not reach everywhere: `toki bake` writes a style as far as OpenUtau's voicebank carries it (no tension;
the report's `dropped` names the rest); a text score (`.txt`, and so `toki cover`) keeps what a style wrote but
not that it was the engine that wrote it, so there only the note limits hold, not the curves' range.
`toki cover` performs before it knows the voice, so its styles carry no `gen`, `vel`, `ten` or `vs` on long notes, and
a style's `attack` is used where the song's `voice: attack` is at its default.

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
| `rough` | a rough voice on a line's top note and on high notes reached by a leap (in `husky` and `shout`: on every note) | see the kinds below |
| `diction` | the words: a nasal (n, m), a flap (r), a voiced stop (b, d, g, z, j) and a vowel sung again on the next note get the dip in level they have when spoken clearly, short notes most; on notes of a quarter second or less the vowel keeps more of the note against a long consonant after it | each brought to the dip of clear speech (4 to 9 dB under the vowel), by 6 dB at most; the vowel keeps 0.7 of a short note |

`breath` is the one element the strength does not scale: every manner but `plain` keeps the breaths quiet (0 to
0.3), because a loud breath is rarely wanted. `--set breath=0.5` gives the voice's own breaths back. Whether there
is a breath at all is not the performance's: `--breaths` (auto, few, none, score; `SingOptions.breaths`) says
where the voice breathes, and with `none` the element has nothing to shape. `toki cover` writes `none`.

`dynamics` and `diction` are the two to reach for when a take sounds even or its words run together:

    toki sing song.ust -o vocal.wav --set dynamics=0.8 --set diction=1
    toki sing song.ust -o vocal.wav --set dynamics=0.3      # nearer one level
    toki sing song.ust -o vocal.wav --set diction=0         # the consonants as the voice sings them

Nothing has to be set: the manner the engine picks has both (`lead` at 0.7: dynamics 0.56, diction 0.49), and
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

(The `engine:` line is how the file knows which lines are still the engine's. Leave it. A file without it is
taken as written, line for line. The file belongs to its score: note lines are found by the beat they start on.)

What can be written:

- at the top: `feel`, `strength`, `rev` (1 or 2), `style` (at revision 2), `seed`, `elements` (any of the eight), `rough_type`, `follow` (see below);
- in a section: `from`, `to` (beats), `kind` (`soft`, `mid`, `out`), `level` (dB), `scale` (how much of the manner
  the part gets), and any element or `rough_type` for that part alone, e.g.
  `- {from: 64, to: 96, kind: out, rough: 0.4, rough_type: growl, vibrato: 0.6}`. Move a boundary by changing
  `from` and `to`; add or remove sections freely;
- in a note line: `late` (ms; negative: early), `scoop`, `fall` (semitones), `fade` (dB at the note's end), `vib`
  (depth in semitones; 0: none), `dyn` (dB over its section's level), `rough` (0..1), `rough_type`, and any other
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
| `kobushi`, `kobushi_n` | cents, 1..3 | `kobushi_n` quick turns (one where it is left out) of 90 ms each, 30 ms apart, upward (below 0: downward), the first from 35 % of the note, earlier where they would not fit. Not on a note under 0.45 s (the length written in the score: notes written alike are treated alike, whichever way their frames were rounded and wherever the performance's timing has moved their starts; a performed score that is saved to a file and read again holds the lengths as performed). The turns are sung before the next note's consonant where they fit there. A note written that long that a feel file's `late` makes shorter gets the turns there is room for, each of them whole |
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
take is turned down by that much, as ever; nothing is clipped.

### The tone of a note

Four more note expressions change the balance of the sung audio itself (`hinase_toki/_tone.py`, numpy only). The
phrase is split into its harmonics and the noise between them with the pitch it was sung at, and each key moves
one part. No manner writes them yet: they are for a score or a feel file, and the styles to come are built on
them.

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

On such a voice the engine also writes `ten` on each note it gives a level to: 0.65 logit per dB the note is
asked over or under the song's middle level, times `dynamics` (none at `dynamics=0`), at most 3.2 either way
(about 1.5 of the voice's standard deviation of tension). Louder asked is more tense, softer less. A note's `ten`
moves over 8 frames at its edges. The constants are `TENSION` and `TENSION_MOST` in `hinase_toki/perform.py`.
`tilt` and the rest are written as before; a note that has its own `ten` keeps it.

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
from -4 to 2.5 logit (the design's first values, not yet checked against a voice's training data). A score is sung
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
raised, the gains on the harmonics within 6 dB together); nothing a person writes is clamped.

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
`python tools/perform_report.py` sings a short score in every manner and every kind of rough voice and prints
those numbers with `toki check`'s findings and the guards no take may fail (`audit.guards`: sound in rests, clicks,
breaths sung as notes, samples that are no number, the noise in the rests, the peak, what the ceiling turned the take down by, LUFS). Nothing in it hears whether a take is beautiful.
