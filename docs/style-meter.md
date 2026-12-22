# The style meter: what a way of singing changes, in numbers

A way of singing (a manner, `--feel shout`) is only worth having when it can be heard, and what can be heard can
be measured. The meter measures a take; the bench sings the same score plain and styled with the same seed and
says what moved; the listening page asks a person. None of the three changes how anything is sung.

The noise bands every threshold leans on come from the calibration below, measured on Toki 1.5 and 1.6
([docs/data](data/README.md)). The eight styles have been measured against their targets on Toki 1.5 and Toki 1.6
([what they read](#what-the-styles-read)); nobody has listened to them.

## The meter (`hinase_toki._measure`)

numpy only, no model. It reads the audio, the pitch that was asked (the plan's f0) and the plan's phoneme times.

```python
from hinase_toki import _measure as ms

song = voice.sing(score, feel="plain", seed=1)
plain = ms.measure(song.audio, song.plan, None, score)  # {"notes": [...], "take": {...}}
styled = ms.measure(other.audio, other.plan, None, other.plan.performance.score)
ms.paired(styled, plain)  # the per-note differences' medians
```

A note's measures are taken on its vowel, over 30 to 90 % of the note. Levels are dB of the mean square. The
plan says where a vowel ends: the next note's consonant lies inside the end of the note before it, and nothing
of a vowel (level, tone, noise, pitch, vibrato) is read there or within 30 ms of the consonants beside it.
Without a plan (`--offline`, a score alone) the vowel's end is not known, and a note's numbers hold the
consonant that follows it.

| measure | what it is |
| --- | --- |
| `presence` | harmonic level at 2-5 kHz minus harmonic level under 1 kHz |
| `harm`, `noise` | harmonic and noise level in 0.1-1, 1-2, 2-4, 4-8 and 8-12 kHz |
| `low` | level under 250 Hz minus level at 250 Hz-1 kHz |
| `air` | level at 6-12 kHz minus level under 1 kHz |
| `sibilance` | level at 5-10 kHz on s, sh, ts, ch |
| `h1h2`, `h1a3` | the first harmonic minus the second; minus the strongest harmonic at 2.5-3.5 kHz |
| `hnr`, `cpp` | harmonics-to-noise ratio and cepstral peak prominence, on a note's steady stretch (the pitch moving under 4 semitones a second, 60 ms or more) |
| `noise_hi`, `noise_rel` | noise level at 2-8 kHz; the same less the note's level |
| `jitter`, `shimmer`, `sub`, `am` | cycle-to-cycle change of period and level (%), energy between the harmonics (dB), the level's movement at 30-80 Hz |
| `attack`, `release` | ms the vowel takes from 10 to 90 % of its level at a line's start (counted from the level its own consonant leaves), from 90 to 10 % at its end |
| `release_fade` | dB the last 60 ms of a line's last vowel lie under its middle |
| `level`, `level_sd`, `level_range` | a note's level; the notes' spread: sd, and 10th to 90th percentile |
| `follows_res` | the median absolute rest of sung against asked note level |
| `loudness`, `crest` | K-weighted loudness of the sung notes (LUFS without the gates); peak over level |
| `crest_mix` | `crest` after the mix's voice chain (the bench and the check, with the [song] extra) |
| `am_x` | how many times as much the level moves at 30-80 Hz on the notes made rough as on the same notes plain |
| `vib_recall`, `vib_share` | the share of the notes a vibrato was asked of (of all notes of 0.5 s or more) on which one was found |
| `vib_rate`, `vib_cents`, `vib_delay`, `lvib` | its rate (Hz), extent (cents each way), start (s into the note) and the level's swing at that rate (dB each way) |
| `scoop`, `scoop_share` | cents a note comes in under where it settles; the share of notes that do by 40 cents or more, of the notes that do not come up from the note before them |
| `gesture_gain`, `gesture_r` | the styled take's pitch less the plain take's, against the gesture asked: the share of it that was sung, and the correlation |
| `formant` | how far up the frequency axis the styled take's harmonic envelope lies from the plain take's, % |
| `late`, `onset_sd` | ms a vowel starts after its note as it was written (the plan's phoneme times against the score before the performance moved its notes); the spread over the notes |
| `leaks`, `clicks`, `rest_noise` | sound in the rests (a breath the score writes is not a rest), samples that jump, the rests' level under the voice |
| `high_ok` | a note at A5 or above: the harmonics stand at the pitch asked (a comb, not a pitch tracker) and not an octave off; a high note that is not sung is not ok |
| `off` | cents the steady part of a note sits from the note; an octave over or under reads 1200 |

Every measure reads back a value planted in a made-up signal before it may gate anything
(`tests/test_measure.py`): levels within 0.5 dB, pitch within 5 cents, rates within 0.2 Hz, the formant shift
within 0.7 %, rise times within 3 ms, and every planted vibrato of 20 cents or more each way is found.

What to know when reading the numbers:

- **A note whispered on purpose** (the devoice rule's す in かすと; `voi` of -10 dB or under) has no harmonics and
  lies about 17 dB under the notes beside it. Nothing that reads the voice (pitch, tone, harmonics-to-noise, a
  vibrato) is read on it, and it is no part of the notes' level spread. Three of bench A's 54 notes are such: with
  them the plain voice's `level_sd` read 4.0 dB (without them 0.8 to 0.9 on Toki 1.5 and 0.9 to 1.0 on Toki 1.6,
  seeds 1 to 3), and the pitch the comb found in their hiss read
  as notes up to an octave off.
- **`attack`** is not read off where 90 % is first touched. A sung vowel often comes up at once to about where
  it settles, dips by a dB or two and comes up again; whether that first swell touches 90 % turns on a few tenths of a
  dB, and the same syllable of one take read 8 and 160 ms. Read is the area the rise leaves open under the level the
  vowel settles at (the median from 80 to 250 ms into it), as the time of the straight ramp that leaves as much;
  within 1 dB of that level counts as risen.
- **`noise_rel`** says how noisy a take is, `noise_hi` how loud its noise is: a take sung 6 dB quieter has 6 dB
  less of the second and none less of the first.
- **Noise** is not what the harmonic mask leaves. Between close harmonics the mask never closes, and a 46 ms
  window's side lobes lie only 30 to 50 dB under a harmonic, so a clean voice would read as noisy. The noise is
  read from a second, longer spectrum (93 ms, a window whose side lobes lie 92 dB down) as the level of the bins
  away from every harmonic. `hnr` built on it reads planted ratios from 5 to 40 dB within 0.2 dB. Each frame of
  that spectrum is read along the pitch asked, so a vibrato does not smear its upper harmonics into those bins:
  with 110 cents each way the planted noise is read within 0.5 dB.
- **`hnr` and `cpp`** are read where the pitch asked moves under 4 semitones a second. The plan first said 1;
  the real voice's planned pitch moves faster than that inside most notes (a steady stretch on 9 of bench A's
  54 notes at 1, on 36 at 4). A note with a vibrato has no such stretch.
- **`formant`** needs each vowel on several pitches. One note knows its envelope only at its harmonics, and
  both takes know it at the same ones. For every shift tried the two takes' partials are moved against each
  other and one smooth envelope a vowel is laid through them all; the shift at which they agree best is read.
  `formant_pitches` in the result says how many pitches a vowel had. On bench B's pitches (every vowel on three)
  a planted shift of 3, 5 or 7 % is read within 0.7 %. A change of tone that is not a shift (a tilt) is not told
  from one.
- **`scoop`** of a note that comes up from the note before it holds the way between the two notes. Such notes
  (`glide`) are not counted in `scoop_share`.
- **An octave** over or under the pitch asked fills the comb the pitch is read with. The meter tells them apart
  by the odd harmonics (empty an octave over) and by what stands halfway between the harmonics (an octave under).
- **A vibrato** is read by fitting the note's pitch with what a style lays on it: a slow curve (where the pitch
  stays, and its drift) and one sine that sets in at some time, grows, and may fade or end before the note
  does. The rate (within 1.5 Hz of the one asked, 4 to 8 Hz when none was), the times and the extent are those
  that leave the least. The fit is a robust one: values far from it lose their say, so the way into a note (a
  scoop, the way up from the note before), the way out of it (a drop at a line's end) and a turn inside it (a
  kobushi) are left out and are no swing of the vibrato. A vibrato is found when the sine reaches 10 cents each
  way over a cycle and a half or more and most of what it runs over agrees with it. `vib_cents` is as far as it
  grows on the note, `vib_delay` where it reaches half of that; without a vibrato found, `vib_cents` is the
  swing of a sine over the whole note (0 on a straight one, with or without a scoop, a drop or a turn).
  Planted on the pitch itself and through audio, the tests read back within 0.2 Hz and 5 cents: a vibrato of
  32 to 110 cents that sets in at 0.42 to 0.6 s of a note of 0.8 to 1 s (under two cycles of it); 22 cents at
  4.5 to 5.2 Hz on a note of 0.5 s; 20 to 110 cents from the note's start beside a scoop of 80 to 220 cents;
  20 to 50 cents at 4.6 to 5.3 Hz before a drop of 200 or 300 cents on a note of 1 s; 110 cents behind one or
  two kobushi from a note of 0.8 s; and its delay within 50 ms beside a drift of up to 80 cents over the note.
  What is left over: under a scoop a vibrato cannot be told to have set in (its delay reads up to 60 ms past
  the scoop's end); a vibrato with under a cycle and a half between where it sets in and where the note or a
  drop ends is not found, and `vib_cents` is then the whole note's (low); one that is still growing when the
  note ends or a drop takes over, with under two cycles in between, reads within 10 cents and 0.3 Hz for the
  most part and up to 25 cents off at worst (how far it would have grown cannot be seen); on a note under 0.8 s that also
  scoops, the rate of a vibrato of 20 cents can read 0.4 Hz off (the extent holds), and beside a scoop that
  takes a third of the note the extent reads within 10 cents; a scoop and a drop that
  together take half of a note leave about 5 cents; and a rate over a quarter of the rate the pitch is read at
  (43 Hz) is not searched. The plain voice gives a long note a gentle vibrato by itself (the `vibrato`
  option), which the meter finds: `vib_share` of a plain take is not 0. A note's fit takes about 0.15 s (a held
  note of bench A), more on a note of several seconds.
- **`sub`** is read along the note's own pitch (the slow movement of its cycles' length is taken out first), so
  a vibrato on the note is no subharmonic: planted vibratos of 40 to 110 cents move it by under 1 dB at a
  noise 60 dB down, and a voice planted an octave under reads the same with and without one.
- **`gesture_gain`** is read where neither take's pitch runs from one note to the next.

The rough-voice measures (`cycles`, `hnr`, `roughness`) moved here from `hinase_toki.song.human`, and `clicks`
from `hinase_toki.song.judge`; both modules keep the names.

## The bench (`tools/style_bench.py`)

    python tools/style_bench.py shout --voice VOICE                        # bench A, seeds 1,2,3
    python tools/style_bench.py shout --voice VOICE --score my.toki.yaml   # your own song
    python tools/style_bench.py shout --voice VOICE --mix                  # after the mix's voice chain
    python tools/style_bench.py shout --voice VOICE --targets shout.yaml   # each target with a status

The two scores:

- `tests/data/bench_a.toki.yaml`: 24 s, A3-D5. One line three times (the bench has the first sung soft, the
  second mid, the third out), with four held notes of 1 s, two leaps of a sixth, a run of eight 0.2 s notes,
  every class of consonant and three line starts after rests.
- `tests/data/bench_b.toki.yaml`: 24 s, G3-A5. The five vowels held for 1.25 s each in three registers.

### What the targets are read on

The styles' own targets (`hinase_toki.styles`) are read the same way by the bench and by `toki style check`: both hand
the meter what `asked_of` reads off the two plans, and both read `crest_mix` after the same chain. Bench A has no
dynamics written on it, and the plain voice sings it as flat as it is written (80 % of its notes lie within
1.6 to 2.2 dB on Toki 1.5 and 1.8 to 2.4 dB on Toki 1.6, seeds 1 to 3). What is meant as the style's own spread
is therefore held against a number of its own (`abs`) and not against plain's:
`level_range` and `level_sd`, `crest_mix`, and `attack` where plain is as fast as a voice gets.

A targets file is a list. A target is a change, styled less plain (`late`, `vib_share`, `scoop_share` and
`vib_rate` as well); `abs` takes the styled take's own number instead. `vib_recall` and `high_ok` are the styled
take's own either way. A measure a style places on some notes only (`vib_cents`, `scoop`, `sub`, `am`) is read on
the notes it was asked of, `late` on the line starts. A name that is no measure is refused, and so are a
target with neither `min` nor `max` (any value would meet it) and a file that holds no target.

```yaml
- {measure: presence, min: 2.5, must: true, control: pres}
- {measure: h1h2, max: -2.0, guard: cer}
- {measure: hnr, min: 15, abs: true}
- {measure: harm.2, min: 1.5}
```

The pass rule: a target passes when every seed moved the same way and the median is past the threshold. The
threshold is the largest of the target's own value, the smallest audible step (band levels 1.5 dB, H1-H2 and HNR
2 dB, formants 3 %, onsets 10 ms, vibrato extent 10 cents, level range 2 dB) and 3 times the paired noise of the
calibration. A target whose range holds zero ("within 1.5 dB") and an absolute one are taken as written.

| status | meaning |
| --- | --- |
| `met` | passed |
| `at_bound(control)` | missed, and the control that moves it stands at its limit (`--at-limit pres,press`) |
| `guard(name)` | missed, and what would meet it trips a guard (`--tripped cer`, or a guard this run found tripped) |
| `below_noise` | missed: the change is under 3 times the paired noise, or under the audible step |
| `missed` | missed, and nothing above explains it |

The guards the bench checks by itself: every note within 50 cents of where the plain take has it on its steady
part, the gesture asked of the note taken out (`pitch_cents`: a drop asked on a short line end is no pitch that
is off; a note whispered on purpose, a devoiced す, has no pitch and none is read of it); every note the plain take sings read in the styled take as well (`pitch_read`); `high_ok`, no clicks,
no leaks, no squeaks (a leap the song's plan starts within 60 ms of the seam of two joined notes is none), no sung breaths, no more bad notes than plain, the render's ceiling gain no more than 1 dB
under plain's, the true peak under -0.1 dBFS. Words (CER) and naturalness (SingMOS) need a recogniser and a
judge, and squeaks, sung breaths and bad notes the [song] extra: a guard that was not measured is printed as
"not measured" (`null` in `--json`), never as ok, and is not held against the way of singing. The bench passes
when every must target is met and no measured guard is tripped. With `--mix` the true peak is still the take's
before the mix: the mix's voice chain ends at full scale whatever goes in (plain as well), so after it the peak
says nothing about the way of singing.

**Telling styles apart** (`--identify lead,sweet,shout`): each take is a point (its paired measures, each in
units of its seed band; a band is never taken smaller than a tenth of the measure's audible step, so that a
measure that happens to be the same on every plain seed does not decide alone). The centres are made from seeds 1 and 2 on bench A; seed 3 of bench A and seeds 1 and 2
of bench B are then named by the nearest centre. Passed when every style is named on 80 % of its held-out takes.

## What the styles read

The eight styles of revision 2, at full strength, against plain. Bench A: the median of seeds 1 to 3; bench B (long
vowels alone, G3 to A5): the middle of seeds 1 and 2. `*`: a target the style must meet. **Bold**: missed. `-`: nothing
to read it on. Measured, not judged by ear; the words (CER) and the naturalness (SingMOS) were not measured.

| style | measure | wanted | A, Toki 1.5 | A, Toki 1.6 | B, Toki 1.5 | B, Toki 1.6 |
| --- | --- | --- | --- | --- | --- | --- |
| lead | `vib_recall` * | 0.7 or more | 1.00 | 1.00 | 1.00 | 1.00 |
| lead | `vib_cents` (its own) * | 30 to 50 | 38.95 | 39.30 | 35.70 | 35.70 |
| lead | `vib_rate` (its own) * | 4.7 to 5.6 | 5.26 | 5.25 | 5.25 | 5.25 |
| lead | `level_range` | 3 or more | 5.74 | 5.52 | **-1.22** | **2.01** |
| lead | `gesture.scoop.gain` | 0.6 to 1.2 | 0.87 | 0.86 | 0.82 | 0.81 |
| lead | `presence` | -1.5 to 1.5 | 0.49 | 0.46 | 0.52 | 0.44 |
| lead | `follows_res` (its own) | 1.5 or less | 0.30 | 0.33 | 1.00 | 0.69 |
| sweet | `h1h2` * | 2 or more | 2.64 | 3.14 | 2.87 | 3.17 |
| sweet | `presence` | -3 to -1.5 | -2.64 | -2.41 | -2.05 | -1.79 |
| sweet | `hnr` | -6 to -2 | -2.68 | -3.14 | -3.80 | -4.58 |
| sweet | `attack` | 15 or more | 27.85 | 26.47 | **8.92** | 16.52 |
| sweet | `vib_rate` (its own) | 4.6 to 5.3 | 4.91 | 4.84 | 4.85 | 4.85 |
| sweet | `release_fade` | 3 or more | 5.23 | 5.04 | 5.95 | 5.79 |
| bright | `presence` * | 2.5 or more | 3.34 | 3.51 | 2.74 | 2.95 |
| bright | `h1h2` | -2 or less | -2.65 | -2.84 | -2.16 | -2.38 |
| bright | `noise_rel` | -1.5 or less | -2.22 | -2.22 | -2.63 | -2.63 |
| bright | `sibilance` | 0.5 or less | -0.78 | -0.67 | - | - |
| bright | `vib_rate` (its own) | 5.4 to 6 | 5.66 | 5.64 | 5.58 | 5.58 |
| rock | `presence` * | 2.5 or more | 3.27 | 3.60 | 2.91 | 2.64 |
| rock | `sub` * | 10 or more | 16.95 | 15.65 | 16.45 | 15.50 |
| rock | `am_x` * | 3 or more | 3.93 | 4.17 | 3.83 | 4.40 |
| rock | `h1h2` | -3 or less | -3.37 | -3.58 | **-2.91** | -3.48 |
| rock | `level_sd` (its own) | 3 or less | 1.52 | 1.33 | 0.61 | 0.50 |
| rock | `gesture.drop.gain` | 0.6 to 1.2 | 1.08 | 1.06 | 1.04 | 1.05 |
| rock | `hnr` | -2 to 2 | 0.75 | 0.74 | 1.15 | 1.54 |
| rock | `crest_mix` (its own) | 13.5 or less | 12.61 | 12.38 | **14.35** | **14.04** |
| shout | `presence` * | 3 or more | 4.28 | 4.08 | 3.54 | 3.62 |
| shout | `level_range` (its own) * | 6 or less | 3.45 | 3.38 | 1.39 | 1.36 |
| shout | `h1h2` | -2.5 or less | -3.78 | -3.85 | -3.14 | -3.15 |
| shout | `attack` (its own) | 15 or less | **18.07** | **17.15** | **20.47** | 14.51 |
| shout | `hnr` (its own) | 15 or more | 24.06 | 23.78 | 21.79 | 22.64 |
| shout | `noise_rel` | -2 or less | -2.52 | -2.50 | -2.48 | -2.95 |
| close | `presence` * | -2.5 or less | -4.56 | -4.92 | -3.24 | -3.10 |
| close | `h1h2` * | 3 or more | 3.84 | 5.21 | 3.85 | 4.68 |
| close | `hnr` | -8 to -4 | -5.48 | -5.51 | -7.25 | -7.32 |
| close | `vib_share` (its own) | 0.2 or less | 0.00 | 0.00 | 0.17 | 0.17 |
| close | `attack` | 20 or more | **12.35** | **16.97** | **6.93** | 22.66 |
| close | `loudness` | -3 to -1 | -1.97 | -2.40 | -2.06 | -2.32 |
| clear | `vib_share` (its own) * | 0.1 or less | 0.00 | 0.00 | **0.13** | **0.17** |
| clear | `onset_sd` (its own) | 10 or less | 3.38 | 3.38 | 2.90 | 2.90 |
| clear | `noise_rel` | -2 or less | -3.43 | -3.46 | -5.02 | -5.21 |
| clear | `hnr` | 2 or more | 3.52 | 3.60 | 5.14 | 5.39 |
| clear | `scoop_share` | 0.05 or less | -0.04 | -0.07 | 0.00 | **0.17** |
| husky | `hnr` * | -6 or less | -7.21 | -6.93 | -10.05 | -10.42 |
| husky | `h1h2` | 3 or more | 3.78 | 6.43 | 3.85 | 6.12 |
| husky | `cpp` | -3 or less | -4.58 | -4.80 | -3.19 | -3.01 |
| husky | `noise_rel` | 5 or more | 7.60 | 7.41 | 12.70 | 13.03 |
| husky | `jitter` (its own) | 0.8 to 2 | 1.67 | 1.49 | 1.43 | 1.46 |

On bench A every must target is met on both voices, on every seed, and no guard trips. What is not met:

- **`shout`: `attack`.** Plain takes 13 to 17 ms by itself, and none of the controls tried makes a vowel rise faster on
  both voices: the growl, the tone, the breath, the consonants (`vel`, `vs`, diction), the timing, the scoops and the
  voice's `attack` option (which is the pitch's). It needs a control of its own.
- **`close`: `attack`.** `on` is at its limit of 60 ms. What it adds to a line's start differs from line to
  line: 30 to 60 ms on some, next to nothing on others, so the median of eight starts moves from seed to seed, 8 to
  29 ms (`sweet` as well: 15 to 37 ms, met by its median).
- **Bench B** has no dynamics, three line starts and no sibilant. There `clear` misses a must target: `vib_share`, 2 or
  3 of 15 notes. It is the voice's own single turn of 40 cents at the end of a note before the next vowel, on the same
  notes in plain, and read as a vibrato. These miss there too: `lead`'s `level_range`, `rock`'s `crest_mix`, on
  Toki 1.5 `rock`'s `h1h2` (-2.91, wanted -3 or less) and the `attack` of `sweet`, `shout` and `close` (three line
  starts; on Toki 1.6 at seed 2 only), on Toki 1.6 `clear`'s `scoop_share` (0.17, wanted 0.05 or less: at seed 1 one
  note more than plain, of the three it is read on), and `husky`'s `cpp` at seed 2 on both voices, though not in the
  middle of the two seeds. `husky` on Toki 1.5 has one bad note more than plain at seed 1 (A5: the pitch tracker
  loses it in the noise, the comb finds it 3 cents off).
- **After the mix's voice chain** (bench A, seed 1) every must target is still met; the compressor takes back most of
  `on` (`attack` of `sweet` and `close`), of `lead`'s level range and of `close`'s lower level.

**Telling them apart** (`--identify`'s rule on the same takes): Toki 1.6 passes, every style named on every held-out
take. Toki 1.5 does not: `bright` is taken for `shout` on one of its three (bench B, seed 1); the other seven are named
each time. `bright` and `shout` are the nearest two: an audible step apart on three measures.
The last changes to `bright` (`press`, `asp`, `sib`, `range`) and to `close` (`offset`; on Toki 1.6 `pres`) were made after these
takes had been read, seed 3 and bench B included, so for those two they are no longer an independent check.

How loud each is against plain (dB, bench A, median of the seeds):

| style | Toki 1.5 | Toki 1.6 |
| --- | --- | --- |
| lead | -2.00 | -2.08 |
| sweet | -1.92 | -2.19 |
| bright | -0.93 | -1.01 |
| rock | -0.66 | -0.75 |
| shout | -0.64 | -0.74 |
| close | -1.97 | -2.40 |
| clear | -1.41 | -1.38 |
| husky | -3.03 | -3.37 |

## The calibration

27 short renders over the two voices. To make them again, into a new file:

    python tools/style_bench.py --calibrate --voice toki-1.6 --list        # what it would render
    python tools/style_bench.py --calibrate --voice toki-1.6 --out calibration_toki-1.6.json
    python tools/style_bench.py --calibrate --voice toki-1.5 --out calibration_toki-1.5.json

The file is written whole after every render, so a run that is stopped goes on where it was (`--step plain_seed3` makes
one). It holds each step's measures, `seed_band` (each measure's spread over five plain seeds), `paired_noise`
(what timing alone changes at one seed: the null band of every paired measure) and `response` (what one step of
one input changes: breathiness, voicing, gender, velocity, tension). The bench reads the file of the voice it
sings with, and refuses one that stands under that voice's name and says it is another voice's.

Steps this engine cannot make yet are written into the file as skipped, with the reason: the tone shift (no
`shift` on a note), tension on a voice that takes none, and the C6-D6 take (no `high_shift` option).

Two more checks belong to the calibration, have not been run, and need takes that are not in this repository:

    python tools/style_bench.py --offline take.wav --score take.toki.yaml  # no model: tilt +3 dB and the shout
                                                                           # kind at 0.4 and 0.8 on a stored take
    python tools/style_bench.py --ablate song.toki.yaml --voice VOICE --beats 32:64 --out ablation.json

`--offline` settles what `tilt` and the `shout` kind do to presence, to the bands and to the spectral centroid of
a real take; `--ablate` sings a manner's four factors (tilt, gender, vowel breathiness, the rough kind) one at a
time against plain.

## The listening page (`tools/style_listen.py`)

    python tools/style_listen.py shout --voice VOICE --out listen/
    python tools/style_listen.py --verdict answers_3fa2c1.json --key listen/listen_3fa2c1.key.json

One page a way of singing, needing nothing from the network: for each of three takes the plain and the styled
take as A and B in an order drawn for each, and three questions (which is the styled one, which way of singing
is it among sixteen, does it sound processed). The file names say nothing; the key lies beside the page. A take
counts when the way of singing was named right and "processed" was answered no; two of three have to count (a
page of one take cannot pass; of a page of more takes, two thirds of them). A key that is not what the page wrote
(no way of singing named, a take without its A or B, a take listed twice) is refused, as are answers that hold a
take twice. Seeds are whole numbers from 1 to 999999999, for both tools.
