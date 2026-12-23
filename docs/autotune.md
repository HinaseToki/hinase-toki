# Autotune

`toki tune` puts the notes of a sung recording right. It takes any recording of **one voice without a band**: a
person's, or a take of Toki's.

    toki tune vocal.wav -o tuned.wav                              # onto the key it fits best
    toki tune vocal.wav --key "D minor" -o tuned.wav              # onto the notes of a key
    toki tune vocal.wav --score song.ust -o tuned.wav             # onto a score
    toki tune vocal.wav --score song.ust --offset auto -o tuned.wav   # the score starts somewhere in the recording
    toki sing song.ust --tune hard -o vocal.wav                   # sung by Toki, then tuned onto its own score

In Python:

    from hinase_toki import Score, tune
    from hinase_toki._audio import read_wav_channels
    audio, rate = read_wav_channels("vocal.wav")
    done = tune.tune(audio, rate, score=Score.load("song.ust"), mode="natural")
    done.save("tuned.wav")
    done.report        # notes, cents_before, cents_after, left, ...
    done.notes         # each note: start, end, the pitch meant, sung and made

## Score or key

A **score** is the surer of the two: it says which note was meant, however far off it was sung. A note starts where the
voice changes, up to 0.12 s from where the score has it. A voice in another octave is corrected in its own octave.
`--offset` is the recording's time of the score's start (seconds), and `auto` looks for it up to 60 s either way.

With a **key** each note goes to the nearest note of the key, so one sung more than halfway to the wrong note goes to
the wrong note. A song that changes key needs a score, `--key chromatic`, or its parts tuned one by one.

## The settings

| | what it does | natural | pop | hard |
|---|---|---|---|---|
| `--amount` 0..1 | how far each note is moved onto its pitch | 1 | 1 | 1 |
| `--speed` ms | how long the voice keeps its own way into and out of a note; what drifts after that is ironed out. 0: a step from note to note | 100 | 35 | 0 |
| `--vibrato` 0..1 | how much of the vibrato stays | 1 | 0.5 | 0 |

A setting given by itself goes over the mode's: `--mode hard --vibrato 0.3`. `--a4 442` tunes to another A4.

## What is left alone

- Breath, s, t, k and everything else without a pitch, and every stretch already in tune: the same samples.
- A note sung more than 3.5 semitones from the one meant (another note, not a wrong one). The report counts them
  (`left`).
- The voice's colour: each period of the voice is moved as it was sung (TD-PSOLA), so the formants stay.

## What it cannot do

- **A mix.** Two voices at once, or a voice over a band, have no one pitch. Separate the voice first.
- A growl, a fry or a whisper has no steady period: such a stretch is left as sung, or may sound rougher.
- A score's `cents`, and slides written into it, are not the goal: a note goes to its written pitch.
- Nobody has judged the modes' numbers by ear; they were set by measurement.
