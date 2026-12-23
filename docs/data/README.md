# Measured data

What the style bench has measured on the real voices ([the style meter](../style-meter.md)).

| file | holds | status |
| --- | --- | --- |
| `calibration_toki-1.5.json` | seed bands, the paired null band and the one-factor responses of Toki 1.5 on bench A | measured |
| `calibration_toki-1.6.json` | the same of Toki 1.6, with tension | measured |
| [`styles_rev2.md`](styles_rev2.md) | the eight styles of revision 2 against their targets and guards, both voices, both benches | measured |

The bench reads the file of the voice it sings with: a change smaller than three times its paired noise is not
counted as one. The one-factor steps are one seed each. Not measured by ear.

Both files were made again, every take sung anew, when the meter learnt to read a rise from its area (`attack`), the
noise against the note's level (`noise_rel`) and a whispered note apart (the levels' spread, every tone measure).
What did not change its definition read the same as before: harmonics-to-noise and `noise_hi` to 0.01 dB.

## Toki 1.5

| | `presence` (dB) | `h1h2` (dB) | `hnr` (dB) | `noise_hi` (dB) | `noise_rel` (dB) | `level` (dB) | `attack` (ms) | `formant` (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed band (sd) | 0.16 | 0.12 | 0.10 | 0.16 | 0.39 | 0.06 | 1.64 | - |
| timing alone | 0.05 | 0.04 | 0.11 | 0.04 | 0.06 | 0.00 | 1.01 | 0.05 |
| `br+3` | +0.09 | +0.79 | -2.19 | +2.58 | +2.26 | +0.27 | +0.57 | +0.75 |
| `br-3` | -0.24 | -0.54 | +2.07 | -2.74 | -2.23 | -0.50 | +0.62 | -0.53 |
| `voi-3` | +0.75 | +0.26 | -1.24 | -0.27 | +1.36 | -1.59 | -0.62 | +0.07 |
| `gen+0.08` | +0.01 | -0.02 | -0.01 | -0.01 | +0.01 | -0.02 | +0.01 | -0.00 |
| `gen+0.2` | +0.04 | -0.04 | -0.02 | -0.02 | +0.03 | -0.05 | +0.04 | -0.00 |
| `vel1.2` | -0.27 | -0.01 | +0.45 | +0.08 | -0.45 | +0.53 | -0.27 | -0.02 |

## Toki 1.6

| | `presence` (dB) | `h1h2` (dB) | `hnr` (dB) | `noise_hi` (dB) | `noise_rel` (dB) | `level` (dB) | `attack` (ms) | `formant` (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed band (sd) | 0.34 | 0.18 | 0.17 | 0.16 | 0.33 | 0.08 | 1.58 | - |
| timing alone | 0.04 | 0.01 | 0.03 | 0.19 | 0.17 | 0.03 | 0.03 | 0.03 |
| `br+3` | +0.29 | +0.19 | -2.44 | +2.43 | +2.44 | +0.07 | -0.14 | +0.06 |
| `br-3` | -0.29 | +0.17 | +2.27 | -2.40 | -2.34 | -0.04 | -0.07 | -0.02 |
| `voi-3` | +0.89 | +0.33 | -1.76 | -0.25 | +1.79 | -2.11 | -1.57 | +0.07 |
| `gen+0.08` | +0.02 | -0.02 | -0.02 | -0.00 | +0.02 | -0.02 | -0.00 | +0.00 |
| `gen+0.2` | +0.04 | -0.05 | -0.04 | -0.01 | +0.04 | -0.05 | +0.00 | +0.00 |
| `vel1.2` | -0.27 | -0.18 | +0.41 | +0.08 | -0.40 | +0.47 | +0.10 | -0.00 |
| `ten-3` | -2.26 | +3.41 | +0.20 | -0.31 | -0.39 | +0.03 | -0.08 | +0.63 |

## What they say

- **`gen` does next to nothing on either voice.** Up to 0.2 moves the formants by 0.00 %. At the ends of its range
  (1 and -1; four held vowels, one seed) it moves them by under 0.06 %, where a semitone would be about 6 %. The
  input is fed in its right range; the models do not answer to it. A way of singing that needs a brighter or
  darker body has to get it from the sung audio.
- **Breathiness (`br`) does what it says**: 3 dB asked, 2.4 to 2.7 dB of noise and 2.1 to 2.4 dB of
  harmonics-to-noise given. Presence hardly moves.
- **Tension (`ten`, Toki 1.6)** is the strongest tone control there is: 3 logit less takes 2.3 dB off the presence
  and adds 3.4 dB to H1-H2 (a slacker voice).
- **Voicing (`voi`) 3 dB less** sings 1.6 to 2.1 dB quieter; the noise stays, so the take is 1.4 to 1.8 dB noisier for
  its level.
- **`vel` 1.2** adds about half a dB of level and no presence.

## Not measured yet

The tone shift (`shift`) and the C6-D6 take (`high_shift`): the engine has neither input. Tilt and the shout kind on
a stored take (`--offline`), and the shout manner's factors one at a time (`--ablate`).
