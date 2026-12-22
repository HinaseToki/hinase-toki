# Measured data

What the style bench has measured on the real voices ([the style meter](../style-meter.md)).

| file | holds | status |
| --- | --- | --- |
| `calibration_toki-1.5.json` | seed bands, the paired null band and the one-factor responses of Toki 1.5 on bench A | measured |
| `calibration_toki-1.6.json` | the same of Toki 1.6, with tension | measured |

The bench reads the file of the voice it sings with: a change smaller than three times its paired noise is not
counted as one. The one-factor steps are one seed each. Not measured by ear.

## Toki 1.5

| | `presence` (dB) | `h1h2` (dB) | `hnr` (dB) | `noise_hi` (dB) | `level` (dB) | `formant` (%) |
| --- | --- | --- | --- | --- | --- | --- |
| seed band (sd) | 0.14 | 0.07 | 0.10 | 0.16 | 0.06 | - |
| timing alone | 0.05 | 0.02 | 0.11 | 0.04 | 0.00 | 0.05 |
| `br+3` | +0.05 | +0.79 | -2.19 | +2.58 | +0.27 | +0.75 |
| `br-3` | -0.25 | -0.55 | +2.07 | -2.74 | -0.50 | -0.53 |
| `voi-3` | +0.73 | +0.25 | -1.24 | -0.27 | -1.59 | +0.07 |
| `gen+0.08` | +0.02 | -0.02 | -0.01 | -0.01 | -0.02 | -0.00 |
| `gen+0.2` | +0.04 | -0.04 | -0.02 | -0.02 | -0.05 | -0.00 |
| `vel1.2` | -0.27 | +0.02 | +0.45 | +0.08 | +0.53 | -0.02 |

## Toki 1.6

| | `presence` (dB) | `h1h2` (dB) | `hnr` (dB) | `noise_hi` (dB) | `level` (dB) | `formant` (%) |
| --- | --- | --- | --- | --- | --- | --- |
| seed band (sd) | 0.37 | 0.17 | 0.17 | 0.16 | 0.08 | - |
| timing alone | 0.02 | 0.00 | 0.03 | 0.19 | 0.03 | 0.03 |
| `br+3` | +0.24 | +0.17 | -2.44 | +2.43 | +0.07 | +0.06 |
| `br-3` | -0.36 | +0.17 | +2.27 | -2.40 | -0.04 | -0.02 |
| `voi-3` | +0.84 | +0.30 | -1.76 | -0.25 | -2.11 | +0.07 |
| `gen+0.08` | +0.02 | -0.01 | -0.02 | -0.00 | -0.02 | +0.00 |
| `gen+0.2` | +0.04 | -0.03 | -0.04 | -0.01 | -0.05 | +0.00 |
| `vel1.2` | -0.26 | -0.18 | +0.41 | +0.08 | +0.47 | -0.00 |
| `ten-3` | -2.12 | +3.38 | +0.20 | -0.31 | +0.03 | +0.63 |

## What they say

- **`gen` does next to nothing on either voice.** Up to 0.2 moves the formants by 0.00 %. At the ends of its range
  (1 and -1; four held vowels, one seed) it moves them by under 0.06 %, where a semitone would be about 6 %. The
  input is fed in its right range; the models do not answer to it. A way of singing that needs a brighter or
  darker body has to get it from the sung audio.
- **Breathiness (`br`) does what it says**: 3 dB asked, 2.4 to 2.7 dB of noise and 2.1 to 2.4 dB of
  harmonics-to-noise given. Presence hardly moves.
- **Tension (`ten`, Toki 1.6)** is the strongest tone control there is: 3 logit less takes 2.1 dB off the presence
  and adds 3.4 dB to H1-H2 (a slacker voice).
- **`vel` 1.2** adds about half a dB of level and no presence.

## Not measured yet

The tone shift (`shift`) and the C6-D6 take (`high_shift`): the engine has neither input. Tilt and the shout kind on
a stored take (`--offline`), and the shout manner's factors one at a time (`--ablate`).
