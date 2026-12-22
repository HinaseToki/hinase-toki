# Measured data

What the style bench has measured on the real voices ([the style meter](../style-meter.md)).

**Status: not yet measured.** No calibration render has been made. The files here are empty forms.

| file | holds | status |
| --- | --- | --- |
| `calibration_toki-1.5.json` | seed bands, the paired null band and the one-factor responses of Toki 1.5 on bench A | not yet measured |
| `calibration_toki-1.6.json` | the same of Toki 1.6, with tension | not yet measured |

| table | Toki 1.5 | Toki 1.6 |
| --- | --- | --- |
| seed band of every measure (five plain seeds) | not yet measured | not yet measured |
| paired null band (timing only against plain) | not yet measured | not yet measured |
| response to one step of breathiness, voicing, gender, velocity | not yet measured | not yet measured |
| response to one step of tension | the voice takes none | not yet measured |
| response to the tone shift | the engine has no such input yet | the engine has no such input yet |
| the C6-D6 take | the engine has no `high_shift` yet | does not apply |
| tilt and the shout kind on a stored take (`--offline`) | not yet measured | not yet measured |
| the shout manner's factors one at a time (`--ablate`) | not yet measured | not yet measured |

To fill them, one short render after another:

    python tools/style_bench.py --calibrate --voice toki-1.6 --out docs/data/calibration_toki-1.6.json
    python tools/style_bench.py --calibrate --voice toki-1.5 --out docs/data/calibration_toki-1.5.json

Until a file's `status` is no longer `not measured` the bench uses no noise band from it: its thresholds are the
targets' own values and the smallest audible steps.
