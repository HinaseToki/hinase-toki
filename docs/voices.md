# The voices

Since 17.1 the default voice (`latest`) is **Toki 1.6**,
[HinaseToki/toki-1.6](https://huggingface.co/HinaseToki/toki-1.6) (~575 MB). Before it, from 15.0 to 17.0, it was
**Toki 1.5**, [HinaseToki/toki-1.5](https://huggingface.co/HinaseToki/toki-1.5), which is still there by name.

## Toki 1.6 against Toki 1.5

Against Toki 1.5, Toki 1.6 takes a tension curve (its acoustic model has one) and carries a tension predictor
(the `tension/` folder, `"tension"` in its `toki.json`) that gives it that curve, so the performance engine moves
tension with the dynamics, softer less tense ([performance.md](performance.md#tension-on-a-voice-that-takes-it)).
Measured on the evaluation scores, against Toki 1.5: notes more than 50 cents off .018 against .026, faults per
100 notes 2.84 against 4.77, the recognizer's error rate the same within the method's noise; it holds its pitch
up to D#6/E6 where Toki 1.5 fails at C6. The r after く starts slightly shallower, and the change in tone colour
with the dynamics is small. Nothing was judged by ear. Toki 1.6 needs the engine of 17.0 or later, and the same
score and seed sing differently with it than with Toki 1.5.

### The `"tension"` entry of a voice's `toki.json`

```json
"tension": {"folder": "tension", "bias": 1.9}
```

is all Toki 1.6 writes; the other keys are optional and say how the performance engine may move the voice's
tension ([performance.md](performance.md#tension-on-a-voice-that-takes-it)):

| key | what it is | without it |
| --- | --- | --- |
| `folder` | the folder of the tension predictor (a second variance model) | needed |
| `bias` | logit added to all the predictor says | 0 |
| `per_db` | logit of `ten` per dB a note is asked under (over) the song's middle level | 4 |
| `under`, `over` | how far under and over the voice's own tension a note's `ten` goes at most | 6 and 0 |
| `slew` | logit per second the `ten` of neighbouring notes may differ by (from one note's start to the next one's); with it every note of a line first gets the mean of the line's values. `null` or 0: each note's own value, no limit | 8 |
| `range` | `[low, high]`: the tension the voice was trained on. The `ten` the engine wrote never takes the tension sung out of it; a `ten` a person wrote is sung as written and warned about where it does. `null`: no limit (the warning then holds a score against -4.0 to 2.5) | `[-4.0, 2.5]` |

`[-4.0, 2.5]` are the 5th and 95th percentile of the tension in Toki 1.6's training data
(`hinase_toki._limits.TRAINED`, the one place it is written). `per_db`, `under`, `over` and `slew` are numbers, 0
or more, and `range` two numbers, low first: anything else is refused when the voice is opened. The range holds
back only what the engine's `ten` adds: the predictor's own curve with the bias is sung as it is, also where it lies
outside the range by itself (on Toki 1.6 sung plain it often does, at the top: performance.md has the numbers),
and there a `ten` may bring it nearer to the range but not further from it. A voice whose acoustic model takes
tension but has no `"tension"` entry (its variance model predicts it) has no range.

## Keeping Toki 1.5

```python
voice = toki.load("toki-1.5")
```

```bash
toki sing score.txt -o vocal.wav --voice toki-1.5     # also toki render and toki bake
toki download toki-1.5
```

In a `.toki.yaml` project, `voice: toki-1.5`; in a `song.yaml`, `voice: {timbre: toki-1.5}`.

## OpenUtau

**The published OpenUtau voicebank is Toki 1.5's**, `HinaseToki_1.5` (`openutau/HinaseToki_1.5.zip` in
[HinaseToki/toki-1.5](https://huggingface.co/HinaseToki/toki-1.5)). **Toki 1.6's is made on your computer** from the
voice itself, in under a minute:

```bash
pip install "hinase-toki[export]"
toki voicebank toki-1.6 -o HinaseToki_1.6.zip     # then drop the zip onto OpenUtau, without unpacking it
toki bake song.ustx -o song_baked.ustx --singer HinaseToki_1.6
```

The zip has the same networks, tension included: OpenUtau asks one graph for every voice curve, so Toki 1.6's tension
networks are joined to it, and each graph draws the noise the library would have given it. The large weights are kept
in half precision, which moves the mel by about 0.01 dB (`--full` keeps them whole). OpenUtau needs the vocoder
`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep` ([openvpi/vocoders](https://github.com/openvpi/vocoders/releases))
once. The bank's dictionary also reads the lyrics of projects made for UTAU voices (`- か`, `a か`, `a R`), but phonemes
set by hand for another voice have to be reset, and the track's phonemizer has to be DiffSinger's Japanese one. A zip
made with 17.5 has no しゃ, しゅ or しょ, nor ゔ, うぃ, いぇ and the like: make it again.

A `.ustx` the library writes names `HinaseToki_1.5` unless `--singer` (`openutau.bake(..., singer=...)`) says otherwise.
Baked for the voice's own bank (`--voice toki-1.6 --singer HinaseToki_1.6`), a project also has the tension the score
asks for (TENC): a note's `ten` and a tension curve. Sung by Toki 1.5's bank, a project baked with Toki 1.6 has Toki 1.6's decisions (pitch line, dynamics, breathiness, ...)
in Toki 1.5's timbre and without tension; the project's comment says so. To bake for exactly that voice, bake with
`--voice toki-1.5`.

Because Toki 1.5 loses its pitch from C6, planning a score with notes at C6 or above for Toki 1.5 logs a warning
(`Voice.plan`, so `toki sing`, `toki render`; `toki song` and `toki cover` print it when the song's voice is
Toki 1.5), and so does `toki bake` with any voice, since the voicebank that sings the project is Toki 1.5's (the
report's `too_high` counts the sung notes; a breath written beside one is none). The notes are sung all the same.
