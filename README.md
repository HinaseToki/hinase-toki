# hinase-toki

Hinase Toki, a Japanese singing voice (DiffSinger, ONNX), as a Python library and a `toki` command.

```bash
pip install hinase-toki            # Python 3.10+; or the wheel of a GitHub release
```

The voice: [HinaseToki/toki-1.4](https://huggingface.co/HinaseToki/toki-1.4) (also an OpenUtau voicebank).

```python
import hinase_toki as toki

voice = toki.load("toki-1.4")  # downloads the voice once (~490 MB)
score = toki.Score([toki.Note("か", "A4", 1), toki.Note("ぜ", "C5", 1, vib=0.3), toki.Note.rest(1)], tempo=120)
voice.sing(score).save("vocal.wav")
```

```bash
toki sing score.txt -o vocal.wav --tempo 120
```

Score file: one note per line, `lyric NOTE beats [key=value ...]`, rests `- 0 beats`, optional `tempo: 120`.
Lyrics are hiragana, katakana or Korean spelling of Japanese.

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

Lanes: pitch, dynamics, breathiness, voicing, gender, velocity, expr (`voice.info.controls` lists what a voice takes).

## Files

`Score.load` / `save`: `.txt`, `.toki.yaml` (a whole project), `.ustx` (OpenUtau), `.mid` with `lyrics=`.
`toki render song.ustx -o vocal.wav` sings an OpenUtau project with the recommended settings.
Tempo maps: `Score(notes, tempo=[(0, 120), (32, 140)])`.

## Song making

```bash
pip install "hinase-toki[song]"
toki song examples/song/song.yaml        # harmony, a band from the MIDI, takes chosen, mixed and mastered
toki song explain                        # every song.yaml setting and its default
```

Extras: `[listen]` (Whisper hears the takes), `[judge]` (SingMOS naturalness), `[separate]` (Demucs), `[all]`.
A soundfont band needs FluidSynth and a `.sf2`; reading other audio and MP3 output need ffmpeg.

## Examples

`examples/`: `sing.py`, `notes.py`, `curves.py`, `plan.py`, `retake.py`, `ustx.py`, and `song/` (song making).

## License

Code: MIT. The voice model: CC BY-NC-SA 4.0 (non-commercial, credit "Hinase Toki").
