# hinase-toki

Hinase Toki, a Japanese singing voice (DiffSinger, ONNX), as a Python library and a `toki` command.

```bash
pip install hinase-toki
```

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

## Song making

```bash
pip install "hinase-toki[song]"
toki song examples/song/song.yaml        # harmony, a band from the MIDI, takes chosen, mixed and mastered
toki song explain                        # every song.yaml setting and its default
```

Extras: `[listen]` (Whisper hears the takes), `[judge]` (SingMOS naturalness), `[separate]` (Demucs), `[all]`.
A soundfont band needs FluidSynth and a `.sf2`; reading other audio and MP3 output need ffmpeg.

## License

Code: MIT. The voice model: CC BY-NC-SA 4.0 (non-commercial, credit "Hinase Toki").
