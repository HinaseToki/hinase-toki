"""Curves over the song: a pitch bend, more breath at the end, a brighter voice throughout."""

import hinase_toki as toki

score = toki.Score.load("examples/score.txt")
score.curves["pitch"] = toki.Curve([(2.0, 0), (2.3, 60), (2.6, 0)], unit="cents")
score.curves["breathiness"] = toki.Curve([(6.0, 0), (9.0, 6)], unit="dB")
score.curves["gender"] = toki.Curve([(0.0, 0.15)], mode="replace")
toki.load("toki-1.4").sing(score).save("curves.wav")
