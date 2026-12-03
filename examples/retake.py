"""Sing again only what you do not like: one phrase, or a stretch of seconds."""

import hinase_toki as toki

voice = toki.load("toki-1.4")
song = voice.sing(toki.Score.load("examples/score.txt"), seed=1)
song = voice.retake(song, phrase=1, seed=5)  # the second phrase with another take
song = voice.retake(song, at=(1.0, 1.6), seed=9)  # only these 0.6 s predicted again
song.save("retake.wav")
