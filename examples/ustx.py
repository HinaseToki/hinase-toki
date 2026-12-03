"""OpenUtau round trip: write a .ustx to edit in OpenUtau, read it back and sing it with the library."""

import hinase_toki as toki

score = toki.Score.load("examples/score.txt")
score.save("song.ustx")  # open in OpenUtau, edit, save
again = toki.Score.load("song.ustx")
toki.load("toki-1.4").sing(again).save("ustx.wav")  # or: toki render song.ustx -o ustx.wav
