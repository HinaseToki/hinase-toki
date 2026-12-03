"""A score written in code, with per-note expression and a phoneme spelled out."""

import hinase_toki as toki

score = toki.Score(
    [
        toki.Note("そ", "C5", 1, scoop=0.5),
        toki.Note("ら", "B4", 0.5, port=0.06),
        toki.Note("に", "A4", 2.5, vib=0.3, vib_rate=5.5, vib_delay=0.4),
        toki.Note.rest(1),
        toki.Note("ひ", "E4", 0.5, br=3),  # breathier
        toki.Note("x", "G4", 0.5, phonemes=["k", "a"], ph_len=[0.08, None]),  # sung "ka", a long k
        toki.Note("り", "A4", 3, flat=1, dyn=-2),
    ],
    tempo=110,
)
toki.load("toki-1.4").sing(score, rules=False).save("notes.wav")
