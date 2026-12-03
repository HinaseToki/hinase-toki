"""Step by step: look at what the model predicted, change it, sing it."""

import hinase_toki as toki

voice = toki.load("toki-1.4")
plan = voice.plan(toki.Score.load("examples/score.txt"))
for p in plan:
    print(p.index, f"{p.start:.2f}s", " ".join(p.phonemes[1:-1]))
first = plan.phrases[0]
first.pitch[60:120] += 0.5  # half a semitone up for a while
first.durations[2] += 6  # a longer third phoneme (the curves follow)
plan = voice.replan(plan, keep="pitch", seed=7)
voice.render(plan).save("plan.wav")
