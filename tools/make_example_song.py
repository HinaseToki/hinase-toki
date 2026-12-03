"""Writes examples/song/: an original 8-bar song (melody, piano, bass, drums as MIDI; lyrics; score; song.yaml).

python tools/make_example_song.py
"""

from __future__ import annotations

from pathlib import Path

import mido

OUT = Path(__file__).resolve().parents[1] / "examples" / "song"
TEMPO, TPB = 112, 480
# (kana, MIDI note, beats); "-" is a rest
MELODY = [
    ("あ", 69, 1),
    ("お", 67, 0.5),
    ("い", 69, 0.5),
    ("そ", 72, 1),
    ("ら", 71, 0.5),
    ("に", 69, 1.5),
    ("-", 0, 3),
    ("ひ", 64, 0.5),
    ("か", 67, 0.5),
    ("り", 69, 1),
    ("が", 72, 0.5),
    ("ふ", 71, 0.5),
    ("る", 69, 3),
    ("-", 0, 2),
    ("て", 72, 1),
    ("を", 74, 0.5),
    ("の", 76, 0.5),
    ("ば", 74, 1),
    ("せ", 72, 1),
    ("ば", 71, 1),
    ("-", 0, 3),
    ("と", 69, 0.5),
    ("ど", 71, 0.5),
    ("く", 72, 1),
    ("よ", 71, 1),
    ("う", 69, 4),
]
CHORDS = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)] * 2  # Am F C G, one bar each


def _track(name: str, events: list[tuple[float, mido.Message]]) -> mido.MidiTrack:
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)])
    last = 0
    for beat, msg in sorted(events, key=lambda e: (e[0], e[1].type == "note_on")):
        tick = round(beat * TPB)
        tr.append(msg.copy(time=tick - last))
        last = tick
    return tr


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=TPB)
    meta = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(TEMPO), time=0)])
    mid.tracks.append(meta)
    ev, t = [], 0.0
    for kana, note, beats in MELODY:
        if kana != "-":
            ev += [
                (t, mido.Message("note_on", note=note, velocity=90, channel=0)),
                (t + beats, mido.Message("note_off", note=note, velocity=0, channel=0)),
            ]
        t += beats
    mid.tracks.append(_track("melody", ev))
    piano, bass, drums = [], [], []
    for bar, chord in enumerate(CHORDS):
        b0 = bar * 4.0
        for k in (0, 2):
            for n in chord:
                piano += [
                    (b0 + k, mido.Message("note_on", note=n, velocity=60, channel=1)),
                    (b0 + k + 1.9, mido.Message("note_off", note=n, velocity=0, channel=1)),
                ]
        for k in range(4):
            root = chord[0] - 12
            bass += [
                (b0 + k, mido.Message("note_on", note=root, velocity=80, channel=2)),
                (b0 + k + 0.9, mido.Message("note_off", note=root, velocity=0, channel=2)),
            ]
            for drum, at in ((36 if k % 2 == 0 else 38, 0.0), (42, 0.0), (42, 0.5)):
                drums += [
                    (b0 + k + at, mido.Message("note_on", note=drum, velocity=70, channel=9)),
                    (b0 + k + at + 0.1, mido.Message("note_off", note=drum, velocity=0, channel=9)),
                ]
    prog = [
        (0.0, mido.Message("program_change", program=0, channel=1)),
        (0.0, mido.Message("program_change", program=33, channel=2)),
    ]
    mid.tracks.append(_track("piano", piano + prog[:1]))
    mid.tracks.append(_track("bass", bass + prog[1:]))
    mid.tracks.append(_track("drums", drums))
    mid.save(OUT / "song.mid")
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    lines = [f"tempo: {TEMPO}"] + [
        f"- 0 {b:g}" if k == "-" else f"{k} {names[n % 12]}{n // 12 - 1} {b:g}" for k, n, b in MELODY
    ]
    (OUT / "score.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "lyrics.txt").write_text("あおいそらに ひかりがふる\nてをのばせば とどくよう\n", encoding="utf-8")
    (OUT / "song.yaml").write_text(
        "# an original song: `toki song examples/song/song.yaml` sings it with harmony, a MIDI band and a mix\n"
        "name: example\nscore: score.txt\ntempo: 112\nmidi: song.mid\nmelody_track: 1\nlyrics: lyrics.txt\n"
        "band: {source: synth}\ntakes: {seeds: [1, 2], again: [], retake: {rounds: 0}}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
