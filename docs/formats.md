# Score files

`Score.load` reads and `Score.save` writes a score by its file name. Only a `.toki.yaml` keeps everything; the
others keep what their format has a place for, and this page says what that is.

| File | Read | Written | Keeps |
|---|---|---|---|
| `.toki.yaml` | yes | yes | everything: notes with every expression, phonemes and their lengths, the tempo map, curves, phrase seeds, and how to sing it (voice, seed, feel, options, the options of the style it was performed in (`style_options`), rules, lyrics, time signatures, the OpenUtau singer and moved phonemes of a project it came from) |
| `.txt` | yes | yes | notes with every expression, phonemes and their lengths, the tempo map, and `written` (below) |
| `.ustx` (OpenUtau) | yes | yes | notes, the dictionary's lyrics, phonemes, vibrato, `cents` (OpenUtau's tuning), the tempo map, time signatures, curves (below) |
| `.ust` (UTAU) | yes | yes | notes, rests, breaths, the tempo map, and a note's dyn, vel, vibrato, scoop, fall, port, gen and br (below) |
| `.mid` | yes | no | read: one track's melody and its words (`Score.from_midi`) |

`Score.save` raises a `ScoreError` for `.mid`, `.midi`, `.wav`, `.flac`, `.mp3` and `.ogg` instead of writing a
text score into them: `voice.sing(score).save("vocal.wav")` sings a score into audio.

A `.txt` is UTF-8 (a byte order mark is skipped). A lyric with spaces in it, which is how a `.ustx` carries
phonemes (`k a cl`), is written in double quotes: `"k a cl" A4 1 ph=k,a,cl`.

A note of a performed score keeps which of its `br`, `voi` and `ten` the performance wrote, not a person
(`[あ, D5, 2, {ten: -1.5, auto: [ten]}]`): the warning of a score that leaves the range the voices were trained on
(docs/performance.md) is for what a person wrote only. Take a key out of `auto` when you change its value by hand.
Nothing sung reads it, and no other format keeps it.

A score performed in a style (`@2`) says on a note or rest whose start the style moved how many beats it is written with:
`[い, D5, 0.98, {rev: 2, written: 1}]`, in a `.txt` `い D5 0.98 written=1.0 rev=2`. The score rules (a whispered す, `center`
and `flat` on long notes) go by it. Take it out when you change such a note's length by hand. A `.ustx` and a `.ust` have
no place for it.

A `.toki.yaml` can name how it is sung:

```yaml
voice: toki-1.6
seed: 1
feel: lead:0.7        # toki render and toki sing perform it so (a manner, plain, or a .feel.yaml beside the
                      # project); toki sing's --feel wins
```

## UTAU (.ust)

```python
score.save("song.ust")  # warns of what a UST has no place for
back = toki.Score.from_ust("song.ust", expression=True)  # the note fields below read back
```

Written as UTAU reads it: 480 ticks a beat, Shift-JIS (cp932), or UTF-8 with `Charset=UTF-8` in `[#VERSION]` when
a lyric has no Shift-JIS spelling (Korean), CRLF line ends, `Mode2=True`. A tempo is written with two decimals
(`120.00`), or with every digit where two would change it. A breath is written `AP`, a rest `R`.

A tempo change goes on the note where it happens; a note (or breath) a tempo change falls inside is split, and its
later pieces are `+`, OpenUtau's extender, read back as one note. UTAU itself has no extender lyric, so in UTAU a
split note's later pieces are not held. A split note's expression is spread over its pieces so that it sounds
where it did: `Intensity` and the flags on every piece, `Velocity` and a scoop or port on the first, a fall at the
end of the last, the pitch points cut where the pieces meet, and a `VBR` on each piece the vibrato sings in (it
fades in in its first, out in its last, and goes on at the phase it reached).

A note's expression:

| Toki | UST field | Conversion |
|---|---|---|
| `dyn` (dB) | `Intensity` | 100 x 10^(dyn / 20), 1..200 (so -40 to +6 dB) |
| `vel` | `Velocity` | 100 + 100 x log2(vel), 0..200 (OpenUtau's VELC) |
| `vib`, `vib_rate`, `vib_delay`, `vib_in`, `vib_out` | `VBR` | length: the share of the note from `vib_delay` on (%); cycle: 1000 / `vib_rate` ms; depth: `vib` x 100 cents; fade in and out: `vib_in`, `vib_out` as % of the vibrato. Toki's own defaults (0.35 s in, 0.12 s out, 5.3 Hz) where a note leaves them out |
| `scoop` (semitones) | `PBS`, `PBW`, `PBY` | the third pitch point at -scoop x 10 (tenths of a semitone), back to the note over 160 ms, or its `scoop_ms` (at most half the note). The first two, on the same moment, are at the pitch of the note before where the two touch: UTAU and OpenUtau put a first point there whatever height it is given |
| `fall` (semitones) | `PBW`, `PBY` | the last pitch point, -fall x 10, over the note's last 200 ms (or half the note) |
| `port` (s) | `PBS`, `PBW` | a first point with no height (`PBS=0`: it starts on the note before), reached after port x 1000 ms |
| `gen` | `Flags` g | -gen x 100 x 5 / 12, -100..100 (OpenUtau's GENC) |
| `br` (dB) | `Flags` B | 50 + br / 0.24, 0..100 (50 is as sung) |

Values are whole numbers in UTAU, so a round trip comes back rounded: dyn to about 0.1 dB near 0 dB (within 1 dB
down to -26 dB), vel to about 0.7 %, br to 0.24 dB, gen to 0.024, the vibrato's timing to 1 % of the note. A
value beyond a field's range is clipped, and `save` says so: dyn below about -40 dB (`Intensity=1`; 0 would be
silence), a port longer than the note (or its first piece), a `vib_in` or `vib_out` longer than the vibrato, a
`vib` deeper than 2 semitones (`VBR` depth 200), a `vib_rate` outside about 1.95 to 100 Hz (a cycle of 512 to
10 ms); a `vib` under half a cent is left out, and said. `save`
also says when a note with both a scoop and a port keeps only the scoop, when a vibrato starts after its note
ends, when a negative `vib` is written as its size half a cycle on (it reads back positive), when a tempo change
is at or after the score's end, and when the score has no sung note (a UST of only rests reads back as no notes).

Not written, and named in the warning: the other expression (`ten`, `voi`, `rough`, `rough_type`, `cents`,
`high`, `center`, `vs`, `flat`, `expr`, `fit`, `tilt`, `art`, the tone keys `pres`, `pres_hz`, `press`, `asp`,
`sib`, the pitch gestures `kobushi`, `kobushi_n`, `flip`, `ovs`, `drop`, `drop_ms`, the vibrato's shape `vib_grow`,
`vib_ramp`, `vib_at`, and `lvib`, `on`, `rough_len`, a style's `keep` and `rev`, `exact`), phonemes and their lengths, curves, phrase seeds.
A rest at the very end of a score is written but not read back (a UST's notes end where its last sung note does).
A lyric that is phonemes (`k a cl`, how a `.ustx` carries a syllable its dictionary has no entry for) is written
in kana (`かっ`), which a UST reader reads as the same sounds.
A note `っ` on its own is read back as part of the note before it (`きゃ` then `っ` comes back as one `きゃっ`), as a
bank's stop sample is.

Reading (`Score.load`, `Score.from_ust`): a UST's lyric field holds a voicebank's sample names, and they are read
as what they mean (`Score.from_ust` lists them). The note fields above are read only with `expression=True`: a UST
made for a UTAU voicebank carries that bank's own vibrato and bends, and Toki's performance leaves a note's
expression alone, so reading them by default would change how every UST sings. Pitch points written by another
tool are read as near as they come: a first point with a height is a scoop (as `save` wrote one up to 17.5), one
without is a port, a last point off the note is a fall. Of the flags, `g` and `B` are read wherever they stand among the others (`Ng-10B80`,
`g+10`; `BRE0` is another flag, not `B`). A field that cannot be read is left out, and only that field. A file is
read as UTF-8 first, then Shift-JIS, then Korean (cp949), so a UTF-8 UST of `らららら` is read as written; Korean
bytes are nearly always valid Shift-JIS too, so a file that reads as Korean (EUC-KR, with Hangul in it) and not
as clean Japanese is Korean. An extender (`+`, `+~`) at the pitch of the note before it holds that note; at
another pitch it is a note of its own that holds the vowel (`ー`), as in a `.ustx`. A note with `Delta` and
`Duration` (UST 2.0) starts `Delta` ticks after the start of the note before and sounds for `Duration`, as OpenUtau
places it; where it would sound past the start of the next, it ends there. A `?` before a lyric is left out, and a
lyric OpenUtau takes for phonemes (`!k u`, `か [k u]`) is read as the kana sung so (`く`). A section starts at a line
that is `[#NAME]` alone, so a bracket in a lyric or in the project's name is part of the value.

## OpenUtau (.ustx)

A project's tracks are read one at a time: `Score.load(path)` reads the first track that has notes,
`Score.load(path, track=n)` any other, and `hinase_toki.openutau.Project.load` the whole project (README,
OpenUtau). `Score.save` writes a project of one track.

| OpenUtau | Toki lane | Conversion (as OpenUtau's DiffSinger renderer reads them) |
|---|---|---|
| PITD | pitch | cents, added to the model's pitch |
| DYN | dynamics | value / 10 dB; -240, its lowest, is silence (read as -96 dB) |
| BREC | breathiness | value x 0.12 dB (100 is 12 dB) |
| VOIC | voicing | (value - 100) x 0.12 dB |
| GENC | gender | -value x 12 / 5 / 100 (100 is 12 semitones down; the voice's range is 5) |
| VELC | velocity | 2^((value - 100) / 100), scaling |
| TENC | tension | value / 20 logit (100 is 5), added to the tension a voice that takes it sings |

A curve is read as OpenUtau samples it: at its default before its first point and after its last (a Toki curve
holds its last value), each part's curve within its part. So a curve that ends off its default is back at the
default a tick after its last point, and `Score.save` writes a curve Toki holds to the end with a last point at
the part's end, which reads back as the curve it was. Values are written as whole numbers within the curve's range
(OpenUtau's curves hold ints; a value beyond the range is clipped with a warning): a round trip comes back
rounded to 1 cent, 0.1 dB of dynamics, 0.12 dB of breathiness and voicing, 0.024 of gender. Two points at the same
time (a step) are written a tick apart. Because OpenUtau mutes a DYN of -240, dynamics under -23.9 dB are written as
-239 (clipped, with a warning), and only -40 dB or less as -240.

A note `AP` is read as a breath (`Note.breath`), as `toki bake` and DiffSinger write one. A lyric is read as
OpenUtau sings it: romaji (`ka`, `sha`) as kana, a phonetic hint (`か[k o]`) in the lyric's place, and any lyric that
starts with `+` (`+2`) as a held vowel. A phoneme override replaces the phoneme at its index (`か` with index 1 `o` is
`k o`); at an index the lyric has no phoneme at it does nothing, as in OpenUtau. So a note sung with more or fewer
phonemes than its lyric has is written with them as its lyric (`k a cl`).

A note's tuning is its `cents`. Pitch points that leave the note's pitch are added to the pitch curve, those before
the note starts measured from the note before it where the two touch, as OpenUtau adds them. A vibrato keeps its fade
in and out, and its drift is added to the pitch curve; its shift is left out, with a warning. Written, a vibrato is
clipped to OpenUtau's ranges (5 to 200 cents, a period of 5 to 500 ms) with a warning; one under half a cent is left
out, and one below 0 is written half a cycle on (shift 50). A project
saved before ustx 0.6 is read with its top-level `bpm`, `beat_per_bar` and `beat_unit`. A file that is not shaped
as a project (a note without a duration, a tempo without a bpm) raises a `ScoreError` that says what is wrong.

A curve is written in the mode its OpenUtau curve has: `add` (velocity: `scale`). A pitch curve that replaces the
pitch (`mode="replace"`, MIDI note numbers) is written as PITD cents from the note sung at each point (in a rest,
the note before it) and comes back as an `add` curve in cents. Any other mode (a `scale` pitch curve, a `replace`
dynamics curve, an `add` velocity curve) raises a `ScoreError` rather than writing a curve that means something
else; a `.toki.yaml` keeps it. Expr and roughness curves have no OpenUtau curve and are left out. `toki bake`
writes the engine's own decisions into a project instead (README, OpenUtau).
