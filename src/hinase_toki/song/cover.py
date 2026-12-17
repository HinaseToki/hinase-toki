"""A song from the file you have, in one command:

    toki cover song.mid                                   the tune sung with the file's words, its other tracks as the band
    toki cover song.mid --lyrics words.txt --backing inst.mp3
    toki cover main.ust harm_r.ust:1:-10 harm_l.ust:-1:-10 --backing inst.wav
    toki cover song.ustx --quick                          one take, no retakes: a draft in a fraction of the time

The first file is the lead (.mid, .ust, .ustx, .txt, .toki.yaml).  The files after it are other sung parts, each
`file[:pan[:dB under the lead]]` (pan -1 left .. 1 right).  What it does is write a song folder (the scores as
Toki sings them, the band's MIDI or recording, a song.yaml that says all of it) and run `toki song` on it: the
same takes, retakes, harmony, band, mix and report, and the folder is yours to edit and run again.

--through and --breath are for UST files (see Score.from_ust): gaps up to --through beats inside a line are sung
through; breaths shorter than --breath beats grow or go.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import yaml

from ..score import Note, Score

AUDIO = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac")


def load(
    path: Path, *, lyrics: str | None = None, track: int | None = None, through: float = 0.0, breath: float = 0.0
) -> Score:
    """A part's score from whatever file it is."""
    name = path.name.lower()
    if name.endswith(".ust"):
        return Score.from_ust(path, through=through, breath=breath)
    if name.endswith((".mid", ".midi")):
        return Score.from_midi(path, track=track, lyrics=lyrics)
    return Score.load(path)


def one_tempo(score: Score) -> tuple[Score, float]:
    """The score with every note at its real time, counted in beats of its first tempo (what `toki song` sings:
    a song at one tempo), and that tempo."""
    tempo = score.tempo
    if tempo is None:
        raise ValueError("the score has no tempo (a `tempo: 120` line)")
    if isinstance(tempo, (int, float)):
        return score, float(tempo)
    first = float(tempo[0][1])
    out: list[Note] = []
    beat = 0.0
    for n in score:
        a, b = score.time_at(beat), score.time_at(beat + n.beats)
        out.append(n.replace(beats=(b - a) * first / 60))
        beat += n.beats
    return Score(out, first), first


def band_track(midi: Path, track: int) -> int | None:
    """The melody's track as `toki song` numbers the file's tracks (a file with every instrument on one track is
    split by channel there): the same number when both count the same tracks, else None."""
    import mido

    from ._midi import MidiFile

    return track if len(MidiFile(midi).tracks) == len(mido.MidiFile(str(midi)).tracks) else None


def prepare(
    lead: Path,
    out: Path,
    *,
    voices: list[tuple[Path, float, float]] | None = None,
    lyrics: Path | None = None,
    track: int | None = None,
    backing: Path | None = None,
    offset: float | None = None,
    through: float = 0.0,
    breath: float = 0.0,
    quick: bool = False,
    loudness: float | None = None,
) -> Path:
    """Writes the song folder `out` and returns its song.yaml."""
    out.mkdir(parents=True, exist_ok=True)
    words = lyrics.read_text(encoding="utf-8") if lyrics else None
    is_midi = lead.suffix.lower() in (".mid", ".midi")
    if is_midi and track is None:
        info = Score.midi_tracks(lead)
        track = max(info, key=lambda t: (t["score"], -t["index"]))["index"] if info else None
    score, tempo = one_tempo(load(lead, lyrics=words, track=track, through=through, breath=breath))
    score.save(out / "score.txt")
    spec: dict[str, Any] = {"name": out.name, "score": "score.txt", "tempo": round(tempo, 6)}
    if lyrics:
        shutil.copyfile(lyrics, out / "lyrics.txt")
        spec["lyrics"] = "lyrics.txt"
    if backing:
        if backing.suffix.lower() not in AUDIO:
            raise ValueError(f"{backing}: the backing is a recording ({', '.join(AUDIO)})")
        shutil.copyfile(backing, out / f"backing{backing.suffix.lower()}")
        spec["band"] = {"source": "audio", "audio": f"backing{backing.suffix.lower()}"}
        if offset is not None:
            spec["band"]["offset"] = offset
    elif is_midi and track is not None and band_track(lead, track) is not None:
        shutil.copyfile(lead, out / "song.mid")
        spec.update(midi="song.mid", melody_track=band_track(lead, track))
    else:  # a tune alone (a UST, a score, a MIDI whose tracks cannot be told apart): the voices without a band
        spec["band"] = {"source": "none"}
        spec["harmony"] = {"enabled": False}  # the second voice follows the band's loud stretches: there are none
    parts = []
    for i, (path, pan, db) in enumerate(voices or []):
        part, _ = one_tempo(load(path, lyrics=None, through=through, breath=0.0 if not breath else 1e9))
        part.save(out / f"voice{i + 1}.txt")
        parts.append({"score": f"voice{i + 1}.txt", "pan": pan, "db": db})
    if parts:
        spec["voices"] = parts
        spec["harmony"] = {"enabled": False}  # the song brings its own harmonies
    if loudness is not None:
        spec["mix"] = {"loudness": float(loudness)}
    for src in [lead, *(p for p, _, _ in voices or [])]:  # what the score's author asks of those who use it
        for readme in sorted(src.parent.glob("*.txt")):
            if src.suffix.lower() == ".ust" and any(
                k in readme.name.lower() for k in ("read", "りどみ", "規約", "利用")
            ):
                shutil.copyfile(readme, out / f"terms_{readme.name}")
    if quick:
        spec["takes"] = {"seeds": [1], "again": [], "retake": {"rounds": 0}}
        spec["assemble"] = {"post": False}
    spec["tidy"] = False if lead.suffix.lower() in (".ust", ".ustx") else {}  # a UST is sung as written
    path = out / "song.yaml"
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def voice_arg(text: str) -> tuple[Path, float, float]:
    """`file[:pan[:dB]]` (a Windows drive letter's colon is not a separator)."""
    bits = text.rsplit(":", 2)
    nums: list[float] = []
    while len(bits) > 1:
        try:
            nums.insert(0, float(bits[-1]))
        except ValueError:
            break
        bits.pop()
    path = Path(":".join(bits))
    pan, db = (nums + [0.0, -8.0][len(nums) :])[:2] if len(nums) <= 2 else (nums[-2], nums[-1])
    if not -1.0 <= pan <= 1.0:
        raise argparse.ArgumentTypeError(f"{text}: pan is -1 (left) .. 1 (right)")
    return path, pan, db


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="toki cover", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("lead", type=Path, help="the lead: .mid, .ust, .ustx, .txt or .toki.yaml")
    ap.add_argument("voices", nargs="*", type=voice_arg, help="other sung parts: file[:pan[:dB under the lead]]")
    ap.add_argument("-o", "--out", type=Path, help="the song folder (default: <lead's name>_cover next to it)")
    ap.add_argument("--lyrics", type=Path, help="the words in kana or Korean spelling (a .mid: one syllable a note)")
    ap.add_argument("--track", type=int, help="a .mid's melody track (default: the likeliest, see toki tracks)")
    ap.add_argument("--backing", type=Path, help="a recording to sing over (set in time with the voice)")
    ap.add_argument("--offset", type=float, help="the recording's time (s) of the score's start (default: found)")
    ap.add_argument("--through", type=float, default=0.0, help="a UST: gaps up to this many beats are sung through")
    ap.add_argument("--breath", type=float, default=0.0, help="a UST: breaths shorter than this many beats grow or go")
    ap.add_argument("--loudness", type=float, help="the mix's loudness in LUFS (default -15; -14 streaming, -10 loud)")
    ap.add_argument("--quick", action="store_true", help="one take, no retakes: a draft")
    ap.add_argument("--no-run", action="store_true", help="write the song folder and stop")
    a = ap.parse_args()
    for f in [a.lead, a.lyrics, a.backing, *(v[0] for v in a.voices)]:
        if f is not None and not f.is_file():
            raise SystemExit(f"no file {f}")
    out = a.out or a.lead.with_name(a.lead.stem + "_cover")
    spec = prepare(
        a.lead, out, voices=a.voices, lyrics=a.lyrics, track=a.track, backing=a.backing, offset=a.offset, through=a.through,
        breath=a.breath, quick=a.quick, loudness=a.loudness,
    )  # fmt: skip
    print(f"song folder: {out} (edit {spec.name} and run `toki song {spec}` to make it again)", flush=True)
    terms = sorted(out.glob("terms_*"))
    if terms:
        print(
            f"the score's terms of use are in {', '.join(t.name for t in terms)}: read them before sharing the song",
            flush=True,
        )
    if a.no_run:
        return
    from . import run as rn
    from . import spec as sp

    rn.build(sp.load(spec), None, None)


if __name__ == "__main__":
    main()
