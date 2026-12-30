"""A song from the file you have, in one command:

    toki cover song.mid                                   the tune sung with the file's words, its other tracks as the band
    toki cover song.mid --lyrics words.txt --backing inst.mp3
    toki cover main.ust harm_r.ust:1:-10 harm_l.ust:-1:-10 --backing inst.wav
    toki cover song.ustx --quick                          one take, no retakes: a draft in a fraction of the time
    toki cover main.ust --backing short.mp3 --feel bright:0.8 --mix dry --no-harmony

The first file is the lead (.mid, .ust, .ustx, .txt, .toki.yaml).  The files after it are other sung parts, each
`file[:pan[:dB under the lead]]` (pan -1 left .. 1 right).  What it does is write a song folder (the scores as
Toki sings them, the band's MIDI or recording, a song.yaml that says all of it) and run `toki song` on it: the
same takes, retakes, harmony, band, mix and report, and the folder is yours to edit and run again.

The song is performed (hinase_toki.perform: timing, entries, releases, vibrato, dynamics, a rough voice where
singers put one), exactly as written (exact).  --feel names the manner (close, lead, rock, bright, sweet,
clear, husky, shout, exact, with a strength: husky:0.6), a .feel.yaml file with every detail, or plain: the voice alone, as
before 17.0.  It is written into song.yaml (feel: ...), and each run writes the choices it made to cover/feel.yaml.
--mix names a mix (sweet, dry, bright, loud); --no-harmony leaves the second voice out.

A cover keeps breath sounds to a minimum: song.yaml gets `voice: {breaths: none, vowel_br: -6}` (no breaths, less
air in the vowels) and `assemble: {post: [splice, attacks, booth], lead: 0.18}` (the post pass adds no breaths
from the takes, and a rest between phrases is silent up to the next note's consonant, as one inside a phrase is).  --breaths few breathes only in rests
of 0.6 s or more, score only where the score writes a breath (AP); either writes only `voice: {breaths: ...}`.
--breaths auto writes none of these settings: the song breathes as covers did before (before each phrase and in
its rests, and the post pass adds breaths from the takes).

A backing shorter than the score (a short version of the song): when the recording ends before the score does,
only the notes it covers are written, and the command says so.  That needs to know where the recording sits:
--offset (the recording's time of the score's start; negative when the recording starts after it), or the place
found by lining it up with the sung notes when that is sure (confidence 4 or more).

A score's curves: the song folder's score is a .txt, which holds none, so its dynamics and breathiness are written on
the notes, and any other curve is named and left out. Such levels do not change how the song is sung: without --feel
it is exact, as it is without them.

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
MINIMAL_VOWEL_BR = -6.0  # breaths none: every sung vowel this many dB less breathy (spec.VOICE has -3)
MINIMAL_LEAD = 0.18  # breaths none: a rest between phrases is silent up to this many s before the next note, as
# a rest inside one is (assemble.clean_rests' inner_lead: room for the next consonant, an s or ts about .15 s)


def load(
    path: Path, *, lyrics: str | None = None, track: int | None = None, through: float = 0.0, breath: float = 0.0
) -> Score:
    """A part's score from whatever file it is."""
    name = path.name.lower()
    if name.endswith(".ust"):
        return Score.from_ust(path, through=through, breath=breath)
    if name.endswith((".mid", ".midi")):
        return Score.from_midi(path, track=track, lyrics=lyrics)
    return Score.load(path, track=track if name.endswith(".ustx") else None)  # a .ustx has tracks too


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
    whole = Score(out, first)
    whole.curves = dict(score.curves)  # their points are in seconds: they stay where they are
    return whole, first


def recording_span(
    backing: Path, score: Score, tempo: float, offset: float | None
) -> tuple[float | None, float, dict[str, Any]] | None:
    """(offset, the recording's length s, how it was found) for a backing under a score: the offset given, or
    found by band.align_score when that is sure (confidence 4 or more; else None).  None when the file cannot be
    read here (the run will say)."""
    from .._audio import SR
    from . import band as bd

    try:
        left, right = bd.stereo(backing)
    except Exception:  # not audio this machine can read (no ffmpeg, a broken file)
        return None
    seconds = len(left) / SR
    if offset is not None:
        return float(offset), seconds, {"by": "given"}
    sung, at = [], 0.0
    for n in score:
        if n.midi is not None and n.lyric not in ("", "AP"):
            sung.append((score.time_at(at), score.time_at(at + n.beats) - score.time_at(at), int(n.midi)))
        at += n.beats
    got = bd.align_score(sung, (left + right) / 2, tempo)
    return (float(got["offset"]) if got["confidence"] >= 4 else None), seconds, got


def cut_to(score: Score, end: float, over: float = 0.25) -> tuple[Score, int]:
    """The score up to `end` seconds: the notes that end by then (a note may run `over` s past it), nothing after
    the first that does not, no rest or breath left at the end.  Returns it and how many sung notes went."""
    keep: list[Note] = []
    beat = 0.0
    for n in score:
        if score.time_at(beat + n.beats) > end + over and n.midi is not None:
            break
        keep.append(n)
        beat += n.beats
    while keep and keep[-1].midi is None:
        keep.pop()
    sung = lambda ns: sum(n.midi is not None and n.lyric not in ("", "AP") for n in ns)  # noqa: E731
    return score._with(keep), sung(score) - sung(keep)


def band_track(midi: Path, track: int) -> int | None:
    """The melody's track as `toki song` numbers the file's tracks (a file with every instrument on one track is
    split by channel there): the same number when both count the same tracks, else None."""
    import mido

    from ._midi import MidiFile

    return track if len(MidiFile(midi).tracks) == len(mido.MidiFile(str(midi)).tracks) else None


def _write(score: Score, path: Path) -> None:
    """The score as a .txt, which holds no curves: its dynamics and breathiness become the notes' own levels
    (feel.bake), and any other curve is named as left out."""
    from . import feel

    baked = feel.bake(score)
    if baked.curves:
        print(
            f"{path.name}: no place for the score's curves over {', '.join(sorted(baked.curves))}; "
            "`toki sing` sings them",
            flush=True,
        )
        baked.curves = {}
    baked.save(path)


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
    feel: str | None = None,
    mix: str | None = None,
    harmony: bool = True,
    breaths: str = "none",
) -> Path:
    """Writes the song folder `out` and returns its song.yaml.  feel: how it is performed, written into song.yaml
    (a manner, "manner:strength", a .feel.yaml file, "plain"; None: exact); mix: a
    named mix; harmony=False: no second voice; breaths: where she breathes (none: as few breath sounds as can be,
    see the module's notes).  A backing that ends before the score does: only the notes it covers are written."""
    from .. import perform as pf
    from .._score import BREATHS
    from . import spec as sp

    sp.mix_preset(mix)  # an unknown name: said before anything is written
    pf.Feel.parse(feel)
    if breaths not in BREATHS:
        raise ValueError(f"breaths: one of {', '.join(BREATHS)}, not {breaths!r}")
    out.mkdir(parents=True, exist_ok=True)
    words = lyrics.read_text(encoding="utf-8-sig") if lyrics else None
    is_midi = lead.suffix.lower() in (".mid", ".midi")
    if is_midi and track is None:
        info = Score.midi_tracks(lead)
        track = max(info, key=lambda t: (t["score"], -t["index"]))["index"] if info else None
    score, tempo = one_tempo(load(lead, lyrics=words, track=track, through=through, breath=breath))
    if backing and backing.suffix.lower() not in AUDIO:
        raise ValueError(f"{backing}: the backing is a recording ({', '.join(AUDIO)})")
    end = None  # the score's time where a shorter recording ends
    span = recording_span(backing, score, tempo, offset) if backing else None
    if span is not None:
        found, seconds, how = span
        last, at = 0.0, 0.0  # where the last sung note ends
        for n in score:
            at += n.beats
            if n.midi is not None and n.lyric not in ("", "AP"):
                last = score.time_at(at)
        if found is not None and seconds - found < last - 0.25:
            end = seconds - found
            whole = sum(n.midi is not None and n.lyric not in ("", "AP") for n in score)
            score, gone = cut_to(score, end)
            offset = found  # what the score was cut by is what the run places the recording by
            print(
                f"the recording ends {end:.1f} s into the score ({last:.1f} s long; offset {found:g} s, "
                f"{'given' if how.get('by') == 'given' else 'found, confidence ' + str(how.get('confidence'))}): "
                f"{whole - gone} of {whole} notes written, the {gone} after it left out",
                flush=True,
            )
        elif found is None and seconds + 5.0 < last:
            print(
                f"the recording ({seconds:.0f} s) is shorter than the score ({last:.0f} s) and does not line up with "
                f"it surely (confidence {how.get('confidence')}): give --offset (the recording's time of the "
                "score's start) and only the notes it covers are written",
                flush=True,
            )
    _write(score, out / "score.txt")
    spec: dict[str, Any] = {"name": out.name, "score": "score.txt", "tempo": round(tempo, 6)}
    if feel and str(feel).lower().endswith((".yaml", ".yml")):
        shutil.copyfile(feel, out / "feel.yaml")
        spec["feel"] = "feel.yaml"
    elif feel:
        spec["feel"] = feel
    elif score.curves and pf.choose(Score(list(score), score.tempo))[0] != "plain":
        spec["feel"] = (
            pf.DEFAULT
        )  # named: the curves' levels, on the notes now, would count as an expression of their own
    if lyrics:
        shutil.copyfile(lyrics, out / "lyrics.txt")
        spec["lyrics"] = "lyrics.txt"
    if backing:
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
        part, own = one_tempo(load(path, lyrics=None, through=through, breath=0.0 if not breath else 1e9))
        if own != tempo:  # the song is sung at the lead's tempo: its time counted in those beats
            curves = part.curves
            part = Score([n.replace(beats=n.beats * tempo / own) for n in part], tempo)
            part.curves = curves
        if end is not None:
            part, _ = cut_to(part, end)
        _write(part, out / f"voice{i + 1}.txt")
        parts.append({"score": f"voice{i + 1}.txt", "pan": pan, "db": db})
    if parts:
        spec["voices"] = parts
        spec["harmony"] = {"enabled": False}  # the song brings its own harmonies
    if not harmony:
        spec["harmony"] = {"enabled": False}
    if mix is not None or loudness is not None:
        spec["mix"] = {
            **({"preset": mix} if mix else {}),
            **({"loudness": float(loudness)} if loudness is not None else {}),
        }
    for src in [lead, *(p for p, _, _ in voices or [])]:  # what the score's author asks of those who use it
        for readme in sorted(src.parent.glob("*.txt")):
            if src.suffix.lower() == ".ust" and any(
                k in readme.name.lower() for k in ("read", "りどみ", "規約", "利用")
            ):
                shutil.copyfile(readme, out / f"terms_{readme.name}")
    if breaths != "auto":
        spec["voice"] = {"breaths": breaths}
    if breaths == "none":  # as few breath sounds as can be (see the module's notes)
        from .post import STEPS

        spec["voice"]["vowel_br"] = MINIMAL_VOWEL_BR
        spec["assemble"] = {"post": [s for s in STEPS if s != "breaths"], "lead": MINIMAL_LEAD}
    if quick:
        spec["takes"] = {"seeds": [1], "again": [], "retake": {"rounds": 0}}
        spec["assemble"] = {**spec.get("assemble", {}), "post": False}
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
    ap.add_argument(
        "--offset",
        type=float,
        help="the recording's time (s) of the score's start; negative: it starts later (default: found)",
    )
    ap.add_argument("--through", type=float, default=0.0, help="a UST: gaps up to this many beats are sung through")
    ap.add_argument("--breath", type=float, default=0.0, help="a UST: breaths shorter than this many beats grow or go")
    ap.add_argument("--loudness", type=float, help="the mix's loudness in LUFS (default -15; -14 streaming, -10 loud)")
    ap.add_argument(
        "--feel",
        metavar="NAME[:STRENGTH]",
        help="how it is performed: a manner (close, lead, rock, bright, sweet, clear, husky, shout, exact) with a strength "
        "0..1, a .feel.yaml file, or plain (the voice alone); auto: chosen from the song; default: exact",
    )
    ap.add_argument("--mix", choices=("sweet", "dry", "bright", "loud"), help="a named mix (default: sweet)")
    ap.add_argument("--no-harmony", action="store_true", help="no second voice under the choruses")
    ap.add_argument("--quick", action="store_true", help="one take, no retakes: a draft")
    ap.add_argument(
        "--breaths",
        choices=("none", "few", "score", "auto"),
        default="none",
        help="where she breathes: none (the default: no breaths, less air, quiet rests), few (rests of 0.6 s or "
        "more), score (the score's own AP) or auto (as covers breathed before)",
    )
    ap.add_argument("--no-run", action="store_true", help="write the song folder and stop")
    a = ap.parse_args()
    for f in [a.lead, a.lyrics, a.backing, *(v[0] for v in a.voices)]:
        if f is not None and not f.is_file():
            raise SystemExit(f"no file {f}")
    out = a.out or a.lead.with_name(a.lead.stem + "_cover")
    spec = prepare(
        a.lead, out, voices=a.voices, lyrics=a.lyrics, track=a.track, backing=a.backing, offset=a.offset, through=a.through,
        breath=a.breath, quick=a.quick, loudness=a.loudness, feel=a.feel, mix=a.mix, harmony=not a.no_harmony,
        breaths=a.breaths,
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
