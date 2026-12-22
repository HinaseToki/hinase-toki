"""An OpenUtau project of several tracks: voice parts (baked by :func:`hinase_toki.openutau.bake_part`, or read from
a project) placed by tick, and wave parts (a backing, a guide) beside them, each track with its volume and pan.

    song = openutau.Project(120, offset=1.25, name="cover")
    song.add_voice(openutau.bake_part(voice, lead), name="Lead")
    song.add_voice(openutau.bake_part(voice, harmony), name="Harmony", volume=-6, pan=-30)
    song.add_wave("inst.wav", name="Backing", volume=-3)
    song.save("cover.ustx")

offset: the recording's time of the score's start (seconds; negative when the recording starts after it), as
`band.offset` and `toki cover --offset` mean it. OpenUtau does not skip the start of a wave part's audio, so the
voice parts are moved instead: a lead-in of that length, at the first tempo, is put before them, and the wave
parts start at 0 (or, for a negative offset, the wave parts start at that time of the score, through its tempo
map). Time signature changes are not moved with them.

:meth:`Project.load` reads every track of a `.ustx`: its parts as OpenUtau wrote them (the notes and curves of a
voice part kept as they are), volume, pan, mute, solo, singer and phonemizer. What else an OpenUtau project
holds is left out when it is written again: its key, expressions and exp_selectors, a track's track_color and
voice_color_names, a part's id, a voice part's masked_curves, a wave part's fadein and fadeout. A file does not
say what lead-in it was saved with: give it as `offset` to place more voice parts, baked from the score, in a
loaded project. `Score.load(path, track=n)` reads one track as a score.
"""

from __future__ import annotations

import math
import ntpath
import os
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from .. import _ustx
from ..errors import ScoreError

__all__ = ["Project", "Track", "VoicePart", "WavePart"]


@dataclass
class VoicePart:
    """Notes and curves as OpenUtau writes them (ticks from the part's start), placed at `position` (ticks)."""

    notes: list[dict[str, Any]]
    curves: list[dict[str, Any]] = field(default_factory=list)
    position: int = 0
    duration: int = 0
    name: str = "Toki"
    comment: str = ""
    tempo_map: list[tuple[float, float]] | None = field(default=None, compare=False, repr=False)
    """[(beat, bpm), ...] the ticks were counted in (bake_part sets it); the project's must be the same."""
    report: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    """What bake_part wrote and had to cut short (the report of :func:`hinase_toki.openutau.bake`)."""
    dropped: dict[str, dict[str, Any]] = field(default_factory=dict, compare=False, repr=False)
    """What the baked score asks for that OpenUtau's renderer has no place for, by key (bake_part sets it): the
    notes it is on, its median size, its largest size (signed) and its unit."""


@dataclass
class WavePart:
    """An audio file placed at `position` (ticks). duration_ms: the file's length, 0 when it is not known
    (OpenUtau measures the file when it opens the project)."""

    path: Path
    position: int = 0
    name: str = ""
    duration_ms: float = 0.0
    skip: int = 0
    trim: int = 0
    named: str = field(default="", compare=False, repr=False)
    """The file as the project names it, when that is a path this system cannot follow (a Windows drive path read
    elsewhere): written back as it is, unless the file is found at `path`."""

    def __post_init__(self) -> None:
        self.path = Path(os.path.abspath(self.path))
        self.name = self.name or self.path.name


@dataclass
class Track:
    """A track: its parts, the voicebank and phonemizer that sing its voice parts, volume (dB) and pan (-100 left
    to 100 right)."""

    name: str
    parts: list[VoicePart | WavePart] = field(default_factory=list)
    singer: str = _ustx.SINGER
    phonemizer: str = _ustx.PHONEMIZER
    volume: float = 0
    pan: float = 0
    mute: bool = False
    solo: bool = False
    renderer_settings: dict[str, Any] = field(default_factory=lambda: {"renderer": "DIFFSINGER"})


def _num(x: float) -> float:
    """A whole number written as one (OpenUtau writes volume 0, not 0.0)."""
    return int(x) if float(x).is_integer() else x


def _same_tempo(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> bool:
    """The same tempo map, to rounding."""
    close = [math.isclose(x, y, abs_tol=1e-6) for p, q in zip(a, b) for x, y in zip(p, q)]
    return len(a) == len(b) and all(close)


def _wav_ms(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return round(w.getnframes() * 1000 / w.getframerate(), 3)
    except (OSError, EOFError, wave.Error):
        return 0.0


def _wave_path(folder: Path, name: str) -> tuple[Path, str]:
    """(where a wave part's file is, its name kept as written or "") for the path a project names.  OpenUtau on
    Windows writes it with backslashes, and as a full path when the file is on another drive.  Read elsewhere, a
    backslash is a separator unless a file by that very name is there, and a drive path cannot be followed: the
    part gets the file's name beside the project (where it can be put) and keeps the path as written."""
    if os.sep == "/" and "\\" in name and not (folder / name).exists():
        if ntpath.splitdrive(name)[0]:
            return folder / ntpath.basename(name), name
        name = name.replace("\\", "/")
    return folder / name, ""


class Project:
    """Tracks over one tempo map. tempo: beats per minute, or a tempo map [(beat, bpm), ...] (a score's
    `tempo_map`); offset: see the module's doc."""

    def __init__(
        self,
        tempo: float | Sequence[tuple[float, float]],
        *,
        offset: float = 0.0,
        time_signatures: Sequence[Sequence[int]] | None = None,
        name: str = "",
        comment: str = "",
    ) -> None:
        tmap: list[tuple[float, float]]
        if isinstance(tempo, Sequence):
            tmap = [(float(b), bpm) for b, bpm in tempo]
        else:  # one tempo: an int or a float as it is, any other number (numpy's) as a float
            tmap = [(0.0, tempo if isinstance(tempo, (int, float)) else float(tempo))]
        if not tmap or tmap[0][0] != 0 or any(bpm <= 0 for _, bpm in tmap):
            raise ScoreError("a tempo map starts at beat 0 and every tempo is positive")
        self.tempo_map = tmap
        lead = round(offset * tmap[0][1] / 60 * _ustx.RESOLUTION) if offset > 0 else 0
        self.voice_start = lead  # tick of the score's beat 0
        self.wave_start = _ustx.ticks_in(tmap, -offset) if offset < 0 else 0  # tick where the recording starts
        self.tempos: list[tuple[int, float]] = [(0, tmap[0][1])]
        self.tempos += [(round(b * _ustx.RESOLUTION) + self.voice_start, bpm) for b, bpm in tmap[1:]]
        self.time_signatures = [(int(b), int(n), int(u)) for b, n, u in time_signatures or [(0, 4, 4)]]
        self.name, self.comment = name, comment
        self.tracks: list[Track] = []

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Project):
            return NotImplemented
        mine = (self.tempos, self.time_signatures, self.name, self.comment, self.tracks)
        return mine == (other.tempos, other.time_signatures, other.name, other.comment, other.tracks)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"Project({self.name!r}, {len(self.tracks)} tracks, tempos={self.tempos!r})"

    def add_voice(self, part: VoicePart, *, name: str | None = None, **track: Any) -> Track:
        """A new track singing `part`, moved by the offset. track: Track's settings (volume, pan, ...); a baked
        part's singer is the voicebank it was baked for."""
        if part.tempo_map is not None and not _same_tempo(part.tempo_map, self.tempo_map):
            raise ScoreError(
                f"part {part.name!r} was baked at {part.tempo_map}, the project's tempo is {self.tempo_map}"
            )
        track.setdefault("singer", part.report.get("singer", _ustx.SINGER))
        placed = replace(part, position=part.position + self.voice_start)
        self.tracks.append(Track(name or part.name, [placed], **track))
        return self.tracks[-1]

    def add_wave(self, path: str | Path, *, name: str | None = None, **track: Any) -> Track:
        """A new track playing the audio file at `path` from the recording's start. track: volume, pan, ..."""
        part = WavePart(Path(path), self.wave_start, duration_ms=_wav_ms(Path(path)))
        self.tracks.append(Track(name or part.name, [part], **track))
        return self.tracks[-1]

    def save(self, path: str | Path) -> None:
        """Writes the project (`name` is the file's stem when not set); a wave part's file is named relative to
        the project's folder."""
        folder = os.path.abspath(Path(path).parent)
        tracks, voice_parts, wave_parts = [], [], []
        for no, t in enumerate(self.tracks):
            tracks.append(
                {
                    "singer": t.singer,
                    "phonemizer": t.phonemizer,
                    "renderer_settings": dict(t.renderer_settings),
                    "track_name": t.name,
                    "mute": t.mute,
                    "solo": t.solo,
                    "volume": _num(t.volume),
                    "pan": _num(t.pan),
                }
            )
            for p in t.parts:
                if isinstance(p, VoicePart):
                    voice_parts.append(
                        {
                            "duration": p.duration,
                            "name": p.name,
                            "comment": p.comment,
                            "track_no": no,
                            "position": p.position,
                            "notes": p.notes,
                            "curves": p.curves,
                        }
                    )
                    continue
                try:
                    rel = os.path.relpath(p.path, folder)
                except ValueError:  # another drive (Windows)
                    rel = str(p.path)
                if p.named and not p.path.exists():
                    rel = p.named
                wave_parts.append(
                    {
                        "name": p.name,
                        "comment": "",
                        "track_no": no,
                        "position": p.position,
                        "relative_path": rel if rel == p.named else rel.replace(os.sep, "/"),
                        "file_duration_ms": _num(p.duration_ms),
                        "skip": p.skip,
                        "trim": p.trim,
                    }
                )
        sigs = self.time_signatures
        out = {
            "name": self.name or Path(path).stem,
            "comment": self.comment,
            "output_dir": "Vocal",
            "cache_dir": "UCache",
            "ustx_version": "0.6",
            "resolution": _ustx.RESOLUTION,
            "bpm": self.tempos[0][1],
            "beat_per_bar": sigs[0][1],
            "beat_unit": sigs[0][2],
            "time_signatures": [{"bar_position": b, "beat_per_bar": n, "beat_unit": u} for b, n, u in sigs],
            "tempos": [{"position": at, "bpm": bpm} for at, bpm in self.tempos],
            "tracks": tracks,
            "voice_parts": voice_parts,
            "wave_parts": wave_parts,
        }
        Path(path).write_text(
            yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, path: str | Path, *, offset: float = 0.0) -> Project:
        """Every track of a `.ustx` with its parts. offset: the one the project was made with (see the module's
        doc), so that more voice parts are placed after its lead-in and its tempo map is the score's."""
        raw = _ustx.read(Path(path))
        if int(raw.get("resolution", _ustx.RESOLUTION)) != _ustx.RESOLUTION:
            raise ScoreError(f"{path}: {raw['resolution']} ticks a beat (OpenUtau writes {_ustx.RESOLUTION})")
        tempos, sigs = _ustx.tempos_of(raw), _ustx.signatures_of(raw)  # before ustx 0.6: the top-level bpm and bar
        lead = round(offset * tempos[0][1] / 60 * _ustx.RESOLUTION) if offset > 0 else 0
        if any(at < lead for at, _ in tempos[1:]):
            raise ScoreError(f"{path}: a tempo change in the lead-in of {offset} s, which is at the first tempo")
        tmap = [(0.0, tempos[0][1])] + [((at - lead) / _ustx.RESOLUTION, bpm) for at, bpm in tempos[1:]]
        out = cls(tmap, offset=offset, time_signatures=sigs or None, name=str(raw.get("name") or ""))
        out.comment = str(raw.get("comment") or "")
        out.tempos = tempos
        for k, t in enumerate(raw.get("tracks") or [{}]):  # no tracks: one, as Score.load reads it
            t = t or {}
            out.tracks.append(
                Track(
                    str(t.get("track_name") or f"Track{k + 1}"),
                    singer=str(t.get("singer") or ""),
                    phonemizer=str(t.get("phonemizer") or ""),
                    volume=t.get("volume", 0),
                    pan=t.get("pan", 0),
                    mute=bool(t.get("mute", False)),
                    solo=bool(t.get("solo", False)),
                    renderer_settings=dict(t.get("renderer_settings") or {}),
                )
            )
        folder = Path(path).parent
        parts: list[tuple[int, VoicePart | WavePart]] = []
        for p in raw.get("voice_parts") or []:
            vp = VoicePart(
                list(p.get("notes") or []),
                list(p.get("curves") or []),
                int(p.get("position", 0)),
                int(p.get("duration", 0)),
                str(p.get("name") or ""),
                str(p.get("comment") or ""),
            )
            parts.append((int(p.get("track_no", 0)), vp))
        for p in raw.get("wave_parts") or []:
            where, named = _wave_path(folder, str(p.get("relative_path") or p.get("name") or ""))
            wp = WavePart(
                where,
                int(p.get("position", 0)),
                str(p.get("name") or ""),
                float(p.get("file_duration_ms", 0.0)),
                int(p.get("skip", 0)),
                int(p.get("trim", 0)),
                named,
            )
            parts.append((int(p.get("track_no", 0)), wp))
        for no, part in sorted(parts, key=lambda x: (x[0], x[1].position)):
            if not 0 <= no < len(out.tracks):
                raise ScoreError(f"{path}: a part on track {no}, which the project does not have")
            out.tracks[no].parts.append(part)
        return out
