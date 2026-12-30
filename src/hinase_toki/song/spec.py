"""The settings of one cover (song.yaml next to its files). Paths are relative to the yaml's folder;
the voice (`voice.timbre`) is an export folder, a name a host registered (hinase_toki.song._paths.MODELS) or a
Hugging Face voice ("latest", "toki-1.6", "toki-1.5").

    score: score.txt                # lyric NOTE beats (toki score midi lines ... --exact)
    tempo: 171
    midi: song.mid                  # the band; melody_track is left out of it
    melody_track: 12
    voice: {timbre: latest, vowel_share: 0.46, floor: 3, steps: 40}
    takes: {seeds: [1, 2, 3], again: [11, 12, 13], retake: {rounds: 2, seeds: 4, over: 0.6}}
    band: {source: auto}            # auto | synth | soundfont | audio | stems | none; audio: inst.wav (separate: true for a full song)
    voices:                         # other sung parts, each a score of its own (a UST's harmonies), beside the lead
      - {score: harm_l.txt, pan: -1, db: -10}
    tidy: {legato: 0.06, borrow: 0.04}   # step 0 (hinase_toki/song/tidy.py); tidy: false sings the score as written
    mix: {level: 0.9, reverb: 0.10, dip: 3, wide: 2.5, band_eq: band_eq.npy, band_tone: true, quiet: [[20, 0], [23, -1.6], [52, -1.6], [57, 0]]}
    mix: {preset: dry, loudness: -14}   # a named mix (sweet | dry | bright | loud) under the song's own settings
    feel: husky:0.6                 # how it is performed (hinase_toki.perform): a manner, a manner and a strength, a
                                    # .feel.yaml file or its settings; plain: the voice alone; auto: chosen from the song; left out: exact
    listen: {enabled: false}        # Whisper hears every take (here: in this process, [listen])
    judge: {naturalness: auto}      # SingMOS where torch and s3prl are installed ([judge]); off elsewhere

takes.seeds sing the whole song; takes.again only the phrases the habit changed or that sound wrong; each
takes.retake round sings the phrases still over `over` faults with `seeds` new seeds. A note wrong in at least
takes.share of the takes is the same in every seed: its score is mended (detune, breathiness) and the phrase
sung once more instead. takes.probe: {seeds: [1, 2], steps: 10} sings the whole takes cheaply, only to find the
habit (never chosen); takes.again then sings every phrase.
"""

from __future__ import annotations

import logging

from typing import Any

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .. import _yaml
from . import _paths as paths
from . import hooks

# the voice: one export ("latest": Toki 1.6 since 17.1; the values below were tuned on Toki 1.5). Two-export recipes (singing, pitch_from, blend, fast) were removed (2026-12-03)
# hold 0: a note before a rest does not fall into it, floor 2: vowels stay within 2 dB of the phrase (2026-12-01;
# were 0.5 and 3). vowel_br -3: vowels
# less breathy (local eval 2026-11-30, 1 seed: CER .359 -> .334, faults/100 3.73 -> 2.87; -8 dB: CER .455)
VOICE = {
    "timbre": "latest",
    "vowel_share": 0.46,
    "floor": 2.0,
    "steps": 40,
    "vsteps": 20,
    "center": None,
    "vibrato": True,
    "attack": 0.08,
    "hold": 0.0,
    "high": None,
    "high_phrases": [],
    "vowel_br": -3.0,
    "breaths": "auto",
}
# breaths: where she breathes (hinase_toki.SingOptions.breaths): auto, few, none or score; `toki cover` writes none
# with less air in the vowels (vowel_br -6), the post pass without its breaths and rests kept quiet (assemble)
REMOVED = {"singing", "pitch_from", "blend", "blend_mix", "fast", "fast_note", "fast_sound"}
# attack .08: long high notes reached 130-150 ms late without it (2026-12-02); with it, none
TAKES = {
    "seeds": [1, 2, 3],
    "again": [11, 12, 13],
    "jobs": 3,
    "threads": 5,
    "retake": {"rounds": 2, "seeds": 4, "over": 0.6},
    "probe": None,
    "share": 0.5,
}
PROBE = {"seeds": [1, 2], "steps": 10}
# sokuon / devoice / center_long / flat_long: the score rules of hinase_toki/rules.py (2026-12-02); sokuon
# needs the song's lyrics (spec `lyrics:`, kana). devoice: the voi of a devoiced mora (None: off); devoice_top: notes
# at this MIDI number or above stay voiced (72 = C5; null: whispered at any pitch, as before 16.0)
ARRANGE = {
    "vibrato_from": 0.5,
    "vibrato_depth": [0.16, 0.30],
    "vibrato_scale": 1.35,
    "habit_over": 0.28,
    "habit_gain": 0.75,
    "rough_br": -15.0,
    "rough_share": 0.5,
    "sokuon": True,
    "devoice": -30.0,
    "devoice_br": 6.0,
    "devoice_top": 72,
    "center_long": 0.4,
    "flat_long": 1.0,
}
ASSEMBLE = {
    "margin": 0.45,
    "breath_under": 27.0,
    "listen_weight": 0.35,
    "rough": 0.5,
    "clean_rests": True,
    "release": 0.12,
    "lead": 0.30,
    "inner_release": 0.08,
    "inner_lead": 0.18,
    "declick": True,
    "split_rest": 0.35,
    "naturalness_weight": 1.0,
    "listen_floor": 0.15,
    "post": True,
}
# post: the assembled vocal through hinase_toki/song/post.py (a clean note from another take where this one is rough,
# softened attacks, breaths from the takes, a small booth) before the mix; a list names the steps it takes
# ([splice, attacks, booth]: all but the breaths)
# sweet and blended (2026-12-02, chosen by ear): the voice warmer (200 Hz body, the boxy 400 Hz down, a little
# 3 kHz, the top eased) in a longer, wider hall the band shares, the band carved less; tame: harsh s/sh (5-10 kHz)
# and a shrill edge (2.5-4.5 kHz) turned down only where they stand far above the voice's own balance, phrase levels
# evened (mix.polish)
MIX = {
    "level": 0.95,
    "reverb": 0.15,
    "dip": 1.5,
    "wide": 3.0,
    "duck": 2.0,
    "band_eq": None,
    "band_tone": False,
    "quiet": [],
    "band_reverb": 0.18,
    "reverb_duck": 6.0,  # dB the voice's hall steps back while she sings (0: off)
    "levels": "score",  # the voice levelled around what the performed score asks (mix.intent); voice: its own slow level
    "preset": None,
    "loudness": -15.0,
    "ceiling": -1.0,
    "presence": 2.0,
    "clarity": 0.86,
    "band_floor": -6.0,
    "tame": True,
    "voice_eq": [
        ["peak", 200, 2.0, 0.8],
        ["peak", 400, -1.5, 1.0],
        ["peak", 3000, 1.0, 0.9],
        ["highshelf", 9000, -1.5, 0.7],
    ],
    # toward a profile (hinase_toki/song/profile.py; mix_profile.py): `profile` a name (band) or a JSON written by
    # `toki song profile`; None: the plain mix. On that path: `profile_loudness` (LUFS, -10 at most), the voice's
    # `plate` send and an eighth-note `echo` (dB; None: none), the harmony beside the lead in the choruses
    "profile": None,
    "profile_loudness": -12.0,
    "plate": 0.12,
    "echo": -18.0,
}
PROFILE_LOUDEST = -10.0  # LUFS: mix.profile_loudness over this is refused
# named mixes (mix.preset): settings laid over the defaults and under the song's own mix keys.
#   sweet   the defaults: a warm voice in a hall the band shares
#   dry     no hall on voice or band, no added width, the words forward (presence 3.5), the box at 350 Hz out: a
#           song that must be clear, "not human"
#   bright  presence and an open top, little hall
#   loud    -10 LUFS, the band up
MIX_PRESETS: dict[str, dict[str, Any]] = {
    "sweet": {},
    "dry": {
        "reverb": 0.0,
        "band_reverb": 0.0,
        "wide": 0.0,
        "presence": 3.5,
        "voice_eq": [["peak", 350, -3.0, 1.0], ["peak", 3000, 1.0, 0.9]],
    },
    "bright": {
        "reverb": 0.06,
        "band_reverb": 0.08,
        "presence": 3.0,
        "voice_eq": [["peak", 400, -1.5, 1.0], ["peak", 3000, 1.5, 0.9], ["highshelf", 9000, 2.0, 0.7]],
    },
    "loud": {"loudness": -10.0, "level": 1.15},
}


def mix_preset(name: str | None) -> dict[str, Any]:
    """A named mix's settings ({} for None); an unknown name is an error that names the choices."""
    if name is None:
        return {}
    if name not in MIX_PRESETS:
        raise ValueError(f"mix.preset is one of {', '.join(MIX_PRESETS)}, not {name!r}")
    return {k: (list(v) if isinstance(v, list) else v) for k, v in MIX_PRESETS[name].items()}


# a second voice under the lead where the band plays loud (the choruses): `db` under the lead, sung kept on pitch
# (center .35, attack .08); `pan`: where it sits (-1 left .. 1 right; 0: in the centre, summed under the lead as ever).
# fit: each note a third, a fourth or a sixth below, whichever the band plays most under it (harmony.fitted, 16.0);
# fit: false (and any song that names `steps` without `fit`): every note `steps` in the key from the lead (-2: a third
# below, warmer than above and never strained), as before
HARMONY = {"enabled": True, "steps": -2, "db": -8.0, "seed": 7, "pan": 0.0, "fit": True}
# how Toki sings (hinase_toki/song/style.py): push = a supported, forward voice; follow = copy the reference vocal's scoops
# note by note, and with push its levels (reference / reference_vocal)
# a listening test 2026-12-02 (Toki 1.4, 8 songs x 3 seeds): push doubled the misheard letters (CER .32 -> .63; its breath
# cuts, br and high, each cost .10-.14) and centering added faults (3.5 -> 1.7 per 100 notes without it): both off
# follow_fit: the reference is followed only where it lines up with the score at least this well (a reference at
# .52: its scoops landed on the wrong notes and the words dragged)
STYLE = {"push": False, "follow": True, "follow_fit": 0.7}
# on: the takes are written down (Whisper) and that counts in the choice; here: in this process ([listen]),
# else by the host's hooks.hear_remote
LISTEN = {"enabled": False, "here": True, "user": None, "model": "large-v3-turbo"}
BAND = {
    "source": "auto",
    "soundfont": None,
    "audio": None,
    "separate": False,
    "offset": "auto",
    "drum_soundfont": None,  # source stems: a kit of their own for the drums
}
JUDGE = {"naturalness": "auto", "model": "singmos_pro"}
TIDY = {"legato": 0.06, "borrow": 0.04}
SONG_RUN = ("search", "workers", "budget_minutes")  # settings of the removed `toki song run`: read past, with a word


def model_dir(name: str | None) -> Path | None:
    """An export folder: a registered name, a folder, or a Hugging Face voice (see hinase_toki.song._paths)."""
    return paths.model_dir(name)


@dataclass
class Spec:
    path: Path
    folder: Path
    name: str
    score: Path
    tempo: float
    midi: Path | None = None
    melody_track: int | None = None
    lyrics: Path | None = None
    voice: dict = field(default_factory=lambda: dict(VOICE))
    takes: dict = field(default_factory=lambda: dict(TAKES))
    arrange: dict = field(default_factory=lambda: dict(ARRANGE))
    assemble: dict = field(default_factory=lambda: dict(ASSEMBLE))
    mix: dict = field(default_factory=lambda: dict(MIX))
    listen: dict = field(default_factory=lambda: dict(LISTEN))
    band: dict = field(default_factory=lambda: dict(BAND))
    judge: dict = field(default_factory=lambda: dict(JUDGE))
    style: dict = field(default_factory=lambda: dict(STYLE))
    harmony: dict = field(default_factory=lambda: dict(HARMONY))
    tidy: dict | None = field(default_factory=lambda: dict(TIDY))  # None: the score is sung as written
    reference: Path | None = None  # the original song (with its voice): separated, the timing reference
    reference_vocal: Path | None = None  # or the original voice alone
    threads: int = 5
    parts: list = field(default_factory=list)  # settings for parts of the song (hinase_toki/song/parts.py)
    voices: list = field(default_factory=list)  # other sung parts: [{score, pan (-1..1), db (under the lead), seed}]
    beats_per_bar: float = 4.0  # what `bars:` in parts counts
    feel: Any = None  # how it is performed (hinase_toki.perform); None: exact, "plain": as written

    @property
    def work(self) -> Path:
        return self.folder / "cover"

    def file(self, name: str | None) -> Path | None:
        if not name:
            return None
        p = Path(name)
        return p if p.is_absolute() else self.folder / p

    def missing(self) -> list[str]:
        """What this song names that is not there, and what it lacks for its band: said before anything is sung
        (a missing MIDI was only found after every take, an hour in)."""
        out = []
        named = [
            ("score", self.score),
            ("midi", self.midi),
            ("lyrics", self.lyrics),
            ("band.audio", self.band.get("audio")),
        ]
        named += [("reference", self.reference), ("reference_vocal", self.reference_vocal)]
        named += [("band.soundfont", self.band.get("soundfont")), ("mix.band_eq", self.file(self.mix.get("band_eq")))]
        named += [("band.drum_soundfont", self.band.get("drum_soundfont"))]
        for key, f in named:
            if f and not Path(f).is_file():
                out.append(f"{key}: no file {f}")
        if self.mix.get("profile"):
            from . import profile as pf

            try:
                pf.load(self.mix["profile"])
            except FileNotFoundError:
                out.append(f"mix.profile: no file {pf.path_of(self.mix['profile'])}")
            except ValueError as e:
                out.append(f"mix.profile: {e}")
        for i, v in enumerate(self.voices):
            f = self.file(v.get("score")) if isinstance(v, dict) else None
            if f is None or not f.is_file():
                out.append(f"voices[{i}]: no score file {f}")
        if self.midi is None and self.band["source"] == "stems":
            out.append("band.source stems needs midi: (with melody_track:): the band is rendered from it by instrument")
        elif self.midi is None and self.band["source"] not in ("audio", "none"):
            out.append(
                "the band needs midi: (with melody_track:), band: {source: audio, audio: ...} or band: {source: none}"
            )
        return out

    @property
    def beat(self) -> float:
        return 60.0 / self.tempo


def load(path: Path) -> Spec:
    path = Path(path).resolve()
    try:
        raw = _yaml.load(path.read_text(encoding="utf-8")) or {}  # a key written `on` is the word (a feel's note line)
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a song is settings by name (score: ..., tempo: ...)")
    if hooks.spec_raw is not None:
        raw = hooks.spec_raw(raw)
    for key in ("listen", "harmony"):  # `on:` reads as the boolean true in YAML: it means enabled
        sec = raw.get(key)
        if isinstance(sec, dict):
            raw[key] = {("enabled" if k is True or k == "on" else k): v for k, v in sec.items()}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a song is settings by name (score: ..., tempo: ...)")
    past = [k for k in SONG_RUN if k in raw]
    if past:
        logging.getLogger("hinase_toki").warning(
            "%s: %s: settings of `toki song run` (removed), read past", path, ", ".join(past)
        )
        raw = {k: v for k, v in raw.items() if k not in SONG_RUN}
    for key in ("score", "tempo"):
        if key not in raw:
            raise ValueError(f"{path}: '{key}' is required")
    unknown = set(raw) - {
        "name",
        "score",
        "tempo",
        "midi",
        "melody_track",
        "lyrics",
        "voice",
        "takes",
        "arrange",
        "assemble",
        "mix",
        "listen",
        "band",
        "judge",
        "tidy",
        "reference",
        "reference_vocal",
        "threads",
        "parts",
        "beats_per_bar",
        "style",
        "harmony",
        "voices",
        "feel",
    }
    if unknown:
        raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
    folder = path.parent
    rel = lambda v: (v if Path(v).is_absolute() else folder / v) if v else None  # noqa: E731
    merged: dict[str, Any] = {}
    for key, base in (
        ("voice", VOICE),
        ("takes", TAKES),
        ("arrange", ARRANGE),
        ("assemble", ASSEMBLE),
        ("mix", MIX),
        ("listen", LISTEN),
        ("band", BAND),
        ("judge", JUDGE),
        ("style", STYLE),
        ("harmony", HARMONY),
    ):
        if raw.get(key) is not None and not isinstance(raw[key], dict):
            raise ValueError(
                f"{path}: {key} is settings by name ({key}: {{{next(iter(base))}: ...}}), not {raw[key]!r}"
            )
        extra = set(raw.get(key) or {}) - set(base)
        gone = extra & REMOVED if key == "voice" else set()
        if gone:
            raise ValueError(
                f"{path}: voice {sorted(gone)}: two-export recipes were removed (2026-12-03); "
                "sing this song with the v14.2 tag"
            )
        if extra:
            raise ValueError(f"{path}: unknown {key} settings {sorted(extra)}")
        if key == "mix":  # a named mix lies under the song's own keys
            try:
                base = {**base, **mix_preset((raw.get(key) or {}).get("preset"))}
            except (TypeError, ValueError) as e:
                raise ValueError(f"{path}: {e}") from None
        merged[key] = {**base, **(raw.get(key) or {})}
    if "steps" in (raw.get("harmony") or {}) and "fit" not in raw["harmony"]:
        merged["harmony"]["fit"] = False  # a song that names its interval keeps it
    retake = (raw.get("takes") or {}).get("retake") or {}
    if set(retake) - set(TAKES["retake"]):  # type: ignore[call-overload]  # moved code: the value is set on this path
        raise ValueError(f"{path}: unknown takes.retake settings {sorted(set(retake) - set(TAKES['retake']))}")  # type: ignore[call-overload]  # moved code: the value is set on this path
    merged["takes"]["retake"] = {**TAKES["retake"], **retake}  # type: ignore[dict-item]  # moved code: the value is set on this path
    seeds = merged["takes"]["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in seeds)
    ):
        raise ValueError(f"{path}: takes.seeds is a list of whole numbers, one take each ([1, 2, 3]), not {seeds!r}")
    for key in ("steps", "vsteps"):
        v = merged["voice"][key]
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{path}: voice.{key} is a whole number of steps, 1 or more, not {v!r}")
    from .._score import BREATHS

    if not isinstance(merged["voice"]["breaths"], str) or merged["voice"]["breaths"] not in BREATHS:
        raise ValueError(f"{path}: voice.breaths is one of {', '.join(BREATHS)}, not {merged['voice']['breaths']!r}")
    if not isinstance(merged["assemble"]["post"], bool):  # the steps by name
        from .post import chosen

        try:
            chosen(merged["assemble"]["post"])
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    if not 0 < float(merged["takes"]["share"]) <= 1:
        raise ValueError(f"{path}: takes.share is a share of the takes, 0 < share <= 1")
    probe = merged["takes"]["probe"]
    if probe is not None:
        if probe is True:
            probe = {}
        if not isinstance(probe, dict) or set(probe) - set(PROBE):
            raise ValueError(f"{path}: takes.probe is {{seeds: [..], steps: n}}")
        probe = {**PROBE, **probe}
        if not probe["seeds"] or not all(isinstance(x, int) for x in probe["seeds"]) or int(probe["steps"]) < 1:
            raise ValueError(f"{path}: takes.probe needs seeds (integers) and steps >= 1")
        if not merged["takes"]["again"]:
            raise ValueError(f"{path}: takes.probe needs takes.again (the probe takes are never chosen)")
        merged["takes"]["probe"] = {"seeds": list(probe["seeds"]), "steps": int(probe["steps"])}
    if merged["mix"]["levels"] not in ("score", "voice"):
        raise ValueError(
            f"{path}: mix.levels is score (what the performed score asks) or voice, not {merged['mix']['levels']!r}"
        )
    prof = merged["mix"]["profile"]
    if prof is not None:
        if not isinstance(prof, str) or not prof:
            raise ValueError(f"{path}: mix.profile is a name (band) or a file written by `toki song profile`")
        if Path(prof).suffix == ".json":
            merged["mix"]["profile"] = str(rel(prof))
        try:
            loud = float(merged["mix"]["profile_loudness"])
        except (TypeError, ValueError):
            raise ValueError(
                f"{path}: mix.profile_loudness is LUFS (-12), not {merged['mix']['profile_loudness']!r}"
            ) from None
        if loud > PROFILE_LOUDEST:
            raise ValueError(
                f"{path}: mix.profile_loudness {loud:g} is over {PROFILE_LOUDEST:g} LUFS: louder than that distorts, and "
                "streaming turns it down again"
            )
        merged["mix"]["profile_loudness"] = loud
    if merged["band"]["source"] not in ("auto", "synth", "soundfont", "audio", "stems", "none"):
        raise ValueError(f"{path}: band.source is one of auto, synth, soundfont, audio, stems, none")
    voices = raw.get("voices") or []
    if not isinstance(voices, list) or not all(isinstance(v, dict) and v.get("score") for v in voices):
        raise ValueError(
            f"{path}: voices is a list of parts, each with its score ([{{score: harm.txt, pan: -1, db: -10}}])"
        )
    for v in voices:
        if set(v) - {"score", "pan", "db", "seed"}:
            raise ValueError(f"{path}: unknown voices settings {sorted(set(v) - {'score', 'pan', 'db', 'seed'})}")
        for k in ("pan", "db"):
            if isinstance(v.get(k, 0.0), bool) or not isinstance(v.get(k, 0.0), (int, float)):
                raise ValueError(f"{path}: voices {k} is a number, not {v[k]!r}")
        if not -1.0 <= float(v.get("pan", 0.0)) <= 1.0:
            raise ValueError(f"{path}: voices pan is -1 (left) .. 1 (right), not {v['pan']!r}")
    merged["voices"] = [dict(v) for v in voices]
    if merged["band"]["source"] == "audio" and not merged["band"]["audio"]:
        raise ValueError(f"{path}: band.source audio needs band.audio (a file)")
    if merged["band"]["audio"]:
        merged["band"]["audio"] = rel(merged["band"]["audio"])
    for key in ("soundfont", "drum_soundfont"):
        if merged["band"][key]:
            merged["band"][key] = rel(merged["band"][key])
    tidy = raw.get("tidy", {})
    if tidy is True:  # tidy: true is the defaults
        tidy = {}
    if tidy is False:
        merged["tidy"] = None
    else:
        if set(tidy or {}) - set(TIDY):
            raise ValueError(f"{path}: unknown tidy settings {sorted(set(tidy) - set(TIDY))}")
        merged["tidy"] = {**TIDY, **(tidy or {})}
    try:
        where = float(merged["harmony"].get("pan") or 0.0)
    except (TypeError, ValueError):
        raise ValueError(f"{path}: harmony.pan is a number, -1 (left) .. 1 (right)") from None
    if not -1.0 <= where <= 1.0:
        raise ValueError(f"{path}: harmony.pan is -1 (left) .. 1 (right), not {where:g}")
    merged["harmony"]["pan"] = where
    if raw.get("midi") and raw.get("melody_track") is None:
        raise ValueError(f"{path}: 'melody_track' is required with 'midi' (the band leaves it out)")
    merged["reference"], merged["reference_vocal"] = rel(raw.get("reference")), rel(raw.get("reference_vocal"))
    for key, kind in (("threads", int), ("beats_per_bar", float)):
        if key in raw:
            merged[key] = kind(raw[key])
    parts = raw.get("parts") or []
    if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
        raise ValueError(f"{path}: parts is a list of {{phrases|at|bars|lyric: ..., set: {{...}}}}")
    from . import _en as en

    for p in parts:
        en.phrase_options(en.Options(), p.get("set") or {})  # unknown settings: an error here
    merged["parts"] = parts
    feel = raw.get("feel")
    if isinstance(feel, str) and feel.lower().endswith((".yaml", ".yml")):
        feel = rel(feel)  # a feel file next to the song
    try:
        from .. import perform as pf

        pf.Feel.parse(feel)  # an unknown manner or element: said here, before anything is sung
    except ValueError as e:
        raise ValueError(f"{path}: feel: {e}") from None
    merged["feel"] = feel
    try:
        tempo = float(raw["tempo"])
    except (TypeError, ValueError):
        raise ValueError(f"{path}: tempo is beats per minute (tempo: 120), not {raw['tempo']!r}") from None
    if not 0 < tempo < 1000:
        raise ValueError(f"{path}: tempo is beats per minute (tempo: 120), not {raw['tempo']!r}")
    return Spec(
        path,
        folder,
        raw.get("name") or folder.name,
        rel(raw["score"]),  # type: ignore[arg-type]  # moved code: the value is set on this path
        tempo,
        rel(raw.get("midi")),
        raw.get("melody_track"),
        rel(raw.get("lyrics")),
        **merged,
    )
