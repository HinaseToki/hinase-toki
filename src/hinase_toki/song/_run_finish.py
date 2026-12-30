"""A cover's last stages: the mix (band, harmony, voice) and the report."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from .._audio import SR, read_wav
from . import _en as en
from . import judge as jd
from . import band as bd
from . import harmony_part as hp
from . import mix as mx
from . import natural as nt
from . import profile as pf
from . import structure as sx
from . import spec as sp
from . import takes as tk
from .band_mix import by_track
from ._run_report import listen_here, previous_reports, write_report  # noqa: E402,F401  (moved; the names stay)
from ._run_steps import _cache, hear, measured, moved_notes, naturalness, next_version  # noqa: E402,F401  (moved; the names stay)


def _run():  # noqa: ANN202 (run, imported when first used: its to_mp3 is the one a test or host replaces)
    from . import run

    return run


PROFILE_PAN = 0.3  # the harmony's place on the profile path when harmony.pan is not set


def mix_settings(m: dict, band_info: dict, beat: float) -> tuple[dict, dict | None]:
    """(the mix settings for this run, the band's stems): the stems leave band_info (it goes into the report); on
    the profile path the settings carry them and the beat to the mix."""
    stems = band_info.pop("_stems", None)
    if m.get("profile"):
        m = {**m, "_beat": beat, "_stems": stems}
    return m, stems


def structure(s: sp.Spec, score: Path, L: np.ndarray, R: np.ndarray) -> sx.Structure:
    """The song's structure, read once and kept as cover/structure.json. A MIDI that cannot be read (the band then
    came from elsewhere) is left out: the sections follow the band's level alone. This runs after every take is
    sung, so no fault in it stops the cover: at worst the structure is only where the band is loud, as before."""
    notes = en.read_score(score)
    try:
        try:
            midi = by_track(s.midi, s.work / "band_tracks.mid") if s.midi else None
            st = sx.read(notes, s.beat, L, R, midi, s.melody_track, s.beats_per_bar)
        except Exception:  # noqa: BLE001  (whatever a MIDI can do to its reader)
            if s.midi is None:
                raise
            st = sx.read(notes, s.beat, L, R, None, None, s.beats_per_bar)
        sx.save(st, s.work / "structure.json")
    except Exception as e:  # noqa: BLE001
        print(f"structure: not read ({type(e).__name__}: {e}); the harmony follows the band's level", flush=True)
        st = sx.Structure(s.beat, s.beats_per_bar, [], [], sx.loud_spans(notes, s.beat, (L + R) / 2, SR), [], [])
    return st


def meant_levels(s: sp.Spec, score: Path, samples: int) -> np.ndarray | None:
    """dB per sample: how loud the performed score asks each moment to be (mix.intent), for the mix to level and
    compress around; None when it asks nothing (a song sung plain) or song.yaml says `mix: {levels: voice}`: the
    voice's own slow level is then what was meant, as in 17.0."""
    if s.mix.get("levels", "score") != "score":
        return None
    from ..score import Score

    sc = Score.load(score)
    sc.tempo = float(s.tempo)
    meant = mx.intent(sc, samples)
    return meant if meant.any() else None


def against_profile(st: np.ndarray, name: str | None) -> dict | None:
    """How far the finished mix is from its profile (the report's table); None if that cannot be worked out: the
    mix is made by then, and a report without the table is better than no report."""
    against = str(name or "band")
    try:
        return {"against": against, "rows": pf.compare(pf.measure(st), pf.load(against))}
    except Exception as e:  # noqa: BLE001
        print(f"profile: not compared ({type(e).__name__}: {e})", flush=True)
        return None


def _mix_and_report(
    s: sp.Spec,
    *,
    voice,
    score0,
    version,
    pick,
    spans,
    P,
    base,
    timing,
    rounds,
    sung_phrases,
    probe_phrases,
    breaths,
    ends,
    rests,
    mended,
    tidied,
    moved,
    smoothed,
    nat_note,
    listen_note,
    rules,
    vocal,
    probe,
    final_rows,
    sung,
    heard,
    final_heard,
    final_mos,
    post_info,
    misheard,
    fixed,
    kept,
    rows,
    have,
    found,
    natural,
) -> dict:
    """Stages 7 (the mix: band, harmony, voice) and 8 (the report) of build."""
    # 7. mix
    m = s.mix
    if s.midi is None and s.band["source"] not in ("audio", "none"):
        raise SystemExit("mix: the spec has no 'midi' for the band")
    L, R, band_info = bd.band(s, s.work, len(voice))
    fir = np.load(s.file(m["band_eq"])) if m.get("band_eq") else None  # type: ignore[arg-type]  # moved code: the value is set on this path
    toward = bool(m.get("profile"))  # the mix toward a profile (mix_profile.py)
    meant = meant_levels(s, score0, len(voice))  # the performed score's dynamics, kept through the chain
    if meant is not None:
        m = {**m, "intent": meant}
    sung_voice = mx.polish(voice, even=not toward, intent=meant) if m.get("tame") else voice
    st_song = structure(s, score0, L, R)
    where_harmony = (sx.spans(st_song, "chorus") if toward else None) or st_song.loud_spans
    harm_wav, harm_info = hp.sing(s, score0, (L + R) / 2, SR, where_harmony)  # 7a. the harmony under the choruses
    band_info.update(harm_info)
    m, _ = mix_settings(m, band_info, s.beat)
    sides = []
    if harm_wav is not None:
        where, under = float(s.harmony.get("pan") or 0.0), float(s.harmony["db"])
        if toward and not where:
            where = PROFILE_PAN
        if where:  # beside the lead (harmony.pan): a voice of its own in the stereo picture
            sides.append(mx.Side(read_wav(harm_wav)[0], where, under))
            band_info["harmony_pan"] = where
        else:  # under the lead, in the centre with it
            sung_voice = mx.with_harmony(sung_voice, read_wav(harm_wav)[0], under)
        print(f"harmony: {harm_info['harmony_phrases']} phrases, {harm_info['harmony_notes']} notes", flush=True)
    for i, v in enumerate(s.voices):  # 7b. the other sung parts, each from its own score, beside the lead
        seed = int(v.get("seed", 21 + i))
        wav = tk.sing(
            {k: x for k, x in s.voice.items() if k != "engine_ten"},  # its own score: what it holds a person wrote
            s.folder / v["score"],
            s.tempo,
            s.work / "voices",
            [seed],
            jobs=1,
            threads=int(s.takes.get("threads", 5)),
            tag=f"v{i}_",
        )[seed]
        sides.append(mx.Side(read_wav(wav)[0], float(v.get("pan", 0.0)), float(v.get("db", -8.0))))
        print(
            f"voice {i + 1}: {v['score']} at {float(v.get('pan', 0.0)):+.2f}, {float(v.get('db', -8.0)):g} dB",
            flush=True,
        )
    band_info["voices"] = len(s.voices)
    st, lowered, clear = mx.mix_clear(sung_voice, L, R, m, fir, sides=sides)
    band_info["lowered_db"] = lowered
    out = s.folder / f"{s.name}_toki_mix_{version}.wav"
    from .master import write as write_stereo

    write_stereo(out, st)
    mix_file = _run().to_mp3(out)
    profile = against_profile(st, m.get("profile"))
    # 8. report
    tr2 = jd.track(voice, SR)
    phrase_pick = [sorted({pick[j] for j in range(len(pick)) if P.owner[j] == p}) for p in range(len(spans))]
    result = {
        "version": version,
        "vocal": str(vocal),
        "mix": str(mix_file),
        "base": base,
        "phrases_from_other_takes": sum(any(k != base for k in ks) for ks in phrase_pick),
        "phrases": len(spans),
        "spans": [[round(a, 3), round(b, 3)] for a, b in spans],
        "pieces": len(P.spans),
        "pieces_from_other_takes": sum(k != base for k in pick),
        "pick": pick,
        "takes": {k: round(jd.faults(r), 1) for k, r in rows.items() if have[k] is None},
        "probe": {k: round(jd.faults(r), 1) for k, r in found.items()} if probe else None,
        "fixed": [p + 1 for p in fixed],
        "kept": sorted(p + 1 for p in kept if p not in fixed),
        "timing": timing,
        "retakes": rounds,
        "sung_phrases": sung_phrases,
        "whole_takes_equal": round(sung_phrases / max(1, len(spans)), 1),
        "probe_phrases": probe_phrases,
        "probe_steps": probe["steps"] if probe else None,
        "notes": jd.summary(final_rows),
        "manner": jd.manner(voice, SR, sung, tr2),
        "breaths": jd.breaths(voice, SR, sung, tr2),
        "breaths_lowered": breaths,
        "ends_eased": ends,
        "clicks": jd.clicks(voice, SR),
        "rests_cleaned": rests,
        "clicks_mended": mended,
        "clarity": round(clear, 3) if clear is not None else None,
        "tidy": tidied,
        "habit_notes": moved,
        "rough_notes_smoothed": smoothed,
        "misheard": {k: v["misheard"] for k, v in heard.items() if have.get(k) is None} if heard else None,
        "final_misheard": final_heard["misheard"] if final_heard else None,
        "naturalness": nt.mean(final_mos) if final_mos else None,
        "naturalness_takes": {k: nt.mean(v) for k, v in natural.items() if have.get(k) is None} or None,
        "naturalness_note": nat_note,
        "listen_note": listen_note,
        "band": band_info,
        "profile": profile,
        "sections": [[x.kind, x.start, x.end] for x in st_song.sections],
        "rules": rules,
        "post": post_info and {k: post_info[k] for k in ("before", "after")},
        "listen_here": listen_here(final_rows, P, spans, pick, misheard, final_mos, kept - set(fixed)),
    }
    write_report(s, result)
    return result
