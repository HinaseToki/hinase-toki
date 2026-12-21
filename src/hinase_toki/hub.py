"""Voices on Hugging Face: names, the cache, downloads."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .errors import DownloadError, VoiceNotFound

__all__ = ["LATEST", "VOICEBANK", "cache_dir", "fetch", "fetch_files", "repo_id"]

ORG = "HinaseToki"
LATEST = "toki-1.6"  # the voice this package version sings with by default
# The newest voice that ships an OpenUtau voicebank (openutau/HinaseToki_1.5.zip). Toki 1.6 has none: a .ustx
# written or baked for a newer voice names this one's voicebank, the singer OpenUtau users actually have.
VOICEBANK = "toki-1.5"
FILES = ["toki.json", "acoustic/*", "variance/*", "vocoder/*", "tension/*"]  # not openutau/ or samples/


def cache_dir() -> Path:
    """``$TOKI_HOME``, else ``~/.cache/hinase_toki``."""
    return Path(os.environ.get("TOKI_HOME") or Path.home() / ".cache" / "hinase_toki")


def repo_id(name: str) -> str:
    """``"toki-1.4"`` -> ``"HinaseToki/toki-1.4"``; ``"latest"`` -> this version's default; ``"org/repo"`` as is."""
    if name == "latest":
        name = LATEST
    if "/" in name:
        return name
    if re.fullmatch(r"toki-\d+\.\d+", name):
        return f"{ORG}/{name}"
    raise VoiceNotFound(f"unknown voice {name!r}: a folder, 'latest', 'toki-X.Y' or a Hugging Face repo id")


def fetch(name: str, *, revision: str | None = None, offline: bool = False) -> Path:
    """The voice's folder in the cache, downloaded first if needed (only the files singing needs)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError

    repo = repo_id(name)
    try:
        folder = snapshot_download(
            repo,
            revision=revision,
            allow_patterns=FILES,
            cache_dir=cache_dir() / "hub",
            local_files_only=offline or os.environ.get("HF_HUB_OFFLINE") == "1",
            etag_timeout=30,
        )
    except RepositoryNotFoundError:
        raise VoiceNotFound(f"no voice {repo!r} on Hugging Face (or no access to it)") from None
    except LocalEntryNotFoundError:
        raise VoiceNotFound(f"{repo!r} is not in the cache and downloads are off (offline)") from None
    except (HfHubHTTPError, OSError) as e:
        raise DownloadError(f"could not download {repo!r}: {e}") from None
    return Path(folder)


def fetch_files(repo: str, files: list[str], *, revision: str | None = None, offline: bool = False) -> Path:
    """A folder holding these files of a Hugging Face model repository (downloaded once)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError

    try:
        folder = snapshot_download(
            repo,
            revision=revision,
            allow_patterns=files,
            cache_dir=cache_dir() / "hub",
            local_files_only=offline or os.environ.get("HF_HUB_OFFLINE") == "1",
            etag_timeout=30,
        )
    except RepositoryNotFoundError:
        raise VoiceNotFound(f"no model {repo!r} on Hugging Face (or no access to it)") from None
    except LocalEntryNotFoundError:
        raise VoiceNotFound(f"{repo!r} is not in the cache and downloads are off (offline)") from None
    except (HfHubHTTPError, OSError) as e:
        raise DownloadError(f"could not download {repo!r}: {e}") from None
    return Path(folder)
