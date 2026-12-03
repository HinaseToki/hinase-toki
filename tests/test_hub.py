import pytest

from hinase_toki import hub
from hinase_toki.errors import VoiceNotFound


def test_names_resolve_to_repositories():
    assert hub.repo_id("toki-1.4") == "HinaseToki/toki-1.4"
    assert hub.repo_id("latest") == f"HinaseToki/{hub.LATEST}"
    assert hub.repo_id("someone/voice") == "someone/voice"
    with pytest.raises(VoiceNotFound):
        hub.repo_id("nope")


def test_cache_follows_toki_home(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKI_HOME", str(tmp_path))
    assert hub.cache_dir() == tmp_path


def test_offline_without_cache_is_voice_not_found(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKI_HOME", str(tmp_path))
    with pytest.raises(VoiceNotFound, match="offline"):
        hub.fetch("toki-1.4", offline=True)
