import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "song"))

from fakes import StandIn, make_voice_dir  # noqa: E402


@pytest.fixture
def voice_dir(tmp_path):
    StandIn.calls = []
    return make_voice_dir(tmp_path / "voice")


@pytest.fixture
def voice(voice_dir):
    from hinase_toki.voice import Voice

    return Voice(voice_dir, _session=StandIn)
