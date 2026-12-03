"""Song making: harmony, the band, the mix, and the whole cover pipeline (``song.yaml``).

    toki song song.yaml              # python -m hinase_toki.song.run song.yaml

Needs ``pip install "hinase-toki[song]"``; listening and naturalness use the ``[listen]`` and ``[judge]`` extras.
"""

try:
    import scipy  # noqa: F401
except ImportError:  # pragma: no cover - the [song] extra is missing
    from ..errors import MissingExtra

    raise MissingExtra("song making", "song") from None
