"""The dense master: three bands held together, a soft clip, then the limiter as ever."""

import numpy as np
import pytest

from hinase_toki._audio import SR
from hinase_toki.song import master as ms


def _two_levels(seed=0):
    rng = np.random.default_rng(seed)
    quiet, loud = 0.03 * rng.standard_normal((12 * SR, 2)), 0.03 * 10**0.5 * rng.standard_normal((12 * SR, 2))
    return np.concatenate([quiet, loud, quiet, loud])


def test_master_dense_reaches_its_loudness_under_the_ceiling():
    y = ms.master_dense(_two_levels(), -12.0, -1.0)
    assert ms.lufs(y) == pytest.approx(-12.0, abs=0.3)
    assert ms.true_peak(y) <= 10 ** (-1 / 20) + 1e-3


def test_master_dense_is_denser_than_master():
    x = _two_levels()
    assert ms.lra(ms.master_dense(x, -12.0)) < ms.lra(ms.master(x, -12.0)) - 2


def test_a_wanted_range_is_approached():
    x = _two_levels()
    assert ms.lra(ms.master_dense(x, -12.0, lra_want=3.0)) < ms.lra(ms.master_dense(x, -12.0))


def test_the_bands_of_a_split_sum_back():
    x = _two_levels()[: 2 * SR]
    parts = ms.split(x, (200.0, 3000.0))
    assert len(parts) == 3 and np.allclose(sum(parts), x, atol=1e-9)
    assert ms.split(x[:, 0], (200.0,))[0].shape == x[:, 0].shape


def test_soft_clip_leaves_what_is_under_the_knee():
    x = np.linspace(-2, 2, 2001)
    y = ms.soft_clip(x, -2.0)
    knee = 10 ** (-2 / 20)
    assert np.allclose(y[np.abs(x) < knee], x[np.abs(x) < knee])
    assert np.abs(y).max() <= 1.0 and np.all(np.diff(y) >= 0)


def test_silence_stays_silence():
    z = np.zeros((SR, 2))
    assert np.allclose(ms.master_dense(z), 0) and np.allclose(ms.multiband(z), 0)
