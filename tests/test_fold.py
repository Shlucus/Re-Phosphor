import numpy as np
import pytest

from rephos.raster.fold import fold


@pytest.mark.parametrize("size,step", [
    (41448, 0.99999), (41448, 1.0 + 3e-5), (2000, 1.0), (2000, 1 + 1e-12), (2000, 0.93),
    (1125 * 296, 67500 * 296 / 20e6), (4 * 41448, 4 * (1 - 1e-5)), (1001, 2.0001)])
def test_same_as_bincount(size, step):
    rng = np.random.default_rng(0)
    for count in (1, 2, 777, 100_000):
        x = rng.exponential(1, count).astype(np.float32)
        start = float(rng.uniform(0, size))
        idx = (start + step * np.arange(count)).astype(np.int64) % size
        s, sq, c = fold(start, step, size, x, x * x)
        assert np.array_equal(s, np.bincount(idx, x, size))
        assert np.array_equal(sq, np.bincount(idx, x * x, size))
        assert np.array_equal(c, np.bincount(idx, minlength=size))
