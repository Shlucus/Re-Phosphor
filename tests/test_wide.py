"""A radio with many times the bandwidth may not give a noisier picture, nor a later one."""
import numpy as np
import pytest

from rephos.live.clear import ClearFolder, Wide, clean, smooth


def noise(rows, bins, seed=0):
    r = np.random.default_rng(seed)
    x = r.standard_normal((rows, bins)) + 1j * r.standard_normal((rows, bins))
    return (x * 0.5 ** 0.5).astype(np.complex64)


def page(bins):
    """Lines of text as wide radios and narrow ones see them."""
    x = np.zeros((752, 352), np.complex64)
    for i, y in enumerate(range(100, 650, 40)):
        x[y:y + 14, 50:150 + 12 * i] = 1
    return x.reshape(752, bins, -1).mean(2)


@pytest.mark.parametrize("loud", [1.0, 3.0])
def test_a_wide_radio_is_no_noisier_than_a_narrow_one(loud) -> None:
    narrow, fine = page(44), page(352)
    one = np.ones(narrow.shape, np.float32)
    a = clean(narrow + loud * noise(752, 44), loud ** 2 * one)
    var = np.full(fine.shape, 8 * loud ** 2, np.float32)
    x = fine + 8 ** 0.5 * loud * noise(752, 352)
    b = Wide(1650 / 352).clean(x, var)
    wrong = np.abs(a - narrow).std()
    assert np.abs(b.reshape(752, 44, 8).mean(2) - narrow).std() < 1.05 * wrong
    assert np.abs(b - fine).std() < 0.9 * np.abs(clean(x, var) - fine).std()


@pytest.mark.parametrize("px", [3.7, 4.6, 9.3, 11.0])
def test_the_noise_of_each_level_is_known(px) -> None:
    w = Wide(px)
    x = noise(752, 356)
    low = x
    for s in w.steps:
        low = smooth(low, 0, 2 * s)
    for z, levels in ((low, w.coarse), (x - low, w.fine)):
        for rows, bins, share, _ in levels:
            under = smooth(z, rows, bins)
            assert (np.abs(z - under) ** 2).mean() == pytest.approx(share, rel=0.2)
            z = under


def test_only_a_wide_radio_is_treated_so() -> None:
    made = [ClearFolder(fs, 594e6, -2e5, 8, 1650, 750) for fs in (2.5e6, 16e6)]
    assert made[0].wide is None and len(made[0].cells) == made[0].nc
    assert made[1].wide and len(made[1].cells) == 55 and made[1].cell.sum() == made[1].nc
