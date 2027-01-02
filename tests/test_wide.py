"""A radio with many times the bandwidth may not give a noisier picture, nor a later one."""
import numpy as np
import pytest

from rephos.live.clear import ClearFolder, Wide, clean, smooth
from rephos.live.still import StillFolder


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


def test_a_wide_radio_locks_on_to_what_a_narrow_one_hears() -> None:
    line = 74.25e6 / 1650
    for fs, reach in ((2.5e6, 2.5e6), (3.2e6, 3.2e6), (8e6, 2.5e6), (16e6, 2.5e6)):
        s = StillFolder(fs, 595.2e6, -1.2e6, 8, 1650, 750)
        for part in (s.steer, s.lead):
            most = np.abs(s.k.ravel()[part]).max() * line / s.vt
            assert most == pytest.approx(reach / 6, rel=0.1)


def test_beside_a_spot_that_starts_again_nothing_shines() -> None:
    """Its noise, many times that of the rest, is not taken for detail of the picture next to it."""
    var = np.full((752, 356), 0.2, np.float32)
    var[200:232, 150:240] = 20
    x = Wide(1650 / 356).clean(noise(752, 356) * np.sqrt(var), var)
    rim = np.ones(var.shape, bool)
    rim[200:232, 150:240] = False
    rim[:184], rim[248:] = False, False
    rim[:, :143], rim[:, 247:] = False, False
    assert np.abs(x[rim]).std() < 0.08
