"""The picture from the whole signal: rephos.live.phase."""

import numpy as np

from rephos.live.folder import to_gray8
from rephos.live.phase import PhaseView


def page(back: complex, box: complex, turn: float = 0.0, seed: int = 0) -> np.ndarray:
    """A raster of one colour with a box of another on it, a little noise, all of it turned."""
    rng = np.random.default_rng(seed)
    x = np.full((600, 50), back, np.complex64)
    x[100:200, 10:30] = box
    x += 0.05 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return (x * np.exp(1j * turn)).astype(np.complex64)


def stands_out(g: np.ndarray) -> float:
    """How far the box is above the rest, in shades of grey."""
    g = g.astype(float)
    return float(g[100:200, 10:30].mean() - g[300:].mean())


def test_colours_that_are_equally_strong_are_told_apart() -> None:
    for turn in (0.0, 0.7, 1.6, 3.0):
        x, view = page(1, np.exp(1.2j), turn), PhaseView()
        view.follow(x)
        g = view.draw(x)
        assert abs(stands_out(to_gray8(np.abs(x)))) < 10 < 130 < stands_out(g)
        assert g.dtype == np.uint8 and g.shape == x.shape


def test_the_background_stays_dark_while_the_signal_turns() -> None:
    view = PhaseView()
    for i in range(30):
        x = page(1, np.exp(1.2j), 0.02 * i, seed=i)
        view.follow(x)
        assert stands_out(view.draw(x)) > 130


def test_two_equal_halves_do_not_take_turns() -> None:
    view, seen = PhaseView(), []
    for i in range(20):
        x = page(1, 1j, seed=i)
        x[:, : 24 + i % 3] = x[:, : 24 + i % 3] * 1j         # now one is more common, now the other
        view.follow(x)
        seen.append(view.back)
    assert max(abs(b - seen[0]) for b in seen) < 0.1


def test_another_page_is_dark_at_once() -> None:
    view = PhaseView()
    for i in range(10):
        view.follow(page(1, np.exp(1.2j), seed=i))
    x = page(np.exp(1.2j), 1j - 1)
    view.follow(x)
    assert stands_out(view.draw(x)) > 130


def test_an_empty_picture_is_no_trouble() -> None:
    view = PhaseView()
    x = np.zeros((600, 50), np.complex64)
    view.follow(x)
    assert not view.draw(x).any()


def test_a_finer_raster_goes_through_the_same_values() -> None:
    from rephos.live.folder import finer

    x = page(1, 1j)[:, :13]
    for k in (2, 3, 4):
        y = finer(x, k)
        assert y.shape == (600, 13 * k) and y.dtype == np.complex64
        assert np.abs(y[:, ::k] - x).max() < 1e-5
    wave = np.exp(2j * np.pi * 0.37 * np.arange(600 * 13 * 4) / 4).astype(np.complex64)
    off = np.abs(finer(wave[::4].reshape(600, 13), 4).ravel() - wave)
    assert off[400:-400].max() < 0.02                   # what lies between, up to the seam
    assert finer(x, 1) is x
