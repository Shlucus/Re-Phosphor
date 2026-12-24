"""The dots and the name on the start pages."""

from __future__ import annotations

import numpy as np

from rephos.live import dither, sidebar


def test_every_threshold_is_there_once_and_neighbours_are_far_apart() -> None:
    m = dither.bayer()
    assert sorted(m.ravel()) == list(range(0, 256, 4))
    assert np.abs(np.diff(m.astype(int), axis=1)).min() >= 64


def test_dots_get_denser_to_the_right_and_move() -> None:
    dots = dither.Dots(100, 160)
    lit = np.mean([dots.cells(s) > 0 for s in np.arange(0, 3, 0.1)], axis=0)
    left, middle, right = (part.mean() for part in np.array_split(lit, 3, axis=1))
    assert left < 0.1 < middle < right
    assert lit[:, 0].max() == 0                  # no edge where the dots begin
    assert (dots.cells(0) != dots.cells(1)).any()
    assert dots.cells(0, glow=1.0).mean() > dots.cells(0).mean()


def test_the_name_falls_into_step() -> None:
    still, off = dither.name(), dither.name(slip=3.0)
    assert still.shape == off.shape == (7, 65)
    assert (still != off).any() and (still.sum(1) == off.sum(1)).all()


def test_the_greens_are_those_of_the_window() -> None:
    im = dither.picture(np.array([[0, 4]]), 3)
    assert im.size == (6, 3)
    assert ["#" + bytes(im.getpixel((x, 0))).hex() for x in (2, 3)] == [sidebar.BACK, sidebar.LOCKED]
