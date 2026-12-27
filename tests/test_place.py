"""Where the picture sits in the raster, from the mode's timing (still.PlaceFinder)."""

import numpy as np
import pytest

from rephos.live.mode import COMMON_MODES, PORCHES
from rephos.live.still import BlankingFinder, CarrierFinder


def raster(name: str, bins: int, turns: int = 0, at=(0, 0), seed: int = 1) -> np.ndarray:
    """One averaged raster: a text page with a plain margin, the blanking at one level, the syncs
    at their own, sound sent in the blanking, a little noise; a tone `turns` frame steps off."""
    t, p, r = COMMON_MODES[name], PORCHES[name], np.random.default_rng(seed)
    w, h, ht, vt = t.width, t.height, t.h_total, t.v_total
    px = np.full((vt, ht), 0.3 - 0.6j)
    page = np.full((h, w), 0.8 + 0.2j)
    for _ in range(60):
        y, x = r.integers(0, h - 20), r.integers(0, w - 300)
        page[y:y + 12, x:x + r.integers(50, 300)] = -0.5 + 0.4j
    page[:, :w // 3] = 1.0                   # a plain margin: as even as the blanking
    px[:h, :w] = page
    px[:, w + p.h_front:w + p.h_front + p.h_sync] = -0.7 - 0.1j
    px[h + p.v_front:h + p.v_front + p.v_sync] = 0.1 + 0.9j
    a = w + p.h_front + p.h_sync + 4
    n = min(64, ht - a)
    px[:, a:a + n] += 0.5 * (r.normal(size=(vt, n)) + 1j * r.normal(size=(vt, n)))   # sound
    edges = np.linspace(0, ht, bins + 1).astype(int)
    m = np.roll(np.add.reduceat(px, edges[:-1], axis=1) / np.diff(edges), at, axis=(0, 1))
    m = m + 0.1 * (r.normal(size=m.shape) + 1j * r.normal(size=m.shape))
    return (m.ravel() * np.exp(2j * np.pi * turns * np.arange(m.size) / m.size)).reshape(m.shape)


def finder(name: str, bins: int, timing: bool = True) -> BlankingFinder:
    t = COMMON_MODES[name]
    mode = (t.width, t.height, t.h_total, t.v_total)
    return BlankingFinder((t.v_total, bins), 1 - t.width / t.h_total, t.v_total - t.height,
                          *((mode, PORCHES[name]) if timing else ()))


@pytest.mark.parametrize("name,bins", [("1280x720@60", 56), ("800x600@60", 66),
                                        ("1024x768@60", 52), ("1920x1080@60", 37),
                                        ("640x480@60", 88)])
def test_the_picture_is_placed_from_the_mode_even_on_a_tone_beside_the_right_one(name, bins):
    """594.2 MHz at 1280x720: the page made a tone 3 frame steps off as strong as the right one, the
    blanking then had no one level, and the picture was cut 6 columns too far right (the "H")."""
    wrong = 0
    for turns in (0, 3, -2):
        for at in ((100, 10), (400, 30)):
            m = raster(name, bins, turns, at, seed=turns + 5)
            f = finder(name, bins)
            assert f.look(m) == at and f.turns == turns
            wrong += finder(name, bins, timing=False).look(m) != at
    if name == "800x600@60":
        assert wrong >= 4                       # evenness alone was fooled by the turned tone


def test_a_changing_page_keeps_the_place_in_use():
    f = finder("1280x720@60", 56)
    assert f.look(raster("1280x720@60", 56, at=(100, 10))) == (100, 10)
    r = np.random.default_rng(3)
    noise = r.normal(size=(750, 56)) + 1j * r.normal(size=(750, 56))
    assert f.look(noise) == (100, 10)


def test_a_mode_without_known_syncs_is_placed_as_before():
    f = BlankingFinder((750, 56), 1 - 1280 / 1650, 30, None, None)
    assert f.placer is None
    assert f.look(raster("1280x720@60", 56, at=(100, 10))) == (100, 10)


def test_a_line_a_few_frame_steps_beside_the_tone_is_not_taken_out():
    """It is the picture: taking it out took the page with it."""
    fs, freq, clock, ht, vt = 2.5e6, 594.2e6, 74.25e6, 1650, 750
    frame = clock / ht / vt
    c = CarrierFinder(fs, freq, clock, ht, vt)
    tone = 8 * clock - freq
    t = np.arange(int(fs)) / fs
    r = np.random.default_rng(0)
    x = (np.exp(2j * np.pi * tone * t) + 3 * np.exp(2j * np.pi * (tone + 3 * frame) * t)
         + 0.8 * np.exp(2j * np.pi * (tone + 300e3 + 17) * t)            # another device
         + 0.05 * (r.normal(size=t.size) + 1j * r.normal(size=t.size))).astype(np.complex64)
    c.push(x)
    out = c.others(tone)
    assert any(abs(f - tone - 300e3 - 17) < 50 for f in out)
    assert not any(abs(f - tone - 3 * frame) < 50 for f in out)


def test_after_a_changing_page_all_tone_steps_are_tried_again_at_once():
    """Else the place stayed wrong until the next search over all of them, 10 looks later."""
    f, r = finder("1280x720@60", 56), np.random.default_rng(4)
    for _ in range(2):
        f.look(r.normal(size=(750, 56)) + 1j * r.normal(size=(750, 56)))
    m = raster("1280x720@60", 56, turns=3, at=(200, 20))
    assert f.look(m) == (200, 20) and f.turns == 3
