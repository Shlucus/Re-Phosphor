"""Where the picture sits in the raster, from the mode's timing (still.PlaceFinder)."""

import numpy as np
import pytest

from rephos.live import still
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


def test_the_exact_place_is_only_looked_for_when_the_rough_one_moves(monkeypatch):
    """A look took 20 times as long as before, once a second: on a uConsole it cost signal."""
    f, finer, exact = finder("1280x720@60", 56), still._finer, []
    monkeypatch.setattr(still, "_finer", lambda *a: exact.append(1) or finer(*a))
    for seed in range(4):
        assert f.look(raster("1280x720@60", 56, at=(100, 10), seed=seed)) == (100, 10)
    assert len(exact) == 1
    assert f.look(raster("1280x720@60", 56, at=(300, 30))) == (300, 30)
    assert len(exact) == 2


@pytest.mark.parametrize("name,bins", [("800x600@60", 66), ("1920x1080@60", 37)])
@pytest.mark.parametrize("in_c", [True, False])
def test_running_sums_give_what_the_areas_themselves_do(name, bins, in_c, monkeypatch):
    """The cost of one place, added up value by value."""
    if in_c and still.compiled is None:
        pytest.skip("no C part here")
    if not in_c:
        monkeypatch.setattr(still, "compiled", None)
    t, p = COMMON_MODES[name], PORCHES[name]
    f = still.PlaceFinder(t.width, t.height, t.h_total, t.v_total, p, bins)
    m, a = raster(name, bins, at=(50, 7)).astype(np.complex64), f.areas[1]
    cost = f._costs(m, [0], 1, np.arange(t.v_total))[0]
    on = np.zeros(bins, bool), np.zeros(bins, bool)
    for which, (first, n) in zip(on, (a.edge, a.inside), strict=True):
        which[np.arange(first, first + n) % bins] = True
    blank = np.ones((t.v_total, bins))
    blank[np.ix_(np.arange(-1, t.height + 1), on[0])] = 0
    vsync = np.zeros((t.v_total, 1))
    vsync[t.height + p.v_front:t.height + p.v_front + p.v_sync] = 1
    for y, x in ((50, 7), (50, 8), (0, 0), (t.v_total - 1, bins - 1)):
        at = np.roll(m, (-y, -x), (0, 1))
        page = at[:t.height, on[1]]
        c = np.array([(at * area).sum() for area in (blank, blank * a.hsync, blank * vsync)])
        rest = (np.abs(at) ** 2 * blank).sum() - np.real(np.conj(c) @ a.inverse @ c)
        want = blank.sum() * np.log(rest / blank.sum()) \
            + f.weight * page.size * np.log(page.var())
        assert cost[y, x] == pytest.approx(want, rel=2e-3)


@pytest.mark.parametrize("name,bins", [("800x600@60", 66), ("1920x1080@60", 37)])
def test_places_are_the_same_in_c_and_in_numpy(name, bins, monkeypatch):
    if still.compiled is None:
        pytest.skip("no C part here")
    t = COMMON_MODES[name]
    f = still.PlaceFinder(t.width, t.height, t.h_total, t.v_total, PORCHES[name], bins)
    m = raster(name, bins, turns=2, at=(t.v_total - 3, bins - 2)).astype(np.complex64)

    def run():
        f.found, f.weight = None, 1.0
        rows = np.arange(t.v_total)
        near = np.arange(-4, 5) % t.v_total
        return (f._costs(m, [0, 2, -5], 1, rows), f._costs(m, [1], 1, rows[::4]),
                f._costs(still._finer(m, 4), [2], 4, near)), f.find(m)

    fast, place = run()
    monkeypatch.setattr(still, "compiled", None)
    slow, same = run()
    assert place[:3] == same[:3] and place.sure == pytest.approx(same.sure, abs=1e-3)
    for a, b in zip(fast, slow, strict=True):
        for k in a:
            assert np.abs(a[k] - b[k]).max() < 2e-4 * np.ptp(b[k])


@pytest.mark.parametrize("name,bins", [("1280x720@60", 356), ("800x600@60", 422)])
def test_a_plain_column_as_wide_as_the_blanking_is_not_taken_for_it(name, bins):
    """Mail and chat programs: one plain column between two others, seen at 800x600."""
    t, p, r = COMMON_MODES[name], PORCHES[name], np.random.default_rng(4)
    w, h, ht, vt = t.width, t.height, t.h_total, t.v_total
    px = np.full((vt, ht), 1.5 - 0.3j)
    px[:, w + p.h_front:w + p.h_front + p.h_sync] = 1.3 - 0.9j
    px[h + p.v_front:h + p.v_front + p.v_sync] = 1.5 - 0.45j
    px[:h, :w] = 0.9 + 0.1j
    px[:h, :w // 5] = -1.0 + 0.5j
    a = w // 5 + ht - w
    px[:h, a:w] += np.repeat(np.repeat(0.5 * r.choice([-1, 1], (h // 12 + 1, (w - a) // 8 + 1)), 12, 0),
                             8, 1)[:h, :w - a]
    edges = np.linspace(0, ht, bins + 1).astype(int)
    m = np.roll(np.add.reduceat(px, edges[:-1], axis=1) / np.diff(edges), (100, 30), axis=(0, 1))
    m = m + r.normal(size=m.shape) + 1j * r.normal(size=m.shape)
    row, col = finder(name, bins).look(m.astype(np.complex64))
    assert abs(row - 100) <= 2 and abs(col - 30) <= 2


def test_an_unsure_first_place_gives_way_to_a_surer_one(monkeypatch):
    f = finder("1280x720@60", 56)
    seen = iter([(0.05, 40), (0.02, 20), (0.2, 10), (0.9, 11), (0.1, 30)])

    def find(raster, turns):
        sure, x = next(seen)
        return still.Place(100, float(x), 0, sure)

    monkeypatch.setattr(f.placer, "find", find)
    m = np.zeros((750, 56), np.complex64)
    assert [f.look(m)[1] for _ in range(5)] == [40, 40, 10, 10, 10]


def test_a_place_found_often_wins_over_one_very_close_by(monkeypatch):
    """At 356 bins the first place was 7 bins off, and stayed."""
    f = finder("1280x720@60", 356)
    found = iter([112, 105, 112, 105, 105, 106, 106, 107])

    def find(raster, turns):
        return still.Place(100, float(next(found)), 0, 0.9)

    monkeypatch.setattr(f.placer, "find", find)
    m = np.zeros((750, 356), np.complex64)
    assert [f.look(m)[1] for _ in range(8)] == [112, 112, 112, 112, 112, 106, 106, 106]
