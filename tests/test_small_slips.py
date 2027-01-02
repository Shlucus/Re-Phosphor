"""A wide radio and a weak picture: a few samples lost without a word, and another page."""

import numpy as np
import pytest

from rephos.live.clear import ClearFolder

LOUD = 13.0                         # times the signal
FS, CLOCK, H_TOTAL, V_TOTAL = 8e6, 40e6, 1056, 628


@pytest.fixture(scope="module")
def page() -> np.ndarray:
    """One frame as the radio hears it, four values a pixel: text in columns, and the blanking."""
    r = np.random.default_rng(3)
    px = np.full((V_TOTAL, H_TOTAL), 0.3 + 0.2j)
    px[:600, :800] = 1 - 0.4j
    px[:600, :150] = 0.4 + 0.1j
    for y in range(20, 580, 24):
        px[y:y + 12, 180:760] = np.repeat(r.choice([1 - 0.4j, 0.35 + 0.15j], 116), 5)[None]
    x = np.repeat(px.ravel(), 4)
    f = np.fft.fftfreq(x.size, 1 / x.size) * CLOCK / (H_TOTAL * V_TOTAL)
    y = np.fft.ifft(np.where(np.abs(f - 0.08 * FS) < 0.4 * FS, np.fft.fft(x), 0))
    y = y - 0.8 * y.mean()
    return (y / y.std()).astype(np.complex64)


@pytest.mark.parametrize("lost,tail", [(6, 0), (219, 0), (3000, 0), (728, 0.02)])
def test_a_few_lost_samples_are_put_right(page, lost, tail):
    r, off, n, block = np.random.default_rng(0), 0.08 * FS, page.size, int(FS / 20)
    f = ClearFolder(FS, 8 * CLOCK + off, -off, 8, H_TOTAL, V_TOTAL, 60.0)
    at = 0

    def listen(blocks: int) -> None:
        nonlocal at
        for _ in range(blocks):
            t = (at + np.arange(block)) / FS
            z = page[(t * CLOCK * 4 % n).astype(np.int64)] * np.exp(-2j * np.pi * (off * t % 1))
            loud = np.where(r.random(block) < tail, 30.0, 3.0)     # not as even as noise should be
            z = z + loud * (r.normal(size=block) + 1j * r.normal(size=block))
            f.push(z.astype(np.complex64))
            at += block

    listen(80)
    assert f.locked
    before, seconds = f.shown - f.shown.mean(), f.seconds
    at += lost
    listen(40)
    after = f.shown - f.shown.mean()
    assert f.slips == 1 and f.seconds > 0.8 * seconds
    fit = np.fft.ifft2(np.fft.fft2(after) * np.conj(np.fft.fft2(before)))
    assert np.abs(fit).argmax() == 0


def test_another_page_replaces_the_one_before(page):
    """At 16 MS/s no single spot stands out of the noise, and both pages were seen for over a minute."""
    r, off, n, block = np.random.default_rng(0), 0.08 * FS, page.size, int(FS / 20)
    other = np.roll(page.reshape(V_TOTAL, -1)[:600], 12, 0)         # the lines of text are elsewhere
    other = np.concatenate([other, page.reshape(V_TOTAL, -1)[600:]]).ravel()
    f = ClearFolder(FS, 8 * CLOCK + off, -off, 8, H_TOTAL, V_TOTAL, 120.0)
    at = 0

    def listen(blocks: int, what: np.ndarray) -> np.ndarray:
        nonlocal at
        for _ in range(blocks):
            t = (at + np.arange(block)) / FS
            z = what[(t * CLOCK * 4 % n).astype(np.int64)] * np.exp(-2j * np.pi * (off * t % 1))
            z = z + LOUD * (r.normal(size=block) + 1j * r.normal(size=block))
            f.push(z.astype(np.complex64))
            at += block
        return f.mean.copy()

    before = listen(300, page)
    after = listen(60, other)
    bins = ((np.arange(V_TOTAL * f.nc) + 0.5) / f.nc * H_TOTAL * 4).astype(np.int64) % n
    old, new = (p[bins].reshape(V_TOTAL, f.nc) for p in (page, other))
    fit = np.fft.ifft2(np.fft.fft2(before) * np.conj(np.fft.fft2(old)))
    place = np.unravel_index(np.abs(fit).argmax(), before.shape)
    old, new = (np.roll(p, place, (0, 1)) for p in (old, new))
    turn = np.vdot(old, before) / np.vdot(old, old)
    share = (np.vdot(new - old, after / turn - old) / np.vdot(new - old, new - old)).real
    assert share > 0.88
