"""python -m pytest experimental/displayport   (not part of the normal test run)"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from scipy import fft

sys.path.insert(0, str(Path(__file__).parent))
from dp_decode import Decoder, find_scrambler  # noqa: E402
from dp_link import (  # noqa: E402
    PERIOD,
    RESET_LINES,
    Mode,
    code_table,
    pixel_symbols,
    scrambler,
    symbol_values,
)

FS, FREQ, PPM = 2.5e6, 350e6, 14.0


def test_scrambler_and_code():
    assert list(scrambler()[:8]) == [0xFF, 0x17, 0xC0, 0x14, 0xB2, 0xE7, 0x02, 0x82]
    code, _ = code_table()
    assert len(np.unique(code)) == len({(b, int(c)) for b, row in enumerate(code) for c in row})
    assert {int(c).bit_count() for c in code.ravel()} == {4, 5, 6}


def page() -> np.ndarray:
    img = np.full((600, 800), 255, np.uint8)
    img[100:220, 80:400] = 0
    img[300:500, 480:560] = 0
    img[380:420, 160:720] = 0
    return img


def record(mode: Mode, img: np.ndarray, seconds: float, snr_db: float, seed: int = 0) -> np.ndarray:
    """What a narrow radio hears from a still page. Lanes reach it with unequal strength and phase."""
    rng, rate, up = np.random.default_rng(seed), mode.symbol_rate * (1 + PPM * 1e-6), 8
    n = int(seconds * FS)
    fine = np.zeros((n + 8) * up, np.complex64)
    line = mode.h_total / mode.pixel_clock * mode.symbol_rate
    k = np.arange(int(seconds * rate))
    row = np.floor(k / line + 1e-9).astype(int)
    start = np.ceil(row * line - 1e-9).astype(int)
    first = np.ceil(row // RESET_LINES * RESET_LINES * line - 1e-9).astype(int)
    blank = int(round((1 - mode.width / mode.h_total) * line)) + 5
    key, table, (_, flips) = (
        scrambler()[(k - first) % PERIOD],
        symbol_values(FREQ, rate * 10),
        code_table(),
    )
    at = k * (FS * up / rate)
    cell = at.astype(int)
    carrier = np.exp(-2j * np.pi * (FREQ * k / rate % 1)).astype(np.complex64)
    for lane in range(mode.lanes):
        strip = np.zeros((mode.v_total, int(line) + 2), np.uint8)
        where = np.minimum(blank + pixel_symbols(mode), strip.shape[1] - 1)
        strip[: mode.height, where] = np.repeat(img[:, lane :: mode.lanes], 3, 1)
        sent = strip[row % mode.v_total, k - start] ^ key
        rd = np.r_[0, np.cumsum(flips[sent])[:-1] & 1]
        z = table[sent, rd] * (rng.uniform(0.5, 1) * np.exp(1j * rng.uniform(0, 1.2)))
        z = np.roll(z * carrier, 2 * lane)
        fine += np.bincount(cell, z.real, len(fine)) + 1j * np.bincount(cell, z.imag, len(fine))
    spec, m = fft.fft(fine), len(fine) // up
    y = fft.ifft(np.r_[spec[: m // 2], spec[-(m - m // 2) :]])[:n]
    s = np.sqrt((np.abs(y) ** 2).mean() / 2 / 10 ** (snr_db / 10))
    return (y + s * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


@pytest.mark.parametrize("lanes", [1, 4])
def test_picture_comes_back_through_a_narrow_radio(lanes):
    mode, img = Mode(lanes=lanes), page()
    iq = record(mode, img, 0.3, 0.0)
    with ThreadPoolExecutor(4) as pool:
        ppm, first, reset, _ = find_scrambler(iq, mode, FS, FREQ, pool, 4, 30, log=lambda s: None)
        assert abs(ppm - PPM) < 10  # a drift of 10 ppm between resets is a third of a sample
        d = Decoder(iq, mode, FS, FREQ, ppm, first, reset)
        d.align()
        assert abs(d.ppm - PPM) < 0.3
        good, wrong = d.picture(pool), d.picture(pool, shift=5000)

    def match(p):
        coarse = p.reshape(60, 10, 40, 20).mean((1, 3))
        return np.corrcoef(coarse.ravel(), img.reshape(60, 10, 40, 20).mean((1, 3)).ravel())[0, 1]

    assert match(good) > 0.8
    assert abs(match(wrong)) < 0.3
