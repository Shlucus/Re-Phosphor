"""What a DisplayPort 1.x main link sends: scrambler, 8b/10b code and where the pixels sit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PERIOD = 65535  # symbols before the scrambler sequence repeats
RESET_LINES = 512  # lines between scrambler resets
_SIX = (
    "100111 011101 101101 110001 110101 101001 011001 111000 111001 100101 010101 110100 001101 "
    "101100 011100 010111 011011 100011 010011 110010 001011 101010 011010 111010 110011 100110 "
    "010110 110110 001110 101110 011110 101011"
).split()
_FOUR = "1011 1001 0101 1100 1101 1010 0110 1110".split()


@dataclass(frozen=True)
class Mode:
    """Video mode and link. Defaults: 800x600 at 60 Hz on one lane at 1.62 Gbit/s."""

    width: int = 800
    height: int = 600
    h_total: int = 1056
    v_total: int = 628
    pixel_clock: float = 40e6
    link_rate: float = 1.62e9
    lanes: int = 1

    @property
    def symbol_rate(self) -> float:
        return self.link_rate / 10

    @property
    def fill(self) -> float:
        """Share of a lane's symbols that carry pixels while a line is drawn."""
        return self.pixel_clock * 3 / self.lanes / self.symbol_rate


def _bits(s: str) -> int:
    return sum(1 << i for i, c in enumerate(s) if c == "1")


def code_table() -> tuple[np.ndarray, np.ndarray]:
    """(256, 2) ten-bit codes for each byte and running disparity, and whether the byte flips it."""
    code, flip = np.zeros((256, 2), np.uint16), np.zeros(256, bool)
    for byte in range(256):
        x, y = byte & 31, byte >> 5
        for start in (0, 1):
            rd, six, four = start, _bits(_SIX[x]), _bits(_FOUR[y])
            uneven = six.bit_count() != 3
            if rd and (uneven or x == 7):
                six ^= 63
            rd ^= uneven
            if y == 7 and ((not rd and x in (17, 18, 20)) or (rd and x in (11, 13, 14))):
                four = _bits("0111")
            uneven = four.bit_count() != 2
            if rd and (uneven or y == 3):
                four ^= 15
            rd ^= uneven
            code[byte, start] = six | four << 6
            flip[byte] = rd != start
    return code, flip


def scrambler() -> np.ndarray:
    """One period of the bytes the link XORs onto the data (x^16+x^5+x^4+x^3+1, start 0xFFFF)."""
    out, s = np.zeros(PERIOD, np.uint8), 0xFFFF
    for i in range(PERIOD):
        for bit in range(8):
            top = s >> 15
            out[i] |= top << bit
            s = (s << 1 & 0xFFFF) ^ (0x39 if top else 0)
    return out


def symbol_values(freq: float, link_rate: float) -> np.ndarray:
    """(256, 2) complex: what each byte adds to a narrow radio channel at `freq`."""
    turn = np.exp(-2j * np.pi * freq / link_rate * np.arange(10))
    return ((code_table()[0][..., None] >> np.arange(10) & 1) * 2.0 - 1) @ turn


def pixel_symbols(mode: Mode) -> np.ndarray:
    """Position of each pixel byte a lane carries, in symbols from the start of the drawn part.

    Data comes in units of 64 symbols: pixels first, then filler up to the end of the unit."""
    n = mode.width * 3 // mode.lanes
    units = int(np.ceil(n / (64 * mode.fill))) + 1
    ends = np.minimum(np.floor(np.arange(units + 1) * 64 * mode.fill + 1e-9), n).astype(int)
    return np.concatenate(
        [u * 64 + np.arange(b - a) for u, (a, b) in enumerate(zip(ends[:-1], ends[1:], strict=True))]
    )
