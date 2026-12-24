"""The dots on the pages before the picture, and the name above them. Both are drawn on one coarse
grid of square cells, in a few flat greens.

The dots are ordered dithering: every cell has its own fixed threshold, and is lit while the field
under it is stronger than that. So a smooth fade becomes a pattern that thins out in steps. The field
is what the program looks for: waves that leave a cable, here somewhere off the lower right corner.

The name starts out of step, every row shifted a little further than the one above, and falls into
place: what a screen looks like at the moment its line rate is found.

Small arrays and whole numbers only, one value per cell. The result is enlarged at the very end."""

from __future__ import annotations

import numpy as np

BACK = (0x10, 0x12, 0x14)
GREEN = (0xA5, 0xE1, 0x0E)
SHADES = (0.0, 0.17, 0.34, 0.62, 1.0)       # of the green: nothing, then further out to close by
STEPS = (0, 84, 150, 222)                   # field strength where each shade after the first begins
WAVE = 26                                   # cells from one crest to the next
SPEED = 9.0                                 # cells a second

GLYPHS = {
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "-": (".....", ".....", ".....", ".###.", ".....", ".....", "....."),
}


def bayer(doublings: int = 3) -> np.ndarray:
    """The thresholds of a square of 2**doublings cells, 0..255, neighbours far apart."""
    m = np.zeros((1, 1), int)
    for _ in range(doublings):
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m * 256 // m.size).astype(np.uint8)


def palette() -> bytes:
    rgb = [[round(b + s * (g - b)) for b, g in zip(BACK, GREEN, strict=True)] for s in SHADES]
    return bytes(v for colour in rgb for v in colour)


def picture(cells: np.ndarray, size: int):
    """Shades (0..4) as a PIL picture, every cell a square of `size` pixels."""
    from PIL import Image

    im = Image.fromarray(np.ascontiguousarray(cells, np.uint8), mode="L")
    im.putpalette(palette())
    return im.convert("RGB").resize((im.width * size, im.height * size), Image.NEAREST)


class Dots:
    """A field of rows x cols cells that gets denser to the right."""

    def __init__(self, rows: int, cols: int) -> None:
        y, x = np.mgrid[:rows, :cols].astype(np.float32)
        reach = np.hypot((cols + 6 - x) / (cols + 6), 0.55 * (rows + 6 - y) / (rows + 6))
        self.level = (255 * np.clip(1 - reach, 0, 1) ** 1.2).astype(np.uint16)
        far = np.hypot(cols + 6 - x, rows + 6 - y)
        self.at = (far * (256 / WAVE)).astype(np.int32)
        self.threshold = np.tile(bayer(), (rows // 8 + 1, cols // 8 + 1))[:rows, :cols]
        self.shade = np.searchsorted(STEPS, np.arange(256), side="right").astype(np.uint8)
        turn = np.arange(256) * (2 * np.pi / 256)
        self.crest = (256 * (0.62 + 0.38 * np.sin(turn))).astype(np.uint16)

    def cells(self, seconds: float, glow: float = 0.0) -> np.ndarray:
        """glow: 0..1, how much brighter everything is for a moment."""
        moved = int(seconds * SPEED * 256 / WAVE)
        level = self.level * self.crest[(self.at - moved) & 255] >> 8
        if glow > 0:
            level = np.minimum(level * int(256 * (1 + 1.2 * glow)) >> 8, 255)
        return self.shade[level] * (level > self.threshold)


def name(text: str = "RE-PHOSPHOR", slip: float = 0.0) -> np.ndarray:
    """The text in cells, 7 rows high. slip: how many cells every row lags behind the one above."""
    rows = [".".join(GLYPHS[c][r] for c in text) for r in range(7)]
    lit = np.array([[c == "#" for c in row] for row in rows], np.uint8) * (len(SHADES) - 1)
    if slip:
        lit = np.stack([np.roll(row, round(slip * (r + 1))) for r, row in enumerate(lit)])
    return lit
