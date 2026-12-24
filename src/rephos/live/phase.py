"""The picture from the whole signal, not only from how strong it is.

Every colour on the screen leaks as one complex value: a strength and a phase. Two colours that are
equally strong look the same in the strength alone, however far apart their phases are. Here every
spot is as bright as its value is far from the background's, the value that most of the screen has.
So text shows on its page if either of the two differs."""

from __future__ import annotations

import numpy as np

from rephos.live.folder import to_gray8


class PhaseView:
    """follow() every new picture, then draw() it. The background's value moves on smoothly, and
    another one takes over only where it is clearly more common: else the picture would flicker."""

    KEEP = 0.6            # of the value so far, per picture
    MORE = 1.3            # times as common as the old background a new one has to be
    CELLS = 8             # that the usual spread of the values is divided in, to count them
    NEAR = 0.25           # of that spread: still the same colour

    def __init__(self) -> None:
        self.back: complex | None = None

    def follow(self, img: np.ndarray) -> None:
        x = img.ravel()[::max(1, img.size // 30000)]
        spread = float(x.std())
        if not spread:
            self.back = complex(x[0])
            return
        found, common = self._settle(x, self._most(x, spread), spread)
        if self.back is not None:
            old, before = self._settle(x, self.back, spread)
            if common < self.MORE * before:
                self.back = self.KEEP * self.back + (1 - self.KEEP) * old
                return
        self.back = found

    def _most(self, x: np.ndarray, spread: float) -> complex:
        """The most common value, roughly: the middle of the 2 x 2 cells that hold the most."""
        size = spread / self.CELLS
        n, middle = 8 * self.CELLS, x.mean()
        i, j = (np.clip(np.floor(p / size) + n // 2, 0, n - 1).astype(np.intp)
                for p in ((x - middle).real, (x - middle).imag))
        count = np.bincount(i * n + j, minlength=n * n).reshape(n, n)
        four = count[1:, 1:] + count[:-1, 1:] + count[1:, :-1] + count[:-1, :-1]
        i, j = np.unravel_index(int(four.argmax()), four.shape)
        return complex(middle) + size * complex(i + 1 - n // 2, j + 1 - n // 2)

    def _settle(self, x: np.ndarray, at: complex, spread: float) -> tuple[complex, int]:
        """The middle of the values around this one, and how many there are."""
        many = 0
        for _ in range(3):
            d = x - np.complex64(at)
            near = d.real ** 2 + d.imag ** 2 < (self.NEAR * spread) ** 2
            many = int(np.count_nonzero(near))
            if not many:
                break
            at = complex(x[near].mean())
        return at, many

    def draw(self, img: np.ndarray) -> np.ndarray:
        """The grey picture. The root keeps small differences visible beside large ones, and the
        quarter closest to the background is black, or it would show mostly noise."""
        return to_gray8(np.sqrt(np.abs(img - np.complex64(self.back))), lo_pct=25)
